"""Inventory callable documentation without importing the package under review."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

_SECTION_UNDERLINE = re.compile(r"^-{3,}[ \t]*$")
_RESULT_SECTION = re.compile(r"(?m)^(?:Returns|Yields)(?::[ \t]*$|\n-{3,}[ \t]*$)")


@dataclass(frozen=True)
class _Callable:
    name: str
    line: int
    public: bool
    missing_docstring: bool
    unmentioned_parameters: tuple[str, ...]
    value_annotation: str | None
    has_result_section: bool
    parameters: tuple[str, ...]
    parameter_section: tuple[tuple[str, ...], tuple[str, ...]] | None


def _parameter_names(arguments: ast.arguments, *, is_method: bool = False) -> Iterator[str]:
    """Yield parameter names in signature order, excluding the receiver.

    The receiver is the first positional parameter of a method,
    whatever it is named; a free function parameter that happens
    to be called ``self`` is a real parameter (movement review
    2026-12-16).
    """
    variadic = (arguments.vararg,) if arguments.vararg is not None else ()
    keywords = (arguments.kwarg,) if arguments.kwarg is not None else ()
    positional = (*arguments.posonlyargs, *arguments.args)
    if is_method and positional:
        positional = positional[1:]
    for node in (
        *positional,
        *variadic,
        *arguments.kwonlyargs,
        *keywords,
    ):
        yield node.arg


def _parameter_section(docstring: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Read explicit NumPy-style parameter declarations, without interpreting prose.

    Parameters
    ----------
    docstring
        Dedented callable docstring.

    Returns
    -------
    tuple[tuple[str, ...], tuple[str, ...]] | None
        Ordered parameter names and unrecognized declaration lines, or
        None when no explicit Parameters heading exists.
    """
    lines = docstring.splitlines()
    start = next(
        (
            index + 2
            for index in range(len(lines) - 1)
            if lines[index].rstrip() == "Parameters"
            and _SECTION_UNDERLINE.fullmatch(lines[index + 1])
        ),
        None,
    )
    if start is None:
        return None
    names: list[str] = []
    unrecognized: list[str] = []
    for index in range(start, len(lines)):
        line = lines[index]
        if (
            index + 1 < len(lines)
            and line
            and not line[0].isspace()
            and _SECTION_UNDERLINE.fullmatch(lines[index + 1])
        ):
            break
        if not line.strip() or line[0].isspace():
            continue
        declaration, separator, annotation = line.partition(":")
        parts = tuple(part.strip() for part in declaration.split(","))
        declared = tuple(part.lstrip("*") for part in parts)
        if (separator and not annotation.strip()) or not all(
            name.isidentifier() and len(part) - len(name) <= 2
            for part, name in zip(parts, declared, strict=True)
        ):
            unrecognized.append(line)
        else:
            names.extend(declared)
    return tuple(names), tuple(unrecognized)


def _value_annotation(annotation: ast.expr | None) -> str | None:
    """Read the return annotation for a callable that advertises a value."""
    if annotation is None:
        return None
    value = (
        annotation.value
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str)
        else ast.unparse(annotation)
    )
    parts = value.split(".")
    if parts[-1] in ("None", "NoneType", "NoReturn", "Never") and all(
        part.isidentifier() for part in parts
    ):
        return None
    return value


def _dotted_name(node: ast.expr) -> str | None:
    """Trailing name of a Name/Attribute/Call decorator or base.

    ``@dataclass(frozen=True)`` is a Call whose func carries the
    name; the bare-name-only reading missed every call-form
    decorator (BH20-33).
    """
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


_FUNCTIONAL_CLASSES = {"NamedTuple", "TypedDict", "Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"}
_CLASS_CALLABLES = {"dataclass", "NamedTuple", "TypedDict"} | _FUNCTIONAL_CLASSES


def _functional_fields(value: ast.Call) -> tuple[str, ...]:
    """Field/member names of a functional class construction, if literal."""
    if len(value.args) < 2:
        return ()
    second = value.args[1]
    fields: list[str] = []
    if isinstance(second, (ast.List, ast.Tuple)):
        for element in second.elts:
            if isinstance(element, ast.Tuple) and element.elts:
                first = element.elts[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    fields.append(first.value)
            elif isinstance(element, ast.Constant) and isinstance(element.value, str):
                fields.append(element.value)
    elif isinstance(second, ast.Dict):
        for key in second.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                fields.append(key.value)
    return tuple(name for name in fields if not name.startswith("_"))


def _definitions(
    node: ast.AST,
    parents: tuple[str, ...],
    public: bool,
    *,
    in_class: bool = False,
    class_doc: str = "",
    is_init_module: bool = False,
) -> Iterator[_Callable]:
    """Yield function and method contracts, marking nested definitions private."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = (*parents, child.name)
            doc = ast.get_docstring(child) or ""
            # A public class's __init__ is a public callable whose
            # parameters the class docstring documents (movement
            # review 2026-12-16: underscore privacy hid them).
            is_init = in_class and child.name == "__init__"
            if is_init and not doc:
                doc = class_doc
            decorators = {
                name
                for decorator in child.decorator_list
                if (name := _dotted_name(decorator)) is not None
            }
            parameters = tuple(
                _parameter_names(
                    child.args, is_method=in_class and "staticmethod" not in decorators
                )
            )
            omitted = tuple(
                name for name in parameters if not re.search(rf"\b{re.escape(name)}\b", doc)
            )
            yield _Callable(
                ".".join(names),
                child.lineno,
                public and (is_init or not child.name.startswith("_")),
                not doc,
                omitted,
                _value_annotation(child.returns),
                bool(_RESULT_SECTION.search(doc)),
                parameters,
                _parameter_section(doc),
            )
            yield from _definitions(child, names, False)
        elif isinstance(child, ast.ClassDef):
            decorators = {
                name
                for node in (*child.decorator_list, *child.bases)
                if (name := _dotted_name(node)) is not None
            }
            if (
                public
                and not child.name.startswith("_")
                and decorators & _CLASS_CALLABLES
                and not any(
                    isinstance(c, ast.FunctionDef) and c.name == "__init__" for c in child.body
                )
            ):
                is_enum = bool(decorators & _FUNCTIONAL_CLASSES - {"NamedTuple", "TypedDict"})
                fields = tuple(
                    c.target.id
                    for c in child.body
                    if isinstance(c, ast.AnnAssign)
                    and isinstance(c.target, ast.Name)
                    and not c.target.id.startswith("_")
                )
                if is_enum:
                    fields += tuple(
                        target.id
                        for c in child.body
                        if isinstance(c, ast.Assign)
                        for target in c.targets
                        if isinstance(target, ast.Name) and not target.id.startswith("_")
                    )
                doc = ast.get_docstring(child) or ""
                yield _Callable(
                    ".".join((*parents, child.name)),
                    child.lineno,
                    True,
                    not doc,
                    tuple(f for f in fields if f not in doc),
                    None,
                    False,
                    fields,
                    None,
                )
            yield from _definitions(
                child,
                (*parents, child.name),
                public and not child.name.startswith("_"),
                in_class=True,
                class_doc=ast.get_docstring(child) or "",
            )
        elif isinstance(child, (ast.Assign, ast.AnnAssign)) and isinstance(child.value, ast.Lambda):
            # A module-level lambda assignment is a callable with
            # no docstring surface (movement review 2026-12-16).
            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    parameters = tuple(_parameter_names(child.value.args, is_method=in_class))
                    yield _Callable(
                        ".".join((*parents, target.id)),
                        child.lineno,
                        public and not target.id.startswith("_"),
                        True,
                        parameters,
                        None,
                        False,
                        parameters,
                        None,
                    )
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            # Re-export surface: __init__ imports, and explicit
            # public aliases anywhere, are public callables (BH19-23).
            # ALL-CAPS bound names are constants by convention, not
            # callables (explicit accept); measured 2026-12-24: 17 of
            # the 93 newly-missing were caps constant aliases.
            for alias in child.names:
                bound = alias.asname or alias.name.split(".")[0]
                if (
                    public
                    and not bound.startswith("_")
                    and not bound.isupper()
                    and (alias.asname is not None or is_init_module)
                ):
                    yield _Callable(
                        ".".join((*parents, bound)),
                        child.lineno,
                        True,
                        True,
                        (),
                        None,
                        False,
                        (),
                        None,
                    )
        elif isinstance(child, (ast.Assign, ast.AnnAssign)) and child.value is not None:
            # Callable-shaped values only: name/attribute aliases,
            # partial() factories, tuple-unpacked aliases. Public
            # constants and arbitrary call results are not callables
            # statically (explicit accept, BH19-23 design).
            def callable_shaped(value: ast.expr) -> bool:
                if isinstance(value, (ast.Name, ast.Attribute)):
                    return True
                if isinstance(value, ast.NamedExpr):
                    return callable_shaped(value.value)
                if isinstance(value, ast.Subscript):
                    # g = globals()["f"] / vars()["f"] dynamic alias.
                    return isinstance(value.value, ast.Call) and _dotted_name(value.value) in (
                        "globals",
                        "vars",
                        "locals",
                    )
                return isinstance(value, ast.Call) and _dotted_name(value) in (
                    "partial",
                    "partialmethod",
                    "getattr",
                )

            targets = child.targets if isinstance(child, ast.Assign) else [child.target]
            pairs: list[tuple[ast.expr, ast.expr]] = []
            for target in targets:
                if (
                    isinstance(target, ast.Tuple)
                    and isinstance(child.value, ast.Tuple)
                    and len(target.elts) == len(child.value.elts)
                ):
                    pairs.extend(zip(target.elts, child.value.elts, strict=True))
                else:
                    pairs.append((target, child.value))
            for target, value in pairs:
                # Functional class constructions (BH20-33):
                # Point = NamedTuple(...), Cfg = TypedDict(...),
                # Color = Enum(...) are public callable classes.
                if (
                    isinstance(target, ast.Name)
                    and public
                    and not target.id.startswith("_")
                    and isinstance(value, ast.Call)
                    and _dotted_name(value) in _FUNCTIONAL_CLASSES
                ):
                    fields = _functional_fields(value)
                    yield _Callable(
                        ".".join((*parents, target.id)),
                        child.lineno,
                        True,
                        True,
                        fields,
                        None,
                        False,
                        fields,
                        None,
                    )
                    continue
                targets = [target]
                if isinstance(value, ast.NamedExpr):
                    # h = (alias := f): both names bind the callable.
                    targets.append(value.target)
                for alias_target in targets:
                    if (
                        isinstance(alias_target, ast.Name)
                        and public
                        and not alias_target.id.startswith("_")
                        and not alias_target.id.isupper()
                        and callable_shaped(value)
                    ):
                        yield _Callable(
                            ".".join((*parents, alias_target.id)),
                            child.lineno,
                            True,
                            True,
                            (),
                            None,
                            False,
                            (),
                            None,
                        )
        elif (
            isinstance(child, ast.Expr)
            and isinstance(child.value, ast.NamedExpr)
            and isinstance(child.value.target, ast.Name)
            and public
            and not child.value.target.id.startswith("_")
            and not child.value.target.id.isupper()
            and isinstance(child.value.value, (ast.Name, ast.Attribute))
        ):
            yield _Callable(
                ".".join((*parents, child.value.target.id)),
                child.lineno,
                True,
                True,
                (),
                None,
                False,
                (),
                None,
            )
        else:
            yield from _definitions(child, parents, public, in_class=in_class, class_doc=class_doc)


def _package_modules(source: Path) -> Iterator[tuple[str, list[_Callable]]]:
    """Parse and enumerate package modules in stable path order."""
    files = sorted((source / "model_protocol_lab").rglob("*.py"))
    if not files:
        raise ValueError("model_protocol_lab source modules are missing")
    for path in files:
        name = path.relative_to(source).as_posix()
        parsed = ast.parse(path.read_bytes(), filename=name)
        yield name, list(_definitions(parsed, (), True, is_init_module=path.name == "__init__.py"))


def audit(source: Path) -> dict[str, object]:
    """Inventory missing docstrings and parameter names in package source.

    Parameters
    ----------
    source
        Checkout or extracted archive containing ``model_protocol_lab``.

    Returns
    -------
    dict[str, object]
        Sorted module summaries and callable locations for lexical review.
        A matched name records its presence in the docstring. Reviewers
        check the meaning and actual return values against the implementation.

    Raises
    ------
    ValueError
        The source contains no package modules.
    OSError
        A source file could not be read.
    SyntaxError
        Python source could not be parsed.
    """
    modules = []
    totals = {"modules": 0, "callables": 0, "public": 0, "missing": 0, "review": 0}
    for module, entries in _package_modules(source):
        public = [entry for entry in entries if entry.public]
        targets = [
            {
                "name": entry.name,
                "line": entry.line,
                "missing_docstring": entry.missing_docstring,
                "unmentioned_parameters": list(entry.unmentioned_parameters),
            }
            for entry in public
            if entry.missing_docstring or entry.unmentioned_parameters
        ]
        totals["modules"] += 1
        totals["callables"] += len(entries)
        totals["public"] += len(public)
        totals["missing"] += sum(entry.missing_docstring for entry in public)
        totals["review"] += sum(bool(entry.unmentioned_parameters) for entry in public)
        modules.append({"path": module, "public": len(public), "targets": targets})
    if totals["callables"] == 0 or totals["public"] == 0:
        raise ValueError("callable audit denominator is zero; refusing a clean inventory")
    return {"totals": totals, "modules": modules}


def audit_returns(source: Path) -> dict[str, object]:
    """Find value annotations without an explicit Returns or Yields heading.

    Parameters
    ----------
    source
        Checkout or extracted archive containing ``model_protocol_lab``.

    Returns
    -------
    dict[str, object]
        Count of public value annotations and review locations grouped by
        module. Single-sentence descriptions can be valid contracts, so
        reviewers check these locations against the callable behavior.
    """
    modules = []
    totals = {"modules": 0, "value_annotations": 0, "review": 0}
    for path, entries in _package_modules(source):
        public = [entry for entry in entries if entry.public and entry.value_annotation is not None]
        targets = [
            {"name": entry.name, "line": entry.line, "return_annotation": entry.value_annotation}
            for entry in public
            if not entry.has_result_section
        ]
        totals["modules"] += 1
        totals["value_annotations"] += len(public)
        totals["review"] += len(targets)
        if targets:
            modules.append({"path": path, "targets": targets})
    return {"totals": totals, "modules": modules}


def audit_sections(source: Path) -> dict[str, object]:
    """Compare explicit Parameters declarations with signature order.

    Parameters
    ----------
    source
        Checkout or extracted archive containing the package.

    Returns
    -------
    dict[str, object]
        Counts and review targets for present NumPy-style parameter
        sections. A concise docstring without a section is not a
        violation; meaning, descriptions and types need human review.
    """
    totals = {"modules": 0, "public": 0, "sections": 0, "review": 0}
    modules = []
    for path, entries in _package_modules(source):
        totals["modules"] += 1
        targets = []
        for entry in entries:
            if not entry.public:
                continue
            totals["public"] += 1
            if entry.parameter_section is None:
                continue
            totals["sections"] += 1
            documented, unrecognized = entry.parameter_section
            expected = entry.parameters
            unique = tuple(dict.fromkeys(documented))
            missing = [name for name in expected if name not in documented]
            unknown = [name for name in unique if name not in expected]
            duplicates = [name for name in unique if documented.count(name) > 1]
            out_of_order = tuple(name for name in unique if name in expected) != tuple(
                name for name in expected if name in documented
            )
            if missing or unknown or duplicates or unrecognized or out_of_order:
                targets.append(
                    {
                        "name": entry.name,
                        "line": entry.line,
                        "signature_parameters": list(expected),
                        "documented_parameters": list(documented),
                        "missing_parameters": missing,
                        "unknown_parameters": unknown,
                        "duplicate_parameters": duplicates,
                        "unrecognized_declarations": list(unrecognized),
                        "out_of_order": out_of_order,
                    }
                )
        if targets:
            totals["review"] += len(targets)
            modules.append({"path": path, "targets": targets})
    return {"totals": totals, "modules": modules}


def main(argv: list[str] | None = None) -> int:
    """Print a JSON inventory for the checkout selected by ``argv``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("."), help="checkout or source archive root"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--returns", action="store_true", help="inspect explicitly documented return sections"
    )
    mode.add_argument(
        "--sections",
        action="store_true",
        help="compare explicit parameter declarations with signatures",
    )
    args = parser.parse_args(argv)
    try:
        if args.sections:
            report = audit_sections(args.source)
        elif args.returns:
            report = audit_returns(args.source)
        else:
            report = audit(args.source)
    except (OSError, SyntaxError, ValueError) as error:
        print(f"callable audit: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
