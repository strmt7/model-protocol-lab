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


def _parameter_names(arguments: ast.arguments) -> Iterator[str]:
    """Yield parameter names in signature order, excluding receivers."""
    variadic = (arguments.vararg,) if arguments.vararg is not None else ()
    keywords = (arguments.kwarg,) if arguments.kwarg is not None else ()
    for node in (
        *arguments.posonlyargs,
        *arguments.args,
        *variadic,
        *arguments.kwonlyargs,
        *keywords,
    ):
        if node.arg not in ("self", "cls"):
            yield node.arg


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


def _definitions(node: ast.AST, parents: tuple[str, ...], public: bool) -> Iterator[_Callable]:
    """Yield function and method contracts, marking nested definitions private."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names = (*parents, child.name)
            doc = ast.get_docstring(child) or ""
            omitted = tuple(
                name
                for name in _parameter_names(child.args)
                if not re.search(rf"\b{re.escape(name)}\b", doc)
            )
            yield _Callable(
                ".".join(names),
                child.lineno,
                public and not child.name.startswith("_"),
                not doc,
                omitted,
                _value_annotation(child.returns),
                bool(_RESULT_SECTION.search(doc)),
            )
            yield from _definitions(child, names, False)
        elif isinstance(child, ast.ClassDef):
            yield from _definitions(
                child, (*parents, child.name), public and not child.name.startswith("_")
            )
        else:
            yield from _definitions(child, parents, public)


def _package_modules(source: Path) -> Iterator[tuple[str, list[_Callable]]]:
    """Parse and enumerate package modules in stable path order."""
    files = sorted((source / "model_protocol_lab").rglob("*.py"))
    if not files:
        raise ValueError("model_protocol_lab source modules are missing")
    for path in files:
        name = path.relative_to(source).as_posix()
        parsed = ast.parse(path.read_bytes(), filename=name)
        yield name, list(_definitions(parsed, (), True))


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


def main(argv: list[str] | None = None) -> int:
    """Print a JSON inventory for the checkout selected by ``argv``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("."), help="checkout or source archive root"
    )
    parser.add_argument(
        "--returns", action="store_true", help="inspect explicitly documented return sections"
    )
    args = parser.parse_args(argv)
    try:
        report = audit_returns(args.source) if args.returns else audit(args.source)
    except (OSError, SyntaxError, ValueError) as error:
        print(f"callable audit: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
