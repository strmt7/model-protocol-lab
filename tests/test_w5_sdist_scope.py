"""W5 push 3 (RR-12) — the sdist scope is declared, and the declaration is pinned.

The finding: the sdist shipped the full test suite while part of it
audits the checkout itself, so a recipient running the tarball's
tests met unexplained collection errors and failures. The fix is a
declared scope: ``tests/CHECKOUT_ONLY`` names every module that
needs checkout content, with the reason per module, and
``tools/sdist_scope.py`` executes the remaining declared scope from
the sdist alone.

These tests pin the contract from the checkout side (the runner
itself is the artifact-side execution, wired into the release
workflow):

* the manifest parses under the runner's own parser, is sorted, and
  every entry names a real test-layer module (a module that is both
  heavy and checkout-bound appears in both declarations);
* every base/posix module that imports the checkout's ``tools``
  package at module or class level — the collection-blocking class —
  is listed (a module that gains such an import without joining the
  manifest fails here, before the runner ever runs);
* every listed module's source carries at least one checkout-content
  reference, so a listing cannot be fabricated for a module that
  does not touch the checkout;
* the parser refuses reasonless, duplicated, or malformed entries;
* MANIFEST.in actually ships the two scope contracts, and the
  release workflow runs the runner against the built sdist.
"""

from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests._test_conventions import nonempty_glob  # noqa: E402
from tools import artifact_census  # noqa: E402
from tools import sdist_scope as scope  # noqa: E402
from tools.release_tree import excluded as _release_excluded  # noqa: E402

TESTS_DIR = REPO_ROOT / "tests"

# Substrings that evidence a checkout-content reference in a module's
# source. Deliberately broad: this is an anti-fabrication tripwire
# for manifest entries, not the derivation itself (the derivation is
# the executed sdist-only run recorded for RR-12).
_CHECKOUT_TOKENS = (
    "examples/",
    "docs/",
    ".github/",
    "tools/",
    "from tools",
    "DEVELOPMENT_PLAN",
    "CITATION.cff",
    "VALIDATION.md",
    "mkdocs.yml",
    "pylock.toml",
    "_collect_cache",
    "test_layers",
    "installed distribution",
    "make_sample_report",
    "sample-report",
    "fixtures.json",
    "fixtures.csv",
    "workflows/",
    "USAGE.md",
    "marker_census.json",
    ".gitleaks.toml",
)


def _manifest_entries() -> list[tuple[str, str]]:
    """Parse the shipped manifest with the runner's own parser."""
    return scope.parse_checkout_only((TESTS_DIR / "CHECKOUT_ONLY").read_text(encoding="utf-8"))


def _layers() -> tuple[list[str], list[str]]:
    """(in-scope, hf) module lists from the layer manifest."""
    return scope.layer_scope((TESTS_DIR / "test_layers.json").read_text(encoding="utf-8"))


def _top_level_tools_imports(path: Path) -> list[str]:
    """tools.* imports at module or class level (the layer semantics:
    what an import of the module itself would execute).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []

    def visit(body: list[ast.stmt]) -> None:
        """Visit."""
        for node in body:
            if isinstance(node, ast.Import):
                found.extend(a.name for a in node.names if a.name.split(".")[0] == "tools")
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] == "tools":
                    found.append(node.module or "")
            elif isinstance(node, ast.ClassDef):
                visit(node.body)

    visit(tree.body)
    return found


# BH19-18: checkout-taint pin. A shipped (sdist-scope) module must
# not touch checkout-only content in any spelling: the cycle-288 pin
# caught only nonempty_glob(REPO / "docs", ...) with the segment in
# the first argument, and 17 of 20 mutated shapes survived it.
# The analysis below taints path construction from checkout segment
# / root-file literals, propagates through assignments and helper
# summaries (local, shipped-helper, and listed-module helpers
# reachable by import from shipped modules — listed modules
# themselves stay exempt, they legitimately read the checkout, but
# a shipped call into one is flagged at the call site), and flags
# sinks: nonempty_glob/rglob in any argument position or spelling,
# direct collections, reads, existence-skip guards, and
# path-shaped checkout literals passed as call arguments (the
# CLI-arg shape). Propagation is path-construction only, never
# arbitrary calls, so an MCP method string like "tools/call"
# returned by a helper does not taint its callers.
# BH20-15: the taint set is derived, not enumerated — every
# checkout root entry that the sdist does not ship. Shipped root
# files come from the artifact census; the shipped trees are the
# package and the test suite; generated state (caches, build
# outputs, egg-info) is excluded by the release tree's own rule.
# A new unshipped root file/segment therefore joins the taint set
# by construction, and one that starts shipping leaves it.
_SHIPPED_ROOT_ENTRIES = frozenset(artifact_census._ROOT_FILES) | {
    "model_protocol_lab",
    "tests",
}
# Gitignored plain names are generated state, not checkout content
# (out/, site/, models/): derived from .gitignore, not enumerated.
_GITIGNORED_ROOT_NAMES = frozenset(
    line.strip().rstrip("/")
    for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith(("#", "!", "*")) and "*" not in line
)
_CHECKOUT_ROOT_ENTRIES = tuple(
    entry
    for entry in sorted(REPO_ROOT.iterdir(), key=lambda path: path.name)
    if entry.name not in _SHIPPED_ROOT_ENTRIES
    and entry.name not in _GITIGNORED_ROOT_NAMES
    and not _release_excluded(entry.name, at_root=True, directory=entry.is_dir())
)
_CHECKOUT_SEGMENTS = frozenset(entry.name for entry in _CHECKOUT_ROOT_ENTRIES if entry.is_dir())
_CHECKOUT_ROOT_FILES = tuple(entry.name for entry in _CHECKOUT_ROOT_ENTRIES if not entry.is_dir())
# (module, sink kind, segment) -> reason. Empty at landing: the one
# present-tense offence (test_gitleaks_sensitivity.py reading
# .gitleaks.toml, BH19-17) is fixed by listing that module, not by
# excepting it here.
_CHECKOUT_TAINT_EXCEPTIONS: dict[tuple[str, str, str], str] = {}
# CLI-arg segments: every checkout segment; tools/ is handled by
# the dot rule in _cli_literal_labels (MCP "tools/call" has no dot,
# a tools/*.py path does).
_CLI_ARG_SEGMENTS = tuple(sorted(_CHECKOUT_SEGMENTS))


def _taint_const_str(node: ast.expr, env: dict[str, str]) -> str | None:
    """Constant-fold a string expression (concat/f-string/join)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _taint_const_str(node.left, env)
        right = _taint_const_str(node.right, env)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            part = _taint_const_str(
                value.value if isinstance(value, ast.FormattedValue) else value, env
            )
            if part is None:
                return None
            parts.append(part)
        return "".join(parts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and node.args
        and isinstance(node.args[0], (ast.List, ast.Tuple))
    ):
        separator = _taint_const_str(node.func.value, env)
        parts = [_taint_const_str(element, env) for element in node.args[0].elts]
        if separator is not None and all(part is not None for part in parts):
            return separator.join(part for part in parts if part is not None)
    # BH20-23 segment constructions: '{}'.format('docs'),
    # b'docs'.decode(), chr(100) + 'ocs', 'scod'[::-1].
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
    ):
        template = _taint_const_str(node.func.value, env)
        args = [_taint_const_str(argument, env) for argument in node.args]
        if template is not None and all(arg is not None for arg in args):
            try:
                return template.format(*args)
            except (IndexError, KeyError, ValueError):
                return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "decode"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, bytes)
    ):
        try:
            return node.func.value.value.decode()
        except UnicodeDecodeError:
            return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "chr"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, int)
    ):
        try:
            return chr(node.args[0].value)
        except (ValueError, OverflowError):
            return None
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        text = _taint_const_str(node.value, env)
        step = node.slice.step
        if (
            text is not None
            and node.slice.lower is None
            and node.slice.upper is None
            and isinstance(step, ast.UnaryOp)
            and isinstance(step.op, ast.USub)
            and isinstance(step.operand, ast.Constant)
            and step.operand.value == 1
        ):
            return text[::-1]
    return None


def _segment_labels(text: str) -> set[str]:
    """Checkout labels for a literal's path segments."""
    labels = set()
    parts = text.replace("\\", "/").split("/")
    for index, part in enumerate(parts):
        if part in _CHECKOUT_ROOT_FILES:
            labels.add(f"checkout:{part}")
        elif part in _CHECKOUT_SEGMENTS:
            # MCP method names ("tools/call") are not paths; a
            # tools/ path in file shape (tools/foo.py) or the bare
            # segment itself still taints.
            if (
                part == "tools"
                and index + 1 < len(parts)
                and "." not in "/".join(parts[index + 1 :])
            ):
                continue
            labels.add(f"checkout:{part}")
    return labels


def _bare_string_labels(text: str) -> set[str]:
    """Labels for a bare string value (assignment/return position).

    Restricted so a non-path string that merely contains a segment
    (the MCP method "tools/call") does not taint: the value must be
    exactly a segment/root file, or path-shaped under a segment
    other than tools/ (whose method-name collision is the known
    false-positive class). A tools/ path used directly at a sink
    still flags there; only the through-a-variable form is traded.
    """
    if text in _CHECKOUT_SEGMENTS or text in _CHECKOUT_ROOT_FILES:
        return {f"checkout:{text}"}
    head = text.replace("\\", "/").split("/", 1)[0]
    if "/" in text and head in _CHECKOUT_SEGMENTS:
        # tools/ paths taint only in file shape (tools/foo.py);
        # the MCP method "tools/call" carries no dot.
        if head == "tools" and "." not in text.split("/", 1)[1]:
            return set()
        return {f"checkout:{head}"}
    return set()


class _TaintModule:
    """One parsed test module: imports, calls, assignments, functions."""

    def __init__(self, filename: str, source: str) -> None:
        self.filename = filename
        self.tree = ast.parse(source)
        self.imported_names: dict[str, tuple[str, str]] = {}
        self.imported_modules: dict[str, str] = {}
        self.referenced: set[str] = set()
        self.sink_aliases: set[str] = set()
        self.os_aliases: set[str] = set()
        self.glob_aliases: set[str] = set()
        self.bare_collection_kinds: dict[str, str] = {}
        self.calls: list[ast.Call] = []
        self.assignments: list[tuple[list[str], ast.expr]] = []
        self.module_assignments: list[tuple[str, ast.expr]] = []
        self.functions: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
        # BH20-23: class -> method names (staticmethod/instance
        # helper summaries), bound sink aliases (g = path.glob),
        # and dynamic imports of sibling test modules.
        self.class_methods: dict[str, set[str]] = {}
        self.bound_sink_aliases: dict[str, tuple[str, ast.expr]] = {}
        self.dynamic_imports: dict[int, str] = {}
        self.called_names: set[str] = set()
        self.string_lists: dict[str, list[str]] = {}
        # CLI-arg labels per call, computed once: the fixpoint
        # rescans calls, and re-walking argument subtrees for
        # path-shaped literals each pass dominated the census cost.
        self.cli_labels: dict[int, set[str]] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self._collect_import(node)
            elif isinstance(node, ast.Call):
                self.calls.append(node)
                cli: set[str] = set()
                for argument in (*node.args, *(kw.value for kw in node.keywords)):
                    for child in ast.walk(argument):
                        if isinstance(child, ast.Constant) and isinstance(child.value, str):
                            text = child.value.replace("\\", "/")
                            head = text.split("/", 1)[0]
                            if "/" in text and head in _CLI_ARG_SEGMENTS:
                                if head == "tools" and "." not in text.split("/", 1)[1]:
                                    continue
                                cli.add(f"checkout:{head}")
                            elif text in _CHECKOUT_ROOT_FILES:
                                cli.add(f"checkout:{text}")
                    # Bare segment in an argv-shaped list/tuple:
                    # subprocess.run(['ls', 'docs']). Restricted to
                    # subprocess-shaped calls so a CLI subcommand
                    # named like a segment (fixtures fuzz) is clean.
                    _func = node.func
                    _func_name = (
                        _func.id
                        if isinstance(_func, ast.Name)
                        else _func.attr
                        if isinstance(_func, ast.Attribute)
                        else ""
                    )
                    if _func_name in (
                        "run",
                        "Popen",
                        "call",
                        "check_call",
                        "check_output",
                        "run_cli",
                    ) and isinstance(argument, (ast.List, ast.Tuple)):
                        for element in argument.elts:
                            if (
                                isinstance(element, ast.Constant)
                                and isinstance(element.value, str)
                                and element.value in _CHECKOUT_SEGMENTS
                            ):
                                cli.add(f"checkout:{element.value}")
                if cli:
                    self.cli_labels[id(node)] = cli
                # Dynamic import of a sibling test module:
                # importlib.import_module('tests.test_listed').
                func = node.func
                if node.args and (
                    (isinstance(func, ast.Name) and func.id in ("import_module", "__import__"))
                    or (isinstance(func, ast.Attribute) and func.attr == "import_module")
                ):
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        parts = first.value.split(".")
                        if len(parts) == 2 and parts[0] == "tests":
                            home = f"{parts[1]}.py"
                            self.referenced.add(home)
                            self.dynamic_imports[id(node)] = home
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.functions.setdefault(node.name, []).append(node)
            elif isinstance(node, ast.ClassDef):
                self.class_methods[node.name] = {
                    child.name
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
            if isinstance(
                node,
                (
                    ast.Assign,
                    ast.AnnAssign,
                    ast.AugAssign,
                    ast.NamedExpr,
                    ast.For,
                    ast.AsyncFor,
                    ast.comprehension,
                ),
            ):
                targets, value = self._binding(node)
                if targets and value is not None:
                    self.assignments.append((targets, value))
        for targets, value in self.assignments:
            if isinstance(value, (ast.List, ast.Tuple)) and all(
                isinstance(element, ast.Constant) and isinstance(element.value, str)
                for element in value.elts
            ):
                for target in targets:
                    self.string_lists[target] = [str(element.value) for element in value.elts]
        self.called_names = {call.func.id for call in self.calls if isinstance(call.func, ast.Name)}
        for targets, value in self.assignments:
            # g = (REPO / 'docs').glob / g = getattr(p, 'glob')
            kind = None
            base: ast.expr | None = None
            if isinstance(value, ast.Attribute) and value.attr in (
                "glob",
                "rglob",
                "iterdir",
                "read_text",
                "read_bytes",
            ):
                kind, base = value.attr, value.value
            elif (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "getattr"
                and len(value.args) >= 2
                and isinstance(value.args[1], ast.Constant)
                and value.args[1].value
                in ("glob", "rglob", "iterdir", "read_text", "read_bytes", "open")
            ):
                kind, base = str(value.args[1].value), value.args[0]
            if kind is not None and base is not None:
                for target in targets:
                    self.bound_sink_aliases[target] = (kind, base)
        # Function parts are fixpoint-invariant; compute once.
        self.function_parts = {
            name: [_function_parts(definition) for definition in definitions]
            for name, definitions in self.functions.items()
        }
        for node in self.tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.module_assignments.append((target.id, node.value))
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.value is not None
            ):
                self.module_assignments.append((node.target.id, node.value))

    @staticmethod
    def _binding(node: ast.AST) -> tuple[list[str], ast.expr | None]:
        """(bound names, value) for one binding node, else ([], None)."""
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets, value = [node.target], node.value
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            targets, value = [node.target], node.iter
        else:
            return [], None
        names: list[str] = []

        def collect(target: ast.expr) -> None:
            if isinstance(target, ast.Name):
                names.append(target.id)
            elif isinstance(target, ast.Attribute):
                # self.d = REPO / 'docs': taint under a base-keyed
                # name so C().d / self.d reads carry the label
                # without tainting every `.d` in the module
                # (BH20-23; unkeyed attribute taint cascades
                # through common attribute names).
                base = target.value
                if isinstance(base, ast.Name):
                    names.append(f"attr:{base.id}.{target.attr}")
            elif isinstance(target, (ast.Tuple, ast.List)):
                for element in target.elts:
                    collect(element)
            elif isinstance(target, ast.Starred):
                collect(target.value)

        for target in targets:
            collect(target)
        return names, value

    def _collect_import(self, node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    self.os_aliases.add(alias.asname or "os")
                elif alias.name == "glob":
                    self.glob_aliases.add(alias.asname or "glob")
                elif alias.name.startswith("tests."):
                    home = f"{alias.name.split('.')[1]}.py"
                    self.referenced.add(home)
                    if alias.asname:
                        self.imported_modules[alias.asname] = home
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "os":
                for alias in node.names:
                    if alias.name in ("listdir", "scandir", "walk"):
                        self.bare_collection_kinds[alias.asname or alias.name] = f"os.{alias.name}"
                return
            if module == "glob":
                for alias in node.names:
                    if alias.name in ("glob", "iglob"):
                        self.bare_collection_kinds[alias.asname or alias.name] = (
                            f"glob.{alias.name}"
                        )
                return
            # tests.<mod> / <mod> (relative): a sibling test module.
            parts = module.split(".")
            home = None
            if len(parts) == 2 and parts[0] == "tests":
                home = f"{parts[1]}.py"
            elif len(parts) == 1 and parts[0] and node.level:
                home = f"{parts[0]}.py"
            elif module in ("tests", "") and (node.level or module == "tests"):
                for alias in node.names:
                    submodule = f"{alias.name}.py"
                    self.referenced.add(submodule)
                    self.imported_modules[alias.asname or alias.name] = submodule
                return
            if home is None:
                return
            self.referenced.add(home)
            for alias in node.names:
                local = alias.asname or alias.name
                self.imported_names[local] = (home, alias.name)
                if alias.name in ("nonempty_glob", "nonempty_rglob") and (
                    home == "_test_conventions.py"
                ):
                    self.sink_aliases.add(local)


def _function_parts(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[list[str], list[ast.Call], list[tuple[list[str], ast.expr]], list[ast.expr]]:
    """(params, calls, assignments, return values) of one function.

    Nested function/class bodies are excluded: their calls and
    returns belong to their own summaries.
    """
    params = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args)]
    params += [arg.arg for arg in node.args.kwonlyargs]
    calls: list[ast.Call] = []
    assignments: list[tuple[list[str], ast.expr]] = []
    returns: list[ast.expr] = []

    def visit(current: ast.AST) -> None:
        for child in ast.iter_child_nodes(current):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.Call):
                calls.append(child)
            elif isinstance(child, ast.Return) and child.value is not None:
                returns.append(child.value)
            targets, value = _TaintModule._binding(child)
            if targets and value is not None:
                assignments.append((targets, value))
            visit(child)

    visit(node)
    return params, calls, assignments, returns


def _checkout_offences(
    sources: dict[str, str],
    shipped: set[str],
    listed: set[str],
) -> list[str]:
    """Checkout-taint offences in shipped modules, sorted.

    ``sources`` maps every tests/*.py filename to its source;
    ``shipped`` modules are judged, ``listed`` (CHECKOUT_ONLY)
    modules reachable by import from shipped ones contribute helper
    summaries only. An unparseable shipped/reachable module is an
    offence in itself (fail closed, never silently skipped).
    """
    modules: dict[str, _TaintModule] = {}
    offences: dict[tuple[str, str, str], int] = {}
    queue = sorted(shipped)
    seen: set[str] = set()
    while queue:
        filename = queue.pop()
        if filename in seen or filename not in sources:
            continue
        seen.add(filename)
        try:
            module = _TaintModule(filename, sources[filename])
        except SyntaxError:
            offences[(filename, "unparseable", "-")] = 0
            continue
        modules[filename] = module
        queue.extend(sorted(module.referenced - seen))

    # summaries[(file, name)]: params, return labels, sink labels.
    summaries: dict[tuple[str, str], dict[str, object]] = {}
    exported: dict[tuple[str, str], set[str]] = {}
    name_labels: dict[str, dict[str, set[str]]] = {name: {} for name in modules}
    envs: dict[str, dict[str, str]] = {name: {} for name in modules}

    # Lambda summaries keyed like function summaries; a helper
    # returning a lambda registers its summary under the name the
    # returned lambda is bound to (closure form, BH20-23).
    lambda_summaries: dict[tuple[str, str], dict[str, object]] = {}

    def call_summary(module: _TaintModule, node: ast.Call) -> dict[str, object] | None:
        func = node.func
        if isinstance(func, ast.Name):
            if (module.filename, func.id) in summaries:
                return summaries[(module.filename, func.id)]
            if (module.filename, func.id) in lambda_summaries:
                return lambda_summaries[(module.filename, func.id)]
            home_name = module.imported_names.get(func.id)
            if home_name is not None:
                return summaries.get(home_name) or lambda_summaries.get(home_name)
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name):
                home = module.imported_modules.get(func.value.id)
                if home is not None:
                    return summaries.get((home, func.attr))
                if func.value.id in ("self", "cls"):
                    return summaries.get((module.filename, func.attr))
                # Static/class method helper: H.docs().
                if func.attr in module.class_methods.get(func.value.id, set()):
                    return summaries.get((module.filename, func.attr))
            elif isinstance(func.value, ast.Call):
                # Instance helper: C().docs(); dynamic import:
                # import_module('tests.test_listed').census().
                inner = func.value.func
                if isinstance(inner, ast.Name) and func.attr in module.class_methods.get(
                    inner.id, set()
                ):
                    return summaries.get((module.filename, func.attr))
                home = module.dynamic_imports.get(id(func.value))
                if home is not None:
                    return summaries.get((home, func.attr))
            elif (
                isinstance(func.value, ast.Attribute)
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "tests"
            ):
                return summaries.get((f"{func.value.attr}.py", func.attr))
        return None

    def labels(
        module: _TaintModule,
        node: ast.expr,
        local_labels: dict[str, set[str]],
    ) -> set[str]:
        text = _taint_const_str(node, envs[module.filename])
        if text is not None and isinstance(
            node, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call, ast.Subscript)
        ):
            return _segment_labels(text)
        if isinstance(node, ast.Name):
            return set(local_labels.get(node.id, ()))
        if isinstance(node, ast.Attribute):
            found = labels(module, node.value, local_labels)
            # Instance attribute taint (BH20-23): self.d assigned in
            # __init__ reads back through any instance expression;
            # obj.d assignments key on the same base name.
            found |= local_labels.get(f"attr:self.{node.attr}", set())
            found |= local_labels.get(f"attr:cls.{node.attr}", set())
            if isinstance(node.value, ast.Name):
                found |= local_labels.get(f"attr:{node.value.id}.{node.attr}", set())
            if isinstance(node.value, ast.Name):
                home = module.imported_modules.get(node.value.id)
                if home is not None:
                    found |= exported.get((home, node.attr), set())
            return found
        if isinstance(node, ast.BinOp):
            return labels(module, node.left, local_labels) | labels(
                module, node.right, local_labels
            )
        if isinstance(node, ast.JoinedStr):
            found: set[str] = set()
            for value in node.values:
                if isinstance(value, ast.FormattedValue):
                    found |= labels(module, value.value, local_labels)
                elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                    found |= _segment_labels(value.value)
            return found
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            found = set()
            for element in node.elts:
                # A bare segment word in a word container (a topics
                # tuple containing "tools") is not a path; only
                # path-shaped constants taint from a container.
                if (
                    isinstance(element, ast.Constant)
                    and isinstance(element.value, str)
                    and element.value in _CHECKOUT_SEGMENTS
                ):
                    continue
                found |= labels(module, element, local_labels)
            return found
        if isinstance(node, ast.Dict):
            found = set()
            for value in node.values:
                if value is None:
                    continue
                if (
                    isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                    and value.value in _CHECKOUT_SEGMENTS
                ):
                    continue
                found |= labels(module, value, local_labels)
            return found
        if isinstance(node, ast.Starred):
            return labels(module, node.value, local_labels)
        if isinstance(node, ast.Subscript):
            return labels(module, node.value, local_labels)
        if isinstance(node, ast.IfExp):
            return labels(module, node.body, local_labels) | labels(
                module, node.orelse, local_labels
            )
        if isinstance(node, ast.BoolOp):
            found = set()
            for value in node.values:
                found |= labels(module, value, local_labels)
            return found
        if isinstance(node, ast.NamedExpr):
            return labels(module, node.value, local_labels)
        if isinstance(node, ast.Call):
            func = node.func
            func_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            if func_name == "join" and node.args and isinstance(node.args[0], ast.Name):
                parts = module.string_lists.get(node.args[0].id)
                separator = (
                    _taint_const_str(func.value, envs[module.filename])
                    if isinstance(func, ast.Attribute)
                    else None
                )
                if parts is not None and separator is not None:
                    return _segment_labels(separator.join(parts))
            if func_name in ("Path", "str", "joinpath", "join", "format", "decode"):
                found = set()
                if isinstance(func, ast.Attribute):
                    found |= labels(module, func.value, local_labels)
                for argument in (*node.args, *(kw.value for kw in node.keywords)):
                    found |= labels(module, argument, local_labels)
                return found
            if isinstance(func, ast.Name) and func.id == "getattr" and node.args:
                return labels(module, node.args[0], local_labels)
            if isinstance(func, ast.Lambda):
                # Inline lambda helper: (lambda seg: REPO / seg)('docs')
                scoped = {name: set(values) for name, values in local_labels.items()}
                params = [arg.arg for arg in (*func.args.posonlyargs, *func.args.args)]
                for index, param in enumerate(params):
                    if index < len(node.args):
                        scoped[param] = labels(module, node.args[index], local_labels)
                return labels(module, func.body, scoped)
            summary = call_summary(module, node)
            if summary is not None:
                return _map_param_labels(module, node, summary, local_labels, "returns")
            return set()
        return set()

    def _map_param_labels(
        module: _TaintModule,
        node: ast.Call,
        summary: dict[str, object],
        local_labels: dict[str, set[str]],
        field: str,
    ) -> set[str]:
        """Summary labels with param: labels replaced by arg labels."""
        params = summary["params"]
        assert isinstance(params, list)
        wanted = summary[field]
        assert isinstance(wanted, set)
        found = {label for label in wanted if label.startswith("checkout:")}
        for label in wanted:
            if not label.startswith("param:"):
                continue
            param = label.removeprefix("param:")
            argument: ast.expr | None = None
            if param in params and params.index(param) < len(node.args):
                argument = node.args[params.index(param)]
            for keyword in node.keywords:
                if keyword.arg == param:
                    argument = keyword.value
            if argument is not None:
                found |= labels(module, argument, local_labels)
            elif any(isinstance(arg, ast.Starred) for arg in node.args):
                for arg in node.args:
                    found |= labels(module, arg, local_labels)
        return found

    def assignment_labels(
        module: _TaintModule,
        value: ast.expr,
        local_labels: dict[str, set[str]],
    ) -> set[str]:
        text = _taint_const_str(value, envs[module.filename])
        if text is not None and isinstance(
            value, (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call, ast.Subscript)
        ):
            return _bare_string_labels(text)
        return labels(module, value, local_labels)

    def cli_var_labels(
        module: _TaintModule,
        argument: ast.expr,
        local_labels: dict[str, set[str]],
    ) -> set[str]:
        """Checkout labels of a non-literal CLI argument, cheaply.

        Only the shapes that carry a bare-string taint into argument
        position: a tainted name/attribute/subscript, or a helper
        call whose summary returns checkout labels. (The full
        labels() walk over every call argument made the census
        quadratic in suite size.)
        """
        if isinstance(argument, ast.Name):
            return {
                label
                for label in local_labels.get(argument.id, ())
                if label.startswith("checkout:")
            }
        if isinstance(argument, ast.Attribute):
            found = {
                label
                for label in local_labels.get(argument.attr, ())
                if label.startswith("checkout:")
            }
            if isinstance(argument.value, ast.Name):
                found |= cli_var_labels(module, argument.value, local_labels)
            return found
        if isinstance(argument, ast.Subscript):
            return cli_var_labels(module, argument.value, local_labels)
        if isinstance(argument, ast.Call):
            summary = call_summary(module, argument)
            if summary is not None and any(
                label.startswith(("checkout:", "param:")) for label in summary["returns"]
            ):
                return {
                    label
                    for label in _map_param_labels(
                        module, argument, summary, local_labels, "returns"
                    )
                    if label.startswith("checkout:")
                }
            text = _taint_const_str(argument, envs[module.filename])
            if text is not None:
                return _bare_string_labels(text)
        return set()

    def sink_labels(
        module: _TaintModule,
        calls: list[ast.Call],
        local_labels: dict[str, set[str]],
    ) -> list[tuple[str, set[str], int]]:
        """(kind, labels, lineno) per sink call carrying any label."""
        found: list[tuple[str, set[str], int]] = []
        for node in calls:
            func = node.func
            func_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else None
            )
            getattr_name = None
            if (
                isinstance(func, ast.Call)
                and isinstance(func.func, ast.Name)
                and func.func.id == "getattr"
                and len(func.args) >= 2
            ):
                getattr_name = _taint_const_str(func.args[1], envs[module.filename])
            # (kind, label source) — labels computed only for the
            # sources a classified sink actually needs.
            specs: list[tuple[str, str]] = []
            if (
                func_name in ("nonempty_glob", "nonempty_rglob")
                or (isinstance(func, ast.Name) and func.id in module.sink_aliases)
                or getattr_name in ("nonempty_glob", "nonempty_rglob")
            ):
                specs.append((getattr_name or func_name or "nonempty_glob", "args"))
            elif isinstance(func, ast.Name) and func.id in module.bare_collection_kinds:
                specs.append((module.bare_collection_kinds[func.id], "args"))
            elif isinstance(func, ast.Attribute):
                base_name = func.value.id if isinstance(func.value, ast.Name) else None
                if func.attr in ("glob", "rglob", "iterdir"):
                    if base_name in module.glob_aliases and func.attr == "glob":
                        specs.append(("glob.glob", "args"))
                    else:
                        specs.append((func.attr, "base+args"))
                elif func.attr in ("listdir", "scandir", "walk") and (
                    base_name in module.os_aliases or base_name == "os"
                ):
                    specs.append((f"os.{func.attr}", "args"))
                elif func.attr == "iglob" and base_name in module.glob_aliases:
                    specs.append(("glob.iglob", "args"))
                elif func.attr in ("read_text", "read_bytes"):
                    specs.append(("read", "base"))
                elif func.attr == "open":
                    specs.append(("read", "base+args"))
            elif isinstance(func, ast.Name) and func.id == "open":
                specs.append(("read", "args"))
            elif isinstance(func, ast.Name) and func.id in module.bound_sink_aliases:
                # Bound-method alias: g = (REPO / 'docs').glob; g(...)
                specs.append((module.bound_sink_aliases[func.id][0], "bound"))
            elif (
                isinstance(func, ast.Call)
                and isinstance(func.func, ast.Name)
                and func.func.id == "getattr"
                and getattr_name in ("glob", "rglob", "iterdir", "read_text", "read_bytes", "open")
            ):
                # getattr(REPO / 'docs', 'glob')('*.md')
                specs.append((getattr_name, "getattr-base"))
            if isinstance(func, ast.Attribute) and func.attr in (
                "exists",
                "is_file",
                "is_dir",
            ):
                # Existence-skip in any spelling, not only inside a
                # skipUnless guard (BH20-23).
                specs.append(("exists-skip", "base"))
            if (
                isinstance(func, ast.Attribute)
                and func.attr in ("exists", "isfile", "isdir")
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "path"
                and isinstance(func.value.value, ast.Name)
                and (func.value.value.id in module.os_aliases or func.value.value.id == "os")
            ):
                specs.append(("exists-skip", "args"))
            if func_name in ("skipUnless", "skipIf"):
                specs.append(("exists-skip", "guard"))
            if isinstance(func, ast.Name) and func.id in ("exec", "eval"):
                specs.append(("exec", "exec"))
            summary = call_summary(module, node)
            if summary is not None:
                specs.append(("helper", "helper"))
            if not specs and func_name not in (
                "Path",
                "str",
                "joinpath",
                "join",
                "format",
                "decode",
            ):
                # CLI-arg shape: a path-shaped checkout literal as a
                # call argument (precomputed), or a tainted variable
                # / helper result in argument position (BH20-23:
                # arg = 'examples/fixtures.json'; run_cli(arg)).
                if id(node) in module.cli_labels:
                    specs.append(("cli-arg", "cli"))
                elif any(
                    cli_var_labels(module, argument, local_labels)
                    for argument in (*node.args, *(kw.value for kw in node.keywords))
                ):
                    specs.append(("cli-arg", "cli-var"))
            if not specs:
                continue
            arguments = [*node.args, *(kw.value for kw in node.keywords)]
            cache: dict[str, set[str]] = {}
            for _kind, source in specs:
                if source in cache:
                    continue
                if source == "args":
                    found_labels: set[str] = set()
                    for argument in arguments:
                        found_labels |= labels(module, argument, local_labels)
                elif source == "base":
                    assert isinstance(func, ast.Attribute)
                    found_labels = labels(module, func.value, local_labels)
                elif source == "base+args":
                    assert isinstance(func, ast.Attribute)
                    found_labels = labels(module, func.value, local_labels)
                    for argument in arguments:
                        found_labels |= labels(module, argument, local_labels)
                elif source == "bound":
                    assert isinstance(func, ast.Name)
                    found_labels = labels(
                        module, module.bound_sink_aliases[func.id][1], local_labels
                    )
                    for argument in arguments:
                        found_labels |= labels(module, argument, local_labels)
                elif source == "getattr-base":
                    assert isinstance(func, ast.Call)
                    found_labels = labels(module, func.args[0], local_labels)
                    for argument in arguments:
                        found_labels |= labels(module, argument, local_labels)
                elif source == "exec":
                    found_labels = set()
                    for argument in arguments:
                        text = _taint_const_str(argument, envs[module.filename])
                        if text is not None:
                            for segment in _CHECKOUT_SEGMENTS:
                                if f"{segment}/" in text or f"'{segment}'" in text:
                                    found_labels.add(f"checkout:{segment}")
                            for root_file in _CHECKOUT_ROOT_FILES:
                                if root_file in text:
                                    found_labels.add(f"checkout:{root_file}")
                elif source == "cli-var":
                    found_labels = set()
                    for argument in arguments:
                        found_labels |= cli_var_labels(module, argument, local_labels)
                elif source == "guard":
                    found_labels = set()
                    for argument in arguments:
                        for child in ast.walk(argument):
                            if isinstance(child, ast.Call) and isinstance(
                                child.func, ast.Attribute
                            ):
                                if child.func.attr in ("exists", "is_file", "is_dir"):
                                    found_labels |= labels(module, child.func.value, local_labels)
                                elif child.func.attr in ("exists", "isfile", "isdir") and (
                                    child.args
                                ):
                                    for sub in child.args:
                                        found_labels |= labels(module, sub, local_labels)
                elif source == "helper":
                    assert summary is not None
                    found_labels = _map_param_labels(module, node, summary, local_labels, "sink")
                else:  # cli
                    found_labels = set(module.cli_labels.get(id(node), ()))
                cache[source] = found_labels
            for kind, source in specs:
                kind_labels = cache[source]
                if kind_labels:
                    found.append((kind, kind_labels, node.lineno))
        return found

    def lambda_summary(
        module: _TaintModule,
        lam: ast.Lambda,
        local_labels: dict[str, set[str]],
    ) -> dict[str, object]:
        """Summary for a lambda helper (BH20-23)."""
        params = [arg.arg for arg in (*lam.args.posonlyargs, *lam.args.args)]
        params += [arg.arg for arg in lam.args.kwonlyargs]
        scoped = {name: set(values) for name, values in local_labels.items()}
        for param in params:
            scoped.setdefault(param, set()).add(f"param:{param}")
        sink: set[str] = set()
        body_calls = [child for child in ast.walk(lam.body) if isinstance(child, ast.Call)]
        for _kind, kind_labels, _lineno in sink_labels(module, body_calls, scoped):
            sink |= kind_labels
        return {
            "params": params,
            "returns": labels(module, lam.body, scoped),
            "sink": sink,
        }

    # Fixpoint over exported constants, name labels and summaries:
    # labels only grow, so this terminates.
    changed = True
    while changed:
        changed = False
        for filename, module in modules.items():
            env = envs[filename]
            for name, value in module.module_assignments:
                text = _taint_const_str(value, env)
                if text is not None and env.get(name) != text:
                    env[name] = text
                    changed = True
            local = name_labels[filename]
            for local_name, home_name in module.imported_names.items():
                imported = exported.get(home_name, set())
                if not imported <= local.get(local_name, set()):
                    local.setdefault(local_name, set()).update(imported)
                    changed = True
            # Local fixpoint first: assignment chains settle here
            # instead of one hop per global iteration (each global
            # iteration recomputes every helper summary).
            for _ in range(len(module.assignments) + 1):
                grew = False
                for targets, value in module.assignments:
                    value_labels = assignment_labels(module, value, local)
                    for target in targets:
                        if not value_labels <= local.get(target, set()):
                            local.setdefault(target, set()).update(value_labels)
                            grew = True
                            changed = True
                if not grew:
                    break
            for name, value in module.module_assignments:
                value_labels = assignment_labels(module, value, local)
                if not value_labels <= exported.get((filename, name), set()):
                    exported.setdefault((filename, name), set()).update(value_labels)
                    changed = True
            for targets, value in module.assignments:
                if not any(target in module.called_names for target in targets):
                    continue
                lam_summary: dict[str, object] | None = None
                if isinstance(value, ast.Lambda):
                    lam_summary = lambda_summary(module, value, local)
                elif isinstance(value, ast.Call):
                    helper = call_summary(module, value)
                    if helper is not None and isinstance(helper.get("lambda"), dict):
                        lam_summary = helper["lambda"]
                if lam_summary is not None:
                    for target in targets:
                        # Merge, never overwrite: same-named lambda
                        # assignments in different scopes would
                        # otherwise oscillate the fixpoint forever.
                        existing = lambda_summaries.get((filename, target))
                        if existing is None:
                            lambda_summaries[(filename, target)] = {
                                "params": list(lam_summary["params"]),
                                "returns": set(lam_summary["returns"]),
                                "sink": set(lam_summary["sink"]),
                            }
                            changed = True
                        else:
                            for field in ("returns", "sink"):
                                merged = existing[field] | lam_summary[field]
                                if merged != existing[field]:
                                    existing[field] = merged
                                    changed = True
            for func_name, definitions in module.function_parts.items():
                params: list[str] = []
                return_labels: set[str] = set()
                sink: set[str] = set()
                lambda_returns: dict[str, dict[str, object]] = {}
                for def_params, calls, assignments, returns in definitions:
                    params = def_params
                    scoped = {name: set(values) for name, values in local.items()}
                    for param in def_params:
                        scoped.setdefault(param, set()).add(f"param:{param}")
                    for _ in range(len(assignments) + 1):
                        grew = False
                        for targets, value in assignments:
                            value_labels = assignment_labels(module, value, scoped)
                            for target in targets:
                                if not value_labels <= scoped.get(target, set()):
                                    scoped.setdefault(target, set()).update(value_labels)
                                    grew = True
                        if not grew:
                            break
                    for return_value in returns:
                        if isinstance(return_value, ast.Lambda):
                            # Closure-returned lambda helper.
                            summary_lambda = lambda_summary(module, return_value, scoped)
                            if (
                                summaries.get((filename, func_name), {}).get("lambda")
                                != summary_lambda
                            ):
                                return_labels |= set()
                            lambda_returns[func_name] = summary_lambda
                            continue
                        text = _taint_const_str(return_value, env)
                        if text is not None and isinstance(
                            return_value,
                            (ast.Constant, ast.JoinedStr, ast.BinOp, ast.Call, ast.Subscript),
                        ):
                            return_labels |= _bare_string_labels(text)
                        else:
                            return_labels |= labels(module, return_value, scoped)
                    for _kind, kind_labels, _lineno in sink_labels(module, calls, scoped):
                        sink |= kind_labels
                summary = {"params": params, "returns": return_labels, "sink": sink}
                if func_name in lambda_returns:
                    summary["lambda"] = lambda_returns[func_name]
                if summaries.get((filename, func_name)) != summary:
                    summaries[(filename, func_name)] = summary
                    changed = True

    for filename in sorted(shipped):
        module = modules.get(filename)
        if module is None:
            continue
        for kind, kind_labels, lineno in sink_labels(module, module.calls, name_labels[filename]):
            for label in kind_labels:
                if label.startswith("checkout:"):
                    segment = label.removeprefix("checkout:")
                    key = (filename, kind, segment)
                    if key not in _CHECKOUT_TAINT_EXCEPTIONS:
                        offences[key] = min(offences.get(key, lineno), lineno)
    return sorted(
        f"{filename}:{lineno} {kind} {segment}"
        for (filename, kind, segment), lineno in offences.items()
    )


class ManifestShapeTests(unittest.TestCase):
    """The manifest is a contract: sorted, reasoned, in-scope."""

    def test_manifest_parses_sorted_and_nonempty(self) -> None:
        """Test manifest parses sorted and nonempty."""
        entries = _manifest_entries()
        modules = [module for module, _reason in entries]
        self.assertEqual(modules, sorted(modules))
        self.assertGreater(len(modules), 0)

    def test_every_entry_is_a_shipped_layer_module(self) -> None:
        """Test every entry is a shipped layer module."""
        in_scope, hf = _layers()
        for module, _reason in _manifest_entries():
            self.assertTrue((TESTS_DIR / module).is_file(), module)
            self.assertTrue(module in in_scope or module in hf, module)

    def test_every_top_level_tools_importer_is_listed(self) -> None:
        """Test every top level tools importer is listed."""
        in_scope, _hf = _layers()
        listed = {module for module, _reason in _manifest_entries()}
        missing = []
        for module in in_scope:
            if module in listed:
                continue
            if _top_level_tools_imports(TESTS_DIR / module):
                missing.append(module)
        self.assertEqual(missing, [])

    def test_no_shipped_module_globs_a_checkout_only_tree(self) -> None:
        """BH19-18: no shipped module touches checkout-only content.

        Checkout-taint analysis over the shipped-unlisted modules
        plus the shipped helpers, with helper summaries from listed
        modules reachable by import (see _checkout_offences). The
        known present-tense offence is BH19-17's
        test_gitleaks_sensitivity.py reading .gitleaks.toml; it
        clears when that module is listed in CHECKOUT_ONLY.
        """
        listed = {module for module, _reason in _manifest_entries()}
        in_scope, _hf = _layers()
        shipped = {module for module in in_scope if module not in listed}
        shipped |= {"_test_conventions.py", "_mutation_gate.py"}
        sources = {
            path.name: path.read_text(encoding="utf-8") for path in nonempty_glob(TESTS_DIR, "*.py")
        }
        self.assertEqual(_checkout_offences(sources, shipped, listed), [])

    def test_checkout_taint_pin_detects_plants(self) -> None:
        """BH19-18 plants: every surviving shape flags, controls clean."""
        plants = {
            "pattern-arg": "nonempty_glob(REPO, 'docs/*.md')",
            "pattern rglob": "nonempty_rglob(REPO, 'docs/**/*.md')",
            "variable root": "_DOCS = REPO / 'docs'\nnonempty_glob(_DOCS, '*.md')",
            "variable segment": "_T = 'tools'\nnonempty_glob(REPO / _T, '*.py')",
            "keyword root": "nonempty_glob(root=REPO / 'docs', patterns='*.md')",
            "alias import": (
                "from tests._test_conventions import nonempty_glob as _ng\n"
                "_ng(REPO / 'docs', '*.md')"
            ),
            "attribute call": "_conv.nonempty_glob(REPO / 'docs', '*.md')",
            "segment concat": "nonempty_glob(REPO / ('do' + 'cs'), '*.md')",
            "segment join": "nonempty_glob(REPO / ''.join(['do', 'cs']), '*.md')",
            "segment fstring": "nonempty_glob(REPO / f'do{\"cs\"}', '*.md')",
            "local helper": (
                "def _docs():\n    return REPO / 'docs'\nnonempty_glob(_docs(), '*.md')"
            ),
            "plain glob": "list((REPO / 'docs').glob('*.md'))",
            "os.walk": "import os\nlist(os.walk(REPO / 'docs'))",
            "iterdir": "list((REPO / 'docs').iterdir())",
            "backslash pattern": "nonempty_glob(REPO, 'docs\\\\*.md')",
            "getattr": "getattr(_c, 'nonempty_' + 'glob')(REPO / 'docs', '*.md')",
            "root file read": "CONFIG = REPO / '.gitleaks.toml'\nCONFIG.open('rb')",
            "starred": "nonempty_glob(*[REPO / 'docs', '*.md'])",
            "cli arg": "run_cli('--fixtures', 'examples/fixtures.json')",
            "exists skip": (
                "import unittest\n"
                "@unittest.skipUnless((REPO / 'docs').exists(), 'no docs')\n"
                "def test_a(): pass"
            ),
            "parametric helper": (
                "def _read(path):\n    return path.read_text()\n_read(REPO / 'VALIDATION.md')"
            ),
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                offences = _checkout_offences({"test_plant.py": plant}, {"test_plant.py"}, set())
                self.assertNotEqual(offences, [], label)
        # Listed-module helper indirection flags at the shipped
        # call site; the listed module itself stays exempt, and an
        # unreachable listed module is not judged at all.
        sources = {
            "test_shipped.py": ("from tests.test_listed import census_docs\ncensus_docs()"),
            "test_listed.py": (
                "def census_docs():\n    return nonempty_glob(REPO / 'docs', '*.md')"
            ),
            "test_unreached.py": "nonempty_glob(REPO / 'docs', '*.md')",
        }
        offences = _checkout_offences(
            sources, {"test_shipped.py"}, {"test_listed.py", "test_unreached.py"}
        )
        self.assertEqual(len(offences), 1, offences)
        self.assertTrue(offences[0].startswith("test_shipped.py:"), offences)
        # Imported tainted constant from a listed module.
        sources = {
            "test_shipped.py": ("from tests.test_listed import DOCS\nnonempty_glob(DOCS, '*.md')"),
            "test_listed.py": "DOCS = REPO / 'docs'",
        }
        self.assertNotEqual(
            _checkout_offences(sources, {"test_shipped.py"}, {"test_listed.py"}), []
        )
        controls = {
            "package glob": "nonempty_glob(PKG, '*.py')",
            "tempdir iterdir": "list(tmp.iterdir())",
            "mcp method helper": ("def _method():\n    return 'tools/call'\nrun_cli(_method())"),
            "unparseable listed unreached": None,
        }
        for label, plant in controls.items():
            with self.subTest(control=label):
                if plant is None:
                    sources = {
                        "test_shipped.py": "x = 1",
                        "test_listed.py": "def broken(:",
                    }
                    offences = _checkout_offences(sources, {"test_shipped.py"}, {"test_listed.py"})
                else:
                    offences = _checkout_offences(
                        {"test_plant.py": plant}, {"test_plant.py"}, set()
                    )
                self.assertEqual(offences, [], label)
        # Unparseable shipped module fails closed.
        self.assertNotEqual(
            _checkout_offences({"test_plant.py": "def broken(:"}, {"test_plant.py"}, set()),
            [],
        )

    def test_checkout_taint_derived_root_set_and_indirection_plants(self) -> None:
        """BH20-15/23: derived root set + helper/sink/segment gaps."""
        # The derived set covers every unshipped root entry.
        for name in (
            "AGENTS.md",
            "SECURITY.md",
            "UPLOAD_TO_GITHUB.md",
            ".pre-commit-config.yaml",
            ".codecov.yml",
            ".editorconfig",
            ".gitignore",
            ".gitattributes",
            "requirements-docs.txt",
        ):
            self.assertIn(name, _CHECKOUT_ROOT_FILES, name)
        for segment in (".agents", ".clusterfuzzlite", "docs", "examples", "tools"):
            self.assertIn(segment, _CHECKOUT_SEGMENTS, segment)
        for shipped in ("README.md", "pyproject.toml", "MANIFEST.in", "LICENSE"):
            self.assertNotIn(shipped, _CHECKOUT_ROOT_FILES, shipped)
        plants = {
            "agents read": "(REPO / 'AGENTS.md').read_text()",
            "security glob": "nonempty_glob(REPO, 'SECURITY.md')",
            "agents segment": "list((REPO / '.agents').iterdir())",
            "lambda helper": "p = lambda seg: REPO / seg\nnonempty_glob(p('docs'), '*.md')",
            "inline lambda": "nonempty_glob((lambda seg: REPO / seg)('docs'), '*.md')",
            "staticmethod helper": (
                "class H:\n    @staticmethod\n    def docs():\n"
                "        return REPO / 'docs'\nnonempty_glob(H.docs(), '*.md')"
            ),
            "closure lambda": (
                "def make():\n    return lambda seg: REPO / seg\n"
                "p = make()\nnonempty_glob(p('docs'), '*.md')"
            ),
            "instance attr": (
                "class C:\n    def __init__(self):\n        self.d = REPO / 'docs'\n"
                "nonempty_glob(C().d, '*.md')"
            ),
            "instance method": (
                "class C:\n    def docs(self):\n        return REPO / 'docs'\n"
                "nonempty_glob(C().docs(), '*.md')"
            ),
            "getattr sink": "getattr(REPO / 'docs', 'glob')('*.md')",
            "bound alias sink": "g = (REPO / 'docs').glob\ng('*.md')",
            "os path exists": "import os\nos.path.exists(REPO / 'docs')",
            "exists skip": "if (REPO / 'docs').exists():\n    pass",
            "subprocess bare segment": "import subprocess\nsubprocess.run(['ls', 'docs'])",
            "cli arg variable": "arg = 'examples/fixtures.json'\nrun_cli(arg)",
            "cli arg helper": ("def _arg():\n    return 'examples/fixtures.json'\nrun_cli(_arg())"),
            "tools cli arg": "run_cli('tools/foo.py')",
            "format segment": "nonempty_glob(REPO / '{}'.format('docs'), '*.md')",
            "join variable parts": (
                "parts = ['do', 'cs']\nnonempty_glob(REPO / ''.join(parts), '*.md')"
            ),
            "chr segment": "nonempty_glob(REPO / (chr(100) + 'ocs'), '*.md')",
            "decode segment": "nonempty_glob(REPO / b'docs'.decode(), '*.md')",
            "reversed segment": "nonempty_glob(REPO / 'scod'[::-1], '*.md')",
            "exec segment": "exec(\"open('docs/x.md')\")",
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                offences = _checkout_offences({"test_plant.py": plant}, {"test_plant.py"}, set())
                self.assertNotEqual(offences, [], label)
        # Dynamic import into a listed module flags at the call site.
        sources = {
            "test_shipped.py": (
                "import importlib\nimportlib.import_module('tests.test_listed').census_docs()"
            ),
            "test_listed.py": (
                "def census_docs():\n    return nonempty_glob(REPO / 'docs', '*.md')"
            ),
        }
        self.assertNotEqual(
            _checkout_offences(sources, {"test_shipped.py"}, {"test_listed.py"}), []
        )
        controls = {
            "shipped root read": "(REPO / 'README.md').read_text()",
            "mcp method": "run_cli('tools/call')",
            "tmp exists": "if (tmp / 'x').exists():\n    pass",
        }
        for label, plant in controls.items():
            with self.subTest(control=label):
                self.assertEqual(
                    _checkout_offences({"test_plant.py": plant}, {"test_plant.py"}, set()),
                    [],
                    label,
                )

    def test_every_entry_references_checkout_content(self) -> None:
        """Test every entry references checkout content."""
        for module, _reason in _manifest_entries():
            source = (TESTS_DIR / module).read_text(encoding="utf-8")
            self.assertTrue(
                any(token in source for token in _CHECKOUT_TOKENS),
                f"{module} is listed but references no checkout content",
            )


class ParserTests(unittest.TestCase):
    """The runner's manifest parser fails closed."""

    def test_reasonless_line_rejected(self) -> None:
        """Test reasonless line rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("test_x.py\n")

    def test_duplicate_rejected(self) -> None:
        """Test duplicate rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("test_x.py | one\ntest_x.py | two\n")

    def test_non_module_name_rejected(self) -> None:
        """Test non module name rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("notes.txt | not a module\n")

    def test_empty_manifest_rejected(self) -> None:
        """Test empty manifest rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("# only comments\n")

    def test_layer_scope_rejects_malformed_json(self) -> None:
        """Test layer scope rejects malformed json."""
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope("{not json")

    def test_layer_scope_refuses_overlapping_layers(self) -> None:
        layers = {"base": ["test_example.py"], "hf": ["test_example.py"], "posix": []}
        with self.assertRaisesRegex(scope.ScopeFailure, "more than once"):
            scope.layer_scope(json.dumps({"layers": layers}))

    def test_backslash_module_rejected(self) -> None:
        """BH13-9: a backslash path is not a module name."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("..\\test_a.py | windows path, not a module\n")

    def test_space_module_rejected(self) -> None:
        """BH13-9: a space-containing name is not a module name."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("test a.py | not a module name\n")

    def test_layer_scope_rejects_dict_layer(self) -> None:
        """BH13-9: a layer given as an object is malformed, not a key list."""
        text = json.dumps({"layers": {"base": {"test_a.py": 1}, "posix": [], "hf": []}})
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope(text)

    def test_layer_scope_rejects_string_layer(self) -> None:
        """BH13-9: a layer given as a string is not a list of modules."""
        text = json.dumps({"layers": {"base": "test_a.py", "posix": [], "hf": []}})
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope(text)

    def test_layer_scope_rejects_int_elements(self) -> None:
        """BH13-9: layer elements must be module-name strings."""
        text = json.dumps({"layers": {"base": [1, 2], "posix": [], "hf": []}})
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope(text)

    def test_layer_scope_accepts_genuine_shape(self) -> None:
        """Test layer scope accepts genuine shape."""
        text = json.dumps(
            {
                "layers": {
                    "base": ["test_b.py", "test_a.py"],
                    "posix": ["test_c.py"],
                    "hf": ["test_h.py"],
                }
            }
        )
        in_scope, hf = scope.layer_scope(text)
        self.assertEqual(in_scope, ["test_a.py", "test_b.py", "test_c.py"])
        self.assertEqual(hf, ["test_h.py"])


class RunnerGateTests(unittest.TestCase):
    """The runner refuses artifacts that do not carry the contract."""

    def test_missing_declared_test_refused_before_install(self) -> None:
        files = {
            "CHECKOUT_ONLY": "test_skip.py | needs checkout\n",
            "test_layers.json": json.dumps(
                {
                    "layers": {
                        "base": ["test_ok.py", "test_missing.py", "test_skip.py"],
                        "hf": [],
                        "posix": [],
                    }
                }
            ),
            "test_ok.py": "def test_ok(): pass\n",
            "test_skip.py": "# excluded\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "fake.tar.gz"
            work = root / "work"

            source = root / "source"

            def write_archive(content):
                # BH19-6: the sdist denominator binds to the source
                # tree, so the fixture source mirrors the archive's
                # declarations and shipped test modules exactly.
                # BH20-10: genuine sdist shape -- shared execution
                # files byte-equal in source and archive.
                shared = {
                    "pyproject.toml": (
                        '[build-system]\nrequires=["setuptools==84.2.1"]\n'
                        'build-backend="setuptools.build_meta"\n'
                        '[project]\nname="model-protocol-lab"\nversion="0.2.0"\n'
                    ),
                    "CHANGELOG.md": "c\n",
                    "CODE_OF_CONDUCT.md": "c\n",
                    "CONTRIBUTING.md": "c\n",
                    "LICENSE": "MIT\n",
                    "MANIFEST.in": "m\n",
                    "README.md": "r\n",
                    "model_protocol_lab/__init__.py": "",
                    "model_protocol_lab/py.typed": "",
                    "tests/_mutation_gate.py": "# helper\n",
                    "tests/_test_conventions.py": "# helper\n",
                    "tests/data/UnicodeData.txt": "data\n",
                }
                tests_dir = source / "tests"
                if tests_dir.exists():
                    shutil.rmtree(tests_dir)
                tests_dir.mkdir(parents=True)
                for name, text in content.items():
                    (tests_dir / name).write_text(text, encoding="utf-8")
                for relative, text in shared.items():
                    path = source / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding="utf-8")
                requirements = source / "tools" / "requirements"
                requirements.mkdir(parents=True, exist_ok=True)
                for name in ("pip.txt", "pip-setuptools.txt", "build.txt", "dev-hf.txt"):
                    shutil.copyfile(
                        REPO_ROOT / "tools" / "requirements" / name, requirements / name
                    )
                metadata = (
                    "Metadata-Version: 2.4\nName: model-protocol-lab\n"
                    "Version: 0.2.0\nLicense-File: LICENSE\n"
                    "Dynamic: license-file\n"
                )
                members = {
                    **{f"tests/{name}": text for name, text in content.items()},
                    **shared,
                    "setup.cfg": "[egg_info]\ntag_build = \ntag_date = 0\n\n",
                    "PKG-INFO": metadata,
                    "model_protocol_lab.egg-info/PKG-INFO": metadata,
                    "model_protocol_lab.egg-info/dependency_links.txt": "\n",
                    "model_protocol_lab.egg-info/entry_points.txt": "",
                    "model_protocol_lab.egg-info/requires.txt": "",
                    "model_protocol_lab.egg-info/top_level.txt": "model_protocol_lab\n",
                }
                members["model_protocol_lab.egg-info/SOURCES.txt"] = (
                    "\n".join(
                        sorted(
                            (set(members) | {"model_protocol_lab.egg-info/SOURCES.txt"})
                            - {"PKG-INFO", "setup.cfg"}
                        )
                    )
                    + "\n"
                )
                with tarfile.open(artifact, mode="w:gz") as archive:
                    for relative, text in members.items():
                        payload = text.encode("utf-8")
                        entry = tarfile.TarInfo(f"model_protocol_lab-0.2.0/{relative}")
                        entry.size = len(payload)
                        archive.addfile(entry, io.BytesIO(payload))

            def simulate_toolchain(args, *, cwd, label, **_kwargs):
                stdout = b""
                if label == "install the sdist":
                    snapshot = Path(args[-1])
                    self.assertNotEqual(snapshot, artifact)
                    self.assertEqual(snapshot.read_bytes(), artifact.read_bytes())
                elif label == "package origin probe":
                    self.assertEqual(args[1:3], ["-I", "-c"])
                    self.assertTrue(cwd.parent.samefile(work))
                    stdout = b"model_protocol_lab/__init__.py"
                elif label == "sdist-only run":
                    # The runner verifies executed counts from the
                    # junit record (movement review 2026-12-16).
                    junit = next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))
                    Path(junit).write_text(
                        '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="0">'
                        '<testcase classname="tests.test_ok" name="test_ok"/>'
                        '<testcase classname="tests.test_missing" name="test_missing"/>'
                        "</testsuite></testsuites>",
                        encoding="utf-8",
                    )
                return subprocess.CompletedProcess(args, 0, stdout, b"")

            write_archive({**files, "test_missing.py": "def test_missing(): pass\n"})
            with patch.object(scope, "_run", side_effect=simulate_toolchain):
                report = scope.run_scope(artifact, source, work, "run")
                self.assertIn("run: green", report)
                self.assertIn(
                    "origin: model_protocol_lab/__init__.py in the isolated venv site-packages",
                    report,
                )

            def unexpected_origin(args, *, cwd, label, **kwargs):
                if label == "package origin probe":
                    return subprocess.CompletedProcess(args, 0, b"unexpected.py", b"")
                return simulate_toolchain(args, cwd=cwd, label=label, **kwargs)

            with (
                patch.object(scope, "_run", side_effect=unexpected_origin) as child,
                self.assertRaisesRegex(scope.ScopeFailure, "installed package origin") as caught,
            ):
                scope.run_scope(artifact, source, work, "collect")
            self.assertEqual(caught.exception.stage, "package origin probe")
            self.assertTrue(all("pytest" not in call.args[0] for call in child.call_args_list))

            write_archive(files)
            with (
                patch.object(scope, "_run") as child,
                self.assertRaisesRegex(
                    scope.ScopeFailure, "Missing modules test_missing.py"
                ) as caught,
            ):
                scope.run_scope(artifact, source, work, "run")
            child.assert_not_called()
            self.assertEqual(
                scope.failure_details(
                    {"stage": caught.exception.stage, "reason": caught.exception.reason}
                ),
                ("select sdist test modules", "invalid input"),
            )

    def test_all_skipped_module_fails_the_run_by_name(self) -> None:
        """Exit 0 is skip-blind; the junit record must show execution.

        Movement review 2026-12-16: "run: green" appended on any
        pytest exit 0, and an all-skipped run exits 0. A selected
        module whose tests all skipped now fails by name.
        """
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "junit.xml"
            junit.write_text(
                '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="1">'
                '<testcase classname="tests.test_ok" name="test_ok"/>'
                '<testcase classname="tests.test_guarded" name="test_x">'
                "<skipped/></testcase>"
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            executed, skipped = scope._verify_executed(junit, ["tests/test_ok.py"])
            self.assertEqual((executed, skipped), (1, 1))
            with self.assertRaisesRegex(scope.ScopeFailure, "test_guarded"):
                scope._verify_executed(junit, ["tests/test_ok.py", "tests/test_guarded.py"])

    def test_junit_dtd_guard_is_decode_aware(self) -> None:
        """BH20-25: UTF-16 junit cannot smuggle a DTD past the guard."""
        entity = (
            '<?xml version="1.0" encoding="{encoding}"?>'
            '<!DOCTYPE t [<!ENTITY x "boom">]>'
            '<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0">'
            '<testcase classname="tests.test_ok" name="&x;"/>'
            "</testsuite></testsuites>"
        )
        clean = (
            '<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0">'
            '<testcase classname="tests.test_ok" name="test_ok"/>'
            "</testsuite></testsuites>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "junit.xml"
            for label, payload in {
                "utf-8 entity": entity.format(encoding="UTF-8").encode("utf-8"),
                "utf-16 entity": entity.format(encoding="UTF-16").encode("utf-16"),
                "utf-16le entity": entity.format(encoding="UTF-16").encode("utf-16-le"),
                "utf-32 entity": entity.format(encoding="UTF-32").encode("utf-32"),
                "utf-16 clean": clean.encode("utf-16"),
                "declared utf-16, utf-8 bytes": entity.format(encoding="UTF-16").encode("utf-8"),
            }.items():
                with self.subTest(shape=label):
                    junit.write_bytes(payload)
                    with self.assertRaises(scope.ScopeFailure):
                        scope._verify_executed(junit, ["tests/test_ok.py"])
            junit.write_text(clean, encoding="utf-8")
            self.assertEqual(scope._verify_executed(junit, ["tests/test_ok.py"]), (1, 0))

    def test_missing_sdist_rejected(self) -> None:
        """Test missing sdist rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.run_scope(
                REPO_ROOT / "dist" / "absent.tar.gz",
                REPO_ROOT,
                TESTS_DIR / "_w5_nowhere",
                "collect",
            )

    def test_sdist_without_checkout_only_rejected(self) -> None:
        """Test sdist without checkout only rejected."""
        import tempfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("model_protocol_lab-0.2.0/tests/test_dummy.py")
            payload = b"# dummy\n"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(buffer.getvalue())
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("CHECKOUT_ONLY", str(caught.exception))

    def test_traversal_sdist_is_a_scope_failure(self) -> None:
        """BH13-8: a traversal member fails as ScopeFailure, not a traceback.

        The data filter refuses the member; run_scope wraps tarfile's
        refusal the way artifact_manifest.rebuild_check does, so the
        CLI reports a named failure instead of a raw traceback.
        """
        import tempfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("../evil.py")
            payload = b"# evil\n"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(buffer.getvalue())
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("extraction refused", str(caught.exception))

    def test_non_gzip_sdist_is_a_scope_failure(self) -> None:
        """BH13-8: non-gzip input fails as ScopeFailure, not a traceback."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(b"this is not a gzip stream")
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("extraction refused", str(caught.exception))

    def test_escaping_symlink_sdist_is_a_scope_failure(self) -> None:
        """BH13-8: an escaping symlink member fails as ScopeFailure."""
        import tempfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("model_protocol_lab-0.2.0/link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            archive.addfile(info)
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(buffer.getvalue())
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("extraction refused", str(caught.exception))


class WiringTests(unittest.TestCase):
    """The scope contracts ship, and the release workflow runs the runner."""

    def test_manifest_in_ships_both_scope_contracts(self) -> None:
        """Test manifest in ships both scope contracts."""
        manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("include tests/CHECKOUT_ONLY", manifest)
        self.assertIn("include tests/test_layers.json", manifest)

    def test_release_workflow_runs_the_scope_runner(self) -> None:
        """Test release workflow runs the scope runner."""
        workflow = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("tools/sdist_scope.py --sdist dist/*.tar.gz", workflow)

    def test_clean_env_drops_pythonpath_and_sets_tmpdir(self) -> None:
        """Test clean env drops pythonpath and sets tmpdir."""
        import os

        with patch.dict(
            os.environ,
            {
                "PYTHONPATH": "/checkout",
                "https_proxy": "http://proxy.invalid:3128",
                "PIP_CACHE_DIR": "/package-cache",
            },
        ):
            env = scope._clean_env(Path("/work/tmp"))
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PYTHONHOME", env)
        # TMPDIR carries the directory's own path string — platform
        # spelling, not a POSIX literal (RR-18 follow-up).
        self.assertEqual(env["TMPDIR"], str(Path("/work/tmp")))
        # The host's egress configuration is not checkout state: it
        # passes through, or the hashed installs cannot reach an index.
        self.assertEqual(env["https_proxy"], "http://proxy.invalid:3128")
        self.assertEqual(env["PIP_CACHE_DIR"], "/package-cache")

    def test_scoped_failure_receipt_preserves_stage_without_raw_output(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "fixture.tar.gz"
            archive.write_bytes(b"fixture")
            receipt = root / "scope.json"
            scratch_dirs = []

            def failing_scope(_archive, _source, scratch, _phase, *, expected_archive):
                self.assertEqual(expected_archive, scope._archive_identity(archive))
                scratch_dirs.append(scratch)
                self.assertTrue(scratch.is_dir())
                return scope._run(["pip"], cwd=root, env={}, label="install dev-hf lock")

            result = subprocess.CompletedProcess(
                [], 1, b"", b"[Errno 28] No space left on device: private output path"
            )
            with (
                patch.object(scope, "run_scope", failing_scope),
                patch.object(scope.subprocess, "run", return_value=result),
                redirect_stderr(io.StringIO()),
            ):
                code = scope.main(["--sdist", str(archive), "--result-json", str(receipt)])
            self.assertEqual(code, 1)
            self.assertEqual(len(scratch_dirs), 1)
            self.assertFalse(scratch_dirs[0].exists())
            raw = receipt.read_bytes()
            self.assertNotIn(b"private output path", raw)
            record = json.loads(raw)
            self.assertEqual(record["result"], "failed")
            self.assertEqual(record["artifact"]["name"], archive.name)
            self.assertEqual(
                record["failure"],
                {
                    "stage": "install dev-hf lock",
                    "reason": "subprocess reported insufficient disk space",
                },
            )
            self.assertIsNone(
                scope.failure_details(
                    {"stage": "install dev-hf lock", "reason": "private output path"}
                )
            )

    def test_failed_scope_retains_bounded_local_test_output(self) -> None:
        """Keep pytest failures available inside an explicitly retained workspace."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            log = root / "sdist-run-failure.log"
            marker = b"private local fixture detail"
            result = subprocess.CompletedProcess(
                [], 1, b"discard earlier" + b"x" * 65536 + marker, b""
            )
            with (
                patch.object(scope.subprocess, "run", return_value=result),
                self.assertRaises(scope.ScopeFailure) as caught,
            ):
                scope._run(["pytest"], cwd=root, env={}, label="sdist-only run", failure_output=log)
            self.assertEqual(caught.exception.reason, "subprocess failed")
            self.assertNotIn(marker.decode(), str(caught.exception))
            raw = log.read_bytes()
            self.assertIn(marker, raw)
            self.assertNotIn(b"discard earlier", raw)
            self.assertLess(len(raw), 66 * 1024)

    def test_scope_receipt_refuses_archive_removed_or_changed_during_run(self) -> None:
        for remove in (False, True):
            with self.subTest(remove=remove), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                archive = root / "fixture.tar.gz"
                archive.write_bytes(b"original")
                original = scope._archive_identity(archive)
                receipt = root / "scope.json"

                def changed_scope(path, *_args, remove=remove, original=original, expected_archive):
                    self.assertEqual(expected_archive, original)
                    if remove:
                        path.unlink()
                    else:
                        path.write_bytes(b"replacement")
                    return ["run: green"]

                with (
                    patch.object(scope, "run_scope", changed_scope),
                    redirect_stderr(io.StringIO()),
                ):
                    code = scope.main(
                        ["--sdist", str(archive), "--work", work, "--result-json", str(receipt)]
                    )
                self.assertEqual(code, 1)
                record = json.loads(receipt.read_bytes())
                self.assertEqual(record["result"], "failed")
                self.assertEqual(record["artifact"], original)
                self.assertEqual(record["failure"]["stage"], "read source archive")


if __name__ == "__main__":
    unittest.main()
