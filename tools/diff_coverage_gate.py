#!/usr/bin/env python3
"""Gate coverage of the package lines and branch arcs a change touched.

The whole-suite floor can hold arithmetically while a cycle's new
branches go unexercised. This gate measures the added package lines
in ``base..head`` against the branch-enabled coverage JSON from the
exact CI suite run. The 90% threshold is derived from cycles
261-280, whose lowest nonzero combined result was 92.3077% (see
CHANGELOG cycle 281); it is a floor, not a target.

Denominator integrity rules (wave-19 repairs BH19-1/2/3/4/8/9/12/13/
14/27/28/29; wave-20 repairs BH20-1/2/3/7/9/18/26/27; wave-21 repairs
BH21-6/7/16, A-4/A-5/A-6): coverage.py's
executed/missing classification is evidence about a line, never the
definition of the denominator.

- Every added package ``.py`` line is a denominator unit unless it is
  provably non-executable in the head source (blank/comment-only,
  docstring, binding-proven ``TYPE_CHECKING`` body, ``global``/
  ``nonlocal``, lazy annotation). Exclusion is token-contained: a
  line sharing its line with other code (``x: int = compute()``,
  ``'doc'; evil()``, ``global X; evil()``) is measured, and a
  missing classification wins over every exclusion except a
  binding-proven ``TYPE_CHECKING`` region (coverage.py does not
  recognise alias spellings, so it marks those bodies missing).
  ``TYPE_CHECKING`` is resolved by binding, not spelling: the name
  (or ``typing`` module, or an alias) must be imported from
  ``typing`` and never shadowed in an enclosing scope.
- A line coverage.py does not classify (continuation, ``# pragma:
  no cover``, ``exclude_lines``, stale report) is covered only when
  it is a continuation of a statement whose first line executed and
  the line is not inside a deferred/conditional sub-expression
  (lambda body, ternary branch, short-circuit operand, chained
  comparison comparator after the first, assert message,
  comprehension element, handler type, match guard/pattern, body
  statement sharing a conditional compound header line such as
  ``def f(): return (`` or ``if cond: x = (``). Deferred
  continuation lines cost one uncovered unit per ten added lines
  per deferred expression; further added lines of the same
  expression are capped and stated in the summary, so a
  legitimately wrapped comprehension pays one unit (like an
  added clause header), not one per wrapped line, while a
  never-evaluated deferred expression still cannot pass on its
  own lines and a long one cannot dilute under the threshold.
- A deferred sub-expression contained in a covered line is not
  proven by that line (BH21-6): provably-not-evaluated regions
  (constant-guarded operand/branch, empty-iterable comprehension
  element, lazy lambda body / type-alias value / PEP 695 bound,
  compound-header body sharing its header line, statement after
  a terminator) are uncovered units outright. Runtime-conditional
  call-bearing regions cost one unit per started three per file,
  the rest capped and stated; charging every such region would
  fail legitimately tested diffs at the package's measured
  deferred-line density. Residual, stated: non-call conditional
  regions and the capped remainder can pass unexercised, as can
  any sub-expression after one that raises (exception-conditional
  order is not line evidence).
- Branch arcs in a changed file must be bound to the head source:
  every arc source must be a branch-capable line (``if``/loop/
  ``match`` case/``def``/``class`` header) and every target a
  structurally possible successor; an ``if``/loop ``else`` or
  ``match`` case reporting exactly one of its two arcs is
  incomplete evidence. Arcs coverage.py optimises away entirely
  (constant conditions, module-end ``if``) stay absent and the
  lines themselves remain denominator units.
- The coverage roster must equal the package ``.py`` files at head;
  symlinks, gitlinks, and non-Python payloads under the package are
  evidence errors (see ``coverage_gate.package_roster``).
- Clause headers (``else:``/``try:``/``finally:``) are unrecorded by
  coverage.py and count uncovered when added: adding one redirects
  an existing body, which arc accounting does not capture. This is
  deliberately harsh; a legit clause refactor pays one unit.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import token
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from tools import coverage_gate
    from tools.json_input import decode_json
else:
    import coverage_gate
    from json_input import decode_json

MINIMUM = 90
PACKAGE = "model_protocol_lab"
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_CLAUSE_HEADER = re.compile(r"(?:else|try|finally)\s*:(?:\s*#.*)?\Z")
# ast.TypeAlias exists only on 3.12+; the gate also runs on 3.11.
_TYPE_ALIAS = getattr(ast, "TypeAlias", None)
# ast.TryStar exists only on 3.11+; the gate also runs on 3.11.
_TRY_STAR = getattr(ast, "TryStar", None)
_INF = 1 << 30
_KEYWORDS = frozenset(
    [
        "and",
        "as",
        "assert",
        "async",
        "await",
        "break",
        "case",
        "class",
        "continue",
        "def",
        "del",
        "elif",
        "else",
        "except",
        "finally",
        "for",
        "from",
        "global",
        "if",
        "import",
        "in",
        "is",
        "lambda",
        "match",
        "nonlocal",
        "not",
        "or",
        "pass",
        "raise",
        "return",
        "try",
        "type",
        "while",
        "with",
        "yield",
        "True",
        "False",
        "None",
    ]
)


@dataclass(frozen=True)
class DiffCoverage:
    """Covered and total changed units, split by lines and branch arcs."""

    base: str
    head: str
    covered_lines: int
    executable_lines: int
    covered_branches: int
    branch_arcs: int
    missing: tuple[str, ...]
    excluded_lines: int = 0
    capped_deferred_lines: int = 0
    same_line_deferred_units: int = 0
    capped_same_line_deferred_units: int = 0

    @property
    def covered(self) -> int:
        return self.covered_lines + self.covered_branches

    @property
    def total(self) -> int:
        return self.executable_lines + self.branch_arcs

    @property
    def passes(self) -> bool:
        return self.total == 0 or 100 * self.covered >= MINIMUM * self.total

    def summary(self) -> str:
        """Render the verdict with its denominator always stated."""
        result = "passed" if self.passes else "failed"
        capped = (
            f"; capped {self.capped_deferred_lines} deferred-continuation lines "
            "beyond one unit per ten deferred lines per expression"
            if self.capped_deferred_lines
            else ""
        )
        same_line = (
            f"; {self.same_line_deferred_units} same-line deferred units"
            if self.same_line_deferred_units
            else ""
        )
        capped_same_line = (
            f"; capped {self.capped_same_line_deferred_units} same-line "
            "deferred units beyond one per three call-bearing "
            "runtime-conditional units per file"
            if self.capped_same_line_deferred_units
            else ""
        )
        return (
            f"Diff coverage gate {result} ({self.covered}/{self.total} combined units; "
            f"lines {self.covered_lines}/{self.executable_lines}, "
            f"branches {self.covered_branches}/{self.branch_arcs}; "
            f"excluded {self.excluded_lines} provably non-executable added lines"
            f"{capped}{same_line}{capped_same_line}; "
            f"threshold {MINIMUM}%; base {self.base}, head {self.head})"
        )


def _git(repo: Path, *args: str) -> str:
    # surrogateescape: a changed file may declare a non-UTF-8 source
    # encoding (coding cookie); the patch structure and paths are
    # ASCII/UTF-8, only content lines carry the foreign bytes, and
    # the parser never interprets content beyond its first byte.
    return coverage_gate.git_bytes(repo, *args).decode("utf-8", "surrogateescape")


def _resolve(repo: Path, ref: str, label: str) -> str:
    return coverage_gate.resolve_commit(repo, ref, label)


def _unquote_path(target: str) -> str:
    """Decode a git C-quoted diff path (tab/newline/quote/backslash).

    Git quotes paths containing special bytes as ``"b/..."`` with
    C escapes and octal byte escapes; ``core.quotePath=false`` (set
    by ``coverage_gate.git_bytes``) keeps non-ASCII names literal,
    but tab, newline, quote, and backslash are always quoted.
    """
    if not target.startswith('"'):
        return target
    if len(target) < 2 or not target.endswith('"'):
        raise ValueError("diff target path is malformed")
    body = target[1:-1]
    raw = bytearray()
    escapes = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11, "\\": 92, '"': 34}
    index = 0
    while index < len(body):
        char = body[index]
        if char != "\\":
            raw.extend(char.encode("utf-8", "surrogateescape"))
            index += 1
            continue
        index += 1
        if index >= len(body):
            raise ValueError("diff target path is malformed")
        char = body[index]
        if char in escapes:
            raw.append(escapes[char])
            index += 1
        elif char in "01234567":
            digits = body[index : index + 3]
            if len(digits) != 3 or any(digit not in "01234567" for digit in digits):
                raise ValueError("diff target path is malformed")
            raw.append(int(digits, 8))
            index += 3
        else:
            raise ValueError("diff target path is malformed")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("diff target path is not UTF-8") from None


def parse_added_lines(patch: str) -> dict[str, set[int]]:
    """Return added new-file line numbers per package Python path.

    The unified diff is evidence, so malformed hunks fail closed rather
    than shrinking the denominator.
    """
    added: dict[str, set[int]] = {}
    path: str | None = None
    new_line: int | None = None
    remaining_old = remaining_new = 0
    completed_hunk = False
    for line in patch.splitlines():
        if completed_hunk and line[:1] in {"+", "-", " "}:
            raise ValueError("diff contains a line outside its declared hunks")
        if line.startswith("diff --git "):
            if remaining_old or remaining_new:
                raise ValueError("diff hunk ended before its declared line counts")
            path = None
            new_line = None
            completed_hunk = False
            continue
        if new_line is None:
            if line.startswith("+++ "):
                target = line[4:]
                # git appends a tab after paths containing a space.
                if target.endswith("\t") and not target.startswith('"'):
                    target = target[:-1]
                target = _unquote_path(target)
                if target == "/dev/null":
                    path = None
                elif target.startswith("b/"):
                    path = target[2:]
                else:
                    raise ValueError("diff target path is malformed")
            match = _HUNK.match(line)
            if match:
                # A new hunk of the same file reopens content lines.
                completed_hunk = False
                remaining_old = int(match.group(2) or "1")
                remaining_new = int(match.group(4) or "1")
                new_line = int(match.group(3))
            continue
        if line.startswith("\\"):
            continue
        if line.startswith("+"):
            if remaining_new <= 0:
                raise ValueError("diff hunk has more added lines than declared")
            if path is not None and path.startswith(f"{PACKAGE}/") and path.endswith(".py"):
                added.setdefault(path, set()).add(new_line)
            new_line += 1
            remaining_new -= 1
        elif line.startswith("-"):
            if remaining_old <= 0:
                raise ValueError("diff hunk has more removed lines than declared")
            remaining_old -= 1
        elif line.startswith(" ") or line == "":
            if remaining_old <= 0 or remaining_new <= 0:
                raise ValueError("diff hunk has more context lines than declared")
            new_line += 1
            remaining_old -= 1
            remaining_new -= 1
        else:
            raise ValueError("diff hunk contains an unrecognized line")
        if remaining_old == 0 and remaining_new == 0:
            new_line = None
            completed_hunk = True
    if remaining_old or remaining_new:
        raise ValueError("diff ended before a hunk's declared line counts")
    return added


def _line_set(record: dict[str, object], key: str, path: str) -> set[int]:
    value = record.get(key)
    if not isinstance(value, list) or any(type(item) is not int or item <= 0 for item in value):
        raise ValueError(f"coverage {key} for {path} is malformed")
    lines = set(value)
    if len(lines) != len(value):
        raise ValueError(f"coverage {key} for {path} contains duplicates")
    return lines


def _arc_set(record: dict[str, object], key: str, path: str) -> set[tuple[int, int]]:
    value = record.get(key)
    if not isinstance(value, list):
        raise ValueError(f"coverage {key} for {path} is malformed")
    arcs: set[tuple[int, int]] = set()
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or type(item[0]) is not int
            or type(item[1]) is not int
            or item[0] <= 0
            or item[1] == 0
        ):
            raise ValueError(f"coverage {key} for {path} is malformed")
        arcs.add((item[0], item[1]))
    if len(arcs) != len(value):
        raise ValueError(f"coverage {key} for {path} contains duplicates")
    return arcs


def _span(node: ast.AST) -> tuple[int, int] | None:
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    if type(start) is int and type(end) is int:
        return (start, end)
    return None


def _region(node: ast.AST) -> tuple[int, int, int, int] | None:
    """Return (start line, start col, end line, end col) for a node."""
    start = getattr(node, "lineno", None)
    start_col = getattr(node, "col_offset", None)
    end = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if type(start) is int and type(start_col) is int and type(end) is int and type(end_col) is int:
        return (start, start_col, end, end_col)
    return None


def _stmt_start(node: ast.stmt) -> int:
    """First line of a statement, including its decorators."""
    start = node.lineno
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        for decorator in node.decorator_list:
            start = min(start, decorator.lineno)
    return start


@dataclass
class _Scope:
    """One lexical scope's bindings for TYPE_CHECKING resolution."""

    kind: str  # module, class, function, lambda, comprehension
    bound_other: set[str] = field(default_factory=set)
    tc_names: set[str] = field(default_factory=set)
    typing_modules: set[str] = field(default_factory=set)
    global_names: set[str] = field(default_factory=set)
    nonlocal_names: set[str] = field(default_factory=set)
    star_other: bool = False


def _scope_info(kind: str, body: list[ast.AST], params: list[str]) -> _Scope:
    """Collect a scope's own bindings without descending nested scopes.

    A name bound anywhere in a function is local throughout it, so
    the whole scope is scanned before any ``if TYPE_CHECKING:`` in
    it is judged. ``bound_other`` holds bindings that are not the
    ``typing`` import itself; any such binding shadows the name.
    """
    scope = _Scope(kind=kind, bound_other=set(params))
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "typing":
                    scope.typing_modules.add(bound)
                else:
                    scope.bound_other.add(bound)
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    if node.module == "typing":
                        # typing.__all__ exports TYPE_CHECKING.
                        scope.tc_names.add("TYPE_CHECKING")
                    else:
                        scope.star_other = True
                    continue
                bound = alias.asname or alias.name
                if node.module == "typing" and alias.name == "TYPE_CHECKING":
                    scope.tc_names.add(bound)
                else:
                    scope.bound_other.add(bound)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope.bound_other.add(node.name)
            # Decorators, defaults, bases, and annotations evaluate
            # in this scope and may bind via walrus; the body is a
            # nested scope. (Annotations: a walrus there binds
            # without future-annotations and is a SyntaxError with
            # it, so scanning is sound either way. Type-parameter
            # bounds reject walrus syntactically; skipped.)
            stack.extend(node.decorator_list)
            if isinstance(node, ast.ClassDef):
                stack.extend(node.bases)
                stack.extend(keyword.value for keyword in node.keywords)
            else:
                stack.extend(node.args.defaults)
                stack.extend(d for d in node.args.kw_defaults if d is not None)
                args = node.args
                stack.extend(
                    arg.annotation
                    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]
                    if arg.annotation is not None
                )
                if args.vararg is not None and args.vararg.annotation is not None:
                    stack.append(args.vararg.annotation)
                if args.kwarg is not None and args.kwarg.annotation is not None:
                    stack.append(args.kwarg.annotation)
                if node.returns is not None:
                    stack.append(node.returns)
            continue
        if isinstance(node, ast.Lambda):
            stack.extend(node.args.defaults)
            stack.extend(d for d in node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # PEP 572: a walrus anywhere inside a comprehension --
            # element, key/value, if conditions, later iterables --
            # binds in the enclosing non-comprehension scope, i.e.
            # this scope (BH21-7). Collect NamedExpr targets from
            # the whole comprehension subtree without descending
            # into nested function/lambda/class bodies (their
            # defaults/decorators/bases still evaluate here, and a
            # walrus there binds here too). Generator targets bind
            # in the comprehension scope and cannot be walruses.
            inner: list[ast.AST] = list(ast.iter_child_nodes(node))
            while inner:
                child = inner.pop()
                if isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name):
                    scope.bound_other.add(child.target.id)
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inner.extend(child.decorator_list)
                    if isinstance(child, ast.ClassDef):
                        inner.extend(child.bases)
                        inner.extend(keyword.value for keyword in child.keywords)
                    else:
                        inner.extend(child.args.defaults)
                        inner.extend(d for d in child.args.kw_defaults if d is not None)
                    continue
                if isinstance(child, ast.Lambda):
                    inner.extend(child.args.defaults)
                    inner.extend(d for d in child.args.kw_defaults if d is not None)
                    continue
                inner.extend(ast.iter_child_nodes(child))
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            scope.bound_other.add(node.id)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            scope.bound_other.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            scope.bound_other.add(node.rest)
        elif isinstance(node, ast.Global):
            scope.global_names.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            scope.nonlocal_names.update(node.names)
        stack.extend(ast.iter_child_nodes(node))
    return scope


def _param_names(args: ast.arguments) -> list[str]:
    names = [arg.arg for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return names


def _resolve_typing(chain: list[_Scope], name: str, attribute: bool) -> bool:
    """True when ``name`` is proven to be typing's TYPE_CHECKING.

    ``attribute`` selects the ``typing.TYPE_CHECKING`` form, where
    ``name`` must resolve to the ``typing`` module itself.
    """
    module_scope = chain[0]
    skip_module = False
    for scope in reversed(chain):
        if scope.kind in {"function", "lambda"} and name in scope.global_names:
            scope = module_scope
        elif scope.kind in {"function", "lambda"} and name in scope.nonlocal_names:
            # Resolves in an enclosing function scope, never module.
            skip_module = True
            continue
        if scope is module_scope and skip_module:
            return False
        proven = name in (scope.typing_modules if attribute else scope.tc_names)
        if proven and name not in scope.bound_other:
            return True
        if name in scope.bound_other or proven or scope.star_other:
            return False
        if scope is module_scope:
            return False
    return False


def _is_type_checking_test(test: ast.expr, chain: list[_Scope]) -> bool:
    if isinstance(test, ast.Name):
        return _resolve_typing(chain, test.id, attribute=False)
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
    ):
        return _resolve_typing(chain, test.value.id, attribute=True)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        # `TYPE_CHECKING == True` / `TYPE_CHECKING is False` style
        # comparisons against a bool constant (A-6): the outcome
        # is fixed because the proven value is False.
        left, right = test.left, test.comparators[0]
        for tc_side, const_side in ((left, right), (right, left)):
            if (
                _is_type_checking_test(tc_side, chain)
                and isinstance(const_side, ast.Constant)
                and isinstance(const_side.value, bool)
            ):
                op = test.ops[0]
                if isinstance(op, (ast.Eq, ast.Is)):
                    return const_side.value is True
                if isinstance(op, (ast.NotEq, ast.IsNot)):
                    return const_side.value is False
    return False


def _is_negated_type_checking_test(test: ast.expr, chain: list[_Scope]) -> bool:
    return (
        isinstance(test, ast.UnaryOp)
        and isinstance(test.op, ast.Not)
        and _is_type_checking_test(test.operand, chain)
    )


@dataclass(frozen=True)
class _Classification:
    covered: set[int]
    uncovered: set[int]
    excluded: set[int]
    capped: set[int]
    possible_arcs: dict[int, set[int]]
    complete_arc_sources: set[int]
    # (line, kind) same-line deferred sub-expressions on covered
    # lines: provably-not-evaluated ones are units outright;
    # runtime-conditional ones are candidates for the per-file cap.
    same_line_units: tuple[tuple[int, str], ...] = ()
    same_line_candidates: tuple[tuple[int, str, bool], ...] = ()


def _possible_arcs(tree: ast.Module) -> tuple[dict[int, set[int]], set[int]]:
    """Structurally possible branch arcs per source line (BH20-26).

    Targets are generous (clause header lines, decorator starts,
    handler lines, exit negatives) so real coverage.py arcs always
    fit; the binding still caps fabrication at the arcs the source
    structure admits instead of arbitrary in-range targets.
    """
    possible: dict[int, set[int]] = {}
    complete: set[int] = set()

    def add(source: int, targets: set[int]) -> None:
        possible.setdefault(source, set()).update(targets)

    def clause_lines(body: list[ast.stmt], orelse: list[ast.stmt]) -> set[int]:
        if not body or not orelse:
            return set()
        body_end = body[-1].end_lineno or body[-1].lineno
        return set(range(body_end + 1, orelse[0].lineno + 1))

    def walk_suite(stmts: list[ast.stmt], after: set[int]) -> None:
        for index, stmt in enumerate(stmts):
            following: set[int] = set()
            cursor = index + 1
            while cursor < len(stmts):
                following.add(_stmt_start(stmts[cursor]))
                # An annotation-only assignment emits no bytecode:
                # coverage.py arcs jump over it to the next real
                # statement (cycle 298 CI evidence error).
                nxt = stmts[cursor]
                if isinstance(nxt, ast.AnnAssign) and nxt.value is None:
                    cursor += 1
                    continue
                break
            if cursor >= len(stmts):
                following |= after
            walk_stmt(stmt, following)

    def walk_stmt(node: ast.stmt, after: set[int]) -> None:
        if isinstance(node, ast.If):
            targets = {_stmt_start(node.body[0])}
            if node.orelse:
                # With an else, both arcs enter a suite; the
                # following statement is not a possible target.
                targets.add(_stmt_start(node.orelse[0]))
                targets |= clause_lines(node.body, node.orelse)
                complete.add(node.lineno)
            else:
                targets |= after
            add(node.lineno, targets)
            walk_suite(node.body, after)
            walk_suite(node.orelse, after)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            targets = {_stmt_start(node.body[0])}
            if node.orelse:
                targets.add(_stmt_start(node.orelse[0]))
                targets |= clause_lines(node.body, node.orelse)
                complete.add(node.lineno)
            else:
                targets |= after
            add(node.lineno, targets)
            walk_suite(node.body, {node.lineno})
            walk_suite(node.orelse, after)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.lineno, {_stmt_start(node.body[0]), -node.lineno} | after)
            walk_suite(node.body, {-node.lineno})
        elif isinstance(node, ast.ClassDef):
            add(node.lineno, {_stmt_start(node.body[0]), -node.lineno} | after)
            walk_suite(node.body, after)
        elif isinstance(node, ast.Match):
            for index, case in enumerate(node.cases):
                following = (
                    {node.cases[index + 1].pattern.lineno}
                    if index + 1 < len(node.cases)
                    else set(after)
                )
                add(case.pattern.lineno, {_stmt_start(case.body[0])} | following | after)
                complete.add(case.pattern.lineno)
                walk_suite(case.body, after)
        elif isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            handler_lines = {handler.lineno for handler in node.handlers}
            body_after = set(after) | handler_lines
            if node.orelse:
                body_after.add(_stmt_start(node.orelse[0]))
            if node.finalbody:
                body_after.add(_stmt_start(node.finalbody[0]))
            walk_suite(node.body, body_after)
            for handler in node.handlers:
                walk_suite(handler.body, after)
            walk_suite(node.orelse, after)
            walk_suite(node.finalbody, after)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            walk_suite(node.body, after)

    walk_suite(tree.body, {-1})
    return possible, complete


def _suites_of(node: ast.AST) -> list[list[ast.stmt]]:
    suites: list[list[ast.stmt]] = []
    for attr in ("body", "orelse", "finalbody"):
        suite = getattr(node, attr, None)
        if isinstance(suite, list) and suite and isinstance(suite[0], ast.stmt):
            suites.append(suite)
    return suites


def _classify_added(
    path: str,
    source: bytes,
    added: set[int],
    executed: set[int],
    missing_lines: set[int],
) -> _Classification:
    """Split added lines into covered, uncovered, excluded, capped.

    Excluded means provably non-executable in the head source.
    Unclassified code lines are uncovered unless they continue an
    executed statement outside any deferred sub-expression; deferred
    lines cost one uncovered unit per deferred expression, with
    further lines capped (stated, never silently dropped).
    """
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        text = source.decode(encoding)
        tree = ast.parse(text, filename=path)
    except (SyntaxError, UnicodeDecodeError, LookupError, ValueError) as error:
        raise ValueError(f"changed package file does not parse at head: {path}") from error
    source_lines = text.splitlines()

    code_lines: set[int] = set()
    # Significant tokens (names, numbers, strings) per line as column
    # intervals; punctuation scaffolding does not make a line
    # executable, so exclusion containment is judged on these.
    significant: dict[int, list[tuple[int, int, str]]] = {}
    non_code = {
        token.COMMENT,
        token.NL,
        token.NEWLINE,
        token.INDENT,
        token.DEDENT,
        token.ENCODING,
        token.ENDMARKER,
    }
    significant_types = {token.NAME, token.NUMBER, token.STRING}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        value = getattr(token, name, None)
        if isinstance(value, int):
            significant_types.add(value)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in non_code:
                continue
            code_lines.update(range(tok.start[0], tok.end[0] + 1))
            if tok.type not in significant_types:
                continue
            for line in range(tok.start[0], tok.end[0] + 1):
                start_col = tok.start[1] if line == tok.start[0] else 0
                end_col = tok.end[1] if line == tok.end[0] else _INF
                significant.setdefault(line, []).append((start_col, end_col, tok.string))
    except (tokenize.TokenError, IndentationError, SyntaxError) as error:
        raise ValueError(f"changed package file does not tokenize at head: {path}") from error

    future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )

    # Hard regions: binding-proven TYPE_CHECKING header/body. They
    # win over missing evidence because coverage.py marks alias
    # spellings missing. Soft regions (docstring, global/nonlocal,
    # lazy annotation) lose to a missing classification.
    hard_regions: list[tuple[int, int, int, int]] = []
    soft_regions: list[tuple[int, int, int, int]] = []
    # (start line, start col, end line, end col, group, evidence
    # line or None, kind, provably-not-evaluated, contains-call).
    # One uncovered unit per ten added lines per group (BH21-16),
    # further added lines capped and stated.
    deferred: list[tuple[int, int, int, int, int, int | None, str, bool, bool, int]] = []
    statements: list[tuple[int, int, int]] = []  # (span start, span end, coverage start)
    group_counter = [0]

    def add_region(regions: list[tuple[int, int, int, int]], node: ast.AST | None) -> None:
        if node is not None:
            region = _region(node)
            if region is not None:
                regions.append(region)

    def add_deferred(
        node: ast.AST | None,
        evidence: int | None = None,
        kind: str = "conditional",
        dead: bool = False,
        construct: int | None = None,
    ) -> None:
        if node is None:
            return
        region = _region(node)
        if region is None:
            return
        group_counter[0] += 1
        has_call = any(isinstance(child, ast.Call) for child in ast.walk(node))
        deferred.append(
            (
                *region,
                group_counter[0],
                evidence,
                kind,
                dead,
                has_call,
                construct if construct is not None else group_counter[0],
            )
        )

    def add_header_body_deferred(
        body: list[ast.stmt], header_line: int, *, first_is_conditional: bool
    ) -> None:
        """Defer continuations of body statements sharing a header line.

        The header line's execution does not prove a conditional
        body ran (``def f(): return (``, ``if cond: x = (``), so
        continuation lines are deferred. For entry-proven suites
        (``try:``/``except:``/``else:``/``finally:``/class body) the
        first statement is unconditional once the header line is
        classified, so only later semicolon statements defer.
        """
        for index, stmt in enumerate(body):
            if stmt.lineno != header_line:
                continue
            if index == 0 and not first_is_conditional:
                continue
            # A conditional body sharing its header line has no arc
            # evidence it ran; charge it even when it fits on the
            # header line (lint/format already ban the shape, so
            # the tax is zero in this tree). Entry-proven later
            # semicolon statements keep the continuation-only rule:
            # the header line itself is already an uncovered unit.
            add_deferred(
                stmt,
                kind="compound" if first_is_conditional else "entry-semi",
                dead=first_is_conditional,
            )

    def const_truth(node: ast.AST) -> bool | None:
        if isinstance(node, ast.Constant):
            return bool(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = const_truth(node.operand)
            return None if inner is None else not inner
        return None

    def empty_iter(node: ast.AST) -> bool:
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return not node.elts
        if isinstance(node, ast.Dict):
            return not node.keys
        return isinstance(node, ast.Constant) and node.value in ("", b"")

    def compare_dead(node: ast.Compare, index: int) -> bool:
        # Comparator `index` (into comparators, >=1) evaluates only
        # when every earlier comparison held; fold constant pairs
        # of one comparable type (bool excluded: it is an int).
        operands = [node.left, *node.comparators]
        for position in range(index):
            left, right = operands[position], operands[position + 1]
            if not (isinstance(left, ast.Constant) and isinstance(right, ast.Constant)):
                continue
            left_value, right_value = left.value, right.value
            if type(left_value) is not type(right_value) or not isinstance(
                left_value, (int, float, str)
            ):
                continue
            if isinstance(left_value, bool) or isinstance(right_value, bool):
                continue
            op = node.ops[position]
            if isinstance(op, ast.Eq):
                held = left_value == right_value
            elif isinstance(op, ast.NotEq):
                held = left_value != right_value
            elif isinstance(left_value, (int, float)) and isinstance(right_value, (int, float)):
                left_number, right_number = float(left_value), float(right_value)
                if isinstance(op, ast.Lt):
                    held = left_number < right_number
                elif isinstance(op, ast.LtE):
                    held = left_number <= right_number
                elif isinstance(op, ast.Gt):
                    held = left_number > right_number
                elif isinstance(op, ast.GtE):
                    held = left_number >= right_number
                else:
                    continue
            else:
                continue
            if not held:
                return True
        return False

    def visit(node: ast.AST, chain: list[_Scope], in_function: bool) -> None:
        # A-4: statements after a terminator in the same suite are
        # unreachable; when they share the terminator's line via
        # semicolon, line evidence cannot see that. Defer them
        # (charged even same-line; lint/format ban the shape).
        for suite in _suites_of(node):
            terminated_line: int | None = None
            for stmt in suite:
                if terminated_line is not None and stmt.lineno == terminated_line:
                    add_deferred(stmt, kind="semi-terminator", dead=True)
                elif isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    terminated_line = stmt.lineno
                elif stmt.lineno != terminated_line:
                    terminated_line = None
        if isinstance(node, ast.stmt):
            span = _span(node)
            if span is not None:
                start, end = span
                coverage_start = start
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    start = _stmt_start(node)
                    coverage_start = start
                statements.append((start, end, coverage_start))
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
        ):
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                add_region(soft_regions, first)
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            add_region(soft_regions, node)
        elif isinstance(node, ast.Lambda):
            # The body never evaluates when the lambda is created.
            add_deferred(node.body, kind="lambda", dead=True)
        elif isinstance(node, ast.IfExp):
            truth = const_truth(node.test)
            # Exactly one branch evaluates; the construct costs at
            # most one same-line unit, not one per branch.
            add_deferred(node.body, dead=truth is False, construct=id(node))
            add_deferred(node.orelse, dead=truth is True, construct=id(node))
        elif isinstance(node, ast.BoolOp):
            decided = False
            for value in node.values[1:]:
                add_deferred(value, dead=decided)
                value_truth = const_truth(value)
                if isinstance(node.op, ast.Or) and value_truth:
                    decided = True
                if isinstance(node.op, ast.And) and value_truth is False:
                    decided = True
            # The first operand may itself decide the chain.
            first_truth = const_truth(node.values[0])
            if (isinstance(node.op, ast.Or) and first_truth) or (
                isinstance(node.op, ast.And) and first_truth is False
            ):
                for entry_index in range(len(deferred) - len(node.values) + 1, len(deferred)):
                    entry = deferred[entry_index]
                    deferred[entry_index] = (*entry[:7], True, entry[8], entry[9])
        elif isinstance(node, ast.Compare):
            # Comparators after the first evaluate only when every
            # earlier comparison held; coverage.py emits no arcs
            # for chained comparisons (BH20-7).
            for index, comparator in enumerate(node.comparators):
                if index >= 1:
                    add_deferred(comparator, dead=compare_dead(node, index))
        elif isinstance(node, ast.Assert):
            add_deferred(node.msg, dead=const_truth(node.test) is True)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            add_deferred(
                node.elt,
                dead=any(empty_iter(gen.iter) for gen in node.generators),
            )
        elif isinstance(node, ast.DictComp):
            dead = any(empty_iter(gen.iter) for gen in node.generators)
            add_deferred(node.key, dead=dead, construct=id(node))
            add_deferred(node.value, dead=dead, construct=id(node))
        elif isinstance(node, ast.comprehension):
            for condition in node.ifs:
                add_deferred(condition, dead=empty_iter(node.iter))
        elif isinstance(node, ast.ExceptHandler):
            # The handler type evaluated exactly when the handler
            # was entered, which its header line records.
            add_deferred(node.type, evidence=node.lineno, kind="handler")
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=False)
        elif isinstance(node, ast.match_case):
            # The pattern evaluates when its case line executes;
            # only its continuations are deferred. The guard is
            # conditional on the pattern matching.
            add_deferred(node.pattern, kind="pattern")
            add_deferred(node.guard)
            add_header_body_deferred(node.body, node.pattern.lineno, first_is_conditional=True)
        elif isinstance(node, ast.AnnAssign) and (future_annotations or in_function):
            # Lazy (future) or local annotations never evaluate;
            # module/class annotations without the future import
            # evaluate with the statement and stay measured.
            if node.value is None:
                add_region(soft_regions, node)
            else:
                add_region(soft_regions, node.annotation)
        if _TYPE_ALIAS is not None and isinstance(node, _TYPE_ALIAS):
            # A type alias value is lazy; it never evaluates at
            # definition time.
            add_deferred(node.value, kind="typealias", dead=True)
        # PEP 695 type-parameter bounds/defaults are lazy too.
        # Unshippable under the 3.11 floor today; charging them
        # keeps the gate honest on 3.12+ instead of covering them.
        for type_param in getattr(node, "type_params", None) or []:
            for attr in ("bound", "default"):
                bound = getattr(type_param, attr, None)
                if bound is not None:
                    add_deferred(bound, kind="pep695", dead=True)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Generators after the first are deferred too; the
            # outermost iterable evaluates with the statement.
            for index, generator in enumerate(node.generators):
                if index >= 1:
                    dead = any(empty_iter(gen.iter) for gen in node.generators[:index])
                    add_deferred(generator.iter, dead=dead)
                    add_deferred(generator.target, dead=dead)

        if isinstance(node, ast.If) and _is_type_checking_test(node.test, chain):
            test_region = _region(node.test)
            if test_region is not None:
                hard_regions.append((node.lineno, node.col_offset, test_region[2], test_region[3]))
            for stmt in node.body:
                region = _region(stmt)
                if region is not None:
                    hard_regions.append((_stmt_start(stmt), 0, region[2], region[3]))
        elif isinstance(node, ast.If) and _is_negated_type_checking_test(node.test, chain):
            # `if not TYPE_CHECKING: ... else: <tc body>` (A-6):
            # the else suite is provably dead at runtime. The else
            # header line itself is hard-excluded with the suite;
            # an elif chain is an If and is judged on its own test.
            if node.orelse and not (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)):
                first = node.orelse[0]
                else_line = first.lineno
                for candidate in range(
                    first.lineno - 1, node.body[-1].end_lineno or node.lineno, -1
                ):
                    if 1 <= candidate <= len(source_lines) and _CLAUSE_HEADER.match(
                        source_lines[candidate - 1].strip()
                    ):
                        else_line = candidate
                        break
                last_region = _region(node.orelse[-1])
                if last_region is not None:
                    hard_regions.append((else_line, 0, last_region[2], last_region[3]))
        elif isinstance(node, ast.While) and _is_type_checking_test(node.test, chain):
            # `while TYPE_CHECKING:` body never runs; the header
            # line stays measured (it executes).
            for stmt in node.body:
                region = _region(stmt)
                if region is not None:
                    hard_regions.append((_stmt_start(stmt), 0, region[2], region[3]))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if future_annotations:
                args = node.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                    add_region(soft_regions, arg.annotation)
                if args.vararg is not None:
                    add_region(soft_regions, args.vararg.annotation)
                if args.kwarg is not None:
                    add_region(soft_regions, args.kwarg.annotation)
                add_region(soft_regions, node.returns)
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=True)
            for child in [*node.decorator_list, node.args]:
                visit(child, chain, in_function)
            if node.returns is not None:
                visit(node.returns, chain, in_function)
            scope = _scope_info("function", list(node.body), _param_names(node.args))
            inner = [item for item in chain if item.kind != "class"] + [scope]
            for stmt in node.body:
                visit(stmt, inner, True)
            return
        if isinstance(node, ast.ClassDef):
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=False)
            for child in [*node.decorator_list, *node.bases]:
                visit(child, chain, in_function)
            for keyword in node.keywords:
                visit(keyword.value, chain, in_function)
            scope = _scope_info("class", list(node.body), [])
            for stmt in node.body:
                visit(stmt, [*chain, scope], False)
            return
        if isinstance(node, ast.Lambda):
            scope = _scope_info("lambda", [node.body], _param_names(node.args))
            inner = [item for item in chain if item.kind != "class"] + [scope]
            visit(node.args, chain, in_function)
            visit(node.body, inner, True)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            targets: list[str] = []
            for generator in node.generators:
                targets.extend(
                    child.id for child in ast.walk(generator.target) if isinstance(child, ast.Name)
                )
            scope = _scope_info("comprehension", [], targets)
            for child in ast.iter_child_nodes(node):
                visit(child, [*chain, scope], in_function)
            return
        if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=True)
            if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)) and node.orelse:
                # else: suite on the orelse statement's line; the
                # first statement is entry-proven, later semicolon
                # statements are not. An elif is an If and handles
                # its own body above.
                first = node.orelse[0]
                prefix = ""
                if 1 <= first.lineno <= len(source_lines):
                    prefix = source_lines[first.lineno - 1][: first.col_offset]
                if "else" in prefix:
                    add_header_body_deferred(node.orelse, first.lineno, first_is_conditional=False)
        if isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=False)
            for suite in (node.orelse, node.finalbody):
                if suite:
                    first = suite[0]
                    prefix = ""
                    if 1 <= first.lineno <= len(source_lines):
                        prefix = source_lines[first.lineno - 1][: first.col_offset]
                    if "else" in prefix or "finally" in prefix:
                        add_header_body_deferred(suite, first.lineno, first_is_conditional=False)
        for child in ast.iter_child_nodes(node):
            visit(child, chain, in_function)

    module_scope = _scope_info("module", list(tree.body), [])
    visit(tree, [module_scope], False)

    def contained(line: int, regions: list[tuple[int, int, int, int]]) -> bool:
        """True when every significant token on the line is in a region."""
        tokens = significant.get(line)
        if not tokens:
            return False
        intervals = [
            (
                start_col if line == start_line else 0,
                end_col if line == end_line else _INF,
            )
            for start_line, start_col, end_line, end_col in regions
            if start_line <= line <= end_line
        ]
        if not intervals:
            return False
        return all(
            any(r_start <= t_start and t_end <= r_end for r_start, r_end in intervals)
            for t_start, t_end, _text in tokens
        )

    covered: set[int] = set()
    uncovered: set[int] = set()
    excluded: set[int] = set()
    capped: set[int] = set()
    deferred_candidates: dict[int, int] = {}
    same_line_units: list[tuple[int, str]] = []
    same_line_candidates: list[tuple[int, str, bool]] = []
    # One same-line unit per construct per file, even when its
    # branches sit on different covered lines (multiline IfExp).
    seen_dead_constructs: set[int] = set()
    seen_candidate_constructs: set[int] = set()

    def collect_same_line(line: int) -> None:
        """Charge deferred sub-expressions contained in a covered line.

        Line evidence proves the statement ran, not that a deferred
        sub-expression on the same line evaluated (BH21-6).
        Provably-not-evaluated regions (constant-guarded, lazy,
        compound-header body, after a terminator) are units
        outright. Runtime-conditional regions are candidates; the
        caller caps them, because charging every ``a or b`` /
        comprehension line at full price taxes legitimately tested
        code at the package's measured deferred-line density.
        Nested regions count once (outermost dead region wins; a
        candidate containing or contained in a dead unit is the
        same code).
        """
        entries = [
            entry
            for entry in deferred
            if entry[0] == line == entry[2] and entry[6] not in {"handler", "entry-semi", "pattern"}
        ]
        dead_entries = sorted(
            (entry for entry in entries if entry[7]),
            key=lambda entry: -(entry[3] - entry[1]),
        )
        kept_dead: list[tuple[int, int]] = []
        dead_constructs: set[int] = seen_dead_constructs
        for entry in dead_entries:
            span = (entry[1], entry[3])
            if entry[9] in dead_constructs:
                continue
            if any(start <= span[0] and span[1] <= end for start, end in kept_dead):
                continue
            kept_dead.append(span)
            dead_constructs.add(entry[9])
            same_line_units.append((line, entry[6]))
        candidates = sorted(
            (entry for entry in entries if not entry[7]),
            key=lambda entry: -(entry[3] - entry[1]),
        )
        kept: list[tuple[int, int]] = []
        kept_constructs: set[int] = seen_candidate_constructs
        for entry in candidates:
            if entry[9] in dead_constructs or entry[9] in kept_constructs:
                continue
            span = (entry[1], entry[3])
            if any(
                (start <= span[0] and span[1] <= end) or (span[0] <= start and end <= span[1])
                for start, end in kept_dead
            ):
                continue
            if any(start <= span[0] and span[1] <= end for start, end in kept):
                continue
            kept.append(span)
            kept_constructs.add(entry[9])
            same_line_candidates.append((line, entry[6], entry[8]))

    for line in sorted(added):
        if contained(line, hard_regions):
            excluded.add(line)
        elif line in missing_lines:
            # Missing evidence wins over soft exclusion and over
            # blank/comment classification (BH20-1).
            uncovered.add(line)
        elif line not in code_lines or contained(line, soft_regions):
            excluded.add(line)
        elif line in executed:
            covered.add(line)
            collect_same_line(line)
        elif 1 <= line <= len(source_lines) and _CLAUSE_HEADER.match(
            source_lines[line - 1].strip()
        ):
            # else:/try:/finally: headers are unrecorded by coverage
            # and redirect existing bodies; count them uncovered.
            uncovered.add(line)
        else:
            entries = [
                entry
                for entry in deferred
                if entry[0] <= line <= entry[2]
                # A deferred region starting mid-line after evaluated
                # tokens does not claim the line: a lambda default
                # continuation sharing the body line evaluated with
                # the statement (A-5). The body itself is charged
                # as a same-line unit when the line covers.
                and not (
                    line == entry[0]
                    and any(
                        token_end <= entry[1] and text not in _KEYWORDS
                        for _token_start, token_end, text in significant.get(line, [])
                    )
                )
            ]
            if entries:
                entry = min(
                    entries,
                    key=lambda item: (item[2] - item[0], -item[0], item[3] - item[1]),
                )
                group, evidence = entry[4], entry[5]
                if evidence is not None and evidence in executed:
                    covered.add(line)
                    collect_same_line(line)
                elif evidence is not None and evidence in missing_lines and evidence in added:
                    # Handler type continuation merged into the
                    # header's uncovered unit (A-5): one handler,
                    # not three units. A lone continuation (header
                    # not added) still costs its own unit below.
                    capped.add(line)
                else:
                    deferred_candidates[line] = group
                continue
            enclosing = [stmt for stmt in statements if stmt[0] <= line <= stmt[1]]
            if not enclosing:
                uncovered.add(line)
                continue
            # Innermost statement wins; its first line is the unit
            # coverage.py records for the whole statement.
            _start, _end, coverage_start = min(
                enclosing, key=lambda stmt: (stmt[1] - stmt[0], -stmt[0])
            )
            if line == coverage_start:
                uncovered.add(line)
            elif coverage_start in executed:
                covered.add(line)
                collect_same_line(line)
            else:
                uncovered.add(line)
    # BH21-16: the cap is capped -- one uncovered unit per ten
    # added deferred lines per expression, so a 20-line lambda
    # body costs two units and a 200-line body twenty, while a
    # legitimately wrapped expression (package census: 367 of 384
    # multiline deferred spans are <=10 lines) still costs one.
    group_positions: dict[int, int] = {}
    for line in sorted(deferred_candidates):
        group = deferred_candidates[line]
        position = group_positions.get(group, 0)
        group_positions[group] = position + 1
        if position % 10 == 0:
            uncovered.add(line)
        else:
            capped.add(line)
    possible_arcs, complete_sources = _possible_arcs(tree)
    return _Classification(
        covered=covered,
        uncovered=uncovered,
        excluded=excluded,
        capped=capped,
        possible_arcs=possible_arcs,
        complete_arc_sources=complete_sources,
        same_line_units=tuple(same_line_units),
        same_line_candidates=tuple(same_line_candidates),
    )


def evaluate(repo: Path, base_ref: str, head_ref: str, coverage_raw: bytes) -> DiffCoverage:
    """Measure changed-unit coverage from git diff and coverage JSON evidence."""
    base = _resolve(repo, base_ref, "base")
    head = _resolve(repo, head_ref, "head")
    roster = coverage_gate.package_roster(repo, head, PACKAGE)
    coverage_gate.CoverageTotals.from_report(coverage_raw, expected_files=roster)
    report = decode_json(coverage_raw)
    if not isinstance(report, dict) or not isinstance(report.get("files"), dict):
        raise ValueError("coverage JSON has no per-file evidence")
    files = report["files"]
    patch = _git(
        repo,
        "diff",
        "--unified=0",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--text",
        "--find-renames",
        base,
        head,
        "--",
        PACKAGE,
    )
    added = parse_added_lines(patch)
    covered_lines = executable_lines = covered_branches = branch_arcs = 0
    excluded_total = capped_total = 0
    same_line_total = capped_same_line_total = 0
    missing: list[str] = []
    for path, lines in sorted(added.items()):
        record = files.get(path)
        if not isinstance(record, dict):
            raise ValueError(f"changed package file is absent from coverage evidence: {path}")
        executed = _line_set(record, "executed_lines", path)
        missing_lines = _line_set(record, "missing_lines", path)
        if executed & missing_lines:
            raise ValueError(f"coverage lines for {path} are both executed and missing")
        source = coverage_gate.git_bytes(repo, "show", f"{head}:{path}")
        line_count = len(source.splitlines())
        classified = executed | missing_lines
        if classified and max(classified) > line_count:
            raise ValueError(
                f"coverage lines for {path} exceed the head source "
                f"({max(classified)} > {line_count}); stale evidence"
            )
        if lines and max(lines) > line_count:
            raise ValueError(f"diff added lines for {path} exceed the head source")
        result = _classify_added(path, source, lines, executed, missing_lines)
        covered, uncovered, excluded = result.covered, result.uncovered, result.excluded
        changed = covered | uncovered
        executed_arcs = _arc_set(record, "executed_branches", path)
        missing_arcs = _arc_set(record, "missing_branches", path)
        if executed_arcs & missing_arcs:
            raise ValueError(f"coverage branches for {path} are both executed and missing")
        arcs_by_source: dict[int, set[int]] = {}
        for arc in executed_arcs | missing_arcs:
            if arc[0] > line_count or abs(arc[1]) > line_count + 1:
                raise ValueError(f"coverage arc {arc} for {path} exceeds the head source")
            # BH20-26: arcs must be bound to the head source's branch
            # structure, not merely in range.
            targets = result.possible_arcs.get(arc[0])
            if targets is None or arc[1] not in targets:
                raise ValueError(
                    f"coverage arc {arc} for {path} has no branch structure in the head source"
                )
            arcs_by_source.setdefault(arc[0], set()).add(arc[1])
        for source_line, targets in sorted(arcs_by_source.items()):
            if source_line in result.complete_arc_sources and len(targets) == 1:
                raise ValueError(
                    f"coverage branch arcs for {path}:{source_line} are incomplete: "
                    "an else/case branch reports exactly one of its two arcs"
                )
        changed_arcs = {arc for arc in executed_arcs | missing_arcs if arc[0] in changed}
        covered_arcs = changed_arcs & executed_arcs
        # BH21-6: provably-not-evaluated same-line deferred regions
        # are units outright. Runtime-conditional call-bearing
        # candidates cost one unit per started three per changed
        # file, the rest capped and stated: charging every such
        # line fails legitimately tested diffs at the package's
        # measured deferred-line density, while a flat per-file
        # cap lets a file pack unbounded untested branches.
        # Arc evidence can prove a compound-header body ran even
        # on the header line (match case arcs target the body
        # line); credit those units instead of charging them.
        arc_targets = {target for _source, target in executed_arcs}
        proven_units = tuple(
            unit
            for unit in result.same_line_units
            if not (unit[1] == "compound" and unit[0] in arc_targets)
        )
        call_candidates = [candidate for candidate in result.same_line_candidates if candidate[2]]
        charged_count = -(-len(call_candidates) // 3)
        charged_candidates = call_candidates[:charged_count]
        capped_same_line = len(result.same_line_candidates) - len(charged_candidates)
        same_line_units = len(proven_units) + len(charged_candidates)
        executable_lines += len(changed) + same_line_units
        same_line_total += same_line_units
        capped_same_line_total += capped_same_line
        covered_lines += len(covered)
        branch_arcs += len(changed_arcs)
        covered_branches += len(covered_arcs)
        excluded_total += len(excluded)
        capped_total += len(result.capped)
        missing.extend(
            f"{path}:{line}" + (" (unclassified)" if line not in missing_lines else "")
            for line in sorted(uncovered)
        )
        missing.extend(
            f"{path}:{source_line}->{target}"
            for source_line, target in sorted(changed_arcs - covered_arcs)
        )
        missing.extend(f"{path}:{line} (same-line deferred {kind})" for line, kind in proven_units)
        missing.extend(
            f"{path}:{line} (same-line deferred {kind})"
            for line, kind, _has_call in charged_candidates
        )
    return DiffCoverage(
        base=base,
        head=head,
        covered_lines=covered_lines,
        executable_lines=executable_lines,
        covered_branches=covered_branches,
        branch_arcs=branch_arcs,
        missing=tuple(missing),
        excluded_lines=excluded_total,
        capped_deferred_lines=capped_total,
        same_line_deferred_units=same_line_total,
        capped_same_line_deferred_units=capped_same_line_total,
    )


def main(argv: list[str] | None = None) -> int:
    """Report changed-unit coverage and return its gate result.

    Returns zero on pass (including an explicitly stated zero
    denominator), one below the threshold, and two when the diff or
    coverage evidence is unreadable or invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="coverage.py JSON report")
    parser.add_argument("--base", required=True, help="base commit or ref for the diff")
    parser.add_argument("--head", default="HEAD", help="head commit or ref (default HEAD)")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="repository root")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args.repo, args.base, args.head, args.report.read_bytes())
    except (OSError, ValueError, RecursionError) as error:
        print(f"Diff coverage evidence error: {error}", file=sys.stderr)
        return 2
    print(result.summary())
    if not result.passes:
        shown = result.missing[:50]
        for item in shown:
            print(f"uncovered changed unit: {item}", file=sys.stderr)
        if len(result.missing) > len(shown):
            print(
                f"uncovered changed units omitted: {len(result.missing) - len(shown)}",
                file=sys.stderr,
            )
    return 0 if result.passes else 1


if __name__ == "__main__":
    raise SystemExit(main())
