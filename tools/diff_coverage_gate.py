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
BH21-6/7/16, A-4/A-5/A-6; wave-22 repairs BH22-7/8/18/19/20,
A22-6/7/8/9; wave-23 repairs BH23-6/7/13/14/18/23/24;
wave-24 repairs BH24-2/3/4/5/10/15/17): coverage.py's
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
  (or ``typing`` module, or an alias) must be imported absolutely
  (``level == 0``; a relative import names a package-local module)
  from ``typing`` and never shadowed in an enclosing scope. The
  same absolute-import proof gates ``__future__`` annotations.
  Class scopes prove only for direct class-body uses after a direct
  class-body import (BH23-6: nested class bodies and comprehensions
  skip enclosing class scopes, and a use before the import resolves
  outward), and any dynamic mutation of the proven binding in the
  file (``typing.TYPE_CHECKING = ...``, ``globals()[...]``,
  ``exec``/``eval``, ``setattr(..., 'TYPE_CHECKING', ...)``,
  ``sys.modules[...]`` assignment) voids the proof (BH23-13).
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
- Conditionalized context (BH22-8): an unchanged line whose region
  signature (plain / conditional / provably dead / TYPE_CHECKING)
  changed between base and head -- a header-only edit wrapped or
  unwrapped it -- is charged one unit per ten such lines per
  construct when head evidence does not prove it ran, capped
  remainder stated. Signature-unchanged context (siblings inside
  an existing region, a renamed condition) pays nothing. The
  signature also carries a guard fingerprint (BH23-7): the shape
  of the enclosing header (match subject, decorator identity,
  comprehension iterable, preceding ``BoolOp`` operands, handler
  type, class bases), with condition names abstracted so a rename
  still pays nothing, so strengthening conditionality inside the
  same level/kind is visible even where no branch arc leaves the
  changed line.
- Packing (BH22-20): a provably-dead same-line region costs one
  unit per call it packs; runtime-conditional candidates cost one
  unit per started three calls per file; a provably-dead deferred
  group costs one unit per started three calls, bounded by its
  lines. Candidate deferred continuations keep the per-ten-lines
  cap (a wrapped comprehension that executed cannot be told from
  one that did not at line granularity).
- Statements after an unconditional terminator in the same suite
  sign at the provably-dead level (BH24-2), so inserting a
  ``return``/``raise``/``break``/``continue`` before unchanged lines
  charges conditionalized context for them; async-ness is part of
  function/for/with/comprehension fingerprints (BH24-5), so an
  ``async`` conversion conditionalizes its body visibly. Deferred
  groups packed onto few continuation lines pay the per-three-calls
  rate beyond their line count (BH24-3), matching the same-line
  candidate rate. Call-free lambda bodies pay nothing, like
  call-free lazy type syntax (BH24-15); a call inside still charges.
  Expression nesting beyond a stated depth is an evidence error,
  never a silent pass (BH24-17).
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
from typing import TYPE_CHECKING, Any, cast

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
    context_units: int = 0
    capped_context_lines: int = 0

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
        context = (
            f"; {self.context_units} conditionalized-context units "
            f"({self.capped_context_lines} capped context lines beyond "
            "one unit per ten per construct)"
            if self.context_units or self.capped_context_lines
            else ""
        )
        return (
            f"Diff coverage gate {result} ({self.covered}/{self.total} combined units; "
            f"lines {self.covered_lines}/{self.executable_lines}, "
            f"branches {self.covered_branches}/{self.branch_arcs}; "
            f"excluded {self.excluded_lines} provably non-executable added lines"
            f"{capped}{same_line}{capped_same_line}{context}; "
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
    """Return added new-file line numbers per package Python path."""
    added, _hunks, _base_paths = _parse_diff(patch)
    return added


def _parse_diff(
    patch: str,
) -> tuple[dict[str, set[int]], dict[str, list[tuple[int, int, int, int]]], dict[str, str]]:
    # Added lines, hunk spans, and base path per package Python path.
    # The unified diff is evidence, so malformed hunks fail closed
    # rather than shrinking the denominator. Hunk spans map unchanged
    # head lines back to base lines for conditionalized-context
    # charging (BH22-8); ``rename from`` names a renamed file's base.
    added: dict[str, set[int]] = {}
    hunks: dict[str, list[tuple[int, int, int, int]]] = {}
    base_paths: dict[str, str] = {}
    rename_from: str | None = None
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
            rename_from = None
            new_line = None
            completed_hunk = False
            continue
        if new_line is None:
            if line.startswith("rename from "):
                rename_from = line[len("rename from ") :]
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
                    if path.startswith(f"{PACKAGE}/") and path.endswith(".py"):
                        base_paths[path] = rename_from or path
                else:
                    raise ValueError("diff target path is malformed")
            match = _HUNK.match(line)
            if match:
                # A new hunk of the same file reopens content lines.
                completed_hunk = False
                remaining_old = int(match.group(2) or "1")
                remaining_new = int(match.group(4) or "1")
                new_line = int(match.group(3))
                if path is not None and path.startswith(f"{PACKAGE}/") and path.endswith(".py"):
                    hunks.setdefault(path, []).append(
                        (int(match.group(1)), remaining_old, new_line, remaining_new)
                    )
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
    return added, hunks, base_paths


def _base_line(hunks: list[tuple[int, int, int, int]], head_line: int) -> int | None:
    # Map an unchanged head line to its base line, or None if added.
    offset = 0
    for _old_start, old_count, new_start, new_count in hunks:
        if head_line < new_start:
            return head_line - offset
        if head_line < new_start + new_count:
            return None  # an added line (unified=0: hunk lines are +/-)
        offset += new_count - old_count
    return head_line - offset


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
    # Earliest binding line per name, and the line of a direct
    # (suite-level) typing import: class bodies execute
    # sequentially, so order decides what a use resolves to
    # (BH23-6). Nested imports bind too, but only a direct import
    # proves the binding was made before a later direct use.
    bound_lines: dict[str, int] = field(default_factory=dict)
    tc_lines: dict[str, int] = field(default_factory=dict)
    typing_lines: dict[str, int] = field(default_factory=dict)
    star_line: int | None = None


def _scope_info(kind: str, body: list[ast.AST], params: list[str]) -> _Scope:
    """Collect a scope's own bindings without descending nested scopes.

    A name bound anywhere in a function is local throughout it, so
    the whole scope is scanned before any ``if TYPE_CHECKING:`` in
    it is judged. ``bound_other`` holds bindings that are not the
    ``typing`` import itself; any such binding shadows the name.
    """
    scope = _Scope(kind=kind, bound_other=set(params))
    scope.bound_lines = dict.fromkeys(params, 0)
    direct = {id(node) for node in body}

    def bind_other(name: str, node: ast.AST) -> None:
        scope.bound_other.add(name)
        line = getattr(node, "lineno", 0)
        if type(line) is int:
            current = scope.bound_lines.get(name)
            scope.bound_lines[name] = line if current is None else min(current, line)

    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.name == "typing":
                    scope.typing_modules.add(bound)
                    if id(node) in direct:
                        scope.typing_lines[bound] = min(
                            scope.typing_lines.get(bound, node.lineno), node.lineno
                        )
                else:
                    bind_other(bound, node)
            continue
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    if node.level == 0 and node.module == "typing":
                        # typing.__all__ exports TYPE_CHECKING. A
                        # relative import names a package-local module
                        # that may set TYPE_CHECKING = True (BH22-7).
                        scope.tc_names.add("TYPE_CHECKING")
                        if id(node) in direct:
                            scope.tc_lines["TYPE_CHECKING"] = min(
                                scope.tc_lines.get("TYPE_CHECKING", node.lineno), node.lineno
                            )
                    else:
                        scope.star_other = True
                        if scope.star_line is None or node.lineno < scope.star_line:
                            scope.star_line = node.lineno
                    continue
                bound = alias.asname or alias.name
                if node.level == 0 and node.module == "typing" and alias.name == "TYPE_CHECKING":
                    scope.tc_names.add(bound)
                    if id(node) in direct:
                        scope.tc_lines[bound] = min(
                            scope.tc_lines.get(bound, node.lineno), node.lineno
                        )
                else:
                    bind_other(bound, node)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bind_other(node.name, node)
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
                    bind_other(child.target.id, child)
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
            bind_other(node.id, node)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            bind_other(node.name, node)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bind_other(node.rest, node)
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


def _const_number(node: ast.AST, _depth: int = 0) -> int | float | complex | None:
    """Fold a numeric literal expression (``-1``, ``2 - 3``), or None.

    Depth-bounded (BH24-17): beyond the bound the fold abstains
    instead of recursing into ``RecursionError``.
    """
    if _depth > 100:
        return None
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, float, complex)):
            return None
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Invert)):
        inner = _const_number(node.operand, _depth + 1)
        if inner is None:
            return None
        if isinstance(node.op, ast.USub):
            return -inner
        if isinstance(node.op, ast.UAdd):
            return +inner
        return ~inner if isinstance(inner, int) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left = _const_number(node.left, _depth + 1)
        right = _const_number(node.right, _depth + 1)
        if left is None or right is None:
            return None
        # Bound the fold: huge literal arithmetic is not a guard.
        if abs(left) > 1 << 62 or abs(right) > 1 << 62:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        return left * right
    return None


def _const_value(node: ast.AST, _depth: int = 0) -> object:
    """Fold a comparable literal (number/str/bytes/bool/None/sequence).

    Returns the ``_NO_CONST`` sentinel when not foldable, so a
    folded ``None`` stays distinguishable. Tuple/list literals fold
    to ``(node type, element values)`` so ordering comparisons
    between literal sequences fold too (BH25-9: ``(1,) < (0,)``)
    while a tuple never equals a list.
    """
    number = _const_number(node)
    if number is not None:
        return number
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes, bool, type(None))):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)) and _depth <= 50:
        values = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                return _NO_CONST
            value = _const_value(elt, _depth + 1)
            if value is _NO_CONST:
                return _NO_CONST
            values.append(value)
        return (type(node), tuple(values))
    return _NO_CONST


_NO_CONST = object()
_RAISES = object()


def _untag_const(value: object) -> object:
    if isinstance(value, tuple) and len(value) == 2 and value[0] in (ast.Tuple, ast.List):
        elements = [_untag_const(elt) for elt in value[1]]
        return tuple(elements) if value[0] is ast.Tuple else elements
    return value


def _compare_held(left_node: ast.AST, op: ast.cmpop, right_node: ast.AST) -> object:
    """Outcome of one literal comparison: True, False, _RAISES, None.

    ``_RAISES`` means both sides are literal and the comparison
    itself raises (``(1,) < [0]``), so a chained comparator after
    it never evaluates (BH25-9). Bool ordering folds (``True <
    False``); membership in a literal container folds (``1 in []``);
    identity against a singleton folds (``1 is None``).
    """
    if isinstance(op, (ast.In, ast.NotIn)):
        left = _const_value(left_node)
        if left is _NO_CONST:
            return None
        container: list[object] | None = None
        if isinstance(right_node, (ast.List, ast.Tuple, ast.Set)):
            container = []
            for elt in right_node.elts:
                if isinstance(elt, ast.Starred):
                    return None
                value = _const_value(elt)
                if value is _NO_CONST:
                    return None
                container.append(value)
        elif isinstance(right_node, ast.Dict):
            container = []
            for key in right_node.keys:
                if key is None:
                    return None
                value = _const_value(key)
                if value is _NO_CONST:
                    return None
                container.append(value)
        elif isinstance(right_node, ast.Constant) and isinstance(right_node.value, (str, bytes)):
            if not isinstance(left, type(right_node.value)):
                return _RAISES
            held = cast(Any, left) in right_node.value
            return held if isinstance(op, ast.In) else not held
        if container is None:
            return None
        held = any(_untag_const(left) == _untag_const(item) for item in container)
        return held if isinstance(op, ast.In) else not held
    left_value, right_value = _const_value(left_node), _const_value(right_node)
    if left_value is _NO_CONST or right_value is _NO_CONST:
        return None
    left, right = _untag_const(left_value), _untag_const(right_value)
    if isinstance(op, ast.Eq):
        return left == right
    if isinstance(op, ast.NotEq):
        return left != right
    if isinstance(op, (ast.Is, ast.IsNot)):
        if (
            left is None
            or right is None
            or isinstance(left, bool)
            or isinstance(right, bool)
            or type(left) is not type(right)
        ):
            held = left is right
            return held if isinstance(op, ast.Is) else not held
        return None  # same-type literal identity is implementation detail
    try:
        if isinstance(op, ast.Lt):
            return cast(Any, left) < cast(Any, right)
        if isinstance(op, ast.LtE):
            return cast(Any, left) <= cast(Any, right)
        if isinstance(op, ast.Gt):
            return cast(Any, left) > cast(Any, right)
        if isinstance(op, ast.GtE):
            return cast(Any, left) >= cast(Any, right)
    except TypeError:
        return _RAISES
    return None


def _literal_seq_length(node: ast.AST, _depth: int = 0) -> tuple[str, int] | None:
    """(kind, length) of a literal sequence expression, or None.

    Covers container/string literals, concatenation and repetition
    of literals (BH25-9: ``([1] + []) * 0``), and constant slices
    of a literal (``(1, 2)[2:]``). Lengths are capped; only the
    zero/non-zero distinction and slice arithmetic consume them.
    """
    if _depth > 50:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
        return (type(node.value).__name__, len(node.value))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if any(isinstance(elt, ast.Starred) for elt in node.elts):
            return None
        return (type(node).__name__, len(node.elts))
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            return None
        return ("Dict", len(node.keys))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _literal_seq_length(node.left, _depth + 1)
        right = _literal_seq_length(node.right, _depth + 1)
        if left is None or right is None or left[0] != right[0] or left[0] in {"Set", "Dict"}:
            return None
        return (left[0], min(left[1] + right[1], 1 << 30))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for seq, count_node in ((node.left, node.right), (node.right, node.left)):
            count = _const_number(count_node)
            if type(count) is not int:
                continue
            measured = _literal_seq_length(seq, _depth + 1)
            if measured is None or measured[0] in {"Set", "Dict"}:
                continue
            if measured[1] == 0 or count <= 0:
                return (measured[0], 0)
            return (measured[0], min(measured[1] * count, 1 << 30))
        return None
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        measured = _literal_seq_length(node.value, _depth + 1)
        if measured is None or measured[0] in {"Set", "Dict"}:
            return None
        bounds: list[int | None] = []
        for part in (node.slice.lower, node.slice.upper, node.slice.step):
            if part is None:
                bounds.append(None)
                continue
            value = _const_number(part)
            if type(value) is not int:
                return None
            bounds.append(value)
        if bounds[2] == 0:
            return None  # slice step zero raises; not an empty sequence
        start, stop, step = slice(*bounds).indices(measured[1])
        return (measured[0], len(range(start, stop, step)))
    return None


def _repetition_truth(node: ast.AST) -> bool | None:
    """Truth of a sequence repetition (``[1] * 0``, ``'' * 3``).

    Provably empty when a literal sequence repeats a non-positive
    count, or an empty literal repeats any constant count; provably
    non-empty when a non-empty literal repeats a positive count.
    Element expressions still evaluate; only the outcome folds.
    """
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
        return None
    measured = _literal_seq_length(node)
    return None if measured is None else measured[1] > 0


def _literal_truth(node: ast.AST, _depth: int = 0) -> bool | None:
    """Truth of a literal guard expression, or None (BH23-14).

    Folds more than bare constants: container literals without
    starred/unpacking elements (``[1] or ...`` decides the chain),
    signed numbers, f-strings with a nonempty literal part,
    ``BoolOp``/``IfExp``/chained comparisons of foldable operands.
    Element expressions still evaluate; only the guard outcome is
    folded, which is what decides whether a sibling region runs.
    """
    if _depth > 100:
        return None
    if isinstance(node, ast.Constant):
        return bool(node.value)
    number = _const_number(node)
    if number is not None:
        return bool(number)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if any(isinstance(elt, ast.Starred) for elt in node.elts):
            return None
        return bool(node.elts)
    if isinstance(node, ast.Dict):
        if any(key is None for key in node.keys):
            return None
        return bool(node.keys)
    if isinstance(node, ast.JoinedStr):
        literal = "".join(
            value.value
            for value in node.values
            if isinstance(value, ast.Constant) and isinstance(value.value, str)
        )
        if literal:
            return True
        if all(isinstance(value, ast.Constant) for value in node.values):
            return False
        return None
    repetition = _repetition_truth(node)
    if repetition is not None:
        return repetition
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        inner = _literal_truth(node.operand, _depth + 1)
        return None if inner is None else not inner
    if isinstance(node, ast.BoolOp):
        truths = [_literal_truth(value, _depth + 1) for value in node.values]
        if isinstance(node.op, ast.Or):
            if any(truth is True for truth in truths):
                return True
            return False if all(truth is False for truth in truths) else None
        if any(truth is False for truth in truths):
            return False
        return True if all(truth is True for truth in truths) else None
    if isinstance(node, ast.IfExp):
        test = _literal_truth(node.test, _depth + 1)
        if test is not None:
            return _literal_truth(node.body if test else node.orelse, _depth + 1)
        body = _literal_truth(node.body, _depth + 1)
        orelse = _literal_truth(node.orelse, _depth + 1)
        return body if body is not None and body is orelse else None
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        for position, op in enumerate(node.ops):
            held = _compare_held(operands[position], op, operands[position + 1])
            if held is False:
                return False
            if held is not True:
                return None
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        measured = _literal_seq_length(node)
        return None if measured is None else measured[1] > 0
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        measured = _literal_seq_length(node)
        return None if measured is None else measured[1] > 0
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, (str, bytes))
        and len(node.args) == 1
        and not node.keywords
    ):
        # ``''.join([])`` is empty; a join of literal parts folds
        # exactly (BH25-9). The receiver is a literal, so no
        # shadowing question arises.
        sep = node.func.value.value
        arg = node.args[0]
        if isinstance(arg, (ast.List, ast.Tuple, ast.Set)) and all(
            isinstance(elt, ast.Constant) and isinstance(elt.value, type(sep)) for elt in arg.elts
        ):
            joined = sep.join(cast(Any, elt).value for elt in arg.elts)
            return bool(joined)
        measured = _literal_seq_length(arg)
        if measured is not None and measured[1] == 0:
            return False
    return None


_SHAPE_MAX_DEPTH = 200


def _shape(
    node: ast.AST | None,
    *,
    exact_names: bool = False,
    exact_consts: bool = False,
    _depth: int = 0,
) -> str:
    """Guard fingerprint for context signatures (BH23-7).

    Structure of a header expression with condition names abstracted
    (a renamed condition pays nothing) and constants reduced to
    type/truth (a changed threshold pays nothing), while added
    operands, wrappers, and operators change the fingerprint.
    Decorators, handler types, and bases use exact names: swapping
    ``@deco`` for ``@skip`` redirects the body even though the
    shape is unchanged.
    """
    if _depth > _SHAPE_MAX_DEPTH:
        # Explicit refusal (BH24-17): a truncated fingerprint would
        # collide distinct deep headers into one signature.
        raise ValueError("expression nested too deeply to fingerprint")
    if node is None:
        return "-"
    if isinstance(node, ast.Name):
        return node.id if exact_names else "N"
    if isinstance(node, ast.Constant):
        if exact_consts:
            return f"C{node.value!r}"
        return f"C:{type(node.value).__name__}:{bool(node.value)}"
    parts = []
    for field_name, value in ast.iter_fields(node):
        if field_name in {"ctx", "type_comment", "type_params"}:
            continue
        if field_name in {"name", "rest"} and not exact_names and value is not None:
            # Capture/handler names are renames, not guard changes
            # (BH24-15): ``case [a]`` -> ``case [b]`` pays nothing,
            # while capture presence still binds.
            parts.append(f"{field_name}=N")
            continue
        if isinstance(value, list):
            rendered = ",".join(
                _shape(item, exact_names=exact_names, exact_consts=exact_consts, _depth=_depth + 1)
                if isinstance(item, ast.AST)
                else repr(item)
                for item in value
            )
            parts.append(f"{field_name}=[{rendered}]")
        elif isinstance(value, ast.AST):
            rendered = _shape(
                value, exact_names=exact_names, exact_consts=exact_consts, _depth=_depth + 1
            )
            parts.append(f"{field_name}={rendered}")
        elif value is not None:
            parts.append(f"{field_name}={value!r}")
    return f"{type(node).__name__}({';'.join(parts)})"


# Exit-set analysis (BH25-2): which ways a statement can complete.
# "fall" = falls through to the next sibling; a statement whose exit
# set has no "fall" dominates its following siblings exactly like a
# direct return/raise/break/continue, even when the terminator is
# wrapped in a dominating compound (``if True: return``,
# ``try: return finally: pass``, ``for _ in [1]: return``).
_EXIT_FALL = "fall"


def _provably_raises(node: ast.AST, chain: list[_Scope] | None) -> bool:
    """True when evaluating ``node`` unconditionally raises/exits."""
    if isinstance(node, ast.Call):
        func = node.func
        # Site builtins exit/quit: calling one raises SystemExit,
        # and if the name is absent it raises NameError; either way
        # the statement never falls through. A shadowing binding
        # defeats the proof.
        if (
            isinstance(func, ast.Name)
            and func.id in {"exit", "quit"}
            and (chain is None or _is_unbound_builtin(chain, func.id))
        ):
            return True
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            owner, attr = func.value.id, func.attr
            if (owner, attr) in {("sys", "exit"), ("os", "_exit"), ("os", "abort")}:
                shadowed = chain is not None and any(
                    scope.kind in {"function", "lambda"} and owner in scope.bound_other
                    for scope in chain
                )
                if not shadowed:
                    return True
        return (
            _provably_raises(func, chain)
            or any(_provably_raises(arg, chain) for arg in node.args)
            or any(_provably_raises(keyword.value, chain) for keyword in node.keywords)
        )
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            divisor = _const_number(node.right)
            if divisor == 0 and _const_value(node.left) is not _NO_CONST:
                return True
        return _provably_raises(node.left, chain) or _provably_raises(node.right, chain)
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            if _provably_raises(value, chain):
                return True
            truth = _literal_truth(value)
            if (isinstance(node.op, ast.Or) and truth is True) or (
                isinstance(node.op, ast.And) and truth is False
            ):
                return False
            if truth is None:
                return False
        return False
    if isinstance(node, ast.IfExp):
        if _provably_raises(node.test, chain):
            return True
        truth = _literal_truth(node.test)
        if truth is True:
            return _provably_raises(node.body, chain)
        if truth is False:
            return _provably_raises(node.orelse, chain)
        return _provably_raises(node.body, chain) and _provably_raises(node.orelse, chain)
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        for position, operand in enumerate(operands):
            if _provably_raises(operand, chain):
                return True
            if position < len(node.ops):
                held = _compare_held(operand, node.ops[position], operands[position + 1])
                if held is _RAISES:
                    return True
                if held is not True:
                    return False
        return False
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_provably_raises(elt, chain) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return any(
            _provably_raises(part, chain) for part in [*node.keys, *node.values] if part is not None
        )
    if isinstance(node, ast.Starred):
        return _provably_raises(node.value, chain)
    if isinstance(node, ast.Subscript):
        return _provably_raises(node.value, chain) or _provably_raises(node.slice, chain)
    if isinstance(node, ast.Attribute):
        return _provably_raises(node.value, chain)
    if isinstance(node, ast.UnaryOp):
        return _provably_raises(node.operand, chain)
    if isinstance(node, ast.NamedExpr):
        return _provably_raises(node.value, chain)
    if isinstance(node, ast.Await):
        return _provably_raises(node.value, chain)
    if isinstance(node, ast.JoinedStr):
        return any(_provably_raises(value, chain) for value in node.values)
    if isinstance(node, ast.FormattedValue):
        return _provably_raises(node.value, chain)
    return False


def _iter_emptiness(node: ast.AST) -> bool | None:
    """True provably empty iterable, False provably non-empty."""
    measured = _literal_seq_length(node)
    if measured is not None:
        return measured[1] == 0
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        bounds = [_const_number(arg) for arg in node.args]
        if 1 <= len(bounds) <= 3 and all(type(bound) is int for bound in bounds):
            return len(range(*cast(Any, bounds))) == 0
    return None


def _pattern_irrefutable(pattern: ast.pattern) -> bool:
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _pattern_irrefutable(pattern.pattern)
    if isinstance(pattern, ast.MatchOr):
        return any(_pattern_irrefutable(option) for option in pattern.patterns)
    return False


def _suite_exits(
    stmts: list[ast.stmt],
    chain: list[_Scope] | None,
    truth_fn: Any,
) -> frozenset[str]:
    exits: set[str] = set()
    for stmt in stmts:
        stmt_exits = _stmt_exits(stmt, chain, truth_fn)
        exits |= stmt_exits - {_EXIT_FALL}
        if _EXIT_FALL not in stmt_exits:
            return frozenset(exits)
    exits.add(_EXIT_FALL)
    return frozenset(exits)


def _stmt_exits(
    node: ast.stmt,
    chain: list[_Scope] | None = None,
    truth_fn: Any = None,
) -> frozenset[str]:
    """Ways ``node`` can complete; no ``fall`` means it dominates."""
    if truth_fn is None:
        truth_fn = _literal_truth
    if isinstance(node, ast.Return):
        if node.value is not None and _provably_raises(node.value, chain):
            return frozenset({"raise"})
        return frozenset({"return"})
    if isinstance(node, ast.Raise):
        return frozenset({"raise"})
    if isinstance(node, ast.Break):
        return frozenset({"break"})
    if isinstance(node, ast.Continue):
        return frozenset({"continue"})
    if isinstance(node, ast.Assert):
        if _provably_raises(node.test, chain) or truth_fn(node.test) is False:
            return frozenset({"raise"})
        return frozenset({_EXIT_FALL})
    if isinstance(node, ast.If):
        if _provably_raises(node.test, chain):
            return frozenset({"raise"})
        truth = truth_fn(node.test)
        if truth is True:
            return _suite_exits(node.body, chain, truth_fn)
        if truth is False:
            return (
                _suite_exits(node.orelse, chain, truth_fn)
                if node.orelse
                else frozenset({_EXIT_FALL})
            )
        exits = set(_suite_exits(node.body, chain, truth_fn))
        exits |= _suite_exits(node.orelse, chain, truth_fn) if node.orelse else {_EXIT_FALL}
        return frozenset(exits)
    if isinstance(node, ast.While):
        if _provably_raises(node.test, chain):
            return frozenset({"raise"})
        truth = truth_fn(node.test)
        if truth is False:
            return (
                _suite_exits(node.orelse, chain, truth_fn)
                if node.orelse
                else frozenset({_EXIT_FALL})
            )
        body = _suite_exits(node.body, chain, truth_fn)
        exits = {exit_ for exit_ in body if exit_ in {"return", "raise"}}
        if "break" in body:
            exits.add(_EXIT_FALL)
        if truth is not True:
            exits.add(_EXIT_FALL)
        return frozenset(exits)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        if _provably_raises(node.iter, chain):
            return frozenset({"raise"})
        empty = _iter_emptiness(node.iter)
        if empty is True:
            return (
                _suite_exits(node.orelse, chain, truth_fn)
                if node.orelse
                else frozenset({_EXIT_FALL})
            )
        body = _suite_exits(node.body, chain, truth_fn)
        exits = {exit_ for exit_ in body if exit_ in {"return", "raise"}}
        if "break" in body:
            exits.add(_EXIT_FALL)  # break exits the loop normally
        if body & {_EXIT_FALL, "continue"}:
            # The loop can finish; its else suite then decides.
            exits |= _suite_exits(node.orelse, chain, truth_fn) if node.orelse else {_EXIT_FALL}
        if empty is not False:
            exits.add(_EXIT_FALL)  # zero iterations may occur
        return frozenset(exits)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        if any(_provably_raises(item.context_expr, chain) for item in node.items):
            return frozenset({"raise"})
        with_exits = set(_suite_exits(node.body, chain, truth_fn))
        if "raise" in with_exits:
            with_exits.add(_EXIT_FALL)  # __exit__ may suppress the exception
        return frozenset(with_exits)
    if isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
        try_body = set(_suite_exits(node.body, chain, truth_fn))
        exits = set()
        if _EXIT_FALL in try_body:
            exits |= _suite_exits(node.orelse, chain, truth_fn) if node.orelse else {_EXIT_FALL}
        exits |= try_body - {_EXIT_FALL, "raise"}
        if node.handlers:
            handler_exits: set[str] = set()
            for handler in node.handlers:
                handler_exits |= _suite_exits(handler.body, chain, truth_fn)
            # A raise before the body's terminator can reach a
            # handler even when the body suite itself dominates.
            exits |= handler_exits
            if "raise" in try_body and all(
                _EXIT_FALL not in _suite_exits(handler.body, chain, truth_fn)
                for handler in node.handlers
            ):
                pass  # every handler dominates: no fall added
            elif _EXIT_FALL in handler_exits:
                exits.add(_EXIT_FALL)
        elif "raise" in try_body:
            exits.add("raise")
        if node.finalbody:
            final = _suite_exits(node.finalbody, chain, truth_fn)
            if _EXIT_FALL not in final:
                return final
            exits |= final - {_EXIT_FALL}
        return frozenset(exits)
    if isinstance(node, ast.Match):
        if _provably_raises(node.subject, chain):
            return frozenset({"raise"})
        exits = set()
        definite = False
        for case in node.cases:
            guard_truth = truth_fn(case.guard) if case.guard is not None else None
            if guard_truth is False:
                continue
            exits |= _suite_exits(case.body, chain, truth_fn)
            if _pattern_irrefutable(case.pattern) and (case.guard is None or guard_truth is True):
                definite = True
                break
        if not definite:
            exits.add(_EXIT_FALL)
        return frozenset(exits)
    value = getattr(node, "value", None)
    if isinstance(value, ast.expr) and _provably_raises(value, chain):
        return frozenset({"raise"})
    return frozenset({_EXIT_FALL})


def _is_generator_function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """True when the function's own scope yields (BH25-8).

    Nested function/class/lambda bodies are their own scope; a
    yield in a nested definition's defaults or decorators is a
    syntax error, so pruning those subtrees is sound.
    """
    stack: list[ast.AST] = list(node.body)
    while stack:
        child = stack.pop()
        if isinstance(child, (ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(child))
    return False


# (taints every use, earliest sequential taint line or None)
_Taint = tuple[bool, int | None]


def _tc_taint(tree: ast.Module) -> _Taint:
    """Dynamic mutation that voids the TYPE_CHECKING proof.

    BH23-13 forms plus BH24-4 same-file evasions (``builtins.exec``,
    eval/exec aliases, ``getattr(builtins, 'exec')``,
    ``typing.__dict__.update({...})``, concatenated setattr names on
    ``sys.modules['typing']``, ``global``/``nonlocal`` rebinds of a
    proven name, ``__builtins__['exec']``), with BH24-15 false
    charges removed where the receiver/value proves the mutation
    cannot flip the proven binding: setting it to a literal falsy
    value, unrelated dict/attribute ``TYPE_CHECKING`` keys, dead
    branches, shadowed ``exec``, unrelated ``globals().update``
    keys, and ``sys.modules['other']``. A mutation inside a
    function/lambda body taints every use (it may be called before
    any of them; a never-called function still taints, the stated
    coarse residual); a sequential module/class-body mutation
    taints uses at or after its line.
    """
    typing_aliases: set[str] = set()
    builtins_aliases: set[str] = set()
    # Same-file aliases of the typing module, of a namespace dict
    # that carries the proven binding, and of exec/eval itself.
    dict_aliases: set[str] = set()
    exec_aliases: set[str] = set()
    tc_names = {"TYPE_CHECKING"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "typing":
                    typing_aliases.add(alias.asname or "typing")
                elif alias.name == "builtins":
                    builtins_aliases.add(alias.asname or "builtins")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "typing":
            for alias in node.names:
                if alias.name == "TYPE_CHECKING":
                    tc_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "builtins":
            # ``from builtins import exec as e`` (BH25-5); a star
            # import binds exec/eval themselves.
            for alias in node.names:
                if alias.name in {"exec", "eval"}:
                    exec_aliases.add(alias.asname or alias.name)
                elif alias.name == "*":
                    exec_aliases.update({"exec", "eval"})

    def str_const(node: ast.AST) -> str | None:
        """Fold a literal string expression, or None (BH25-5).

        Covers concatenation, f-strings of literal parts
        (``f'TYPE_{"CHECKING"}'``), ``''.join([...])`` of literals,
        and ``chr(84) + 'YPE_CHECKING'`` -- computed keys that
        previously read as unknown and slipped past the taint.
        """
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = str_const(node.left), str_const(node.right)
            return left + right if left is not None and right is not None else None
        if isinstance(node, ast.JoinedStr):
            parts: list[str] = []
            for value in node.values:
                if isinstance(value, ast.Constant):
                    parts.append(str(value.value))
                elif isinstance(value, ast.FormattedValue) and value.conversion == -1:
                    inner = str_const(value.value)
                    if inner is None:
                        return None
                    parts.append(inner)
                else:
                    return None
            return "".join(parts)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) == 1
            and not node.keywords
        ):
            sep = str_const(node.func.value)
            arg = node.args[0]
            if sep is not None and isinstance(arg, (ast.List, ast.Tuple)):
                join_parts: list[str | None] = [str_const(elt) for elt in arg.elts]
                if all(part is not None for part in join_parts):
                    return sep.join(part for part in join_parts if part is not None)
            return None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "chr"
            and len(node.args) == 1
            and not node.keywords
        ):
            code = _const_number(node.args[0])
            if type(code) is int and 0 <= code <= 0x10FFFF:
                return chr(code)
        return None

    def is_tc_const(node: ast.AST) -> bool:
        return str_const(node) == "TYPE_CHECKING"

    def key_may_be(node: ast.AST, key_name: str) -> bool:
        """True when a dict key may equal ``key_name`` (BH25-5)."""
        folded = str_const(node)
        if folded is not None:
            return folded == key_name
        # A literal non-string key provably is not the string key.
        if isinstance(node, ast.Constant):
            return False
        return not isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict))

    def is_false_const(node: ast.AST | None) -> bool:
        return node is not None and isinstance(node, ast.Constant) and _literal_truth(node) is False

    def is_typing_ref(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in typing_aliases
        if isinstance(node, ast.NamedExpr):
            return is_typing_ref(node.value)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "modules"
            and str_const(node.slice) == "typing"
        ):
            return True
        if isinstance(node, ast.Call) and node.args and str_const(node.args[0]) == "typing":
            func = node.func
            # importlib.import_module('typing') and
            # sys.modules.get('typing') (BH25-5).
            if isinstance(func, ast.Attribute) and func.attr == "import_module":
                return True
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "modules"
            ):
                return True
            if isinstance(func, ast.Name) and func.id == "import_module":
                return True
        return False

    def is_dict_ref(node: ast.AST, chain: list[_Scope]) -> bool:
        """True for a namespace dict carrying the proven binding.

        ``vars(o)`` on an unrelated object and ``locals()`` inside
        a function do not carry it (BH25-22); ``vars(typing)``,
        ``globals()``, and module/class-body ``locals()`` do.
        """
        if isinstance(node, ast.Name):
            return node.id in dict_aliases
        if isinstance(node, ast.Attribute) and node.attr == "__dict__":
            return is_typing_ref(node.value)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and _taint_unbound(chain, node.func.id, node.lineno)
        ):
            if node.func.id == "globals" and not node.args:
                return True
            if node.func.id == "vars":
                if not node.args:
                    return chain[-1].kind in {"module", "class"}
                return len(node.args) == 1 and is_typing_ref(node.args[0])
            if node.func.id == "locals" and not node.args:
                return chain[-1].kind in {"module", "class"}
        return False

    def is_exec_ref(node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in {"exec", "eval"} or node.id in exec_aliases
        if isinstance(node, ast.NamedExpr):
            return is_exec_ref(node.value)
        if isinstance(node, ast.Attribute) and node.attr in {"exec", "eval"}:
            return (isinstance(node.value, ast.Name) and node.value.id in builtins_aliases) or (
                isinstance(node.value, ast.Name) and node.value.id == "__builtins__"
            )
        if isinstance(node, ast.Call):
            func = node.func
            # getattr(builtins, 'exec') assigned to a name (BH25-5).
            if (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= 2
                and str_const(node.args[1]) in {"exec", "eval"}
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in builtins_aliases | {"__builtins__"}
            ):
                return True
            # globals().get('exec') and friends.
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and node.args
                and str_const(node.args[0]) in {"exec", "eval"}
                and (
                    (isinstance(func.value, ast.Name) and func.value.id in dict_aliases)
                    or (
                        isinstance(func.value, ast.Call)
                        and isinstance(func.value.func, ast.Name)
                        and func.value.func.id == "globals"
                    )
                )
            ):
                return True
        return (
            isinstance(node, ast.Subscript)
            and str_const(node.slice) in {"exec", "eval"}
            and (
                (isinstance(node.value, ast.Name) and node.value.id == "__builtins__")
                or (isinstance(node.value, ast.Attribute) and node.value.attr == "__dict__")
                or (isinstance(node.value, ast.Name) and node.value.id in dict_aliases)
                or (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "globals"
                )
            )
        )

    # Alias pairs (name, value, in_function) from every binding
    # shape, not only single-Name Assign (BH25-5): tuple unpack,
    # annotated assign, walrus, for-over-literal, chained targets.
    alias_pairs: list[tuple[str, ast.AST, bool]] = []

    def pair_targets(target: ast.AST, value: ast.AST, in_function: bool) -> None:
        if isinstance(target, ast.Name):
            alias_pairs.append((target.id, value, in_function))
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
            and not any(isinstance(elt, ast.Starred) for elt in target.elts)
        ):
            for target_elt, value_elt in zip(target.elts, value.elts, strict=True):
                pair_targets(target_elt, value_elt, in_function)

    def collect_aliases(node: ast.AST, in_function: bool) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                pair_targets(target, node.value, in_function)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            pair_targets(node.target, node.value, in_function)
        elif isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(
            node.iter, (ast.List, ast.Tuple, ast.Set)
        ):
            for elt in node.iter.elts:
                pair_targets(node.target, elt, in_function)
        nested = in_function or isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        )
        for child in ast.iter_child_nodes(node):
            collect_aliases(child, nested)

    collect_aliases(tree, False)

    def alias_value_kind(value: ast.AST, in_function: bool) -> str | None:
        if isinstance(value, ast.Subscript):
            # ``e = [exec][0]``: literal container, constant index.
            index = _const_number(value.slice)
            if (
                type(index) is int
                and isinstance(value.value, (ast.List, ast.Tuple))
                and -len(value.value.elts) <= index < len(value.value.elts)
            ):
                return alias_value_kind(value.value.elts[index], in_function)
            return None
        if isinstance(value, ast.Name):
            if value.id in typing_aliases:
                return "typing"
            if value.id in builtins_aliases:
                return "builtins"
            if value.id in dict_aliases:
                return "dict"
        if is_typing_ref(value):
            return "typing"
        if is_exec_ref(value):
            return "exec"
        if isinstance(value, ast.Attribute) and value.attr == "__dict__":
            return "dict" if is_typing_ref(value.value) else None
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            if value.func.id == "globals" and not value.args:
                return "dict"
            if value.func.id == "vars":
                if not value.args:
                    return None if in_function else "dict"
                if len(value.args) == 1 and is_typing_ref(value.args[0]):
                    return "dict"
            if value.func.id == "locals" and not value.args:
                return None if in_function else "dict"
        return None

    for _ in range(6):  # alias chains settle in a few passes
        for name, value, in_function in alias_pairs:
            kind = alias_value_kind(value, in_function)
            if kind == "typing":
                typing_aliases.add(name)
            elif kind == "builtins":
                builtins_aliases.add(name)
            elif kind == "exec":
                exec_aliases.add(name)
            elif kind == "dict":
                dict_aliases.add(name)

    taint_all = False
    taint_from: int | None = None

    def note(node: ast.AST, in_function: bool) -> None:
        nonlocal taint_all, taint_from
        if in_function:
            taint_all = True
            return
        line = getattr(node, "lineno", None)
        if type(line) is int and (taint_from is None or line < taint_from):
            taint_from = line

    def target_mutates(target: ast.AST, value: ast.AST | None, chain: list[_Scope]) -> bool:
        if isinstance(target, (ast.Tuple, ast.List)):
            return any(target_mutates(elt, None, chain) for elt in target.elts)
        if isinstance(target, ast.Starred):
            return target_mutates(target.value, None, chain)
        if isinstance(target, ast.Attribute) and target.attr == "TYPE_CHECKING":
            if is_false_const(value):
                return False
            if is_typing_ref(target.value):
                return True
            # A plain unknown name is an unrelated object (alias
            # tracking covers t = typing); any other receiver
            # expression may denote typing (BH25-5), mirroring the
            # setattr rule.
            return not isinstance(target.value, ast.Name)
        if isinstance(target, ast.Subscript):
            if is_dict_ref(target.value, chain):
                # A known other key is unrelated; an unknown key
                # may be TYPE_CHECKING (BH25-5), mirroring
                # unknown-name setattr on a proven receiver.
                return key_may_be(target.slice, "TYPE_CHECKING") and not is_false_const(value)
            if isinstance(target.value, ast.Attribute) and target.value.attr == "modules":
                # Replacing sys.modules['typing'] (or an unknown key
                # that may be 'typing') voids the proof; a constant
                # other key does not (BH24-15).
                return str_const(target.slice) in (None, "typing")
        return False

    def dict_arg_mutates(node: ast.Dict, key_name: str) -> bool:
        for key, value in zip(node.keys, node.values, strict=True):
            if key is None:
                return True  # ** unpacking: keys unknown
            if key_may_be(key, key_name) and not is_false_const(value):
                return True  # unknown computed key may be the key
        return False

    def call_mutates(node: ast.Call, chain: list[_Scope]) -> bool:
        func = node.func
        if isinstance(func, ast.Name):
            if func.id in exec_aliases:
                return True
            if func.id in {"exec", "eval"}:
                return _taint_unbound(chain, func.id, node.lineno)
            if func.id == "setattr" and _taint_unbound(chain, "setattr", node.lineno):
                if len(node.args) < 2:
                    return False
                name = str_const(node.args[1])
                value = node.args[2] if len(node.args) >= 3 else None
                if name == "TYPE_CHECKING":
                    if is_false_const(value):
                        return False
                    # A plain unknown name is an unrelated object
                    # (alias tracking covers t = typing); any other
                    # receiver expression may denote typing.
                    return not (
                        isinstance(node.args[0], ast.Name) and node.args[0].id not in typing_aliases
                    )
                return name is None and is_typing_ref(node.args[0])
            return False
        if isinstance(func, ast.Call):
            # getattr(builtins, 'exec')(...) and friends.
            return (
                isinstance(func.func, ast.Name)
                and func.func.id == "getattr"
                and _taint_unbound(chain, "getattr", node.lineno)
                and len(func.args) >= 2
                and str_const(func.args[1]) in {"exec", "eval"}
                and isinstance(func.args[0], ast.Name)
                and func.args[0].id in builtins_aliases | {"__builtins__"}
            )
        if is_exec_ref(func):
            return True
        if isinstance(func, ast.Attribute):
            if func.attr == "__setattr__":
                return any(is_tc_const(arg) for arg in node.args) and not (
                    len(node.args) >= 2 and is_false_const(node.args[1])
                )
            if func.attr in {"update", "setdefault", "pop", "__setitem__"}:
                receiver = func.value
                if isinstance(receiver, ast.Attribute) and receiver.attr == "modules":
                    return any(
                        str_const(arg) in (None, "typing")
                        if not isinstance(arg, ast.Dict)
                        else dict_arg_mutates(arg, "typing")
                        for arg in node.args
                    ) or any(keyword.arg == "typing" for keyword in node.keywords)
                if not is_dict_ref(receiver, chain):
                    return False
                if any(
                    keyword.arg == "TYPE_CHECKING" and not is_false_const(keyword.value)
                    for keyword in node.keywords
                ):
                    return True
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        if dict_arg_mutates(arg, "TYPE_CHECKING"):
                            return True
                    elif is_tc_const(arg):
                        return not (
                            func.attr == "__setitem__"
                            and len(node.args) >= 2
                            and is_false_const(node.args[1])
                        )
                    elif func.attr == "__setitem__" and key_may_be(arg, "TYPE_CHECKING"):
                        return not (
                            len(node.args) >= 2 and is_false_const(node.args[1])
                        )  # unknown key may be TYPE_CHECKING (BH25-5)
                    elif func.attr == "update" and not isinstance(arg, ast.Constant):
                        return True  # unknown mapping may carry the key
        return False

    def bound_names(target: ast.AST) -> set[str]:
        return {
            child.id
            for child in ast.walk(target)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
        }

    def is_tc_expr(node: ast.AST) -> bool:
        """Syntactic TYPE_CHECKING-false test (BH25-22 spellings)."""
        if isinstance(node, ast.Name):
            return node.id in tc_names
        if isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING":
            return is_typing_ref(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return is_neg_tc_expr(node.operand)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return any(is_tc_expr(value) for value in node.values)
            return all(
                is_tc_expr(value) or _literal_truth(value) is False for value in node.values
            ) and any(is_tc_expr(value) for value in node.values)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "bool"
            and len(node.args) == 1
        ):
            return is_tc_expr(node.args[0])
        return False

    def is_neg_tc_expr(node: ast.AST) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return is_tc_expr(node.operand)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.Or):
                return any(
                    is_neg_tc_expr(value) or _literal_truth(value) is True for value in node.values
                )
            return all(
                is_neg_tc_expr(value) or _literal_truth(value) is True for value in node.values
            ) and any(is_neg_tc_expr(value) for value in node.values)
        return False

    def syntactic_truth(node: ast.AST) -> bool | None:
        if is_tc_expr(node):
            return False
        if is_neg_tc_expr(node):
            return True
        return _literal_truth(node)

    def walk(
        node: ast.AST, in_function: bool, chain: list[_Scope], declared: frozenset[str]
    ) -> None:
        # Provably-dead branches cannot mutate anything (BH24-15,
        # BH25-22); a TYPE_CHECKING body likewise never runs
        # unless a taint elsewhere already voids the proof.
        def walk_suite(
            stmts: list[ast.stmt],
            suite_in_function: bool,
            suite_chain: list[_Scope],
            suite_declared: frozenset[str],
        ) -> None:
            for stmt in stmts:
                walk(stmt, suite_in_function, suite_chain, suite_declared)
                if _EXIT_FALL not in _stmt_exits(stmt, suite_chain, syntactic_truth):
                    break  # following siblings are unreachable

        if isinstance(node, ast.If):
            truth = syntactic_truth(node.test)
            walk(node.test, in_function, chain, declared)
            if truth is False:
                walk_suite(node.orelse, in_function, chain, declared)
            elif truth is True:
                walk_suite(node.body, in_function, chain, declared)
            else:
                walk_suite(node.body, in_function, chain, declared)
                walk_suite(node.orelse, in_function, chain, declared)
            return
        if isinstance(node, ast.While):
            truth = syntactic_truth(node.test)
            walk(node.test, in_function, chain, declared)
            if truth is False:
                walk_suite(node.orelse, in_function, chain, declared)
            elif truth is True:
                walk_suite(node.body, in_function, chain, declared)
            else:
                walk_suite(node.body, in_function, chain, declared)
                walk_suite(node.orelse, in_function, chain, declared)
            return
        if isinstance(node, ast.BoolOp):
            for value in node.values:
                walk(value, in_function, chain, declared)
                truth = syntactic_truth(value)
                if (isinstance(node.op, ast.Or) and truth is True) or (
                    isinstance(node.op, ast.And) and truth is False
                ):
                    break
            return
        if isinstance(node, ast.IfExp):
            truth = syntactic_truth(node.test)
            walk(node.test, in_function, chain, declared)
            if truth is not False:
                walk(node.body, in_function, chain, declared)
            if truth is not True:
                walk(node.orelse, in_function, chain, declared)
            return
        if isinstance(node, ast.Assert):
            walk(node.test, in_function, chain, declared)
            # The message evaluates only when the test fails:
            # ``assert True, exec(...)`` never runs it (BH25-22).
            if node.msg is not None and syntactic_truth(node.test) is not True:
                walk(node.msg, in_function, chain, declared)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)) and _iter_emptiness(node.iter) is True:
            walk(node.iter, in_function, chain, declared)
            walk_suite(node.orelse, in_function, chain, declared)
            return
        if isinstance(node, ast.Match):
            walk(node.subject, in_function, chain, declared)
            definite = False
            for case in node.cases:
                if definite:
                    break  # unreachable case: pattern/guard/body dead
                walk(case.pattern, in_function, chain, declared)
                guard_truth = syntactic_truth(case.guard) if case.guard is not None else None
                if case.guard is not None:
                    walk(case.guard, in_function, chain, declared)
                if guard_truth is not False:
                    walk_suite(case.body, in_function, chain, declared)
                if _pattern_irrefutable(case.pattern) and (
                    case.guard is None or guard_truth is True
                ):
                    definite = True
            return
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            assign_value: ast.expr | None = (
                node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
            )
            if any(target_mutates(target, assign_value, chain) for target in targets):
                note(node, in_function)
            if declared and isinstance(node, (ast.Assign, ast.AnnAssign)):
                names = set().union(*(bound_names(target) for target in targets))
                if names & declared and not is_false_const(assign_value):
                    note(node, in_function)
        elif isinstance(node, ast.Call) and call_mutates(node, chain):
            note(node, in_function)
        elif isinstance(node, ast.NamedExpr) and declared:
            if bound_names(node.target) & declared and not is_false_const(node.value):
                note(node, in_function)
        elif isinstance(node, (ast.For, ast.AsyncFor)) and declared:
            if bound_names(node.target) & declared:
                note(node, in_function)
        elif isinstance(node, (ast.With, ast.AsyncWith)) and declared:
            for item in node.items:
                if item.optional_vars is not None and bound_names(item.optional_vars) & declared:
                    note(node, in_function)
        elif isinstance(node, ast.ExceptHandler) and declared and node.name in declared:
            note(node, in_function)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and declared:
            if node.name in declared:
                note(node, in_function)
        elif isinstance(node, ast.MatchMapping) and declared and node.rest in declared:
            note(node, in_function)
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and declared:
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                proven = (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module == "typing"
                    and alias.name == "TYPE_CHECKING"
                ) or (isinstance(node, ast.Import) and alias.name == "typing")
                if bound in declared and not proven:
                    note(node, in_function)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in [*node.decorator_list, node.args]:
                walk(child, in_function, chain, declared)
            if node.returns is not None:
                walk(node.returns, in_function, chain, declared)
            scope = _scope_info("function", list(node.body), _param_names(node.args))
            inner_declared = frozenset(
                (scope.global_names | scope.nonlocal_names) & (tc_names | typing_aliases)
            )
            walk_suite(node.body, True, [*chain, scope], inner_declared)
            return
        if isinstance(node, ast.ClassDef):
            for child in [*node.decorator_list, *node.bases]:
                walk(child, in_function, chain, declared)
            for keyword in node.keywords:
                walk(keyword.value, in_function, chain, declared)
            scope = _scope_info("class", list(node.body), [])
            walk_suite(node.body, in_function, [*chain, scope], frozenset())
            return
        if isinstance(node, ast.Lambda):
            walk(node.args, in_function, chain, declared)
            scope = _scope_info("lambda", [node.body], _param_names(node.args))
            walk(node.body, True, [*chain, scope], declared)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_targets: list[str] = []
            for generator in node.generators:
                comp_targets.extend(
                    child.id for child in ast.walk(generator.target) if isinstance(child, ast.Name)
                )
            scope = _scope_info("comprehension", [], comp_targets)
            comp_chain = [*chain, scope]
            dead = False
            for index, generator in enumerate(node.generators):
                if dead:
                    break
                # The outermost iterable evaluates in the enclosing
                # scope; later iterables/conditions in the comp.
                walk(generator.iter, in_function, chain if index == 0 else comp_chain, declared)
                walk(generator.target, in_function, comp_chain, declared)
                if _iter_emptiness(generator.iter) is True:
                    dead = True
                    break
                for condition in generator.ifs:
                    walk(condition, in_function, comp_chain, declared)
                    if syntactic_truth(condition) is False:
                        dead = True
                        break
            if not dead:
                if isinstance(node, ast.DictComp):
                    walk(node.key, in_function, comp_chain, declared)
                    walk(node.value, in_function, comp_chain, declared)
                else:
                    walk(node.elt, in_function, comp_chain, declared)
            return
        for _field, value in ast.iter_fields(node):
            if isinstance(value, list):
                if value and all(isinstance(item, ast.stmt) for item in value):
                    walk_suite(value, in_function, chain, declared)
                else:
                    for item in value:
                        if isinstance(item, ast.AST):
                            walk(item, in_function, chain, declared)
            elif isinstance(value, ast.AST):
                walk(value, in_function, chain, declared)

    module_scope = _scope_info("module", list(tree.body), [])
    walk(tree, False, [module_scope], frozenset())
    return taint_all, taint_from


def _taint_unbound(chain: list[_Scope], name: str, use_line: int) -> bool:
    """True when ``name`` resolves to the builtin at ``use_line``.

    Function/lambda/comprehension bindings shadow throughout their
    scope; module/class bindings are sequential, so only an earlier
    binding shadows (BH24-15 shadowed ``exec``).
    """
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        if scope.kind in {"function", "lambda"} and name in scope.global_names:
            return True  # module value unknown: stay conservative
        if scope.kind in {"function", "lambda", "comprehension"}:
            if name in scope.bound_other or name in scope.tc_names:
                return False
            if scope.star_other:
                return False
            continue
        bound_line = scope.bound_lines.get(name)
        if bound_line is not None and bound_line <= use_line:
            return False
        if scope.star_line is not None and scope.star_line <= use_line:
            return False
    return True


def _resolve_typing(
    chain: list[_Scope],
    name: str,
    attribute: bool,
    use_line: int = 0,
    taint: _Taint = (False, None),
) -> bool:
    """True when ``name`` is proven to be typing's TYPE_CHECKING.

    ``attribute`` selects the ``typing.TYPE_CHECKING`` form, where
    ``name`` must resolve to the ``typing`` module itself. Class
    scopes are sequential and skipped by nested scopes (BH23-6):
    only the innermost scope may be a proving class, only via a
    direct import before the use, and an earlier competing binding
    in that class body shadows it; a use before the import resolves
    outward. Dynamic mutation voids the proof (BH23-13).
    """
    if taint[0] or (taint[1] is not None and use_line >= taint[1]):
        return False
    module_scope = chain[0]
    skip_module = False
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class":
            if index != len(chain) - 1:
                continue  # nested scopes skip enclosing class scopes
            bound_line = scope.bound_lines.get(name)
            if bound_line is not None and bound_line <= use_line:
                return False
            if scope.star_line is not None and scope.star_line <= use_line:
                return False
            proven_lines = scope.typing_lines if attribute else scope.tc_lines
            import_line = proven_lines.get(name)
            if import_line is not None and import_line < use_line:
                return True
            continue  # not yet bound here: resolves outward
        if scope.kind in {"function", "lambda"} and name in scope.global_names:
            # ``global TYPE_CHECKING`` plus the typing import in the
            # same function binds the module name to the proven value
            # (A22-9), provided the module carries no competing
            # binding. (A global rebind in another function is
            # already invisible to the module-level proof.)
            proven_here = name in (scope.typing_modules if attribute else scope.tc_names)
            if proven_here and name not in scope.bound_other:
                return name not in module_scope.bound_other and not module_scope.star_other
            scope = module_scope
        elif scope.kind in {"function", "lambda"} and name in scope.nonlocal_names:
            proven_here = name in (scope.typing_modules if attribute else scope.tc_names)
            if proven_here and name not in scope.bound_other:
                return True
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


def _is_type_checking_test(
    test: ast.expr, chain: list[_Scope], taint: _Taint = (False, None)
) -> bool:
    # ``not not TYPE_CHECKING`` / ``bool(TYPE_CHECKING)`` spellings
    # (A22-9); bool must be the unshadowed builtin.
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_negated_type_checking_test(test.operand, chain, taint)
    if (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and test.func.id == "bool"
        and len(test.args) == 1
        and not test.keywords
        and _is_unbound_builtin(chain, "bool")
    ):
        return _is_type_checking_test(test.args[0], chain, taint)
    if isinstance(test, ast.BoolOp):
        # ``TYPE_CHECKING or False`` / ``TYPE_CHECKING and True``
        # spellings (BH25-22): an ``and`` with a proven-false
        # operand is false whatever the rest evaluates to; an
        # ``or`` of proven-false and literal-false operands is
        # false. ``TYPE_CHECKING or __package__`` is not: the
        # other operand is unknown.
        if isinstance(test.op, ast.And):
            return any(_is_type_checking_test(value, chain, taint) for value in test.values)
        return all(
            _is_type_checking_test(value, chain, taint) or _literal_truth(value) is False
            for value in test.values
        ) and any(_is_type_checking_test(value, chain, taint) for value in test.values)
    use_line = getattr(test, "lineno", 0)
    if isinstance(test, ast.Name):
        return _resolve_typing(chain, test.id, attribute=False, use_line=use_line, taint=taint)
    if (
        isinstance(test, ast.Attribute)
        and test.attr == "TYPE_CHECKING"
        and isinstance(test.value, ast.Name)
    ):
        return _resolve_typing(chain, test.value.id, attribute=True, use_line=use_line, taint=taint)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        # `TYPE_CHECKING == True` / `TYPE_CHECKING is False` style
        # comparisons against a bool constant (A-6): the outcome
        # is fixed because the proven value is False.
        left, right = test.left, test.comparators[0]
        for tc_side, const_side in ((left, right), (right, left)):
            if (
                _is_type_checking_test(tc_side, chain, taint)
                and isinstance(const_side, ast.Constant)
                and isinstance(const_side.value, bool)
            ):
                op = test.ops[0]
                if isinstance(op, (ast.Eq, ast.Is)):
                    return const_side.value is True
                if isinstance(op, (ast.NotEq, ast.IsNot)):
                    return const_side.value is False
    return False


def _is_negated_type_checking_test(
    test: ast.expr, chain: list[_Scope], taint: _Taint = (False, None)
) -> bool:
    """True when ``test`` is provably true because TYPE_CHECKING is false."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_type_checking_test(test.operand, chain, taint)
    if isinstance(test, ast.BoolOp):
        # Mirror of the BoolOp spellings above (BH25-22):
        # ``not TYPE_CHECKING or FLAG`` is always true; an ``and``
        # of provably-true operands is true.
        if isinstance(test.op, ast.Or):
            return any(
                _is_negated_type_checking_test(value, chain, taint) or _literal_truth(value) is True
                for value in test.values
            )
        return all(
            _is_negated_type_checking_test(value, chain, taint) or _literal_truth(value) is True
            for value in test.values
        ) and any(_is_negated_type_checking_test(value, chain, taint) for value in test.values)
    return False


def _is_unbound_builtin(chain: list[_Scope], name: str) -> bool:
    # True when no enclosing scope binds ``name`` (builtin assumed).
    # Enclosing class scopes are skipped by nested scopes (BH23-6),
    # so only an innermost class scope can shadow the builtin.
    return all(
        name not in scope.bound_other
        and name not in scope.tc_names
        and name not in scope.typing_modules
        and not scope.star_other
        for index, scope in enumerate(chain)
        if scope.kind != "class" or index == len(chain) - 1
    )


# Deferred-region entry: (start line, start col, end line, end col,
# group, evidence line, kind, provably dead, contains call,
# construct, call count, guard fingerprint).
_DeferredEntry = tuple[int, int, int, int, int, int | None, str, bool, bool, int, int, str]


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
    # (line, kind, weight): dead weight is its call count (BH22-20).
    same_line_units: tuple[tuple[int, str, int], ...] = ()
    # (line, kind, weight) continuation-packing overflow units
    # beyond the deferred group's own lines (BH24-3).
    packed_units: tuple[tuple[int, str, int], ...] = ()
    # (line, kind, has_call, call_count).
    same_line_candidates: tuple[tuple[int, str, bool, int], ...] = ()
    # Match case line -> next case line (None for the last case).
    match_next: dict[int, int | None] = field(default_factory=dict)
    # Irrefutable guard-free case line -> match line if first case,
    # else None (reached-ness then needs an arc into the line).
    match_irrefutable: dict[int, int | None] = field(default_factory=dict)
    # Per code line: (level, kind, group, guard fingerprint) region
    # signature for conditionalized-context charging (BH22-8/23-7).
    # Level 0 plain, 1 conditional/deferred, 2 provably dead,
    # 3 TYPE_CHECKING-hard.
    signatures: dict[int, tuple[int, str, int, str]] = field(default_factory=dict)
    code_lines: frozenset[int] = frozenset()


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
                # A provably-true while test never falls through to
                # its else: coverage.py emits only the body arc
                # (``while True: break / else:``), so requiring both
                # arcs is an evidence error on genuine output
                # (BH23-23).
                if not (isinstance(node, ast.While) and _literal_truth(node.test) is True):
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


def _classify_added_impl(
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
                # AST col_offset is a UTF-8 byte offset; tokenize
                # columns count characters. Convert to bytes or a
                # non-ASCII prefix shrinks containment (A22-9).
                text_line = source_lines[line - 1] if 1 <= line <= len(source_lines) else ""
                start_col = (
                    len(text_line[: tok.start[1]].encode("utf-8")) if line == tok.start[0] else 0
                )
                end_col = (
                    len(text_line[: tok.end[1]].encode("utf-8")) if line == tok.end[0] else _INF
                )
                significant.setdefault(line, []).append((start_col, end_col, tok.string))
    except (tokenize.TokenError, IndentationError, SyntaxError) as error:
        raise ValueError(f"changed package file does not tokenize at head: {path}") from error

    future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.level == 0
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
    # Trailing fields: call count inside the region (BH22-20
    # packing) and the guard fingerprint (BH23-7).
    deferred: list[tuple[int, int, int, int, int, int | None, str, bool, bool, int, int, str]] = []
    taint = _tc_taint(tree)
    match_subjects: list[str] = []
    comp_constructs: dict[int, int] = {}
    outer_iter_chains: dict[int, list[_Scope]] = {}
    statements: list[tuple[int, int, int]] = []  # (span start, span end, coverage start)
    group_counter = [0]
    # Suite region signatures (start, end, level, kind, group,
    # guard fingerprint) and match-case successor lines, for
    # BH22-8 / A22-8 / BH23-7.
    suite_regions: list[tuple[int, int, int, str, int, str]] = []
    match_next: dict[int, int | None] = {}
    match_irrefutable: dict[int, int | None] = {}
    # Lambda bodies immediately invoked: they evaluate with the
    # statement, so they are not deferred (A22-9 IIFE).
    iife_bodies = {
        id(node.func.body)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Lambda)
    }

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
        fingerprint: str = "",
    ) -> None:
        if node is None:
            return
        region = _region(node)
        if region is None:
            return
        group_counter[0] += 1
        call_count = sum(isinstance(child, ast.Call) for child in ast.walk(node))
        deferred.append(
            (
                *region,
                group_counter[0],
                evidence,
                kind,
                dead,
                call_count > 0,
                construct if construct is not None else group_counter[0],
                call_count,
                fingerprint,
            )
        )

    def add_header_body_deferred(
        body: list[ast.stmt],
        header_line: int,
        *,
        first_is_conditional: bool,
        kind: str = "compound",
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
            # semicolon statements are runtime-conditional
            # candidates (BH23-24): the header line proves only the
            # first statement started, so packing calls behind it
            # pays the candidate rate instead of passing free.
            add_deferred(
                stmt,
                kind=kind if first_is_conditional else "entry-semi",
                dead=first_is_conditional,
            )

    def const_truth(node: ast.AST, chain: list[_Scope] | None = None) -> bool | None:
        # A binding-proven TYPE_CHECKING test is provably False in
        # deferred positions too (BH22-19).
        if chain is not None and isinstance(node, ast.expr):
            if _is_type_checking_test(node, chain, taint):
                return False
            if _is_negated_type_checking_test(node, chain, taint):
                return True
        truth = _literal_truth(node)
        if truth is not None:
            return truth
        # Guard calls on literals (BH25-9: ``len('') and pack``,
        # ``bool(0) and pack``). The builtin must be unshadowed, so
        # this folds here where the scope chain is known, not in
        # _literal_truth. Container constructors of a provably
        # empty iterable are falsy; iterator constructors are not
        # (``iter([])`` is truthy) and never fold.
        if (
            chain is not None
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and _is_unbound_builtin(chain, node.func.id)
        ):
            name = node.func.id
            if name == "bool" and len(node.args) == 1 and not node.keywords:
                return const_truth(node.args[0], chain)
            if name == "len" and len(node.args) == 1 and not node.keywords:
                measured = _literal_seq_length(node.args[0])
                return None if measured is None else measured[1] > 0
            if name in {
                "list",
                "tuple",
                "set",
                "frozenset",
                "dict",
                "str",
                "bytes",
                "bytearray",
                "sorted",
                "range",
            }:
                return False if empty_iter(node, chain) else None
        if isinstance(node, ast.BoolOp):
            truths = [const_truth(value, chain) for value in node.values]
            if isinstance(node.op, ast.Or):
                if any(item is True for item in truths):
                    return True
                return False if all(item is False for item in truths) else None
            if any(item is False for item in truths):
                return False
            return True if all(item is True for item in truths) else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = const_truth(node.operand, chain)
            return None if inner is None else not inner
        if isinstance(node, ast.IfExp):
            test = const_truth(node.test, chain)
            if test is not None:
                return const_truth(node.body if test else node.orelse, chain)
        return None

    def empty_iter(node: ast.AST, chain: list[_Scope] | None = None) -> bool:
        if _repetition_truth(node) is False:
            return True
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return not node.elts
        if isinstance(node, ast.Dict):
            return not node.keys
        if isinstance(node, ast.Constant) and node.value in ("", b""):
            return True
        # Slices and views of a provably-empty container are empty
        # (BH23-14): ``[][ : ]``, ``{}.keys()``, ``[].copy()``. A
        # constant slice of a literal that selects nothing is
        # empty too (BH25-9: ``(1, 2)[2:]``, ``'a'[1:]``).
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                measured = _literal_seq_length(node)
                if measured is not None:
                    return measured[1] == 0
            return empty_iter(node.value, chain)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"keys", "values", "items", "copy"}
            and not node.args
            and not node.keywords
        ):
            return empty_iter(node.func.value, chain)
        # Provably-empty builtin iterables (BH22-19): range with
        # constant bounds, iter/reversed/container of an empty
        # literal or no argument, with the builtin unshadowed.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and (not node.keywords or node.func.id == "sorted")
        ):
            name = node.func.id
            if chain is not None and not _is_unbound_builtin(chain, name):
                return False
            if name == "range" and 1 <= len(node.args) <= 3:
                bounds = []
                for arg in node.args:
                    value = _const_number(arg)
                    if type(value) is not int or abs(value) >= 1 << 62:
                        return False
                    bounds.append(value)
                return len(range(*bounds)) == 0
            if name in {"iter", "reversed", "list", "tuple", "set", "frozenset", "dict"}:
                return not node.args or (len(node.args) == 1 and empty_iter(node.args[0], chain))
            # Empty constructors (BH25-9): ``sorted([])``,
            # ``bytes(0)``, ``bytearray()``, ``str()``.
            if name == "sorted":
                return bool(node.args) and empty_iter(node.args[0], chain)
            if name in {"bytes", "bytearray"}:
                if not node.args:
                    return True
                if len(node.args) == 1:
                    count = _const_number(node.args[0])
                    return count == 0 or empty_iter(node.args[0], chain)
                return False
            if name == "str":
                return not node.args or (
                    len(node.args) == 1
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == ""
                )
            # zip/enumerate/map/filter over an empty iterable never
            # yield (BH23-14).
            if name == "zip":
                return not node.args or any(empty_iter(arg, chain) for arg in node.args)
            if name == "enumerate":
                return bool(node.args) and empty_iter(node.args[0], chain)
            if name in {"map", "filter"}:
                return len(node.args) >= 2 and any(empty_iter(arg, chain) for arg in node.args[1:])
        return False

    def add_lazy_annotation(node: ast.AST | None) -> None:
        # A call inside a lazy annotation never evaluates (BH22-18):
        # charge it as a dead deferred region. A call-free
        # annotation stays soft-excluded, so legit annotations and
        # wrapped annotation lines pay nothing.
        if node is None:
            return
        if any(isinstance(child, ast.Call) for child in ast.walk(node)):
            add_deferred(node, kind="lazy-annotation", dead=True)
        else:
            add_region(soft_regions, node)

    def add_suite_region(
        body: list[ast.stmt], level: int, kind: str, group: int, fingerprint: str = ""
    ) -> None:
        for stmt in body:
            span = _span(stmt)
            if span is not None:
                suite_regions.append((_stmt_start(stmt), span[1], level, kind, group, fingerprint))

    def compare_dead(node: ast.Compare, index: int) -> bool:
        # Comparator `index` (into comparators, >=1) evaluates only
        # when every earlier comparison held; fold literal pairs,
        # including tuple/list and bool ordering and membership
        # (BH24-10, BH25-9). A comparison that itself raises also
        # stops the chain before the comparator.
        operands = [node.left, *node.comparators]
        for position in range(index):
            held = _compare_held(operands[position], node.ops[position], operands[position + 1])
            if held is False or held is _RAISES:
                return True
        return False

    def handler_shape(node: ast.AST | None) -> str:
        # ``except ValueError`` -> ``except (ValueError,)`` is the
        # same handler (BH24-15); unwrap a one-element tuple type.
        while isinstance(node, ast.Tuple) and len(node.elts) == 1:
            node = node.elts[0]
        return _shape(node, exact_names=True)

    def visit(node: ast.AST, chain: list[_Scope], in_function: bool) -> None:
        # A-4: statements after a terminator in the same suite are
        # unreachable; when they share the terminator's line via
        # semicolon, line evidence cannot see that. Defer them
        # (charged even same-line; lint/format ban the shape).
        for suite in _suites_of(node):
            terminated_line: int | None = None
            terminator: ast.stmt | None = None
            for stmt in suite:
                if terminator is not None:
                    # BH24-2: unchanged lines after a newly inserted
                    # terminator sign provably dead, so context
                    # charging sees them; same-line semicolon form
                    # also defers (line evidence cannot see it).
                    add_suite_region([stmt], 2, "after-terminator", id(terminator))
                    if stmt.lineno == terminated_line:
                        add_deferred(stmt, kind="semi-terminator", dead=True)
                elif _EXIT_FALL not in _stmt_exits(
                    stmt, chain, lambda test: const_truth(test, chain)
                ):
                    # Direct terminator, or a dominating compound
                    # whose every path terminates (BH25-2:
                    # ``if True: return``, ``try: return finally:
                    # pass``, ``assert False``, ``sys.exit()``).
                    terminated_line = stmt.lineno
                    terminator = stmt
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
            # The body never evaluates when the lambda is created,
            # unless it is immediately invoked (A22-9).
            if id(node.body) not in iife_bodies:
                add_deferred(node.body, kind="lambda", dead=True)
        elif isinstance(node, ast.IfExp):
            truth = const_truth(node.test, chain)
            # Exactly one branch evaluates; the construct costs at
            # most one same-line unit, not one per branch.
            fingerprint = f"ifexp:{_shape(node.test)}"
            add_deferred(
                node.body, dead=truth is False, construct=id(node), fingerprint=fingerprint
            )
            add_deferred(
                node.orelse, dead=truth is True, construct=id(node), fingerprint=fingerprint
            )
        elif isinstance(node, ast.BoolOp):
            decided = False
            for position, value in enumerate(node.values[1:], start=1):
                # Fingerprint: preceding operands' shapes/truths, so
                # inserting an operand before this one (``FLAG or
                # True or evil()``) changes its signature (BH23-7)
                # while renaming a preceding name does not.
                preceding = ",".join(
                    f"{_shape(operand)}={const_truth(operand, chain)}"
                    for operand in node.values[:position]
                )
                add_deferred(
                    value,
                    dead=decided,
                    fingerprint=f"boolop:{type(node.op).__name__}:{preceding}",
                )
                value_truth = const_truth(value, chain)
                if isinstance(node.op, ast.Or) and value_truth:
                    decided = True
                if isinstance(node.op, ast.And) and value_truth is False:
                    decided = True
            # The first operand may itself decide the chain.
            first_truth = const_truth(node.values[0], chain)
            if (isinstance(node.op, ast.Or) and first_truth) or (
                isinstance(node.op, ast.And) and first_truth is False
            ):
                for entry_index in range(len(deferred) - len(node.values) + 1, len(deferred)):
                    entry = deferred[entry_index]
                    deferred[entry_index] = (*entry[:7], True, *entry[8:])
        elif isinstance(node, ast.Compare):
            # Comparators after the first evaluate only when every
            # earlier comparison held; coverage.py emits no arcs
            # for chained comparisons (BH20-7).
            for index, comparator in enumerate(node.comparators):
                if index >= 1:
                    preceding = ",".join(
                        f"{_shape(operand)}:{type(op).__name__}"
                        for operand, op in zip(
                            [node.left, *node.comparators[:index]], node.ops[:index], strict=False
                        )
                    )
                    add_deferred(
                        comparator,
                        dead=compare_dead(node, index),
                        fingerprint=f"compare:{preceding}",
                    )
        elif isinstance(node, ast.Assert):
            add_deferred(
                node.msg,
                dead=const_truth(node.test, chain) is True,
                fingerprint=f"assert:{_shape(node.test)}",
            )
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            # Element is provably dead when any iterable is empty
            # or any condition is constant-false / TYPE_CHECKING
            # (BH22-19).
            # Element/conditions/later iterables skip an enclosing
            # class scope (BH23-6/BH24-15); only the outermost
            # iterable resolves in it.
            inner_chain = chain[:-1] if chain and chain[-1].kind == "class" else chain
            dead = any(
                empty_iter(gen.iter, chain if index == 0 else inner_chain)
                or any(const_truth(cond, inner_chain) is False for cond in gen.ifs)
                for index, gen in enumerate(node.generators)
            )
            fingerprint = "comp:" + ",".join(
                f"{'async-' if gen.is_async else ''}{_shape(gen.iter)}"
                f"|{','.join(_shape(cond) for cond in gen.ifs)}"
                for gen in node.generators
            )
            for gen in node.generators:
                comp_constructs[id(gen)] = id(node)
            if isinstance(node, ast.DictComp):
                add_deferred(node.key, dead=dead, construct=id(node), fingerprint=fingerprint)
                add_deferred(node.value, dead=dead, construct=id(node), fingerprint=fingerprint)
            else:
                add_deferred(node.elt, dead=dead, construct=id(node), fingerprint=fingerprint)
        elif isinstance(node, ast.comprehension):
            decided = empty_iter(node.iter, chain)
            for condition in node.ifs:
                add_deferred(
                    condition,
                    dead=decided,
                    construct=comp_constructs.get(id(node)),
                    fingerprint=f"compcond:{_shape(node.iter)}",
                )
                if const_truth(condition, chain) is False:
                    decided = True
        elif isinstance(node, ast.ExceptHandler):
            # The handler type evaluated exactly when the handler
            # was entered, which its header line records.
            add_deferred(
                node.type,
                evidence=node.lineno,
                kind="handler",
                fingerprint=f"handler:{handler_shape(node.type)}",
            )
            add_suite_region(
                node.body,
                1,
                "handler-suite",
                id(node),
                f"handler:{handler_shape(node.type)}",
            )
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=False)
        elif isinstance(node, ast.match_case):
            # The pattern evaluates when its case line executes;
            # only its continuations are deferred. The guard is
            # conditional on the pattern matching.
            subject = match_subjects[-1] if match_subjects else ""
            case_fingerprint = (
                f"match:{subject}|{_shape(node.pattern, exact_consts=True)}|{_shape(node.guard)}"
            )
            add_deferred(node.pattern, kind="pattern", fingerprint=case_fingerprint)
            add_deferred(
                node.guard,
                dead=node.guard is not None and const_truth(node.guard, chain) is False,
                fingerprint=case_fingerprint,
            )
            add_header_body_deferred(
                node.body, node.pattern.lineno, first_is_conditional=True, kind="match-case"
            )
        elif isinstance(node, ast.AnnAssign) and (future_annotations or in_function):
            # Lazy (future) or local annotations never evaluate;
            # module/class annotations without the future import
            # evaluate with the statement and stay measured.
            if node.value is None and not any(
                isinstance(child, ast.Call) for child in ast.walk(node.annotation)
            ):
                add_region(soft_regions, node)
            else:
                add_lazy_annotation(node.annotation)
        if _TYPE_ALIAS is not None and isinstance(node, _TYPE_ALIAS):
            # A type alias value is lazy; it never evaluates at
            # definition time.
            add_deferred(node.value, kind="typealias", dead=True)
        # PEP 695 type-parameter bounds and PEP 696 defaults are
        # lazy too. The default field is ``default_value`` (3.13+;
        # absent on 3.12) -- ``default`` matched no version, so a
        # ``def f[T = evil()]`` default was never charged (BH23-18).
        for type_param in getattr(node, "type_params", None) or []:
            for attr in ("bound", "default_value"):
                bound = getattr(type_param, attr, None)
                if bound is not None:
                    add_deferred(bound, kind="pep695", dead=True)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # Generators after the first are deferred too; the
            # outermost iterable evaluates with the statement.
            for index, generator in enumerate(node.generators):
                if index >= 1:
                    dead = any(empty_iter(gen.iter, chain) for gen in node.generators[:index])
                    add_deferred(generator.iter, dead=dead, construct=id(node))
                    # A plain capture target evaluates nothing; only
                    # a call-bearing target (``for d[k()] in ...``)
                    # is a deferred region (BH24-15 triple charge).
                    if any(isinstance(child, ast.Call) for child in ast.walk(generator.target)):
                        add_deferred(generator.target, dead=dead, construct=id(node))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            # map/filter/sorted/min/max over a provably empty
            # iterable never invoke the callable (A22-7). The
            # builtin must be unshadowed.
            func_name = node.func.id
            if _is_unbound_builtin(chain, func_name):
                if func_name in {"map", "filter"} and len(node.args) >= 2:
                    if any(empty_iter(arg, chain) for arg in node.args[1:]):
                        add_deferred(node.args[0], kind="empty-callable", dead=True)
                elif (
                    func_name in {"sorted", "min", "max"}
                    and node.args
                    and empty_iter(node.args[0], chain)
                ):
                    for keyword in node.keywords:
                        if keyword.arg == "key":
                            add_deferred(keyword.value, kind="empty-callable", dead=True)

        # Suite region signatures (BH22-8): the level/kind a line
        # sits at, so a header-only edit that conditionalizes or
        # de-conditionalizes unchanged lines is visible.
        if isinstance(node, (ast.If, ast.While)):
            truth = const_truth(node.test, chain)
            body_level = (
                3
                if _is_type_checking_test(node.test, chain, taint)
                else (2 if truth is False else 1)
            )
            fingerprint = f"{type(node).__name__}:{_shape(node.test)}"
            add_suite_region(node.body, body_level, "suite", id(node), fingerprint)
            add_suite_region(node.orelse, 2 if truth is True else 1, "suite", id(node), fingerprint)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            body_level = 2 if empty_iter(node.iter, chain) else 1
            fingerprint = (
                f"{'async-for' if isinstance(node, ast.AsyncFor) else 'for'}:{_shape(node.iter)}"
            )
            add_suite_region(node.body, body_level, "suite", id(node), fingerprint)
            add_suite_region(node.orelse, 1, "suite", id(node), fingerprint)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = ",".join(
                _shape(decorator, exact_names=True, exact_consts=True)
                for decorator in node.decorator_list
            )
            kind = "async-def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            if _is_generator_function(node):
                # A yield anywhere in the function's own scope
                # makes calling it return a generator without
                # running the body (BH25-8), like async-ness.
                kind = f"{kind}+gen"
            add_suite_region(node.body, 1, "function-suite", id(node), f"{kind}:{decorators}")
        elif isinstance(node, ast.ClassDef):
            header = ",".join(
                [
                    *(
                        _shape(decorator, exact_names=True, exact_consts=True)
                        for decorator in node.decorator_list
                    ),
                    *(_shape(base, exact_names=True) for base in node.bases),
                    *(
                        f"{keyword.arg}={_shape(keyword.value, exact_names=True)}"
                        for keyword in node.keywords
                    ),
                ]
            )
            add_suite_region(node.body, 1, "class-suite", id(node), f"class:{header}")
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            items = ",".join(_shape(item.context_expr, exact_names=True) for item in node.items)
            kind = "async-with" if isinstance(node, ast.AsyncWith) else "with"
            add_suite_region(node.body, 1, "with-suite", id(node), f"{kind}:{items}")
        elif isinstance(node, ast.Match):
            for index, case in enumerate(node.cases):
                match_next[case.pattern.lineno] = (
                    node.cases[index + 1].pattern.lineno if index + 1 < len(node.cases) else None
                )
                guard_dead = case.guard is not None and const_truth(case.guard, chain) is False
                fingerprint = (
                    f"match:{_shape(node.subject)}"
                    f"|{_shape(case.pattern, exact_consts=True)}|{_shape(case.guard)}"
                )
                add_suite_region(
                    case.body, 2 if guard_dead else 1, "match-suite", id(case), fingerprint
                )
                if (
                    case.guard is None
                    and isinstance(case.pattern, ast.MatchAs)
                    and (case.pattern.pattern is None)
                ):
                    match_irrefutable[case.pattern.lineno] = node.lineno if index == 0 else None
        if isinstance(node, ast.If) and _is_type_checking_test(node.test, chain, taint):
            test_region = _region(node.test)
            if test_region is not None:
                hard_regions.append((node.lineno, node.col_offset, test_region[2], test_region[3]))
            for stmt in node.body:
                region = _region(stmt)
                if region is not None:
                    hard_regions.append((_stmt_start(stmt), 0, region[2], region[3]))
        elif isinstance(node, ast.If) and _is_negated_type_checking_test(node.test, chain, taint):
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
        elif isinstance(node, ast.While) and _is_negated_type_checking_test(
            node.test, chain, taint
        ):
            # ``while not TYPE_CHECKING: ... else: <tc body>``: the
            # else suite runs only when the test was false at entry,
            # which TYPE_CHECKING never is (A22-9).
            if node.orelse:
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
        elif isinstance(node, ast.While) and _is_type_checking_test(node.test, chain, taint):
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
                    add_lazy_annotation(arg.annotation)
                if args.vararg is not None:
                    add_lazy_annotation(args.vararg.annotation)
                if args.kwarg is not None:
                    add_lazy_annotation(args.kwarg.annotation)
                add_lazy_annotation(node.returns)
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
            comp_targets: list[str] = []
            for generator in node.generators:
                comp_targets.extend(
                    child.id for child in ast.walk(generator.target) if isinstance(child, ast.Name)
                )
            scope = _scope_info("comprehension", [], comp_targets)
            # The outermost iterable evaluates in the enclosing
            # scope (BH23-6: a class-body comprehension's iterable
            # sees the class namespace; its element/conditions do
            # not), so visit it without the comprehension scope.
            if node.generators:
                outer_iter_chains[id(node.generators[0])] = chain
            try:
                for child in ast.iter_child_nodes(node):
                    visit(child, [*chain, scope], in_function)
            finally:
                if node.generators:
                    outer_iter_chains.pop(id(node.generators[0]), None)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            # Entry-proven like try/class (A22-9): the first body
            # statement runs when the header line executes, barring
            # __enter__ raising -- the same residual class bodies
            # already carry. Later semicolon statements defer.
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=False)
        if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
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
        if isinstance(node, ast.comprehension) and id(node) in outer_iter_chains:
            visit(node.iter, outer_iter_chains[id(node)], in_function)
            visit(node.target, chain, in_function)
            for condition in node.ifs:
                visit(condition, chain, in_function)
            return
        if isinstance(node, ast.Match):
            match_subjects.append(_shape(node.subject))
            try:
                for child in ast.iter_child_nodes(node):
                    visit(child, chain, in_function)
            finally:
                match_subjects.pop()
            return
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
    same_line_units: list[tuple[int, str, int]] = []
    same_line_candidates: list[tuple[int, str, bool, int]] = []
    # One same-line unit per construct per file, even when its
    # branches sit on different covered lines (multiline IfExp).
    seen_dead_constructs: set[int] = set()
    seen_candidate_constructs: set[int] = set()
    # Construct -> (unit index, merged call count): disjoint parts
    # of one construct (comprehension element/condition/later
    # iterable, dict-comp key/value) charge once at their summed
    # call count, not once per part (BH24-15).
    dead_construct_units: dict[int, tuple[int, int]] = {}
    candidate_construct_units: dict[int, tuple[int, int]] = {}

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
            if entry[0] == line == entry[2] and entry[6] not in {"handler", "pattern"}
        ]
        dead_entries = sorted(
            (entry for entry in entries if entry[7]),
            key=lambda entry: -(entry[3] - entry[1]),
        )
        kept_dead: list[tuple[int, int]] = []
        dead_constructs: set[int] = seen_dead_constructs
        for entry in dead_entries:
            span = (entry[1], entry[3])
            if any(start <= span[0] and span[1] <= end for start, end in kept_dead):
                continue
            if entry[9] in dead_construct_units:
                index, calls = dead_construct_units[entry[9]]
                calls += entry[10]
                dead_construct_units[entry[9]] = (index, calls)
                unit_line, unit_kind, _weight = same_line_units[index]
                same_line_units[index] = (unit_line, unit_kind, max(1, calls))
                kept_dead.append(span)
                continue
            if entry[9] in dead_constructs:
                continue
            kept_dead.append(span)
            dead_constructs.add(entry[9])
            # Packing (BH22-20): a dead region costs one unit per
            # call it packs, not one per region. Call-free lazy
            # type syntax (``type X = int``, ``def f[T: int]``) and
            # call-free lambda bodies are not untested behaviour
            # and pay nothing (BH23-23/BH24-15); a call inside
            # still charges.
            if entry[6] in {"typealias", "pep695", "lambda"} and entry[10] == 0:
                continue
            dead_construct_units[entry[9]] = (len(same_line_units), entry[10])
            same_line_units.append((line, entry[6], max(1, entry[10])))
        candidates = sorted(
            (entry for entry in entries if not entry[7]),
            key=lambda entry: -(entry[3] - entry[1]),
        )
        kept: list[tuple[int, int]] = []
        kept_constructs: set[int] = seen_candidate_constructs
        for entry in candidates:
            if entry[9] in dead_constructs:
                continue
            span = (entry[1], entry[3])
            if any(
                (start <= span[0] and span[1] <= end) or (span[0] <= start and end <= span[1])
                for start, end in kept_dead
            ):
                continue
            if any(start <= span[0] and span[1] <= end for start, end in kept):
                continue
            if entry[9] in candidate_construct_units:
                index, calls = candidate_construct_units[entry[9]]
                calls += entry[10]
                candidate_construct_units[entry[9]] = (index, calls)
                cand_line, cand_kind, _has_call, _calls = same_line_candidates[index]
                same_line_candidates[index] = (cand_line, cand_kind, calls > 0, calls)
                kept.append(span)
                continue
            if entry[9] in kept_constructs:
                continue
            kept.append(span)
            kept_constructs.add(entry[9])
            candidate_construct_units[entry[9]] = (len(same_line_candidates), entry[10])
            same_line_candidates.append((line, entry[6], entry[8], entry[10]))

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
                # A lambda body starting mid-line after evaluated
                # tokens does not claim the line: a lambda default
                # continuation sharing the body line evaluated with
                # the statement (A-5). Every other deferred region
                # claims its continuation line even mid-line, or a
                # tuple/dict/call-arg continuation converts the
                # deferred unit into a capped candidate and credits
                # the line covered (A22-6).
                and not (
                    entry[6] == "lambda"
                    and line == entry[0]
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
    # BH22-20: a provably-dead group also costs one unit per
    # started three calls it packs (bounded by its line count),
    # so a 100-line lambda body of 100 calls costs 34 units, not
    # 10. Candidate groups keep the line cap: a wrapped
    # comprehension that executed is indistinguishable at line
    # granularity from one that did not (BH20-9 control).
    group_meta = {entry[4]: entry for entry in deferred}
    packed_units: list[tuple[int, str, int]] = []

    def outermost_entries(entries: list[_DeferredEntry]) -> list[_DeferredEntry]:
        """Drop entries contained in another entry's region."""
        ordered = sorted(
            entries,
            key=lambda entry: (-(entry[2] - entry[0]), entry[0], entry[1], -entry[3]),
        )
        kept: list[_DeferredEntry] = []
        for entry in ordered:
            if any(
                outer[0] <= entry[0]
                and entry[2] <= outer[2]
                and (outer[0], outer[1]) <= (entry[0], entry[1])
                and (entry[2], entry[3]) <= (outer[2], outer[3])
                for outer in kept
            ):
                continue
            kept.append(entry)
        return kept

    # BH25-3: packed accounting is per connected set of deferred
    # continuation lines across ALL groups touching them, not per
    # assigned group. Fragmenting one pack into twenty single-call
    # groups on one continuation line charged one unit total; the
    # calls on the line are what pack, however they are grouped.
    line_entries: dict[int, list[_DeferredEntry]] = {}
    for line in sorted(deferred_candidates):
        covering = [
            entry
            for entry in deferred
            if entry[0] <= line <= entry[2] and entry[6] not in {"handler", "pattern"}
        ]
        line_entries[line] = outermost_entries(covering)
    parent = {line: line for line in deferred_candidates}

    def find(line: int) -> int:
        while parent[line] != line:
            parent[line] = parent[parent[line]]
            line = parent[line]
        return line

    entry_owner: dict[int, int] = {}
    for line, entries in line_entries.items():
        for entry in entries:
            owner = entry_owner.setdefault(entry[4], line)
            parent[find(line)] = find(owner)
    components: dict[int, list[int]] = {}
    for line in sorted(deferred_candidates):
        components.setdefault(find(line), []).append(line)
    for lines in components.values():
        entries_by_group = {entry[4]: entry for line in lines for entry in line_entries[line]}
        entries = list(entries_by_group.values())
        if entries and all(
            entry[6] in {"typealias", "pep695"} and entry[10] == 0 for entry in entries
        ):
            units = 0  # call-free lazy type syntax (BH23-23); a
            # multiline call-free lambda body still pays the cap
            # (BH21-16) -- only the same-line form is exempt.
        else:
            dead_calls = sum(entry[10] for entry in entries if entry[7])
            candidate_calls = sum(entry[10] for entry in entries if not entry[7])
            # BH24-3: wrapping a pack onto a continuation line must
            # not convert the per-call rate into one unit. Dead
            # calls pay per three outright; candidate calls keep
            # the line cap for legitimately wrapped expressions
            # (calls spread over lines) and pay for the excess
            # beyond three per line.
            units = max(-(-len(lines) // 10), -(-dead_calls // 3) if dead_calls else 0)
            excess = candidate_calls - 3 * len(lines)
            if excess > 0:
                units += -(-excess // 3)
        uncovered.update(lines[:units])
        capped.update(lines[units:])
        if units > len(lines):
            meta = group_meta.get(deferred_candidates[lines[0]])
            kind = meta[6] if meta is not None else "conditional"
            packed_units.append((lines[0], f"{kind}-continuation-pack", units - len(lines)))
    # Handler/pattern types are exempt from candidate excess
    # because their header line records evaluation, but a pack of
    # calls inside one still packs (BH25-3 secondary:
    # ``except (pack20 or ValueError)`` on a continuation line).
    # Charge the per-three excess beyond three calls per added
    # line the entry covers, minus calls already charged through
    # a nested deferred entry.
    for entry in deferred:
        if entry[6] not in {"handler", "pattern"} or entry[10] <= 3:
            continue
        covered_lines = [
            line for line in sorted(added) if entry[0] <= line <= entry[2] and line in code_lines
        ]
        if not covered_lines:
            continue
        nested = outermost_entries(
            [
                other
                for other in deferred
                if other[6] not in {"handler", "pattern"}
                and entry[0] <= other[0]
                and other[2] <= entry[2]
                and (entry[0], entry[1]) <= (other[0], other[1])
                and (other[2], other[3]) <= (entry[2], entry[3])
            ]
        )
        uncharged_calls = entry[10] - sum(other[10] for other in nested)
        excess = uncharged_calls - 3 * len(covered_lines)
        if excess > 0:
            packed_units.append((covered_lines[0], f"{entry[6]}-pack", -(-excess // 3)))
    # Region signatures per code line (BH22-8/23-7). The level and
    # grouping kind come from the winning region (highest level,
    # then deferred over suite, then innermost), but the
    # fingerprint composes EVERY enclosing region (BH25-1): a
    # single-winner fingerprint let an outer header change
    # (``def`` -> ``async def``, decorator swap, handler type)
    # hide behind an inner region with a smaller span, charging
    # nothing for unchanged lines that no longer run. Multiplicity
    # is kept, so adding a second identical wrapper still changes
    # the composed fingerprint.
    signatures: dict[int, tuple[int, str, int, str]] = {}
    _regions_by_line: dict[int, list[tuple[int, str, int, int, int, str]]] = {}

    def note_signature(
        line: int, level: int, kind: str, group: int, rank: int, span: int, fingerprint: str
    ) -> None:
        _regions_by_line.setdefault(line, []).append((level, kind, group, rank, span, fingerprint))

    for start, end, level, kind, group, fingerprint in suite_regions:
        for line in range(start, end + 1):
            if line in code_lines:
                note_signature(line, level, kind, group, 1, end - start, fingerprint)
    for entry in deferred:
        for line in range(entry[0], entry[2] + 1):
            if line in code_lines:
                note_signature(
                    line,
                    2 if entry[7] else 1,
                    entry[6],
                    entry[4],
                    2,
                    entry[2] - entry[0],
                    entry[11],
                )
    for start_line, _sc, end_line, _ec in hard_regions:
        for line in range(start_line, end_line + 1):
            if line in code_lines:
                note_signature(line, 3, "type-checking", -start_line, 3, end_line - start_line, "")
    for line, regions in _regions_by_line.items():
        level, kind, group, _wr, _ws, _wf = max(
            regions, key=lambda region: (region[0], region[3], -region[4])
        )
        composed = "|".join(
            f"{region[0]}:{region[1]}:{region[5]}"
            for region in sorted(
                regions, key=lambda region: (-region[4], region[0], region[1], region[5])
            )
        )
        signatures[line] = (level, kind, group, composed)
    possible_arcs, complete_sources = _possible_arcs(tree)
    return _Classification(
        covered=covered,
        uncovered=uncovered,
        excluded=excluded,
        capped=capped,
        possible_arcs=possible_arcs,
        complete_arc_sources=complete_sources,
        same_line_units=tuple(same_line_units),
        packed_units=tuple(packed_units),
        same_line_candidates=tuple(same_line_candidates),
        match_next=match_next,
        match_irrefutable=match_irrefutable,
        signatures=signatures,
        code_lines=frozenset(code_lines),
    )


def _classify_added(
    path: str,
    source: bytes,
    added: set[int],
    executed: set[int],
    missing_lines: set[int],
) -> _Classification:
    """Classify with explicit refusal on unrenderable depth (BH24-17)."""
    try:
        return _classify_added_impl(path, source, added, executed, missing_lines)
    except RecursionError as error:
        raise ValueError(f"package file nested too deeply to classify: {path}") from error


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
    added, hunks, base_paths = _parse_diff(patch)
    covered_lines = executable_lines = covered_branches = branch_arcs = 0
    excluded_total = capped_total = 0
    same_line_total = capped_same_line_total = 0
    context_total = capped_context_total = 0
    missing: list[str] = []
    # Files with hunks but no added lines (deletion-only header
    # edits) are visited too: they can conditionalize context.
    for path in sorted(set(added) | set(hunks)):
        lines = added.get(path, set())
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
        try:
            result = _classify_added(path, source, lines, executed, missing_lines)
        except RecursionError as error:
            # BH24-17: explicit evidence refusal, never a verdict
            # computed from a truncated traversal.
            raise ValueError(f"changed package file nested too deeply: {path}") from error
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
        # BH22-8: conditionalized context. An unchanged line whose
        # region signature (level, kind) changed between base and
        # head -- a header-only edit wrapped it in a condition,
        # lambda, dead suite, or TYPE_CHECKING, or unwrapped it --
        # is charged when head evidence does not prove it ran.
        # One unit per ten context lines per construct, capped
        # remainder stated, exactly like deferred continuations.
        # Lines whose signature is unchanged (siblings inside an
        # existing TYPE_CHECKING/lambda/conditional region, a
        # renamed condition) pay nothing.
        context_units = capped_context = 0
        context_missing: list[int] = []
        base_path = base_paths.get(path, path)
        try:
            base_source: bytes | None = coverage_gate.git_bytes(repo, "show", f"{base}:{base_path}")
        except ValueError:
            base_source = None  # new file: every line is added
        if base_source is not None:
            try:
                base_result = _classify_added(base_path, base_source, set(), set(), set())
            except RecursionError as error:
                raise ValueError(f"base package file nested too deeply: {base_path}") from error
            context_groups: dict[int, list[int]] = {}
            for line in sorted(result.code_lines - lines):
                signature = result.signatures.get(line)
                if signature is None or signature[0] < 1:
                    continue
                if line in executed and signature[0] < 3:
                    continue
                base_line = _base_line(hunks.get(path, []), line)
                if base_line is None or base_line not in base_result.code_lines:
                    continue
                base_signature = base_result.signatures.get(base_line, (0, "plain", 0, ""))
                if (signature[0], signature[1], signature[3]) == (
                    base_signature[0],
                    base_signature[1],
                    base_signature[3],
                ):
                    continue
                context_groups.setdefault(signature[2], []).append(line)
            for group_lines in context_groups.values():
                units = -(-len(group_lines) // 10)
                # A missing changed arc into the group already
                # charges the transition once (suite shapes);
                # context charges only beyond that unit, so a
                # one-line body is not double-counted while a
                # 100-line conditionalized body still pays ten.
                if any(target in group_lines for _source, target in changed_arcs - covered_arcs):
                    units = max(0, units - 1)
                context_units += units
                capped_context += len(group_lines) - units
                context_missing.extend(group_lines[:units])

        # BH21-6: provably-not-evaluated same-line deferred regions
        # are units outright. Runtime-conditional call-bearing
        # candidates cost one unit per started three per changed
        # file, the rest capped and stated: charging every such
        # line fails legitimately tested diffs at the package's
        # measured deferred-line density, while a flat per-file
        # cap lets a file pack unbounded untested branches.
        # A22-8: a same-line match-case body is proven only by an
        # executed arc from its own case line that skips the next
        # case (body ran, control left the match). An arc into the
        # case line is its predecessor's pattern failure, and the
        # last case's exit arc is indistinguishable from fall-
        # through, so neither credits. Other compound bodies keep
        # charging: if/for same-line hit/miss arcs are identical.
        def match_proven(
            unit: tuple[int, str, int],
            result: _Classification = result,
            executed: set[int] = executed,
            executed_arcs: set[tuple[int, int]] = executed_arcs,
        ) -> bool:
            if unit[1] != "match-case":
                return False
            next_case = result.match_next.get(unit[0])
            if next_case is not None and any(
                source == unit[0] and target != next_case and target != unit[0]
                for source, target in executed_arcs
            ):
                return True
            # Irrefutable guard-free case (``case _:``) that was
            # reached: an arc into it, or first case of an executed
            # match. Entry proves the same-line body started.
            if unit[0] in result.match_irrefutable:
                match_line = result.match_irrefutable[unit[0]]
                if match_line is not None:
                    return match_line in executed
                return any(target == unit[0] for _source, target in executed_arcs)
            return False

        proven_units = tuple(unit for unit in result.same_line_units if not match_proven(unit))
        # BH22-20: candidates cost one unit per started three
        # calls across the file, so packing twenty calls into one
        # operand costs seven units, not one.
        call_candidates = [c for c in result.same_line_candidates if c[2]]
        charged_count = -(-sum(c[3] for c in call_candidates) // 3)
        potential = sum(max(1, -(-c[3] // 3)) if c[2] else 1 for c in result.same_line_candidates)
        capped_same_line = max(0, potential - charged_count)
        packed_weight = sum(unit[2] for unit in result.packed_units)
        same_line_units = sum(unit[2] for unit in proven_units) + charged_count + packed_weight
        executable_lines += len(changed) + same_line_units + context_units
        same_line_total += same_line_units
        capped_same_line_total += capped_same_line
        context_total += context_units
        capped_context_total += capped_context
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
        missing.extend(
            f"{path}:{line} (same-line deferred {kind}" + (f" x{weight})" if weight > 1 else ")")
            for line, kind, weight in proven_units
        )
        if charged_count:
            missing.extend(
                f"{path}:{line} (same-line deferred {kind})"
                for line, kind, _has_call, _calls in call_candidates[:charged_count]
            )
            if charged_count > len(call_candidates):
                missing.append(
                    f"{path}: (same-line deferred packed calls "
                    f"x{charged_count - len(call_candidates)} more units)"
                )
        missing.extend(
            f"{path}:{line} (conditionalized context)" for line in sorted(context_missing)
        )
        missing.extend(
            f"{path}:{line} (deferred {kind} x{weight})"
            for line, kind, weight in result.packed_units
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
        context_units=context_total,
        capped_context_lines=capped_context_total,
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
