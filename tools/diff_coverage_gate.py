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
wave-24 repairs BH24-2/3/4/5/10/15/17; wave-25 repairs
BH25-1/2/3/5/8/9/22; wave-26 repairs BH26-1..9/19; wave-27 repairs
BH27-1/2/4/5/8/9; wave-28 repairs
BH28-2/3/5/9/10/13; wave-29 repairs
BH29-1/2/3/4/5/6): coverage.py's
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
- Sibling reachability and header identity (BH26-1/3): a suite
  fingerprint carries the earlier handlers/cases that can mask
  it, the try/loop body's exits for an else suite, and the
  callable/class/with/for identity (name, parameters, defaults,
  targets) that redirects its unchanged body. Terminator
  dominance (BH26-2/4) is exit-set exact: a handler is reachable
  only when the try body can raise, a loop-else only when the
  test can be false, and exit aliases, literal-raising
  expressions, raise-only local definitions, and raising
  comprehension elements dominate their following siblings.
  Packing weight (BH26-6/7) counts non-call effects (await,
  yield, subscript, attribute, arithmetic) beyond a small
  allowance, and the candidate allowance is per effect-bearing
  line, so filler lines cannot inflate it; deferred lines of
  one enclosing statement are one wrapped expression (BH26-9).
- Data-flip and sibling depth (BH27-1/2/8): a name bound exactly
  once at module level to a literal (or plain reference), never
  mutated, resolves to that value in guard fingerprints and
  constant folding, so flipping the literal a guard, handler,
  default, match subject, or decorator reads conditionalizes the
  unchanged body like flipping the guard itself; guard constants
  and match pattern classes are exact, and a handler fingerprint
  carries its try body's exception surface (raise types, nested
  handler types, call/subscript identity), so widening an inner
  handler or retyping a raise cannot mask an outer handler.
  Design boundary, stated: general dataflow is out of scope -- a
  multiply-bound, computed, mutated, or function-local name does
  not resolve, and renaming a guard to such a name keeps the
  rename exemption above, charging only the missing branch arc
  (one unit however large the body; a rename is indistinguishable
  from a legitimate rename, and charging context for it would
  tax every rename -- the arc is the stated bound). Terminator
  dominance (BH27-4) follows assignment/container/partial/walrus
  aliases, raising lambdas and classes, infinite
  ``itertools.count``/``repeat`` loops, and provably
  non-suppressing ``contextlib`` contexts; an unknown context
  manager may suppress and stays conservative. The
  ``TYPE_CHECKING`` taint (BH27-5) follows setattr aliases,
  ``operator`` getter/caller extraction, ``types.FunctionType``
  over ``compile``, namespace-dict ``|=``/``__ior__``, ``reduce``
  over ``exec``, and alias-named namespace keys. A terminating
  suite on a header line arcs to the enclosing scope's exit
  (BH27-9), and a call-free multiline comprehension element line
  coverage.py never records is credited once its statement
  executed; a call-bearing element still charges.
- Literal homes, call sites, and terminator aliases (BH28-2/3/5):
  an exactly-once literal resolves in every syntactic home --
  tuple-unpack, chained, walrus, class/instance attribute,
  ``SimpleNamespace`` keyword, property, dataclass/init default,
  subscript store, namespace-dict store, handler tuple, enum
  member -- and across files: a changed package module's literal
  flip conditionalizes unchanged importers (from-import, relative
  import, module attribute, star import respecting ``__all__``,
  re-export through an unchanged intermediate), charged as
  context when the guarded body did not execute. A function,
  method, or lambda body signature carries its same-file
  call-site fingerprint (arguments with literal/literal-bound
  values exact, wrapper, dispatch/callback position, enclosing
  conditional context, rebinding), so removing, redirecting, or
  re-arguing the only call charges the unchanged body; a body
  that executed pays nothing, which is how callers in other
  files/tests prove themselves. Terminator dominance follows
  attribute/container/default-arg/getattr/attrgetter/exec-eval
  aliases, raising ``__call__``/``__enter__``, unconditional
  recursion, and infinite ``cycle``/sentinel iterators; an async
  terminator dominates only when awaited or run. The
  ``TYPE_CHECKING`` proof is voided by a star import after the
  typing import (the source module may rebind it; a star import
  before it is overwritten) and by ``operator.setitem`` /
  methodcaller writes to a proven namespace (BH28-9). The match
  subject identity is exact (BH28-10): no arc leaves the subject
  line, so a subject rename charges context like a handler
  rename. Stated bounds: multiply-bound, computed-from-unknown,
  mutated, and function-local names do not resolve; renaming an
  unproven call argument keeps the rename exemption; a
  function-level or dynamic cross-file import, an unknown
  context manager that may suppress, and a caller overriding a
  terminator default argument are residuals whose compensating
  controls are the changed line itself being measured, execution
  evidence, and the whole-suite floor -- never a silent pass
  claimed as proof.
- Cross-file depth, call-site reach, and totality (BH29-1/2/3/
  4/5/6): every literal home crosses files (module, class/
  dataclass/enum/namespace attribute, subscript), through
  re-export by assignment, module-attribute reads of a
  re-exporting module, ``__all__`` in every literal spelling,
  importer-side alias/container/class-attribute/lambda-default
  derivations seeded into the literal fixpoint, ``getattr``/
  ``vars``/``__dict__`` consumers, and try/except import
  fallbacks, up to a stated re-export depth of 32 (past it the
  changed constants line itself, execution evidence, and the
  whole-suite floor are the compensating controls). Call-site
  fingerprints carry sibling arguments (``functools.partial``),
  dispatch-table extraction, ``globals()``/``getattr``/``eval``
  dynamic calls, namespace/``setattr`` monkeypatching,
  attribute store/delete on a method receiver, proven
  parameter-default and exactly-once local-literal arguments,
  and references from changed callers in other files, so
  removing or re-arguing the only cross-file call charges the
  unchanged callee body. The memoized re-export cache records
  and revalidates every intermediate source it read and never
  returns an alias of a cached entry. Terminator dominance
  follows ``dict.get`` extraction and ``compile``-wrapped
  literal programs. The CLI fails closed: any internal error
  is a named evidence error (exit 2), never a traceback with
  no verdict. Stated bounds, pinned in tests: multiply-bound
  and computed names, a rename of an unproven call argument, a
  function-level or dynamic import, a computed ``getattr``
  name, and a re-export chain past depth 32 do not resolve.
- Prefilter, cache, and descriptor honesty (BH30-1/2/5/6/7/8/9):
  the cross-file prefilter is a sound substring/relative-import
  check, so multi-import and line-continuation spellings
  resolve like plain imports; a re-export cache entry whose
  walk was truncated at the depth bound is marked and never
  reused by a shallower caller; decidable dynamic/alias
  cross-file calls (``getattr``/``__dict__``/``vars`` extraction,
  exactly-once alias and dispatch container, literal ``eval``,
  exactly-once instance, ``sys.modules``/literal
  ``import_module``, ``attrgetter``) and dynamic constant
  consumers (local-literal ``getattr`` name, ``__dict__.get`` /
  ``vars().get``, readonly literal ``eval``, ``attrgetter`` /
  ``itemgetter``, ``sys.modules``) resolve like plain reads;
  literal descriptors past 512 chars and wide sibling-argument
  fingerprints are hash-bounded, never dropped, with sibling
  shapes computed once per call node so fingerprint volume is
  linear in references; the literal fixpoint is a dependency
  worklist with no round cap, so derivation cycles of any
  length resolve and an oscillating derivation is poisoned,
  not trusted. Stated bounds, pinned in tests: a computed
  ``getattr``/consumer name, a multiply-bound alias, a
  function-level import, a re-export chain past depth 32, a
  package name spelled with NFKC-variant characters or built
  dynamically, and a SHA-256 descriptor collision do not
  resolve -- the changed line itself, execution evidence, and
  the whole-suite floor are the compensating controls, never a
  silent pass claimed as proof.
- Honest-shape evidence (BH28-13): single-line if/else/elif
  suites and wrapped match patterns report genuine arcs (header
  to after for a taken same-line body, case keyword line as arc
  source) and are accepted, not refused; a same-line ``def``
  body is proven by its executed exit arc; a call-free wrapped
  IfExp branch, lambda body, or match pattern line of a newly
  added executed statement is credited, while an edited
  continuation of an unchanged statement, a BoolOp operand, a
  chained comparator, and an unevaluated assert message keep
  their units. A single-line loop body emits no arc evidence
  and keeps its stated one-unit charge.
- Clause headers (``else:``/``try:``/``finally:``) are unrecorded by
  coverage.py and count uncovered when added: adding one redirects
  an existing body, which arc accounting does not capture. This is
  deliberately harsh; a legit clause refactor pays one unit.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import operator
import re
import shutil
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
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
    # BH26-4: import aliases that prove an exit call, local
    # definitions whose bodies never fall through, and the earliest
    # non-definition rebinding line per name (a rebind before a use
    # defeats the alias proof; one after it does not).
    module_aliases: dict[str, str] = field(default_factory=dict)
    module_bindings: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    exit_names: set[str] = field(default_factory=set)
    exit_lines: dict[str, list[int]] = field(default_factory=dict)
    terminating_names: set[str] = field(default_factory=set)
    terminating_lines: dict[str, list[int]] = field(default_factory=dict)
    rebound_lines: dict[str, int] = field(default_factory=dict)
    # BH27-4: assignment aliases (``e = sys.exit``, ``h = g``),
    # every rebinding line (an alias proof is defeated only by a
    # rebind between the alias and the use), classes whose
    # instantiation provably raises, and absolute from-imports
    # (``from contextlib import nullcontext``) for proven-name
    # checks that spelling alone cannot make.
    alias_values: dict[str, list[tuple[int, ast.expr]]] = field(default_factory=dict)
    rebound_all: dict[str, list[int]] = field(default_factory=dict)
    class_terminating_names: set[str] = field(default_factory=set)
    class_terminating_lines: dict[str, list[int]] = field(default_factory=dict)
    from_imports: dict[str, tuple[str, str]] = field(default_factory=dict)
    # BH28-5: attribute aliases (``C.e = sys.exit``, class-body
    # ``e = sys.exit``), container mutations (``lst.append(...)``,
    # ``d['e'] = ...``), classes whose ``__call__``/``__enter__``
    # always raises, and async definitions whose body never
    # falls through (terminating only when awaited/run).
    attr_aliases: dict[tuple[str, str], list[tuple[int, ast.expr]]] = field(default_factory=dict)
    container_mutations: dict[str, list[tuple[int, str, object, ast.expr | None]]] = field(
        default_factory=dict
    )
    class_method_terminating: set[tuple[str, str]] = field(default_factory=set)
    class_call_terminating_names: set[str] = field(default_factory=set)
    class_enter_terminating_names: set[str] = field(default_factory=set)
    async_terminating_names: set[str] = field(default_factory=set)
    async_terminating_lines: dict[str, list[int]] = field(default_factory=dict)
    star_lines: list[int] = field(default_factory=list)


def _param_defaults(args: ast.arguments) -> dict[str, ast.expr]:
    """Parameter name -> default expression (BH28-5)."""
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(
        args.defaults
    )
    result = {
        arg.arg: default
        for arg, default in zip(positional, defaults, strict=True)
        if default is not None
    }
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if default is not None:
            result[arg.arg] = default
    return result


def _scope_info(
    kind: str,
    body: list[ast.AST],
    params: list[str],
    defaults: dict[str, ast.expr] | None = None,
) -> _Scope:
    """Collect a scope's own bindings without descending nested scopes.

    A name bound anywhere in a function is local throughout it, so
    the whole scope is scanned before any ``if TYPE_CHECKING:`` in
    it is judged. ``bound_other`` holds bindings that are not the
    ``typing`` import itself; any such binding shadows the name.
    """
    scope = _Scope(kind=kind, bound_other=set(params))
    scope.bound_lines = dict.fromkeys(params, 0)
    direct = {id(node) for node in body}

    local_defs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    local_classes: list[ast.ClassDef] = []
    for param in params:
        scope.rebound_lines[param] = 0
        scope.rebound_all[param] = [0]
    # BH28-5: a parameter default is an alias binding at line 0
    # (``def g(e=sys.exit): e()``); a caller overriding it is the
    # stated residual, exactly like an assignment alias a caller
    # could have rebound through a global.
    for param, default in (defaults or {}).items():
        scope.alias_values.setdefault(param, []).append((0, default))

    def bind_other(name: str, node: ast.AST, *, is_def: bool = False) -> None:
        scope.bound_other.add(name)
        line = getattr(node, "lineno", 0)
        if type(line) is int:
            current = scope.bound_lines.get(name)
            scope.bound_lines[name] = line if current is None else min(current, line)
            if not is_def:
                current_rebound = scope.rebound_lines.get(name)
                scope.rebound_lines[name] = (
                    line if current_rebound is None else min(current_rebound, line)
                )
                scope.rebound_all.setdefault(name, []).append(line)

    def pair_alias(target: ast.AST, value: ast.expr, line: int) -> None:
        if isinstance(target, ast.Name):
            scope.alias_values.setdefault(target.id, []).append((line, value))
        elif isinstance(target, ast.Starred):
            pair_alias(target.value, value, line)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if (
                isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)
                and not any(isinstance(elt, ast.Starred) for elt in target.elts)
            ):
                for target_elt, value_elt in zip(target.elts, value.elts, strict=True):
                    pair_alias(target_elt, value_elt, line)
            else:
                for elt in target.elts:
                    pair_alias(elt, value, line)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            scope.attr_aliases.setdefault((target.value.id, target.attr), []).append((line, value))
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            key = _const_eval(target.slice)
            scope.container_mutations.setdefault(target.value.id, []).append(
                (
                    line,
                    "setitem",
                    key if isinstance(key, (str, int)) and not isinstance(key, bool) else None,
                    value,
                )
            )

    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                scope.module_aliases[bound] = alias.name.split(".")[0]
                scope.module_bindings.setdefault(bound, []).append(
                    (node.lineno, alias.name.split(".")[0])
                )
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
                    if node.level == 0 and node.module == "sys":
                        scope.exit_names.add("exit")
                        scope.exit_lines.setdefault("exit", []).append(node.lineno)
                    if node.level == 0 and node.module == "os":
                        scope.exit_names.add("abort")
                        scope.exit_lines.setdefault("abort", []).append(node.lineno)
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
                        scope.star_lines.append(node.lineno)
                        if scope.star_line is None or node.lineno < scope.star_line:
                            scope.star_line = node.lineno
                    continue
                bound = alias.asname or alias.name
                if node.level == 0 and node.module is not None:
                    scope.from_imports[bound] = (node.module, alias.name)
                elif node.level > 0:
                    # Relative import, recorded with its dots so
                    # cross-file resolution can name the module
                    # (BH28-2); it never matches a stdlib proof.
                    scope.from_imports[bound] = (
                        "." * node.level + (node.module or ""),
                        alias.name,
                    )
                if node.level == 0 and (
                    (node.module, alias.name) in {("sys", "exit"), ("os", "_exit"), ("os", "abort")}
                    or (node.module == "builtins" and alias.name in {"exit", "quit"})
                ):
                    scope.exit_names.add(bound)
                    scope.exit_lines.setdefault(bound, []).append(node.lineno)
                    bind_other(bound, node, is_def=True)
                elif node.level == 0 and node.module == "typing" and alias.name == "TYPE_CHECKING":
                    scope.tc_names.add(bound)
                    if id(node) in direct:
                        scope.tc_lines[bound] = min(
                            scope.tc_lines.get(bound, node.lineno), node.lineno
                        )
                else:
                    bind_other(bound, node)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bind_other(node.name, node, is_def=True)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local_defs.append(node)
            if isinstance(node, ast.ClassDef):
                local_classes.append(node)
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
        # BH28-5: alias bindings in every syntactic home -- plain,
        # chained, tuple-unpack, walrus, attribute, and container
        # mutation -- not only ``e = sys.exit``.
        if isinstance(node, ast.Assign):
            for target in node.targets:
                pair_alias(target, node.value, node.lineno)
        elif isinstance(node, (ast.NamedExpr, ast.AnnAssign)):
            alias_value = node.value
            if alias_value is not None:
                pair_alias(node.target, alias_value, node.lineno)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            # ``for e in [sys.exit]: e()`` binds an element; the
            # alias value is the element tuple, which resolves
            # only when every element is a terminator.
            if isinstance(node.iter, (ast.List, ast.Tuple, ast.Set)) and node.iter.elts:
                pair_alias(
                    node.target,
                    ast.BoolOp(op=ast.Or(), values=list(node.iter.elts)),
                    node.lineno,
                )
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name) and isinstance(node.op, ast.Add):
                scope.container_mutations.setdefault(node.target.id, []).append(
                    (node.lineno, "extend", None, node.value)
                )
            elif isinstance(node.target, ast.Attribute) and isinstance(node.target.value, ast.Name):
                scope.attr_aliases.setdefault((node.target.value.id, node.target.attr), []).append(
                    (node.lineno, ast.Constant(value=None))
                )
            elif isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                scope.container_mutations.setdefault(node.target.value.id, []).append(
                    (node.lineno, "unknown", None, None)
                )
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                    scope.attr_aliases.setdefault((target.value.id, target.attr), []).append(
                        (node.lineno, ast.Constant(value=None))
                    )
                elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    key = _const_eval(target.slice)
                    scope.container_mutations.setdefault(target.value.id, []).append(
                        (
                            node.lineno,
                            "delitem",
                            key
                            if isinstance(key, (str, int)) and not isinstance(key, bool)
                            else None,
                            None,
                        )
                    )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = node.func.value
            if isinstance(receiver, ast.Name) and node.func.attr in {
                "append",
                "add",
                "insert",
                "extend",
                "update",
                "setdefault",
                "pop",
                "remove",
                "discard",
                "clear",
                "sort",
                "reverse",
            }:
                method = node.func.attr
                mutation: tuple[int, str, object, ast.expr | None] | None = None
                if method in {"append", "add"} and node.args:
                    mutation = (node.lineno, "append", None, node.args[0])
                elif method == "insert" and len(node.args) >= 2:
                    index = _const_number(node.args[0])
                    mutation = (
                        node.lineno,
                        "insert",
                        index if type(index) is int else None,
                        node.args[1],
                    )
                elif method in {"extend", "update"}:
                    if node.args:
                        mutation = (node.lineno, "extend", None, node.args[0])
                    elif node.keywords:
                        mutation = (
                            node.lineno,
                            "extend",
                            None,
                            ast.Dict(
                                keys=[
                                    ast.Constant(value=keyword.arg)
                                    if keyword.arg is not None
                                    else None
                                    for keyword in node.keywords
                                ],
                                values=[keyword.value for keyword in node.keywords],
                            ),
                        )
                elif method == "setdefault" and len(node.args) >= 2:
                    key = _const_eval(node.args[0])
                    mutation = (
                        node.lineno,
                        "setdefault",
                        key if isinstance(key, (str, int)) and not isinstance(key, bool) else None,
                        node.args[1],
                    )
                elif method == "pop" and node.args:
                    key = _const_eval(node.args[0])
                    mutation = (
                        node.lineno,
                        "delitem",
                        key if isinstance(key, (str, int)) and not isinstance(key, bool) else None,
                        None,
                    )
                else:
                    mutation = (node.lineno, "unknown", None, None)
                if mutation is not None:
                    scope.container_mutations.setdefault(receiver.id, []).append(mutation)
        if _TYPE_ALIAS is not None and isinstance(node, _TYPE_ALIAS):
            bind_other(node.name, node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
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
    # BH26-4: a local definition whose body never falls through
    # (``def _g(): raise SystemExit``) makes a call to it a
    # terminator, provided the name is not rebound before the call
    # (checked at the use site) and every definition of the name
    # terminates. Iterate to a fixpoint so ``def h(): g()`` chains.
    # BH28-5: async definitions terminate only when awaited, a
    # generator definition never runs its body on call, a
    # subclass inherits a raising ``__init__``/``__call__``/
    # ``__enter__``, and unconditional (mutual) recursion never
    # falls through -- the last is a greatest fixpoint, since a
    # least fixpoint from empty cannot prove ``def g(): g()``.
    for class_def in local_classes:
        for stmt in class_def.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        scope.attr_aliases.setdefault((class_def.name, target.id), []).append(
                            (stmt.lineno, stmt.value)
                        )
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.value is not None
            ):
                scope.attr_aliases.setdefault((class_def.name, stmt.target.id), []).append(
                    (stmt.lineno, stmt.value)
                )

    def own_chain(definition: ast.FunctionDef | ast.AsyncFunctionDef) -> list[_Scope]:
        return [
            scope,
            _scope_info(
                "function",
                list(definition.body),
                _param_names(definition.args),
                _param_defaults(definition.args),
            ),
        ]

    def body_raises(definition: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        return _suite_exits(definition.body, own_chain(definition), _literal_truth) == frozenset(
            {"raise"}
        )

    defs_by_name: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for definition in local_defs:
        defs_by_name.setdefault(definition.name, []).append(definition)

    def least_fixpoint() -> None:
        for _ in range(len(defs_by_name) + len(local_classes) + 1):
            grew = False
            for class_def in local_classes:
                if class_def.name in params or class_def.decorator_list or class_def.keywords:
                    continue
                methods = {
                    stmt.name: stmt
                    for stmt in class_def.body
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                base_names = [base.id for base in class_def.bases if isinstance(base, ast.Name)]
                bases_known = len(base_names) == len(class_def.bases)

                def inherits(
                    names: set[str],
                    method: str,
                    _known: bool = bases_known,
                    _bases: list[str] = base_names,
                    _methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = methods,
                ) -> bool:
                    return (
                        _known
                        and bool(_bases)
                        and method not in _methods
                        and all(base in names for base in _bases)
                    )

                if class_def.name not in scope.class_terminating_names:
                    init = methods.get("__init__")
                    new = methods.get("__new__")
                    if (
                        (
                            new is not None
                            and not isinstance(new, ast.AsyncFunctionDef)
                            and body_raises(new)
                        )
                        or (
                            init is not None
                            and not isinstance(init, ast.AsyncFunctionDef)
                            and not class_def.bases
                            and "__new__" not in methods
                            and body_raises(init)
                        )
                        or inherits(scope.class_terminating_names, "__init__")
                    ):
                        scope.class_terminating_names.add(class_def.name)
                        scope.class_terminating_lines[class_def.name] = [class_def.lineno]
                        grew = True
                for method_name, names in (
                    ("__call__", scope.class_call_terminating_names),
                    ("__enter__", scope.class_enter_terminating_names),
                ):
                    if class_def.name in names:
                        continue
                    method = methods.get(method_name)
                    if (
                        method is not None
                        and not isinstance(method, ast.AsyncFunctionDef)
                        and body_raises(method)
                    ) or inherits(names, method_name):
                        names.add(class_def.name)
                        grew = True
                for method_name, method in methods.items():
                    if (class_def.name, method_name) in scope.class_method_terminating:
                        continue
                    if not isinstance(method, ast.AsyncFunctionDef) and body_raises(method):
                        scope.class_method_terminating.add((class_def.name, method_name))
                        grew = True
                if bases_known:
                    for base in base_names:
                        for owner, method_name in list(scope.class_method_terminating):
                            if (
                                owner == base
                                and method_name not in methods
                                and (class_def.name, method_name)
                                not in scope.class_method_terminating
                            ):
                                scope.class_method_terminating.add((class_def.name, method_name))
                                grew = True
            for name, definitions in defs_by_name.items():
                if name in params:
                    continue
                # Only a raise-only body makes the call a
                # terminator: a plain ``return`` is normal
                # completion for the caller, which falls through
                # to its next sibling. A generator body does not
                # run on call at all.
                if name not in scope.terminating_names and all(
                    not isinstance(definition, ast.AsyncFunctionDef)
                    and not _is_generator_function(definition)
                    and body_raises(definition)
                    for definition in definitions
                ):
                    scope.terminating_names.add(name)
                    scope.terminating_lines[name] = [d.lineno for d in definitions]
                    grew = True
                if name not in scope.async_terminating_names and all(
                    isinstance(definition, ast.AsyncFunctionDef)
                    and not _is_generator_function(definition)
                    and body_raises(definition)
                    for definition in definitions
                ):
                    scope.async_terminating_names.add(name)
                    scope.async_terminating_lines[name] = [d.lineno for d in definitions]
                    grew = True
            if not grew:
                break

    least_fixpoint()
    # Unconditional recursion (BH28-5): start from every
    # single-definition candidate assumed terminating and remove
    # those whose body does not raise under the current set.
    # Conditional recursion and recursion through a returning
    # partner are removed; direct/mutual unconditional recursion
    # survives, which is sound because such a call can only
    # complete by raising (RecursionError at the limit).
    for async_candidates in (False, True):
        candidates = {
            name: definitions[0]
            for name, definitions in defs_by_name.items()
            if len(definitions) == 1
            and name not in params
            and isinstance(definitions[0], ast.AsyncFunctionDef) == async_candidates
            and not _is_generator_function(definitions[0])
            and name
            not in (scope.async_terminating_names if async_candidates else scope.terminating_names)
            and scope.rebound_lines.get(name) is None
        }
        if not candidates:
            continue
        names = scope.async_terminating_names if async_candidates else scope.terminating_names
        lines_map = scope.async_terminating_lines if async_candidates else scope.terminating_lines
        names.update(candidates)
        for name, definition in candidates.items():
            lines_map[name] = [definition.lineno]
        changed = True
        while changed:
            changed = False
            for name, definition in list(candidates.items()):
                if not body_raises(definition):
                    names.discard(name)
                    lines_map.pop(name, None)
                    del candidates[name]
                    changed = True
    least_fixpoint()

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
    # BH26-8: dict/set literals, literal arithmetic (``2 ** 0``),
    # f-strings of literal parts, and literal subscripts fold too,
    # so ``{'a': 1} == {'a': 1} or pack`` decides its chain.
    evaluated = _const_eval(node, _depth=_depth)
    if evaluated is _NO_CONST or evaluated is _RAISES:
        return _NO_CONST
    if isinstance(
        evaluated,
        (
            int,
            float,
            complex,
            str,
            bytes,
            bytearray,
            bool,
            tuple,
            list,
            set,
            frozenset,
            dict,
            range,
            type(None),
        ),
    ):
        return evaluated
    return _NO_CONST


_NO_CONST = object()
_RAISES = object()


def _untag_const(value: object) -> object:
    if isinstance(value, tuple) and len(value) == 2 and value[0] in (ast.Tuple, ast.List):
        elements = [_untag_const(elt) for elt in value[1]]
        return tuple(elements) if value[0] is ast.Tuple else elements
    return value


_CONST_ERRORS = (
    TypeError,
    ValueError,
    ZeroDivisionError,
    OverflowError,
    IndexError,
    KeyError,
    AttributeError,
    StopIteration,
)
_SAFE_METHODS = frozenset(
    {
        "join",
        "upper",
        "lower",
        "title",
        "capitalize",
        "casefold",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "rsplit",
        "replace",
        "startswith",
        "endswith",
        "find",
        "rfind",
        "index",
        "rindex",
        "count",
        "format",
        "keys",
        "values",
        "items",
        "copy",
        "get",
        "bit_length",
        "is_integer",
        "isdigit",
        "isalpha",
        "isalnum",
        "isspace",
        "islower",
        "isupper",
        "zfill",
        "center",
        "ljust",
        "rjust",
        "partition",
        "rpartition",
        "removeprefix",
        "removesuffix",
        "encode",
        "decode",
        "hex",
        "pop",
        "real",
        "imag",
        "conjugate",
    }
)
_SAFE_BUILTINS = {
    "all": all,
    "any": any,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "len": len,
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "str": str,
    "bytes": bytes,
    "bytearray": bytearray,
    "chr": chr,
    "ord": ord,
    "hex": hex,
    "oct": oct,
    "bin": bin,
    "repr": repr,
    "ascii": ascii,
    "sorted": sorted,
    "list": list,
    "tuple": tuple,
    "set": set,
    "frozenset": frozenset,
    "dict": dict,
    "range": range,
    "iter": iter,
    "reversed": reversed,
    "round": round,
    "divmod": divmod,
    "pow": pow,
    "next": next,
}
_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitAnd: operator.and_,
    ast.BitXor: operator.xor,
    ast.MatMult: operator.matmul,
}
_CMP_OPS: dict[type, Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: operator.contains,
    ast.NotIn: lambda a, b: a not in b,
}


def _const_bounded(value: object) -> bool:
    if isinstance(value, int) and not isinstance(value, bool):
        return value.bit_length() <= 4096
    if isinstance(value, (str, bytes, bytearray, list, tuple, set, frozenset, dict)):
        return len(value) <= 10000
    return True


def _const_truth_value(value: object) -> bool | None:
    if value is _NO_CONST or value is _RAISES or not _const_bounded(value):
        return None
    if isinstance(
        value,
        (
            int,
            float,
            complex,
            str,
            bytes,
            bytearray,
            bool,
            tuple,
            list,
            set,
            frozenset,
            dict,
            range,
            type(None),
        ),
    ):
        return bool(value)
    return None


def _const_eval(node: ast.AST, unbound: Any = None, _depth: int = 0) -> object:
    """Evaluate a literal expression, or ``_NO_CONST``/``_RAISES``.

    BH26-8 third ring: builtin calls on literal arguments
    (``all([])``, ``sum([])``, ``range(1)``, ``str(0)``), dict/set
    equality, ``2 ** 0``, and f-strings of literal parts decide a
    guard chain exactly like a bare constant. Builtin names fold
    only when ``unbound`` proves the name is the builtin (a
    shadowed ``all`` must not fold); literal-receiver methods fold
    without a name question. Every result is size-bounded so a
    guard cannot make the gate allocate.
    """
    if _depth > 60:
        return _NO_CONST
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        values = []
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                return _NO_CONST
            value = _const_eval(elt, unbound, _depth + 1)
            if value is _NO_CONST or value is _RAISES:
                return value
            values.append(value)
        try:
            result: object = (
                tuple(values)
                if isinstance(node, ast.Tuple)
                else list(values)
                if isinstance(node, ast.List)
                else set(values)
            )
        except TypeError:
            return _RAISES
        return result if _const_bounded(result) else _NO_CONST
    if isinstance(node, ast.Dict):
        mapping: dict[object, object] = {}
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                return _NO_CONST
            key = _const_eval(key_node, unbound, _depth + 1)
            value = _const_eval(value_node, unbound, _depth + 1)
            if key is _NO_CONST or value is _NO_CONST:
                return _NO_CONST
            if key is _RAISES or value is _RAISES:
                return _RAISES
            try:
                mapping[key] = value
            except TypeError:
                return _RAISES
        return mapping if _const_bounded(mapping) else _NO_CONST
    if isinstance(node, ast.UnaryOp):
        operand = _const_eval(node.operand, unbound, _depth + 1)
        if operand is _NO_CONST or operand is _RAISES:
            return operand
        try:
            if isinstance(node.op, ast.Not):
                return not operand
            if isinstance(node.op, ast.USub):
                result = -operand  # type: ignore[operator]
            elif isinstance(node.op, ast.UAdd):
                result = +operand  # type: ignore[operator]
            elif isinstance(node.op, ast.Invert):
                result = ~operand  # type: ignore[operator]
            else:
                return _NO_CONST
        except TypeError:
            return _RAISES
        return result if _const_bounded(result) else _NO_CONST
    if isinstance(node, ast.BinOp):
        left = _const_eval(node.left, unbound, _depth + 1)
        right = _const_eval(node.right, unbound, _depth + 1)
        if left is _NO_CONST or right is _NO_CONST:
            return _NO_CONST
        if left is _RAISES or right is _RAISES:
            return _RAISES
        # Bound allocation before computing (``'a' * 10**9``).
        if isinstance(node.op, ast.Pow) and isinstance(right, int) and abs(right) > 128:
            return _NO_CONST
        if (
            isinstance(node.op, (ast.LShift, ast.RShift))
            and isinstance(right, int)
            and right > 4096
        ):
            return _NO_CONST
        if isinstance(node.op, ast.Mult):
            for seq, count in ((left, right), (right, left)):
                if (
                    isinstance(seq, (str, bytes, bytearray, list, tuple))
                    and isinstance(count, int)
                    and count > 0
                    and len(seq) * count > 10000
                ):
                    return _NO_CONST
        func = _BIN_OPS.get(type(node.op))
        if func is None:
            return _NO_CONST
        try:
            result = func(left, right)
        except _CONST_ERRORS:
            return _RAISES
        return result if _const_bounded(result) else _NO_CONST
    if isinstance(node, ast.BoolOp):
        result = _NO_CONST
        for value_node in node.values:
            result = _const_eval(value_node, unbound, _depth + 1)
            if result is _NO_CONST or result is _RAISES:
                return result
            if isinstance(node.op, ast.Or) and result:
                return result
            if isinstance(node.op, ast.And) and not result:
                return result
        return result
    if isinstance(node, ast.IfExp):
        test = _const_eval(node.test, unbound, _depth + 1)
        if test is _NO_CONST or test is _RAISES:
            return test
        return _const_eval(node.body if test else node.orelse, unbound, _depth + 1)
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        values = []
        for operand in operands:
            value = _const_eval(operand, unbound, _depth + 1)
            if value is _NO_CONST or value is _RAISES:
                return value
            values.append(value)
        for position, op in enumerate(node.ops):
            left, right = values[position], values[position + 1]
            if isinstance(op, (ast.Is, ast.IsNot)):
                if (
                    left is None
                    or right is None
                    or isinstance(left, bool)
                    or isinstance(right, bool)
                ):
                    held = left is right
                elif type(left) is not type(right):
                    held = False
                else:
                    return _NO_CONST
                if isinstance(op, ast.IsNot):
                    held = not held
            else:
                func = _CMP_OPS.get(type(op))
                if func is None:
                    return _NO_CONST
                try:
                    held = func(left, right)
                except _CONST_ERRORS:
                    return _RAISES
            if not held:
                return False
        return True
    if isinstance(node, ast.Subscript):
        value = _const_eval(node.value, unbound, _depth + 1)
        if value is _NO_CONST or value is _RAISES:
            return value
        if isinstance(node.slice, ast.Slice):
            bounds: list[object] = []
            for part in (node.slice.lower, node.slice.upper, node.slice.step):
                if part is None:
                    bounds.append(None)
                    continue
                bound = _const_eval(part, unbound, _depth + 1)
                if bound is _NO_CONST or bound is _RAISES:
                    return bound
                bounds.append(bound)
            index: object = slice(*bounds)
        else:
            index = _const_eval(node.slice, unbound, _depth + 1)
            if index is _NO_CONST or index is _RAISES:
                return index
        try:
            result = value[index]  # type: ignore[index]
        except _CONST_ERRORS:
            return _RAISES
        return result if _const_bounded(result) else _NO_CONST
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value_node in node.values:
            if isinstance(value_node, ast.Constant):
                parts.append(str(value_node.value))
                continue
            if not isinstance(value_node, ast.FormattedValue):
                return _NO_CONST
            inner = _const_eval(value_node.value, unbound, _depth + 1)
            if inner is _NO_CONST or inner is _RAISES:
                return inner
            spec = ""
            if value_node.format_spec is not None:
                spec_value = _const_eval(value_node.format_spec, unbound, _depth + 1)
                if not isinstance(spec_value, str):
                    return _NO_CONST
                spec = spec_value
            try:
                if value_node.conversion == 114:
                    inner = repr(inner)
                elif value_node.conversion == 97:
                    inner = ascii(inner)
                parts.append(format(inner, spec))
            except _CONST_ERRORS:
                return _RAISES
        joined = "".join(parts)
        return joined if len(joined) <= 10000 else _NO_CONST
    if isinstance(node, ast.Attribute):
        value = _const_eval(node.value, unbound, _depth + 1)
        if value is _NO_CONST or value is _RAISES:
            return value
        # ``None.missing`` raises; an existing attribute's value is
        # not a literal we need beyond that distinction.
        return _NO_CONST if hasattr(value, node.attr) else _RAISES
    if isinstance(node, ast.Starred):
        return _const_eval(node.value, unbound, _depth + 1)
    if isinstance(node, ast.NamedExpr):
        return _const_eval(node.value, unbound, _depth + 1)
    if isinstance(node, ast.Call):
        args: list[object] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                return _NO_CONST
            value = _const_eval(arg, unbound, _depth + 1)
            if value is _NO_CONST or value is _RAISES:
                return value
            args.append(value)
        kwargs: dict[str, object] = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                return _NO_CONST
            kw_value = _const_eval(keyword.value, unbound, _depth + 1)
            if kw_value is _NO_CONST or kw_value is _RAISES:
                return kw_value
            kwargs[keyword.arg] = kw_value
        call_target: Any = None
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_BUILTINS:
            if unbound is None or not unbound(node.func.id):
                return _NO_CONST
            call_target = _SAFE_BUILTINS[node.func.id]
            # Guard bulk construction / iteration over huge ranges.
            if (
                node.func.id in {"bytes", "bytearray"}
                and args
                and isinstance(args[0], int)
                and args[0] > 10000
            ):
                return _NO_CONST
            if node.func.id in {
                "sum",
                "min",
                "max",
                "all",
                "any",
                "sorted",
                "list",
                "tuple",
                "set",
                "frozenset",
            }:
                for arg_value in args:
                    if isinstance(arg_value, range) and len(arg_value) > 10000:
                        return _NO_CONST
            if (
                node.func.id == "pow"
                and len(args) >= 2
                and isinstance(args[1], int)
                and abs(args[1]) > 128
            ):
                return _NO_CONST
        elif isinstance(node.func, ast.Attribute) and node.func.attr in _SAFE_METHODS:
            receiver = _const_eval(node.func.value, unbound, _depth + 1)
            if receiver is _NO_CONST or receiver is _RAISES:
                return receiver
            if not hasattr(receiver, node.func.attr):
                return _RAISES
            call_target = getattr(receiver, node.func.attr)
        else:
            return _NO_CONST
        try:
            result = call_target(*args, **kwargs)
        except _CONST_ERRORS:
            return _RAISES
        return result if _const_bounded(result) else _NO_CONST
    return _NO_CONST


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
    if isinstance(node, (ast.Lambda, ast.GeneratorExp)):
        return True  # a function/generator object is always truthy
    evaluated = _const_eval(node, _depth=_depth)
    truth = _const_truth_value(evaluated)
    if truth is not None:
        return truth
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
    resolver: Any = None,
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
        # BH27-1: a name bound once at module level to a literal
        # (or a plain reference such as ``Err = KeyError``) carries
        # its resolved value, so flipping the literal changes the
        # fingerprint while a rename to an unproven name still
        # abstracts to ``N`` (the stated rename exemption).
        resolved = resolver(node) if resolver is not None else None
        if resolved is not None:
            return f"{node.id}={resolved}" if exact_names else f"N={resolved}"
        return node.id if exact_names else "N"
    if isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)) and resolver is not None:
        # BH28-2: attribute/subscript literals (``C.FLAG``,
        # ``CFG['on']``, a cross-file ``constants.FLAG``) carry
        # their resolved value like a literal-bound name.
        resolved_attr = resolver(node)
        if resolved_attr is not None:
            return f"{type(node).__name__}={resolved_attr}"
    if isinstance(node, ast.MatchClass):
        # BH27-8: the pattern class is identity, not a rename:
        # ``case int()`` widened to ``case object()`` masks every
        # later case. Captures inside still abstract.
        cls = _shape(
            node.cls,
            exact_names=True,
            exact_consts=exact_consts,
            resolver=resolver,
            _depth=_depth + 1,
        )
        patterns = ",".join(
            _shape(
                item,
                exact_names=exact_names,
                exact_consts=exact_consts,
                resolver=resolver,
                _depth=_depth + 1,
            )
            for item in node.patterns
        )
        kwd = ",".join(
            attr
            + "="
            + _shape(
                item,
                exact_names=exact_names,
                exact_consts=exact_consts,
                resolver=resolver,
                _depth=_depth + 1,
            )
            for attr, item in zip(node.kwd_attrs, node.kwd_patterns, strict=True)
        )
        return f"MatchClass({cls};{patterns};{kwd})"
    if isinstance(node, ast.MatchValue):
        return (
            "MatchValue("
            + _shape(
                node.value,
                exact_names=True,
                exact_consts=True,
                resolver=resolver,
                _depth=_depth + 1,
            )
            + ")"
        )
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
                _shape(
                    item,
                    exact_names=exact_names,
                    exact_consts=exact_consts,
                    resolver=resolver,
                    _depth=_depth + 1,
                )
                if isinstance(item, ast.AST)
                else repr(item)
                for item in value
            )
            parts.append(f"{field_name}=[{rendered}]")
        elif isinstance(value, ast.AST):
            rendered = _shape(
                value,
                exact_names=exact_names,
                exact_consts=exact_consts,
                resolver=resolver,
                _depth=_depth + 1,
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


def _scope_rebound(scope: _Scope, name: str, use_line: int) -> bool:
    line = scope.rebound_lines.get(name)
    return line is not None and line <= use_line


def _module_of_name(chain: list[_Scope] | None, name: str, use_line: int) -> str | None:
    """Module a name is proven to denote, ``""`` if bound to
    something else, or None if unbound in every scope (BH26-4)."""
    if chain is None:
        return None
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        bindings = scope.module_bindings.get(name)
        if bindings:
            rebound = scope.rebound_lines.get(name)
            prior = [(line, module) for line, module in bindings if line <= use_line]
            if prior:
                line, module = max(prior)
                if rebound is not None and line < rebound <= use_line:
                    return ""
                return module
            if rebound is not None and rebound <= use_line:
                return ""
            return min(bindings)[1]
        if _scope_rebound(scope, name, use_line) or name in scope.bound_other:
            return ""
        if scope.star_other:
            return ""
    return None


def _proof_valid(scope: _Scope, name: str, use_line: int, lines: list[int]) -> bool:
    """Alias proof at a use, defeated by an intervening rebind."""
    if not lines:
        return False
    prior = [line for line in lines if line <= use_line]
    rebinds = scope.rebound_all.get(name)
    if rebinds is None:
        rebound = scope.rebound_lines.get(name)
        rebinds = [rebound] if rebound is not None else []
    if prior:
        return not any(max(prior) < rebound <= use_line for rebound in rebinds)
    rebound = scope.rebound_lines.get(name)
    return rebound is None or rebound > use_line


def _from_import(chain: list[_Scope] | None, name: str) -> tuple[str, str] | None:
    """Absolute from-import a name is proven to denote, if any."""
    if chain is None:
        return None
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        if name in scope.from_imports:
            return scope.from_imports[name]
        if name in scope.bound_other or scope.star_other:
            return None
    return None


def _module_ref(node: ast.AST, chain: list[_Scope] | None) -> str | None:
    """Proven module denoted by an expression, or None (BH26-4).

    Covers import aliases, ``__import__('sys')``, and
    ``sys.modules['sys']`` spellings.
    """
    if isinstance(node, ast.Name):
        module = _module_of_name(chain, node.id, getattr(node, "lineno", 0))
        if module:
            return module
        if module is None and node.id in {
            "sys",
            "os",
            "itertools",
            "contextlib",
            "functools",
            "importlib",
            "operator",
            "types",
            "builtins",
            "asyncio",
        }:
            return node.id  # unbound: the attribute access raises
        return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "__import__"
    ):
        if node.args:
            value = _const_eval(node.args[0])
            if isinstance(value, str):
                return value.split(".")[0]
        return None
    if isinstance(node, ast.Subscript):
        value = _const_eval(node.slice)
        if (
            isinstance(value, str)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "modules"
        ):
            return value.split(".")[0]
    if isinstance(node, ast.NamedExpr):
        return _module_ref(node.value, chain)
    if isinstance(node, ast.Call) and node.args:
        # BH27-4: ``importlib.import_module('sys').exit()`` and the
        # from-import spelling denote the named module.
        func = node.func
        is_import_module = (
            isinstance(func, ast.Attribute)
            and func.attr == "import_module"
            and _module_ref(func.value, chain) == "importlib"
        ) or (
            isinstance(func, ast.Name)
            and _from_import(chain, func.id) == ("importlib", "import_module")
        )
        if is_import_module:
            value = _const_eval(node.args[0])
            if isinstance(value, str):
                return value.split(".")[0]
    return None


_EXIT_ATTRS = {
    ("sys", "exit"),
    ("os", "_exit"),
    ("os", "abort"),
    ("builtins", "exit"),
    ("builtins", "quit"),
}


def _resolve_str_const(node: ast.AST, chain: list[_Scope] | None, _depth: int = 0) -> str | None:
    """Literal string a name/expression is proven to denote (BH28-5)."""
    if _depth > 12:
        return None
    value = _const_eval(node)
    if isinstance(value, str):
        return value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _resolve_str_const(node.left, chain, _depth + 1)
        right = _resolve_str_const(node.right, chain, _depth + 1)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.IfExp):
        body = _resolve_str_const(node.body, chain, _depth + 1)
        orelse = _resolve_str_const(node.orelse, chain, _depth + 1)
        return body if body is not None and body == orelse else None
    if isinstance(node, ast.Name) and chain is not None:
        use_line = getattr(node, "lineno", 0)
        for index in range(len(chain) - 1, -1, -1):
            scope = chain[index]
            if scope.kind == "class" and index != len(chain) - 1:
                continue
            aliases = [
                (line, alias_value)
                for line, alias_value in scope.alias_values.get(node.id, [])
                if line <= use_line
            ]
            if aliases:
                line, alias_value = max(aliases, key=lambda item: item[0])
                if any(
                    line < rebound <= use_line for rebound in scope.rebound_all.get(node.id, [])
                ):
                    return None
                return _resolve_str_const(alias_value, chain[: index + 1], _depth + 1)
            if node.id in scope.bound_other or scope.star_other:
                return None
    return None


def _resolve_code_const(
    node: ast.AST, chain: list[_Scope] | None, _depth: int = 0
) -> tuple[str, str | None] | None:
    """Literal program ``(source, mode)`` an expression denotes.

    ``mode`` is None for a plain string (the exec/eval spelling
    decides) and the ``compile`` mode otherwise.

    BH29-6: ``exec(compile('raise SystemExit', '<s>', 'exec'))``
    is the same literal program as ``exec('raise SystemExit')``
    one wrapper out; a name aliasing either form resolves too.
    """
    if _depth > 12:
        return None
    code = _resolve_str_const(node, chain, _depth)
    if code is not None:
        return code, None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compile"
        and node.args
        and (chain is None or _is_unbound_builtin(chain, "compile"))
    ):
        source = _resolve_str_const(node.args[0], chain, _depth + 1)
        if source is None:
            raw = _const_eval(node.args[0])
            if isinstance(raw, bytes):
                try:
                    source = raw.decode("utf-8")
                except UnicodeDecodeError:
                    return None
        if source is None:
            return None
        mode = "exec"
        mode_node = node.args[2] if len(node.args) >= 3 else None
        for keyword in node.keywords:
            if keyword.arg == "mode":
                mode_node = keyword.value
        if mode_node is not None:
            resolved_mode = _resolve_str_const(mode_node, chain, _depth + 1)
            if resolved_mode is None:
                return None
            mode = resolved_mode
        return source, mode
    if isinstance(node, ast.Name) and chain is not None:
        use_line = getattr(node, "lineno", 0)
        for index in range(len(chain) - 1, -1, -1):
            scope = chain[index]
            if scope.kind == "class" and index != len(chain) - 1:
                continue
            aliases = [
                (line, value)
                for line, value in scope.alias_values.get(node.id, [])
                if line <= use_line
            ]
            if aliases:
                line, value = max(aliases, key=lambda item: item[0])
                if any(
                    line < rebound <= use_line for rebound in scope.rebound_all.get(node.id, [])
                ):
                    return None
                return _resolve_code_const(value, chain[: index + 1], _depth + 1)
            if node.id in scope.bound_other or scope.star_other:
                return None
    return None


def _attr_alias_value(
    owner: str, attr: str, chain: list[_Scope] | None, use_line: int
) -> tuple[ast.expr, list[_Scope]] | None:
    """Latest attribute-alias value for ``owner.attr`` (BH28-5)."""
    if chain is None:
        return None
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        aliases = [
            (line, value)
            for line, value in scope.attr_aliases.get((owner, attr), [])
            if line <= use_line
        ]
        if aliases:
            line, value = max(aliases, key=lambda item: item[0])
            if any(line < rebound <= use_line for rebound in scope.rebound_all.get(owner, [])):
                return None
            return value, chain[: index + 1]
    return None


def _container_element(
    name: str,
    key: object,
    chain: list[_Scope] | None,
    use_line: int,
    _depth: int = 0,
) -> tuple[ast.expr, list[_Scope]] | None:
    """Element proven at ``name[key]`` after mutations (BH28-5).

    Starts from the latest assignment alias (a container literal
    or another container name) and applies append/insert/extend/
    setitem/update/setdefault mutations in line order. An
    unknown mutation clears what it may have changed; a later
    exact ``setitem`` re-establishes its key.
    """
    if chain is None or _depth > 12 or not isinstance(key, (str, int)) or isinstance(key, bool):
        return None
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        aliases = [
            (line, value) for line, value in scope.alias_values.get(name, []) if line <= use_line
        ]
        mutations = sorted(
            (
                mutation
                for mutation in scope.container_mutations.get(name, [])
                if mutation[0] <= use_line
            ),
            key=lambda mutation: mutation[0],
        )
        if not aliases and not mutations:
            if name in scope.bound_other or scope.star_other:
                return None
            continue
        prefix = chain[: index + 1]
        elements: dict[object, ast.expr] = {}
        known_length: int | None = None
        last: ast.expr | None = None
        unknown = True
        initial_line = -1
        if aliases:
            initial_line, initial = max(aliases, key=lambda item: item[0])
            extend_lines = {m[0] for m in mutations if m[1] == "extend"}
            if any(
                initial_line < rebound <= use_line and rebound not in extend_lines
                for rebound in scope.rebound_all.get(name, [])
            ):
                return None
            if isinstance(initial, ast.Name):
                return _container_element(initial.id, key, prefix, use_line, _depth + 1)
            if (
                isinstance(initial, ast.Call)
                and isinstance(initial.func, ast.Name)
                and initial.func.id in {"list", "tuple"}
                and initial.args
            ):
                initial = initial.args[0]
            if isinstance(initial, (ast.List, ast.Tuple)):
                if not any(isinstance(elt, ast.Starred) for elt in initial.elts):
                    elements = dict(enumerate(initial.elts))
                    known_length = len(initial.elts)
                    unknown = False
            elif isinstance(initial, ast.Dict):
                unknown = False
                for key_node, value_node in zip(initial.keys, initial.values, strict=True):
                    if key_node is None:
                        unknown = True
                        continue
                    folded = _const_eval(key_node)
                    if isinstance(folded, (str, int)) and not isinstance(folded, bool):
                        elements[folded] = value_node
        for line, kind, mutation_key, value in mutations:
            if line <= initial_line:
                continue
            if kind == "setitem" and mutation_key is not None and value is not None:
                elements[mutation_key] = value
                if isinstance(mutation_key, int) and known_length is not None:
                    known_length = max(known_length, mutation_key + 1)
            elif kind == "append" and value is not None:
                if known_length is not None:
                    elements[known_length] = value
                    known_length += 1
                last = value
            elif kind == "insert" and value is not None:
                if type(mutation_key) is int and known_length is not None:
                    position = (
                        mutation_key if mutation_key >= 0 else max(0, known_length + mutation_key)
                    )
                    elements = {
                        (
                            position_key + 1
                            if type(position_key) is int and position_key >= position
                            else position_key
                        ): element
                        for position_key, element in elements.items()
                    }
                    elements[position] = value
                    known_length += 1
                else:
                    elements.clear()
                    known_length = None
                    last = None
                    unknown = True
            elif kind == "extend" and value is not None:
                if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in value.elts:
                        if known_length is not None:
                            elements[known_length] = elt
                            known_length += 1
                        last = elt
                elif isinstance(value, ast.Dict):
                    for key_node, value_node in zip(value.keys, value.values, strict=True):
                        if key_node is None:
                            unknown = True
                            continue
                        folded = _const_eval(key_node)
                        if isinstance(folded, (str, int)) and not isinstance(folded, bool):
                            elements[folded] = value_node
                else:
                    elements.clear()
                    known_length = None
                    last = None
                    unknown = True
            elif kind == "setdefault" and mutation_key is not None and value is not None:
                if mutation_key not in elements and not unknown:
                    elements[mutation_key] = value
            elif kind == "delitem" and mutation_key is not None:
                elements.pop(mutation_key, None)
                if type(mutation_key) is int:
                    elements = {
                        element_key: element
                        for element_key, element in elements.items()
                        if type(element_key) is not int
                    }
                    known_length = None
                    last = None
            else:
                elements.clear()
                known_length = None
                last = None
                unknown = True
        lookup = key
        if type(lookup) is int and lookup < 0:
            if known_length is not None:
                lookup = known_length + lookup
            elif lookup == -1 and last is not None:
                return last, prefix
        element = elements.get(lookup)
        return (element, prefix) if element is not None else None
    return None


def _is_async_terminator_callable(
    node: ast.AST, chain: list[_Scope] | None, _depth: int = 0
) -> bool:
    """True when awaiting a call to ``node`` never falls through."""
    if _depth > 24 or not isinstance(node, ast.Name) or chain is None:
        return False
    use_line = getattr(node, "lineno", 0)
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        if node.id in scope.async_terminating_names and _proof_valid(
            scope, node.id, use_line, scope.async_terminating_lines.get(node.id, [])
        ):
            return True
        aliases = [
            (line, value) for line, value in scope.alias_values.get(node.id, []) if line <= use_line
        ]
        if aliases:
            line, value = max(aliases, key=lambda item: item[0])
            if any(line < rebound <= use_line for rebound in scope.rebound_all.get(node.id, [])):
                return False
            return _is_async_terminator_callable(value, chain[: index + 1], _depth + 1)
        if node.id in scope.bound_other or scope.star_other:
            return False
    return False


def _enter_terminating(node: ast.AST, chain: list[_Scope] | None) -> bool:
    """True when entering ``node`` as a context manager raises."""
    if not isinstance(node, ast.Call) or chain is None:
        return False
    func = node.func
    if not isinstance(func, ast.Name):
        return False
    for index in range(len(chain) - 1, -1, -1):
        scope = chain[index]
        if scope.kind == "class" and index != len(chain) - 1:
            continue
        if func.id in scope.class_enter_terminating_names:
            return True
        if func.id in scope.bound_other or scope.star_other:
            return False
    return False


def _is_terminator_callable(node: ast.AST, chain: list[_Scope] | None, _depth: int = 0) -> bool:
    """True when calling ``node`` provably never falls through.

    BH27-4: exit/terminating callables reached through assignment
    aliases (``e = sys.exit; e()``, ``h = g; h()``), container
    extraction (``[sys.exit][0]()``, ``{'e': sys.exit}['e']()``),
    namespace dicts (``vars(sys)['exit']()``,
    ``sys.__dict__['exit']()``), ``importlib`` module references,
    walrus bindings, ``functools.partial`` wrapping, raising
    lambdas, and classes whose ``__init__`` always raises. An
    intervening rebinding defeats an alias proof; unknown
    callables stay unproven.
    """
    if _depth > 24:
        return False
    use_line = getattr(node, "lineno", 0)
    if isinstance(node, ast.Name):
        if chain is not None:
            for index in range(len(chain) - 1, -1, -1):
                scope = chain[index]
                if scope.kind == "class" and index != len(chain) - 1:
                    continue
                for names, lines_map in (
                    (scope.exit_names, scope.exit_lines),
                    (scope.terminating_names, scope.terminating_lines),
                    (scope.class_terminating_names, scope.class_terminating_lines),
                ):
                    if node.id in names and _proof_valid(
                        scope, node.id, use_line, lines_map.get(node.id, [])
                    ):
                        return True
                aliases = [
                    (line, value)
                    for line, value in scope.alias_values.get(node.id, [])
                    if line <= use_line
                ]
                if aliases:
                    line, value = max(aliases, key=lambda item: item[0])
                    if any(
                        line < rebound <= use_line for rebound in scope.rebound_all.get(node.id, [])
                    ):
                        return False
                    # The alias value resolved in its defining
                    # scope chain, not the use site's inner scopes.
                    return _is_terminator_callable(value, chain[: index + 1], _depth + 1)
                if (
                    node.id in scope.bound_other
                    or node.id in scope.tc_names
                    or node.id in scope.typing_modules
                    or scope.star_other
                ):
                    return False
        return node.id in {"exit", "quit"}
    if isinstance(node, ast.Attribute):
        module = _module_ref(node.value, chain)
        if module is not None and (module, node.attr) in _EXIT_ATTRS:
            return True
        if node.attr == "__call__":
            return _is_terminator_callable(node.value, chain, _depth + 1)
        # BH28-5: attribute aliases and raising methods.
        owner = node.value
        owner_name = owner.id if isinstance(owner, ast.Name) else None
        if owner_name is None and isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name):
            owner_name = owner.func.id
        if owner_name is not None and chain is not None:
            for scope in chain:
                if (owner_name, node.attr) in scope.class_method_terminating:
                    return True
            resolved = _attr_alias_value(owner_name, node.attr, chain, use_line)
            if resolved is not None:
                value, prefix = resolved
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Name)
                    and value.func.id in {"staticmethod", "classmethod"}
                    and value.args
                ):
                    value = value.args[0]
                return _is_terminator_callable(value, prefix, _depth + 1)
            if owner_name in {"self", "cls"}:
                # ``self.e`` where some class in scope bound
                # ``e``: only when every such binding terminates.
                verdicts = []
                for scope in chain:
                    for (alias_owner, alias_attr), aliases in scope.attr_aliases.items():
                        if alias_attr != node.attr or alias_owner in {"self", "cls"}:
                            continue
                        prior = [item for item in aliases if item[0] <= use_line]
                        if prior:
                            verdicts.append(
                                _is_terminator_callable(
                                    max(prior, key=lambda item: item[0])[1], chain, _depth + 1
                                )
                            )
                return bool(verdicts) and all(verdicts)
        return False
    if isinstance(node, ast.BoolOp):
        # ``(None or sys.exit)()`` / ``(sys.exit and sys.exit)()``:
        # the selected operand is a terminator when every operand
        # that could be selected is one, or literal truthiness
        # decides the selection before an unknown operand.
        for value in node.values:
            truth = _literal_truth(value)
            if isinstance(node.op, ast.Or):
                if truth is False:
                    continue
                return _is_terminator_callable(value, chain, _depth + 1)
            if truth is True:
                continue
            if truth is False:
                return False
            return _is_terminator_callable(value, chain, _depth + 1) and all(
                _is_terminator_callable(rest, chain, _depth + 1)
                for rest in node.values[node.values.index(value) + 1 :]
            )
        return (
            isinstance(node.op, ast.And)
            and bool(node.values)
            and all(_is_terminator_callable(value, chain, _depth + 1) for value in node.values)
        )
    if isinstance(node, ast.NamedExpr):
        return _is_terminator_callable(node.value, chain, _depth + 1)
    if isinstance(node, ast.Lambda):
        called_params = {
            child.func.id
            for child in ast.walk(node.body)
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
        }
        if called_params & set(_param_names(node.args)):
            return False
        return _provably_raises(node.body, chain, _depth + 1)
    if isinstance(node, ast.IfExp):
        return _is_terminator_callable(node.body, chain, _depth + 1) and _is_terminator_callable(
            node.orelse, chain, _depth + 1
        )
    if isinstance(node, ast.Subscript):
        container = node.value
        # vars(sys)['exit'] / sys.__dict__['exit']
        attr = _const_eval(node.slice)
        if isinstance(attr, str):
            module = None
            if isinstance(container, ast.Attribute) and container.attr == "__dict__":
                module = _module_ref(container.value, chain)
            elif (
                isinstance(container, ast.Call)
                and isinstance(container.func, ast.Name)
                and container.func.id == "vars"
                and len(container.args) == 1
                and (chain is None or _is_unbound_builtin(chain, "vars"))
            ):
                module = _module_ref(container.args[0], chain)
            if module is not None and (module, attr) in _EXIT_ATTRS:
                return True
            # BH28-5: ``globals()['__builtins__']['exec']`` and
            # ``__builtins__['exec']`` reach the builtin exec.
            if attr in {"exec", "eval", "exit", "quit"} and (
                (isinstance(container, ast.Name) and container.id == "__builtins__")
                or (
                    isinstance(container, ast.Subscript)
                    and _const_eval(container.slice) == "__builtins__"
                )
            ):
                return True
        # BH28-5: container mutation (``lst.append(sys.exit)``,
        # ``d['e'] = sys.exit``) then extraction.
        if isinstance(container, ast.Name):
            key = _const_eval(node.slice)
            if isinstance(key, (str, int)) and not isinstance(key, bool):
                element = _container_element(container.id, key, chain, use_line)
                if element is not None:
                    value, prefix = element
                    return _is_terminator_callable(value, prefix, _depth + 1)
        # ``list(reversed([sys.exit]))[0]`` / ``sorted([...])[0]``:
        # unwrap one container-constructor layer.
        if (
            isinstance(container, ast.Call)
            and isinstance(container.func, ast.Name)
            and container.func.id in {"list", "tuple", "set", "frozenset", "sorted", "reversed"}
            and container.args
            and (chain is None or _is_unbound_builtin(chain, container.func.id))
        ):
            inner = container.args[0]
            if container.func.id == "reversed" and isinstance(inner, (ast.List, ast.Tuple)):
                inner = ast.List(elts=list(reversed(inner.elts)), ctx=ast.Load())
            synthetic = ast.Subscript(value=inner, slice=node.slice, ctx=ast.Load())
            synthetic.lineno = use_line
            return _is_terminator_callable(synthetic, chain, _depth + 1)
        if isinstance(container, ast.Attribute) and isinstance(container.value, ast.Name):
            resolved = _attr_alias_value(container.value.id, container.attr, chain, use_line)
            if resolved is not None:
                value, prefix = resolved
                synthetic = ast.Subscript(value=value, slice=node.slice, ctx=ast.Load())
                synthetic.lineno = use_line
                return _is_terminator_callable(synthetic, prefix, _depth + 1)
        # Container literal extraction, including through an
        # assignment alias of the container itself.
        if isinstance(container, ast.Name) and chain is not None:
            for index in range(len(chain) - 1, -1, -1):
                scope = chain[index]
                if scope.kind == "class" and index != len(chain) - 1:
                    continue
                aliases = [
                    (line, value)
                    for line, value in scope.alias_values.get(container.id, [])
                    if line <= use_line
                ]
                if aliases:
                    line, value = max(aliases, key=lambda item: item[0])
                    if any(
                        line < rebound <= use_line
                        for rebound in scope.rebound_all.get(container.id, [])
                    ):
                        return False
                    container = value
                    chain = chain[: index + 1]
                    break
                if container.id in scope.bound_other or scope.star_other:
                    break
        if isinstance(container, (ast.List, ast.Tuple)):
            index_value = _const_number(node.slice)
            if type(index_value) is int and -len(container.elts) <= index_value < len(
                container.elts
            ):
                return _is_terminator_callable(container.elts[index_value], chain, _depth + 1)
            return bool(container.elts) and all(
                _is_terminator_callable(elt, chain, _depth + 1)
                for elt in container.elts
                if not isinstance(elt, ast.Starred)
            )
        if isinstance(container, ast.Dict):
            key = _const_eval(node.slice)
            matched = [
                value
                for key_node, value in zip(container.keys, container.values, strict=True)
                if key_node is not None and _const_eval(key_node) == key
            ]
            if matched:
                return _is_terminator_callable(matched[-1], chain, _depth + 1)
            return bool(container.values) and all(
                _is_terminator_callable(value, chain, _depth + 1) for value in container.values
            )
        return False
    if isinstance(node, ast.Call):
        func = node.func
        # BH29-6: ``{'e': sys.exit}.get('e')()`` -- dict.get
        # extraction, the sibling of subscript extraction above.
        # A known-absent key with no default extracts None, and
        # calling None raises, so that form terminates too.
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "get"
            and node.args
            and not node.keywords
        ):
            key = _const_eval(node.args[0])
            if isinstance(key, (str, int)) and not isinstance(key, bool):
                receiver = func.value
                default = node.args[1] if len(node.args) >= 2 else None
                if isinstance(receiver, ast.Dict):
                    matched = [
                        value
                        for key_node, value in zip(receiver.keys, receiver.values, strict=True)
                        if key_node is not None and _const_eval(key_node) == key
                    ]
                    if matched:
                        return _is_terminator_callable(matched[-1], chain, _depth + 1)
                    if any(key_node is None for key_node in receiver.keys):
                        return False
                    return default is None or _is_terminator_callable(default, chain, _depth + 1)
                if isinstance(receiver, ast.Name):
                    element = _container_element(receiver.id, key, chain, use_line)
                    if element is not None:
                        value, prefix = element
                        return _is_terminator_callable(value, prefix, _depth + 1)
                module = None
                if isinstance(receiver, ast.Attribute) and receiver.attr == "__dict__":
                    module = _module_ref(receiver.value, chain)
                elif (
                    isinstance(receiver, ast.Call)
                    and isinstance(receiver.func, ast.Name)
                    and receiver.func.id == "vars"
                    and len(receiver.args) == 1
                    and (chain is None or _is_unbound_builtin(chain, "vars"))
                ):
                    module = _module_ref(receiver.args[0], chain)
                if module is not None and isinstance(key, str):
                    return (module, key) in _EXIT_ATTRS
                if isinstance(receiver, ast.Attribute) and isinstance(receiver.value, ast.Name):
                    resolved = _attr_alias_value(receiver.value.id, receiver.attr, chain, use_line)
                    if resolved is not None:
                        value, prefix = resolved
                        synthetic_get = ast.Call(
                            func=ast.Attribute(value=value, attr="get", ctx=ast.Load()),
                            args=list(node.args),
                            keywords=[],
                        )
                        synthetic_get.lineno = use_line
                        return _is_terminator_callable(synthetic_get, prefix, _depth + 1)
        # functools.partial(sys.exit) / partial(g)
        is_partial = (
            isinstance(func, ast.Attribute)
            and func.attr == "partial"
            and _module_ref(func.value, chain) == "functools"
        ) or (
            isinstance(func, ast.Name) and _from_import(chain, func.id) == ("functools", "partial")
        )
        if is_partial and node.args:
            return _is_terminator_callable(node.args[0], chain, _depth + 1)
        # getattr(sys, 'exit') / getattr(sys, name) with a
        # literal-bound name (BH28-5).
        if (
            isinstance(func, ast.Name)
            and func.id == "getattr"
            and len(node.args) >= 2
            and (chain is None or _is_unbound_builtin(chain, "getattr"))
        ):
            attr = _resolve_str_const(node.args[1], chain)
            module = _module_ref(node.args[0], chain)
            if attr is not None and module is not None and (module, attr) in _EXIT_ATTRS:
                return True
            # getattr(C, 'e') where C.e is a terminator alias.
            if attr is not None and isinstance(node.args[0], ast.Name):
                resolved = _attr_alias_value(node.args[0].id, attr, chain, use_line)
                if resolved is not None:
                    value, prefix = resolved
                    return _is_terminator_callable(value, prefix, _depth + 1)
            return False
        # BH28-5: operator.attrgetter('exit')(sys),
        # operator.itemgetter('exit')(vars(sys)) / (0)([sys.exit]).
        if isinstance(func, ast.Call) and func.args:
            inner = func.func
            factory = None
            if isinstance(inner, ast.Attribute) and _module_ref(inner.value, chain) == "operator":
                factory = inner.attr
            elif isinstance(inner, ast.Name):
                imported = _from_import(chain, inner.id)
                if imported is not None and imported[0] == "operator":
                    factory = imported[1]
            if factory == "attrgetter" and node.args:
                attr = _resolve_str_const(func.args[0], chain)
                module = _module_ref(node.args[0], chain)
                if attr is not None and module is not None and (module, attr) in _EXIT_ATTRS:
                    return True
                if attr is not None and isinstance(node.args[0], ast.Name):
                    resolved = _attr_alias_value(node.args[0].id, attr, chain, use_line)
                    if resolved is not None:
                        value, prefix = resolved
                        return _is_terminator_callable(value, prefix, _depth + 1)
                return False
            if factory == "itemgetter" and node.args:
                key = _const_eval(func.args[0])
                if isinstance(key, (str, int)) and not isinstance(key, bool):
                    synthetic = ast.Subscript(
                        value=node.args[0], slice=ast.Constant(value=key), ctx=ast.Load()
                    )
                    synthetic.lineno = use_line
                    return _is_terminator_callable(synthetic, chain, _depth + 1)
                return False
        # BH28-5: next(iter([sys.exit])) extracts the element.
        if (
            isinstance(func, ast.Name)
            and func.id == "next"
            and node.args
            and (chain is None or _is_unbound_builtin(chain, "next"))
        ):
            iterable = node.args[0]
            if (
                isinstance(iterable, ast.Call)
                and isinstance(iterable.func, ast.Name)
                and iterable.func.id in {"iter", "reversed"}
                and iterable.args
            ):
                iterable = iterable.args[0]
            synthetic = ast.Subscript(value=iterable, slice=ast.Constant(value=0), ctx=ast.Load())
            synthetic.lineno = use_line
            return _is_terminator_callable(synthetic, chain, _depth + 1)
        # BH28-5: Boom() where Boom.__call__ always raises --
        # calling the instance never falls through.
        if isinstance(func, ast.Name) and chain is not None:
            for scope in chain:
                if func.id in scope.class_call_terminating_names:
                    return True
    return False


def _provably_raises(node: ast.AST, chain: list[_Scope] | None, _depth: int = 0) -> bool:
    """True when evaluating ``node`` unconditionally raises/exits.

    BH26-4: exit aliases (``import sys as s; s.exit()``,
    ``from sys import exit``, ``__import__('sys').exit()``,
    ``getattr(sys, 'exit')()``), literal-raising expressions
    (``[][0]``, ``None.missing``, ``'a' - 1``, ``int('zzz')``,
    ``next(iter([]))``), calls to local definitions whose bodies
    never fall through, and comprehensions over a provably
    non-empty iterable whose element raises. A shadowing binding
    defeats every name proof.
    """
    if _depth > 32:
        return False
    use_line = getattr(node, "lineno", 0)
    if isinstance(node, ast.Call):
        func = node.func
        if _is_terminator_callable(func, chain):
            return True
        if isinstance(func, ast.Name):
            if chain is not None:
                for index in range(len(chain) - 1, -1, -1):
                    scope = chain[index]
                    if scope.kind == "class" and index != len(chain) - 1:
                        continue
                    if func.id in scope.exit_names and _proof_valid(
                        scope, func.id, use_line, scope.exit_lines.get(func.id, [])
                    ):
                        return True
                    if func.id in scope.terminating_names and _proof_valid(
                        scope, func.id, use_line, scope.terminating_lines.get(func.id, [])
                    ):
                        return True
                    if _scope_rebound(scope, func.id, use_line) or func.id in scope.bound_other:
                        break
            # Site builtins exit/quit: calling one raises SystemExit,
            # and if the name is absent it raises NameError; either
            # way the statement never falls through.
            if func.id in {"exit", "quit"} and (
                chain is None or _is_unbound_builtin(chain, func.id)
            ):
                return True
            # A builtin call on literal arguments that raises
            # (``int('zzz')``, ``len(1)``, ``next(iter([]))``).
            if (
                func.id in _SAFE_BUILTINS
                and (chain is None or _is_unbound_builtin(chain, func.id))
                and _const_eval(node, unbound=lambda _name: True) is _RAISES
            ):
                return True
            # Consuming a generator expression whose element raises
            # over a provably non-empty iterable.
            if (
                func.id
                in {
                    "next",
                    "sum",
                    "any",
                    "all",
                    "list",
                    "tuple",
                    "set",
                    "frozenset",
                    "sorted",
                    "min",
                    "max",
                }
                and node.args
                and isinstance(node.args[0], ast.GeneratorExp)
                and (chain is None or _is_unbound_builtin(chain, func.id))
                and _comp_element_raises(node.args[0], chain)
            ):
                return True
        if isinstance(func, ast.Attribute):
            module = _module_ref(func.value, chain)
            if module is not None and (module, func.attr) in _EXIT_ATTRS:
                return True
            # A literal-receiver method call that raises
            # (``''.join(1)``) or a missing method (``None.m()``).
            if _const_eval(node) is _RAISES:
                return True
        if isinstance(func, ast.Call):
            # ``getattr(sys, 'exit')()`` and friends.
            inner = func
            if (
                isinstance(inner.func, ast.Name)
                and inner.func.id == "getattr"
                and len(inner.args) >= 2
                and (chain is None or _is_unbound_builtin(chain, "getattr"))
            ):
                attr = _resolve_str_const(inner.args[1], chain)
                module = _module_ref(inner.args[0], chain)
                if attr is not None and module is not None and (module, attr) in _EXIT_ATTRS:
                    return True
            # BH28-5: operator.methodcaller('exit')(sys).
            if inner.args and node.args:
                factory = None
                if (
                    isinstance(inner.func, ast.Attribute)
                    and _module_ref(inner.func.value, chain) == "operator"
                ):
                    factory = inner.func.attr
                elif isinstance(inner.func, ast.Name):
                    imported = _from_import(chain, inner.func.id)
                    if imported is not None and imported[0] == "operator":
                        factory = imported[1]
                if factory == "methodcaller":
                    method = _resolve_str_const(inner.args[0], chain)
                    module = _module_ref(node.args[0], chain)
                    if (
                        method is not None
                        and module is not None
                        and (module, method) in _EXIT_ATTRS
                    ):
                        return True
        # BH28-5: exec/eval of a literal program that raises,
        # and asyncio.run over an async terminating definition.
        if (
            isinstance(func, ast.Name)
            and func.id in {"exec", "eval"}
            and node.args
            and (chain is None or _is_unbound_builtin(chain, func.id))
        ):
            resolved_code = _resolve_code_const(node.args[0], chain)
            if resolved_code is not None:
                code, compile_mode = resolved_code
                parse_mode = "eval" if (compile_mode or func.id) == "eval" else "exec"
                try:
                    parsed = ast.parse(code, mode=parse_mode)
                except SyntaxError:
                    return True  # the literal program itself raises
                if isinstance(parsed, ast.Expression):
                    return _provably_raises(parsed.body, chain, _depth + 1)
                if isinstance(parsed, ast.Module):
                    return _suite_exits(parsed.body, chain, _literal_truth) == frozenset({"raise"})
                return False
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "run"
            and _module_ref(func.value, chain) == "asyncio"
            and node.args
            and isinstance(node.args[0], ast.Call)
        ):
            return _is_async_terminator_callable(node.args[0].func, chain)
        return (
            _provably_raises(func, chain, _depth + 1)
            or any(_provably_raises(arg, chain, _depth + 1) for arg in node.args)
            or any(_provably_raises(keyword.value, chain, _depth + 1) for keyword in node.keywords)
        )
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
        if _comp_element_raises(node, chain):
            return True
        return bool(node.generators) and _provably_raises(
            node.generators[0].iter, chain, _depth + 1
        )
    if isinstance(node, ast.GeneratorExp):
        # Creation evaluates only the outermost iterable.
        return bool(node.generators) and _provably_raises(
            node.generators[0].iter, chain, _depth + 1
        )
    if isinstance(node, ast.Lambda):
        defaults = [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
        return any(_provably_raises(default, chain, _depth + 1) for default in defaults)
    if isinstance(node, ast.BinOp):
        if _const_eval(node) is _RAISES:
            return True
        return _provably_raises(node.left, chain, _depth + 1) or _provably_raises(
            node.right, chain, _depth + 1
        )
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            if _provably_raises(value, chain, _depth + 1):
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
        if _provably_raises(node.test, chain, _depth + 1):
            return True
        truth = _literal_truth(node.test)
        if truth is True:
            return _provably_raises(node.body, chain, _depth + 1)
        if truth is False:
            return _provably_raises(node.orelse, chain, _depth + 1)
        return _provably_raises(node.body, chain, _depth + 1) and _provably_raises(
            node.orelse, chain, _depth + 1
        )
    if isinstance(node, ast.Compare):
        if _const_eval(node) is _RAISES:
            return True
        operands = [node.left, *node.comparators]
        for position, operand in enumerate(operands):
            if _provably_raises(operand, chain, _depth + 1):
                return True
            if position < len(node.ops):
                held = _compare_held(operand, node.ops[position], operands[position + 1])
                if held is _RAISES:
                    return True
                if held is not True:
                    return False
        return False
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        if _const_eval(node) is _RAISES:
            return True
        return any(_provably_raises(elt, chain, _depth + 1) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return any(
            _provably_raises(part, chain, _depth + 1)
            for part in [*node.keys, *node.values]
            if part is not None
        )
    if isinstance(node, ast.Starred):
        return _provably_raises(node.value, chain, _depth + 1)
    if isinstance(node, ast.Subscript):
        if _const_eval(node) is _RAISES:
            return True
        parts = [node.value, node.slice]
        if isinstance(node.slice, ast.Slice):
            parts = [
                node.value,
                *(
                    part
                    for part in (node.slice.lower, node.slice.upper, node.slice.step)
                    if part is not None
                ),
            ]
        return any(_provably_raises(part, chain, _depth + 1) for part in parts)
    if isinstance(node, ast.Attribute):
        if _const_eval(node) is _RAISES:
            return True
        return _provably_raises(node.value, chain, _depth + 1)
    if isinstance(node, ast.UnaryOp):
        if _const_eval(node) is _RAISES:
            return True
        return _provably_raises(node.operand, chain, _depth + 1)
    if isinstance(node, ast.NamedExpr):
        return _provably_raises(node.value, chain, _depth + 1)
    if isinstance(node, ast.Await):
        if isinstance(node.value, ast.Call) and _is_async_terminator_callable(
            node.value.func, chain
        ):
            return True
        return _provably_raises(node.value, chain, _depth + 1)
    if isinstance(node, (ast.Yield, ast.YieldFrom)):
        return node.value is not None and _provably_raises(node.value, chain, _depth + 1)
    if isinstance(node, ast.JoinedStr):
        if _const_eval(node) is _RAISES:
            return True
        return any(_provably_raises(value, chain, _depth + 1) for value in node.values)
    if isinstance(node, ast.FormattedValue):
        return _provably_raises(node.value, chain, _depth + 1)
    return False


def _comp_element_raises(
    node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    chain: list[_Scope] | None,
) -> bool:
    """Element provably evaluates and raises (BH26-4)."""
    for generator in node.generators:
        if _iter_emptiness(generator.iter) is not False:
            return False
        if any(_literal_truth(condition) is not True for condition in generator.ifs):
            return False
    if isinstance(node, ast.DictComp):
        return _provably_raises(node.key, chain) or _provably_raises(node.value, chain)
    return _provably_raises(node.elt, chain)


def _expr_may_raise(node: ast.AST, chain: list[_Scope] | None, truth_fn: Any) -> bool:
    """Conservative may-raise for handler/else reachability.

    BH26-2/9: a handler or loop-else is reachable only when the
    guarded suite can actually raise / fall through; ``try:
    return / except: pass`` never reaches its handler, while
    ``try: evil() / except: pass`` may. Literal-only expressions
    and bare ``pass``/``return 0`` provably cannot raise; anything
    that calls, subscripts, attributes, or names an unknown value
    may.
    """
    if isinstance(node, ast.Constant):
        return False
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_expr_may_raise(elt, chain, truth_fn) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return any(
            _expr_may_raise(part, chain, truth_fn)
            for part in [*node.keys, *node.values]
            if part is not None
        )
    if isinstance(node, ast.BoolOp):
        for value in node.values:
            if _expr_may_raise(value, chain, truth_fn):
                return True
            truth = truth_fn(value)
            if (isinstance(node.op, ast.Or) and truth is True) or (
                isinstance(node.op, ast.And) and truth is False
            ):
                return False
            if truth is None:
                return True
        return False
    if isinstance(node, ast.IfExp):
        if _expr_may_raise(node.test, chain, truth_fn):
            return True
        truth = truth_fn(node.test)
        if truth is True:
            return _expr_may_raise(node.body, chain, truth_fn)
        if truth is False:
            return _expr_may_raise(node.orelse, chain, truth_fn)
        return _expr_may_raise(node.body, chain, truth_fn) or _expr_may_raise(
            node.orelse, chain, truth_fn
        )
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        for position, operand in enumerate(operands):
            if _expr_may_raise(operand, chain, truth_fn):
                return True
            if position < len(node.ops):
                held = _compare_held(operand, node.ops[position], operands[position + 1])
                if held is _RAISES:
                    return True
                if held is not True:
                    return _const_eval(operand) is _NO_CONST
        return False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _expr_may_raise(node.operand, chain, truth_fn)
    if isinstance(node, ast.Lambda):
        defaults = [*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)]
        return any(_expr_may_raise(default, chain, truth_fn) for default in defaults)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        if node.generators and _expr_may_raise(node.generators[0].iter, chain, truth_fn):
            return True
        if isinstance(node, ast.GeneratorExp):
            return False
        if any(_iter_emptiness(gen.iter) is True for gen in node.generators):
            return False
        parts: list[ast.AST] = []
        for gen in node.generators:
            parts.extend(gen.ifs)
        if isinstance(node, ast.DictComp):
            parts.extend([node.key, node.value])
        else:
            parts.append(node.elt)
        return any(_expr_may_raise(part, chain, truth_fn) for part in parts)
    if isinstance(node, ast.JoinedStr):
        return any(_expr_may_raise(value, chain, truth_fn) for value in node.values)
    if isinstance(node, ast.FormattedValue):
        return _expr_may_raise(node.value, chain, truth_fn)
    if isinstance(node, ast.Starred):
        return _expr_may_raise(node.value, chain, truth_fn)
    if isinstance(node, ast.NamedExpr):
        return _expr_may_raise(node.value, chain, truth_fn)
    # A literal expression that folds cannot raise; one that folds
    # to _RAISES certainly does. Everything else (names, calls,
    # subscripts, attributes, arithmetic on unknowns) may.
    evaluated = _const_eval(node)
    if evaluated is _RAISES:
        return True
    return evaluated is _NO_CONST


def _suite_may_raise(stmts: list[ast.stmt], chain: list[_Scope] | None, truth_fn: Any) -> bool:
    for stmt in stmts:
        if _stmt_may_raise(stmt, chain, truth_fn):
            return True
        if _EXIT_FALL not in _stmt_exits(stmt, chain, truth_fn):
            return False
    return False


def _stmt_may_raise(node: ast.stmt, chain: list[_Scope] | None, truth_fn: Any) -> bool:
    if isinstance(node, (ast.Pass, ast.Break, ast.Continue, ast.Global, ast.Nonlocal)):
        return False
    if isinstance(node, ast.Return):
        return node.value is not None and _expr_may_raise(node.value, chain, truth_fn)
    if isinstance(node, ast.Raise):
        return True
    if isinstance(node, ast.Assert):
        return _expr_may_raise(node.test, chain, truth_fn) or truth_fn(node.test) is not True
    if isinstance(node, ast.If):
        if _expr_may_raise(node.test, chain, truth_fn):
            return True
        truth = truth_fn(node.test)
        if truth is True:
            return _suite_may_raise(node.body, chain, truth_fn)
        if truth is False:
            return _suite_may_raise(node.orelse, chain, truth_fn)
        return _suite_may_raise(node.body, chain, truth_fn) or _suite_may_raise(
            node.orelse, chain, truth_fn
        )
    if isinstance(node, ast.While):
        if _expr_may_raise(node.test, chain, truth_fn):
            return True
        truth = truth_fn(node.test)
        if truth is False:
            return _suite_may_raise(node.orelse, chain, truth_fn)
        return _suite_may_raise(node.body, chain, truth_fn) or (
            truth is not True and _suite_may_raise(node.orelse, chain, truth_fn)
        )
    if isinstance(node, (ast.For, ast.AsyncFor)):
        if _expr_may_raise(node.iter, chain, truth_fn):
            return True
        if _iter_emptiness(node.iter) is True:
            return _suite_may_raise(node.orelse, chain, truth_fn)
        return _suite_may_raise(node.body, chain, truth_fn) or _suite_may_raise(
            node.orelse, chain, truth_fn
        )
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return any(
            _expr_may_raise(item.context_expr, chain, truth_fn) for item in node.items
        ) or _suite_may_raise(node.body, chain, truth_fn)
    if isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
        if _suite_may_raise(node.body, chain, truth_fn):
            # A handler may catch it; the finally suite and the
            # handlers themselves may raise uncaught.
            return (
                any(_suite_may_raise(handler.body, chain, truth_fn) for handler in node.handlers)
                or _suite_may_raise(node.finalbody, chain, truth_fn)
                or not node.handlers
            )
        return _suite_may_raise(node.orelse, chain, truth_fn) or _suite_may_raise(
            node.finalbody, chain, truth_fn
        )
    if isinstance(node, ast.Match):
        if _expr_may_raise(node.subject, chain, truth_fn):
            return True
        definite = False
        for case in node.cases:
            if definite:
                break
            if case.guard is not None and _expr_may_raise(case.guard, chain, truth_fn):
                return True
            if _suite_may_raise(case.body, chain, truth_fn):
                return True
            guard_truth = truth_fn(case.guard) if case.guard is not None else None
            if _pattern_irrefutable(case.pattern) and (case.guard is None or guard_truth is True):
                definite = True
        return False
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts: list[ast.AST] = [
            *node.decorator_list,
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ]
        return any(_expr_may_raise(part, chain, truth_fn) for part in parts)
    if isinstance(node, ast.ClassDef):
        parts = [*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)]
        return any(_expr_may_raise(part, chain, truth_fn) for part in parts) or _suite_may_raise(
            node.body, chain, truth_fn
        )
    # Simple statements: any evaluated sub-expression may raise.
    for _field, value in ast.iter_fields(node):
        if isinstance(value, ast.expr) and _expr_may_raise(value, chain, truth_fn):
            return True
        if isinstance(value, list):
            for item in value:
                if isinstance(item, ast.expr) and _expr_may_raise(item, chain, truth_fn):
                    return True
    return isinstance(node, (ast.Import, ast.ImportFrom, ast.Delete))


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


_EXCEPTION_PARENTS = {
    "BaseException": None,
    "Exception": "BaseException",
    "SystemExit": "BaseException",
    "KeyboardInterrupt": "BaseException",
    "GeneratorExit": "BaseException",
    "ArithmeticError": "Exception",
    "LookupError": "Exception",
    "ValueError": "Exception",
    "TypeError": "Exception",
    "RuntimeError": "Exception",
    "OSError": "Exception",
    "IOError": "OSError",
    "StopIteration": "Exception",
    "StopAsyncIteration": "Exception",
    "AssertionError": "Exception",
    "AttributeError": "Exception",
    "NameError": "Exception",
    "ImportError": "Exception",
    "ModuleNotFoundError": "ImportError",
    "ZeroDivisionError": "ArithmeticError",
    "OverflowError": "ArithmeticError",
    "FloatingPointError": "ArithmeticError",
    "IndexError": "LookupError",
    "KeyError": "LookupError",
    "PermissionError": "OSError",
    "FileNotFoundError": "OSError",
    "TimeoutError": "OSError",
    "ConnectionError": "OSError",
    "UnicodeError": "ValueError",
    "UnicodeDecodeError": "UnicodeError",
    "NotImplementedError": "RuntimeError",
    "RecursionError": "RuntimeError",
    "MemoryError": "Exception",
    "EOFError": "Exception",
    "SyntaxError": "Exception",
    "IndentationError": "SyntaxError",
    "Warning": "Exception",
    "UserWarning": "Warning",
    "DeprecationWarning": "Warning",
}


def _exception_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _exception_name(node.func)
    return None


def _is_subexception(name: str, ancestor: str) -> bool | None:
    """True/False for known builtin exceptions, None if unknown."""
    if name not in _EXCEPTION_PARENTS or ancestor not in _EXCEPTION_PARENTS:
        return None
    current: str | None = name
    while current is not None:
        if current == ancestor:
            return True
        current = _EXCEPTION_PARENTS[current]
    return False


def _context_kind(
    expr: ast.AST, chain: list[_Scope] | None, _depth: int = 0
) -> tuple[str | None, list[ast.expr]]:
    """contextlib kind a call expression constructs (BH28-5).

    Follows assignment aliases (``s = contextlib.suppress``),
    ``getattr(contextlib, 'suppress')``, container extraction,
    and ``functools.partial`` (whose bound arguments precede the
    call's own). Returns the kind and any partial-bound args.
    """
    if _depth > 12 or not isinstance(expr, ast.Call):
        return None, []
    func = expr.func
    if isinstance(func, ast.Attribute) and _module_ref(func.value, chain) == "contextlib":
        return func.attr, []
    if isinstance(func, ast.Name):
        imported = _from_import(chain, func.id)
        if imported is not None and imported[0] == "contextlib":
            return imported[1], []
        if chain is not None:
            use_line = getattr(expr, "lineno", 0)
            for index in range(len(chain) - 1, -1, -1):
                scope = chain[index]
                if scope.kind == "class" and index != len(chain) - 1:
                    continue
                aliases = [
                    (line, value)
                    for line, value in scope.alias_values.get(func.id, [])
                    if line <= use_line
                ]
                if aliases:
                    line, value = max(aliases, key=lambda item: item[0])
                    if any(
                        line < rebound <= use_line for rebound in scope.rebound_all.get(func.id, [])
                    ):
                        return None, []
                    synthetic = ast.Call(func=value, args=expr.args, keywords=expr.keywords)
                    synthetic.lineno = use_line
                    return _context_kind(synthetic, chain[: index + 1], _depth + 1)
                if func.id in scope.bound_other or scope.star_other:
                    return None, []
    if isinstance(func, ast.Call):
        # getattr(contextlib, 'suppress')(...) and
        # functools.partial(contextlib.suppress, ValueError)(...).
        if (
            isinstance(func.func, ast.Name)
            and func.func.id == "getattr"
            and len(func.args) >= 2
            and _module_ref(func.args[0], chain) == "contextlib"
        ):
            return _resolve_str_const(func.args[1], chain), []
        is_partial = (
            isinstance(func.func, ast.Attribute)
            and func.func.attr == "partial"
            and _module_ref(func.func.value, chain) == "functools"
        ) or (
            isinstance(func.func, ast.Name)
            and _from_import(chain, func.func.id) == ("functools", "partial")
        )
        if is_partial and func.args:
            synthetic = ast.Call(func=func.args[0], args=expr.args, keywords=expr.keywords)
            synthetic.lineno = getattr(expr, "lineno", 0)
            kind, _extra = _context_kind(synthetic, chain, _depth + 1)
            return kind, list(func.args[1:])
    if isinstance(func, ast.Subscript):
        # [contextlib.suppress][0](...)
        synthetic = ast.Call(func=func, args=expr.args, keywords=expr.keywords)
        synthetic.lineno = getattr(expr, "lineno", 0)
        container = func.value
        if isinstance(container, (ast.List, ast.Tuple)) and container.elts:
            index_value = _const_number(func.slice)
            elt = (
                container.elts[index_value]
                if type(index_value) is int
                and -len(container.elts) <= index_value < len(container.elts)
                else container.elts[0]
            )
            synthetic = ast.Call(func=elt, args=expr.args, keywords=expr.keywords)
            synthetic.lineno = getattr(expr, "lineno", 0)
            return _context_kind(synthetic, chain, _depth + 1)
    return None, []


def _with_item_never_suppresses(
    item: ast.withitem, body: list[ast.stmt], chain: list[_Scope] | None
) -> bool:
    """Proven non-suppressing context manager (BH27-4/BH28-5).

    ``contextlib.nullcontext``/``closing`` never suppress;
    ``contextlib.suppress(*types)`` suppresses only the named
    types, so a body raising a known non-subclass exception
    still propagates; an ``ExitStack`` whose every entered
    context is proven non-suppressing (and which registers no
    callback) likewise. Aliases of these constructors resolve.
    Unknown contexts may suppress and stay conservative.
    """
    expr = item.context_expr
    if not isinstance(expr, ast.Call):
        return False
    kind, bound_args = _context_kind(expr, chain)
    if kind in {"nullcontext", "closing"}:
        return True
    if kind == "ExitStack":
        stack_name = item.optional_vars.id if isinstance(item.optional_vars, ast.Name) else None
        for stmt in body:
            for child in ast.walk(stmt):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and isinstance(child.func.value, ast.Name)
                    and child.func.value.id == stack_name
                ):
                    if child.func.attr == "enter_context" and child.args:
                        entered = ast.withitem(context_expr=child.args[0], optional_vars=None)
                        if not _with_item_never_suppresses(entered, body, chain):
                            return False
                    elif child.func.attr in {"callback", "push", "pop_all", "enter_context"}:
                        return False
        return True
    if kind != "suppress":
        return False
    args = [*bound_args, *expr.args]
    if not args:
        return True  # suppress() suppresses nothing
    suppressed: list[str] = []
    for arg in args:
        names = arg.elts if isinstance(arg, ast.Tuple) else [arg]
        for elt in names:
            name = _exception_name(elt)
            if name is None or name not in _EXCEPTION_PARENTS:
                return False
            suppressed.append(name)
    raised = None
    for stmt in body:
        if isinstance(stmt, ast.Raise):
            raised = _exception_name(stmt.exc)
            break
        if isinstance(stmt, ast.Expr) and _is_terminator_callable(
            stmt.value.func if isinstance(stmt.value, ast.Call) else stmt.value, chain
        ):
            raised = "SystemExit"
            break
        if isinstance(stmt, ast.Pass):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and stmt.value.func.attr == "enter_context"
        ):
            continue
        return False
    if raised is None or raised not in _EXCEPTION_PARENTS:
        return False
    return all(_is_subexception(raised, name) is False for name in suppressed)


def _is_infinite_iter(node: ast.AST, chain: list[_Scope] | None) -> bool:
    """Iterators that never exhaust (BH27-4/BH28-5).

    ``itertools.count()``, ``repeat(x)`` without a times bound,
    ``cycle`` over a provably non-empty literal, and
    ``iter(callable, sentinel)`` where the callable is a builtin
    whose no-argument result is a constant unequal to the
    sentinel (``iter(int, 1)``).
    """
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    kind = None
    if isinstance(func, ast.Attribute) and _module_ref(func.value, chain) == "itertools":
        kind = func.attr
    elif isinstance(func, ast.Name):
        imported = _from_import(chain, func.id)
        if imported is not None and imported[0] == "itertools":
            kind = imported[1]
        elif (
            func.id == "iter"
            and len(node.args) == 2
            and (chain is None or _is_unbound_builtin(chain, "iter"))
        ):
            callable_node, sentinel = node.args
            if isinstance(callable_node, ast.Name) and (
                chain is None or _is_unbound_builtin(chain, callable_node.id)
            ):
                produced = _const_eval(
                    ast.Call(func=callable_node, args=[], keywords=[]),
                    unbound=lambda _name: True,
                )
                sentinel_value = _const_eval(sentinel)
                return (
                    produced is not _NO_CONST
                    and produced is not _RAISES
                    and sentinel_value is not _NO_CONST
                    and produced != sentinel_value
                )
            return False
    if kind == "count":
        return True
    if kind == "repeat":
        return len(node.args) == 1 and not node.keywords
    if kind == "cycle" and node.args:
        return _iter_emptiness(node.args[0]) is False
    return False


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
            exits.add(_EXIT_FALL)  # break skips the else suite
        # BH26-2: the else suite runs when the test is false at
        # entry (truth not True) or after a fall/continue iteration
        # re-tests false. ``while FLAG: return / else: return``
        # therefore never falls through; the old code added an
        # unconditional fall and never consulted the else suite.
        if truth is not True:
            exits |= _suite_exits(node.orelse, chain, truth_fn) if node.orelse else {_EXIT_FALL}
        return frozenset(exits)
    if isinstance(node, (ast.For, ast.AsyncFor)):
        if _provably_raises(node.iter, chain):
            return frozenset({"raise"})
        if isinstance(node, ast.For) and _is_infinite_iter(node.iter, chain):
            body = _suite_exits(node.body, chain, truth_fn)
            if "break" not in body:
                # Never exhausts and never breaks: only return /
                # raise leave the loop, so following siblings are
                # dominated exactly like ``while True: pass``.
                return frozenset(body - {_EXIT_FALL, "continue"})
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
            # Zero iterations may occur; control then enters the
            # else suite, not the following sibling (BH26-2:
            # ``for _ in ITEMS: return / else: return`` dominates).
            exits |= _suite_exits(node.orelse, chain, truth_fn) if node.orelse else {_EXIT_FALL}
        return frozenset(exits)
    if isinstance(node, (ast.With, ast.AsyncWith)):
        if any(_provably_raises(item.context_expr, chain) for item in node.items):
            return frozenset({"raise"})
        if any(_enter_terminating(item.context_expr, chain) for item in node.items):
            # ``with Boom():`` where ``__enter__`` always raises:
            # the body never runs and the statement never falls
            # through (BH28-5).
            return frozenset({"raise"})
        with_exits = set(_suite_exits(node.body, chain, truth_fn))
        if "raise" in with_exits and not all(
            _with_item_never_suppresses(item, node.body, chain) for item in node.items
        ):
            with_exits.add(_EXIT_FALL)  # __exit__ may suppress the exception
        return frozenset(with_exits)
    if isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
        try_body = set(_suite_exits(node.body, chain, truth_fn))
        exits = set()
        if _EXIT_FALL in try_body:
            exits |= _suite_exits(node.orelse, chain, truth_fn) if node.orelse else {_EXIT_FALL}
        exits |= try_body - {_EXIT_FALL, "raise"}
        # BH26-2: a handler is reachable only when the try body
        # can raise. ``try: return / except ValueError: pass``
        # never enters its handler, so the handler's fall-through
        # must not resurrect the following siblings; a body that
        # may raise before its terminator (``evil(); return``)
        # still reaches the handler.
        may_raise = _suite_may_raise(node.body, chain, truth_fn)
        if node.handlers:
            if may_raise:
                for handler in node.handlers:
                    exits |= _suite_exits(handler.body, chain, truth_fn)
        elif "raise" in try_body or may_raise:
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
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts: list[ast.AST] = [
            *node.decorator_list,
            *node.args.defaults,
            *(d for d in node.args.kw_defaults if d is not None),
        ]
        if any(_provably_raises(part, chain) for part in parts):
            return frozenset({"raise"})
        return frozenset({_EXIT_FALL})
    if isinstance(node, ast.ClassDef):
        parts = [*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)]
        if any(_provably_raises(part, chain) for part in parts):
            return frozenset({"raise"})
        # The class body executes at definition time.
        return _suite_exits(node.body, chain, truth_fn)
    value = getattr(node, "value", None)
    if isinstance(value, ast.expr) and _provably_raises(value, chain):
        return frozenset({"raise"})
    single_target = getattr(node, "target", None)
    targets = getattr(node, "targets", None) or (
        [single_target] if isinstance(single_target, ast.expr) else []
    )
    if any(_provably_raises(target, chain) for target in targets):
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
    # BH26-5 third ring: getattr/import_module aliases, containers
    # holding a proven value, and class attributes holding one.
    getattr_aliases: set[str] = set()
    import_module_aliases: set[str] = set()
    # BH27-5 fourth ring: setattr aliases, operator getter/caller
    # factories and their constructed forms, types.FunctionType,
    # functools.reduce -- all as generic proven-value kinds.
    name_kinds: dict[str, set[str]] = {}
    operator_aliases: set[str] = set()
    types_aliases: set[str] = set()
    functools_aliases: set[str] = set()
    container_kinds: dict[str, set[str]] = {}
    class_attr_kinds: dict[tuple[str, str], set[str]] = {}
    future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    tc_names = {"TYPE_CHECKING"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "typing":
                    typing_aliases.add(alias.asname or "typing")
                elif alias.name == "builtins":
                    builtins_aliases.add(alias.asname or "builtins")
                elif alias.name == "operator":
                    operator_aliases.add(alias.asname or "operator")
                elif alias.name == "types":
                    types_aliases.add(alias.asname or "types")
                elif alias.name == "functools":
                    functools_aliases.add(alias.asname or "functools")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "typing":
            for alias in node.names:
                if alias.name == "TYPE_CHECKING":
                    tc_names.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "importlib":
            for alias in node.names:
                if alias.name == "import_module":
                    import_module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "builtins":
            # ``from builtins import exec as e`` (BH25-5); a star
            # import binds exec/eval themselves.
            for alias in node.names:
                if alias.name in {"exec", "eval"}:
                    exec_aliases.add(alias.asname or alias.name)
                elif alias.name in {"setattr", "getattr"}:
                    name_kinds.setdefault(alias.asname or alias.name, set()).add(alias.name)
                elif alias.name == "*":
                    exec_aliases.update({"exec", "eval"})
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "operator":
            for alias in node.names:
                if alias.name in {"attrgetter", "itemgetter", "methodcaller", "setitem"}:
                    name_kinds.setdefault(alias.asname or alias.name, set()).add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "types":
            for alias in node.names:
                if alias.name in {"FunctionType", "LambdaType"}:
                    name_kinds.setdefault(alias.asname or alias.name, set()).add("functiontype")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "functools":
            for alias in node.names:
                if alias.name == "reduce":
                    name_kinds.setdefault(alias.asname or alias.name, set()).add("reduce")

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

    def is_tc_key(node: ast.AST) -> bool:
        # BH27-5: a namespace-dict key naming an imported alias
        # (``globals()['TC']`` after ``TYPE_CHECKING as TC``)
        # flips the proven binding exactly like the canonical key.
        return str_const(node) in tc_names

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
        return "typing" in value_kinds(node, False)

    def is_dict_ref(node: ast.AST, chain: list[_Scope]) -> bool:
        """True for a namespace dict carrying the proven binding.

        ``vars(o)`` on an unrelated object and ``locals()`` inside
        a function do not carry it (BH25-22); ``vars(typing)``,
        ``globals()``, and module/class-body ``locals()`` do.
        """
        if "dict" in value_kinds(node, chain[-1].kind in {"function", "lambda"}):
            return True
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
        return "exec" in value_kinds(node, False)

    def value_kinds(value: ast.AST, in_function: bool) -> set[str]:
        """Proven-value kinds an expression may denote (BH26-5).

        Kinds: ``typing``, ``builtins``, ``dict`` (a namespace dict
        carrying the proven binding), ``exec``, ``getattr``,
        ``import_module``, and ``holds:<kind>`` for a container
        holding such a value. Conditional/boolop expressions union
        their branches, container literals hold their elements, and
        extraction (subscript, ``.pop()``, ``next(iter(...))``,
        ``getattr(builtins, K)`` with an unknown key,
        ``sys.modules[K]``, ``__import__(K)``) unwraps one layer.
        An unknown key that may name the proven value is treated
        as naming it; a literal other key is not.
        """
        if isinstance(value, ast.Name):
            kinds: set[str] = set()
            if value.id in typing_aliases:
                kinds.add("typing")
            if value.id in builtins_aliases:
                kinds.add("builtins")
            if value.id in dict_aliases:
                kinds.add("dict")
            if value.id in exec_aliases or value.id in {"exec", "eval"}:
                kinds.add("exec")
            if value.id in getattr_aliases or value.id == "getattr":
                kinds.add("getattr")
            if value.id in import_module_aliases or value.id == "import_module":
                kinds.add("import_module")
            if value.id == "setattr":
                kinds.add("setattr")
            kinds.update(name_kinds.get(value.id, ()))
            kinds.update(f"holds:{kind}" for kind in container_kinds.get(value.id, ()))
            return kinds
        if isinstance(value, ast.NamedExpr):
            return value_kinds(value.value, in_function)
        if isinstance(value, ast.Starred):
            return value_kinds(value.value, in_function)
        if isinstance(value, ast.IfExp):
            return value_kinds(value.body, in_function) | value_kinds(value.orelse, in_function)
        if isinstance(value, ast.BoolOp):
            kinds = set()
            for operand in value.values:
                kinds |= value_kinds(operand, in_function)
            return kinds
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            kinds = set()
            for elt in value.elts:
                kinds.update(f"holds:{kind}" for kind in value_kinds(elt, in_function))
            return kinds
        if isinstance(value, ast.Dict):
            kinds = set()
            for part in [*value.keys, *value.values]:
                if part is not None:
                    kinds.update(f"holds:{kind}" for kind in value_kinds(part, in_function))
            return kinds
        if isinstance(value, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return {f"holds:{kind}" for kind in value_kinds(value.elt, in_function)}
        if isinstance(value, ast.DictComp):
            kinds = set()
            for part in (value.key, value.value):
                kinds.update(f"holds:{kind}" for kind in value_kinds(part, in_function))
            return kinds
        if isinstance(value, ast.Subscript):
            # sys.modules['typing'] / sys.modules[K] (unknown key
            # may be 'typing'); a literal other key may not.
            if isinstance(value.value, ast.Attribute) and value.value.attr == "modules":
                key = str_const(value.slice)
                if key == "typing" or (key is None and key_may_be(value.slice, "typing")):
                    return {"typing"}
                return set()
            container = value.value
            if isinstance(container, (ast.List, ast.Tuple)):
                index = _const_number(value.slice)
                if type(index) is int and -len(container.elts) <= index < len(container.elts):
                    return value_kinds(container.elts[index], in_function)
                kinds = set()
                for elt in container.elts:
                    kinds |= value_kinds(elt, in_function)
                return kinds
            if isinstance(container, ast.Dict):
                key = str_const(value.slice)
                kinds = set()
                for key_node, value_node in zip(container.keys, container.values, strict=True):
                    if key is not None and key_node is not None and str_const(key_node) != key:
                        continue
                    kinds |= value_kinds(value_node, in_function)
                return kinds
            kinds = value_kinds(container, in_function)
            extracted = {kind[6:] for kind in kinds if kind.startswith("holds:")}
            # Namespace-dict extraction of exec/eval:
            # globals()['exec'], vars(builtins)['exec'],
            # builtins.__dict__['exec'], __builtins__['exec'].
            if str_const(value.slice) in {"exec", "eval"} and (
                "dict" in kinds
                or "holds:exec" in kinds
                or (isinstance(container, ast.Name) and container.id == "__builtins__")
                or (isinstance(container, ast.Attribute) and container.attr == "__dict__")
                or (
                    isinstance(container, ast.Subscript)
                    and str_const(container.slice) == "__builtins__"
                )
            ):
                extracted.add("exec")
            if str_const(value.slice) == "__builtins__" and "dict" in kinds:
                # globals()['__builtins__'] is the builtins dict
                # (or module); either way it holds exec (BH28-9).
                extracted.add("holds:exec")
            return extracted
        if isinstance(value, ast.Attribute):
            if value.attr == "__dict__":
                if is_typing_ref(value.value):
                    return {"dict"}
                if "builtins" in value_kinds(value.value, in_function) or (
                    isinstance(value.value, ast.Name) and value.value.id == "__builtins__"
                ):
                    return {"holds:exec"}
                return set()
            if value.attr in {"exec", "eval"} and (
                "builtins" in value_kinds(value.value, in_function)
                or (isinstance(value.value, ast.Name) and value.value.id == "__builtins__")
            ):
                return {"exec"}
            if value.attr == "__call__" and "exec" in value_kinds(value.value, in_function):
                return {"exec"}
            if value.attr in {"setattr", "getattr"} and (
                "builtins" in value_kinds(value.value, in_function)
                or (isinstance(value.value, ast.Name) and value.value.id == "__builtins__")
            ):
                return {value.attr}
            if isinstance(value.value, ast.Name):
                owner_id = value.value.id
                if owner_id in operator_aliases and value.attr in {
                    "attrgetter",
                    "itemgetter",
                    "methodcaller",
                    "setitem",
                }:
                    return {value.attr}
                if owner_id in types_aliases and value.attr in {"FunctionType", "LambdaType"}:
                    return {"functiontype"}
                if owner_id in functools_aliases and value.attr == "reduce":
                    return {"reduce"}
            # Class attribute: C.e where class C bound e = exec,
            # including through an instance C().e.
            owner = value.value
            owner_name = None
            if isinstance(owner, ast.Name):
                owner_name = owner.id
            elif isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name):
                owner_name = owner.func.id
            if owner_name is not None and (owner_name, value.attr) in class_attr_kinds:
                return set(class_attr_kinds[(owner_name, value.attr)])
            # err.args / container attribute keeps the held kinds.
            receiver_kinds = value_kinds(value.value, in_function)
            return {kind for kind in receiver_kinds if kind.startswith("holds:")}
        if isinstance(value, ast.Call):
            func = value.func
            func_kinds = value_kinds(func, in_function)
            # BH27-5: operator factories construct a getter/caller
            # carrying its key; calling the constructed form on a
            # proven receiver extracts the proven value.
            for factory in ("attrgetter", "itemgetter", "methodcaller"):
                if factory in func_kinds and value.args:
                    key = str_const(value.args[0])
                    extra = ""
                    if factory == "methodcaller" and len(value.args) >= 2:
                        extra = str_const(value.args[1]) or ""
                    return {f"{factory}:{key if key is not None else '?'}:{extra}"}
            for kind in func_kinds:
                if kind.startswith(("attrgetter:", "itemgetter:")) and value.args:
                    key = kind.split(":", 2)[1]
                    receiver = value.args[0]
                    receiver_kinds = value_kinds(receiver, in_function)
                    if "builtins" in receiver_kinds or (
                        isinstance(receiver, ast.Name) and receiver.id == "__builtins__"
                    ):
                        if key in {"exec", "eval"}:
                            return {"exec"}
                        if key in {"setattr", "getattr"}:
                            return {key}
                        if key == "__dict__":
                            return {"holds:exec"}
                        if key == "?":
                            return {"exec", "setattr", "holds:exec"}
                        return set()
                    if is_typing_ref(receiver):
                        return {"dict"} if key in {"__dict__", "?"} else set()
                    if isinstance(receiver, ast.Name) and receiver.id in operator_aliases:
                        return (
                            {key}
                            if key in {"setitem", "attrgetter", "itemgetter", "methodcaller"}
                            else set()
                        )
                    if ("holds:exec" in receiver_kinds or "dict" in receiver_kinds) and key in {
                        "exec",
                        "eval",
                        "?",
                    }:
                        return {"exec"}
                    return set()
            if "functiontype" in func_kinds and value.args:
                # types.FunctionType(compile(...), globals())()
                # executes the compiled code when called.
                code = value.args[0]
                if (
                    isinstance(code, ast.Call)
                    and isinstance(code.func, ast.Name)
                    and code.func.id == "compile"
                ):
                    return {"exec"}
                return set()
            if "reduce" in func_kinds and len(value.args) >= 2:
                # functools.reduce(f, [exec]) may return exec
                # itself (a one-element fold never calls f).
                arg_kinds = value_kinds(value.args[1], in_function)
                if "holds:exec" in arg_kinds:
                    return {"exec"}
                return set()
            # __import__('typing') / __import__(K) / import_module.
            is_import_call = (
                (isinstance(func, ast.Name) and func.id == "__import__")
                or "import_module" in value_kinds(func, in_function)
                or (isinstance(func, ast.Attribute) and func.attr == "import_module")
            )
            if is_import_call and value.args:
                module = str_const(value.args[0])
                if module == "typing" or (module is None and key_may_be(value.args[0], "typing")):
                    return {"typing"}
                if module == "builtins":
                    return {"builtins"}
                return set()
            # getattr(builtins, 'exec') / getattr(builtins, K).
            if "getattr" in value_kinds(func, in_function) and len(value.args) >= 2:
                receiver = value.args[0]
                if "builtins" in value_kinds(receiver, in_function) or (
                    isinstance(receiver, ast.Name) and receiver.id == "__builtins__"
                ):
                    key = str_const(value.args[1])
                    if key in {"exec", "eval"}:
                        return {"exec"}
                    if key in {"setattr", "getattr"}:
                        return {key}
                    if key == "__dict__":
                        # getattr(builtins, '__dict__').get('exec')
                        return {"holds:exec"}
                    if key is None and key_may_be(value.args[1], "exec"):
                        return {"exec", "setattr", "holds:exec"}
                    return set()
                if is_typing_ref(receiver):
                    if str_const(value.args[1]) == "__dict__":
                        return {"dict"}
                    return set()
            if isinstance(func, ast.Attribute):
                receiver = func.value
                # sys.modules.get('typing' / K)
                if (
                    func.attr == "get"
                    and isinstance(receiver, ast.Attribute)
                    and receiver.attr == "modules"
                    and value.args
                ):
                    key = str_const(value.args[0])
                    if key == "typing" or (key is None and key_may_be(value.args[0], "typing")):
                        return {"typing"}
                    return set()
                # Container extraction: [exec].pop(), d.get('k'),
                # {'k': exec}.get('k'), vars(builtins).get('exec').
                if func.attr in {"pop", "get", "setdefault"}:
                    if isinstance(receiver, ast.Dict):
                        key = str_const(value.args[0]) if value.args else None
                        kinds = set()
                        for key_node, value_node in zip(
                            receiver.keys, receiver.values, strict=True
                        ):
                            if (
                                key is not None
                                and key_node is not None
                                and str_const(key_node) != key
                            ):
                                continue
                            kinds |= value_kinds(value_node, in_function)
                        return kinds
                    receiver_kinds = value_kinds(receiver, in_function)
                    extracted = {kind[6:] for kind in receiver_kinds if kind.startswith("holds:")}
                    if (
                        value.args
                        and str_const(value.args[0]) in {"exec", "eval"}
                        and ("dict" in receiver_kinds or "holds:exec" in receiver_kinds)
                    ):
                        extracted.add("exec")
                    return extracted
                if func.attr in {"keys", "values", "items", "copy"}:
                    if isinstance(receiver, ast.Dict):
                        parts = (
                            [k for k in receiver.keys if k is not None]
                            if func.attr == "keys"
                            else receiver.values
                        )
                        kinds = set()
                        for part in parts:
                            kinds.update(f"holds:{kind}" for kind in value_kinds(part, in_function))
                        return kinds
                    return {
                        kind
                        for kind in value_kinds(receiver, in_function)
                        if kind.startswith("holds:")
                    }
                if func.attr in {"nullcontext", "closing", "partial"} and value.args:
                    return value_kinds(value.args[0], in_function)
            if isinstance(func, ast.Name):
                name = func.id
                if name == "globals" and not value.args:
                    return {"dict"}
                if name == "vars":
                    if not value.args:
                        return set() if in_function else {"dict"}
                    if len(value.args) == 1:
                        if is_typing_ref(value.args[0]):
                            return {"dict"}
                        if "builtins" in value_kinds(value.args[0], in_function):
                            return {"holds:exec"}
                    return set()
                if name == "locals" and not value.args:
                    return set() if in_function else {"dict"}
                if (
                    name in {"list", "tuple", "set", "frozenset", "sorted", "reversed", "iter"}
                    and value.args
                ):
                    # list([exec]) / iter([exec]) holds the elements.
                    arg_kinds = value_kinds(value.args[0], in_function)
                    return {kind for kind in arg_kinds if kind.startswith("holds:")}
                if name == "next" and value.args:
                    arg_kinds = value_kinds(value.args[0], in_function)
                    return {kind[6:] for kind in arg_kinds if kind.startswith("holds:")}
                if name in {"partial", "nullcontext"} and value.args:
                    return value_kinds(value.args[0], in_function)
            # A constructor call may hold its arguments:
            # ValueError(exec).args[0] is exec (BH26-5).
            func_name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            if func_name[:1].isupper():
                kinds = set()
                for arg in value.args:
                    kinds.update(f"holds:{kind}" for kind in value_kinds(arg, in_function))
                return kinds
            return set()
        return set()

    # Alias pairs (name, value, in_function, extract) from every
    # binding shape (BH25-5, BH26-5): tuple/starred unpack,
    # annotated assign, walrus, for/comprehension targets,
    # parameter defaults, with-as, match captures, except-as.
    # ``extract`` unwraps one container layer (for-targets and
    # friends bind an element, not the container).
    alias_pairs: list[tuple[str, ast.AST, bool, bool]] = []
    class_attr_pairs: list[tuple[str, str, ast.AST, bool]] = []
    container_pairs: list[tuple[str, ast.AST, bool]] = []

    def pair_targets(
        target: ast.AST, value: ast.AST, in_function: bool, extract: bool = False
    ) -> None:
        if isinstance(target, ast.Name):
            alias_pairs.append((target.id, value, in_function, extract))
        elif isinstance(target, ast.Starred):
            pair_targets(target.value, value, in_function, extract)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and not extract:
                starred = [
                    index for index, elt in enumerate(target.elts) if isinstance(elt, ast.Starred)
                ]
                if not starred and len(target.elts) == len(value.elts):
                    for target_elt, value_elt in zip(target.elts, value.elts, strict=True):
                        pair_targets(target_elt, value_elt, in_function)
                    return
                if len(starred) == 1:
                    index = starred[0]
                    suffix = len(target.elts) - index - 1
                    if len(value.elts) >= index + suffix:
                        for offset in range(index):
                            pair_targets(target.elts[offset], value.elts[offset], in_function)
                        for offset in range(suffix):
                            pair_targets(
                                target.elts[index + 1 + offset],
                                value.elts[len(value.elts) - suffix + offset],
                                in_function,
                            )
                        remainder = ast.Tuple(
                            elts=list(value.elts[index : len(value.elts) - suffix or None]),
                            ctx=ast.Load(),
                        )
                        pair_targets(target.elts[index], remainder, in_function)
                        return
            for elt in target.elts:
                pair_targets(elt, value, in_function, extract=True)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            class_attr_pairs.append((target.value.id, target.attr, value, in_function))
            container_pairs.append((target.value.id, value, in_function))
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            container_pairs.append((target.value.id, value, in_function))

    def pair_pattern(pattern: ast.pattern, value: ast.AST, in_function: bool) -> None:
        if isinstance(pattern, ast.MatchAs):
            if pattern.name:
                alias_pairs.append((pattern.name, value, in_function, False))
            if pattern.pattern is not None:
                pair_pattern(pattern.pattern, value, in_function)
        elif isinstance(pattern, ast.MatchStar):
            if pattern.name:
                alias_pairs.append((pattern.name, value, in_function, False))
        elif isinstance(pattern, ast.MatchMapping):
            if pattern.rest:
                alias_pairs.append((pattern.rest, value, in_function, False))
            for sub in pattern.patterns:
                pair_pattern(sub, value, in_function)
        elif isinstance(pattern, ast.MatchClass):
            for sub in [*pattern.patterns, *pattern.kwd_patterns]:
                pair_pattern(sub, value, in_function)
        elif isinstance(pattern, (ast.MatchSequence, ast.MatchOr)):
            for sub in pattern.patterns:
                pair_pattern(sub, value, in_function)

    def collect_aliases(node: ast.AST, in_function: bool) -> None:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                pair_targets(target, node.value, in_function)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            pair_targets(node.target, node.value, in_function)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            container_pairs.append((node.target.id, node.value, in_function))
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            pair_targets(node.target, node.iter, in_function, extract=True)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    pair_targets(item.optional_vars, item.context_expr, in_function, extract=True)
        elif isinstance(node, ast.Match):
            for case in node.cases:
                pair_pattern(case.pattern, node.subject, in_function)
        elif isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            # except ValueError as err: err.args[0] may be the
            # exec passed to the raise in the try body.
            for handler in node.handlers:
                if handler.name:
                    for stmt in node.body:
                        for child in ast.walk(stmt):
                            if isinstance(child, ast.Raise) and child.exc is not None:
                                alias_pairs.append((handler.name, child.exc, in_function, False))
        elif isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            class_attr_pairs.append((node.name, target.id, stmt.value, in_function))
                elif (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.value is not None
                ):
                    class_attr_pairs.append((node.name, stmt.target.id, stmt.value, in_function))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # Store-then-use: x.append(exec), x.extend([exec]).
            receiver = node.func.value
            if isinstance(receiver, ast.Name) and node.args:
                if node.func.attr in {"append", "add", "insert"}:
                    container_pairs.append((receiver.id, node.args[-1], in_function))
                elif node.func.attr in {"extend", "update"}:
                    container_pairs.append((receiver.id, node.args[0], in_function))
                elif node.func.attr == "setdefault" and len(node.args) >= 2:
                    container_pairs.append((receiver.id, node.args[1], in_function))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            # Parameter defaults bind in the body scope:
            # def f(e=exec): e('...') (BH26-5).
            args = node.args
            positional = [*args.posonlyargs, *args.args]
            defaults: list[ast.expr | None] = [None] * (
                len(positional) - len(args.defaults)
            ) + list(args.defaults)
            for arg, default in zip(positional, defaults, strict=True):
                if default is not None:
                    alias_pairs.append((arg.arg, default, True, False))
            for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                if default is not None:
                    alias_pairs.append((arg.arg, default, True, False))
        nested = in_function or isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        )
        for child in ast.iter_child_nodes(node):
            collect_aliases(child, nested)

    collect_aliases(tree, False)

    def settle_kinds(name: str, kinds: set[str]) -> None:
        for kind in kinds:
            if kind == "typing":
                typing_aliases.add(name)
            elif kind == "builtins":
                builtins_aliases.add(name)
            elif kind == "exec":
                exec_aliases.add(name)
            elif kind == "dict":
                dict_aliases.add(name)
            elif kind == "getattr":
                getattr_aliases.add(name)
            elif kind == "import_module":
                import_module_aliases.add(name)
            elif kind.startswith("holds:"):
                container_kinds.setdefault(name, set()).add(kind[6:])
            else:
                name_kinds.setdefault(name, set()).add(kind)

    for _ in range(8):  # alias chains settle in a few passes
        for name, value, in_function, extract in alias_pairs:
            kinds = value_kinds(value, in_function)
            if extract:
                kinds = {kind[6:] if kind.startswith("holds:") else kind for kind in kinds}
            settle_kinds(name, kinds)
        for class_name, attr, value, in_function in class_attr_pairs:
            class_attr_kinds.setdefault((class_name, attr), set()).update(
                value_kinds(value, in_function)
            )
        for name, value, in_function in container_pairs:
            kinds = value_kinds(value, in_function)
            held = {kind[6:] if kind.startswith("holds:") else kind for kind in kinds}
            container_kinds.setdefault(name, set()).update(held)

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
                # unknown-name setattr on a proven receiver. A key
                # naming an imported alias flips it too (BH27-5).
                return (
                    is_tc_key(target.slice) or key_may_be(target.slice, "TYPE_CHECKING")
                ) and not is_false_const(value)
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
            if is_false_const(value):
                continue
            if key_name == "TYPE_CHECKING" and is_tc_key(key):
                return True
            if key_may_be(key, key_name):
                return True  # unknown computed key may be the key
        return False

    def call_mutates(node: ast.Call, chain: list[_Scope]) -> bool:
        func = node.func
        func_kinds = value_kinds(func, chain[-1].kind in {"function", "lambda"})
        if (
            "setattr" in func_kinds
            and len(node.args) >= 2
            and not (
                isinstance(func, ast.Name)
                and func.id == "setattr"
                and not _taint_unbound(chain, "setattr", node.lineno)
            )
        ):
            # BH27-5: setattr reached through an alias or
            # getattr(builtins, 'setattr') mutates like the builtin.
            name = str_const(node.args[1])
            value = node.args[2] if len(node.args) >= 3 else None
            if name == "TYPE_CHECKING":
                if not is_false_const(value) and (
                    is_typing_ref(node.args[0]) or not isinstance(node.args[0], ast.Name)
                ):
                    return True
            elif name is None and is_typing_ref(node.args[0]):
                return True
            # An unknown-key extraction may be exec instead of
            # setattr; fall through to the exec check below.
        if "setitem" in func_kinds and len(node.args) >= 3:
            # BH28-9: operator.setitem(globals(), 'TYPE_CHECKING',
            # True) and the vars(typing)/typing.__dict__ forms.
            if is_dict_ref(node.args[0], chain) and (
                is_tc_key(node.args[1]) or key_may_be(node.args[1], "TYPE_CHECKING")
            ):
                return not is_false_const(node.args[2])
            return False
        for kind in func_kinds:
            if kind.startswith("methodcaller:") and node.args:
                # operator.methodcaller('exec', code)(builtins)
                _factory, method, extra = kind.split(":", 2)
                receiver = node.args[0]
                if method in {"exec", "eval"} and (
                    "builtins" in value_kinds(receiver, False)
                    or (isinstance(receiver, ast.Name) and receiver.id == "__builtins__")
                ):
                    return True
                if method == "__setattr__" and extra == "TYPE_CHECKING":
                    return is_typing_ref(receiver) or not isinstance(receiver, ast.Name)
                if method == "__setitem__" and extra in tc_names:
                    return is_dict_ref(receiver, chain)
                if method == "?" and (
                    is_typing_ref(receiver) or "builtins" in value_kinds(receiver, False)
                ):
                    return True
        if "reduce" in func_kinds and node.args and is_exec_ref(node.args[0]):
            return True  # reduce(exec, xs) calls exec itself
        if isinstance(func, ast.Name):
            if func.id in exec_aliases:
                return True
            if func.id in {"exec", "eval"}:
                return _taint_unbound(chain, func.id, node.lineno)
            return False
        if isinstance(func, ast.Call):
            # getattr(builtins, 'exec')(...) / g(builtins, K)(...)
            # and every other extraction form value_kinds proves.
            return is_exec_ref(func)
        if is_exec_ref(func):
            return True
        if isinstance(func, ast.Attribute):
            if func.attr == "__setattr__":
                if not any(is_tc_const(arg) for arg in node.args):
                    return False
                if len(node.args) >= 2 and is_false_const(node.args[1]):
                    return False
                # BH26-9: object.__setattr__(o, 'TYPE_CHECKING', ..)
                # on an unrelated plain name cannot flip the proven
                # binding, mirroring the setattr receiver rule.
                receiver = func.value
                if isinstance(receiver, ast.Name) and receiver.id in {
                    "object",
                    "type",
                }:
                    return bool(node.args) and not (
                        isinstance(node.args[0], ast.Name) and node.args[0].id not in typing_aliases
                    )
                return not (isinstance(receiver, ast.Name) and receiver.id not in typing_aliases)
            if func.attr in {"update", "setdefault", "pop", "__setitem__", "__ior__"}:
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
                    keyword.arg in tc_names and not is_false_const(keyword.value)
                    for keyword in node.keywords
                ):
                    return True
                for arg in node.args:
                    if isinstance(arg, ast.Dict):
                        if dict_arg_mutates(arg, "TYPE_CHECKING"):
                            return True
                    elif is_tc_key(arg):
                        return not (
                            func.attr == "__setitem__"
                            and len(node.args) >= 2
                            and is_false_const(node.args[1])
                        )
                    elif func.attr == "__setitem__" and key_may_be(arg, "TYPE_CHECKING"):
                        return not (
                            len(node.args) >= 2 and is_false_const(node.args[1])
                        )  # unknown key may be TYPE_CHECKING (BH25-5)
                    elif func.attr in {"update", "__ior__"} and not isinstance(arg, ast.Constant):
                        return True  # unknown mapping may carry the key
        return False

    def bound_names(target: ast.AST) -> set[str]:
        return {
            child.id
            for child in ast.walk(target)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
        }

    def is_tc_expr(node: ast.AST, chain: list[_Scope]) -> bool:
        """Binding-proven TYPE_CHECKING-false test (BH25-22/26-5).

        Resolution goes through the scope chain, so a parameter
        named TYPE_CHECKING or a shadowed ``bool`` does not prune
        a live branch out of the taint walk.
        """
        if isinstance(node, ast.Name):
            return _resolve_typing(chain, node.id, attribute=False, use_line=node.lineno)
        if isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING":
            if isinstance(node.value, ast.Name):
                return _resolve_typing(chain, node.value.id, attribute=True, use_line=node.lineno)
            return is_typing_ref(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return is_neg_tc_expr(node.operand, chain)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return any(is_tc_expr(value, chain) for value in node.values)
            return all(
                is_tc_expr(value, chain) or _literal_truth(value) is False for value in node.values
            ) and any(is_tc_expr(value, chain) for value in node.values)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "bool"
            and len(node.args) == 1
            and _taint_unbound(chain, "bool", node.lineno)
        ):
            return is_tc_expr(node.args[0], chain)
        return False

    def is_neg_tc_expr(node: ast.AST, chain: list[_Scope]) -> bool:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return is_tc_expr(node.operand, chain)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.Or):
                return any(
                    is_neg_tc_expr(value, chain) or _literal_truth(value) is True
                    for value in node.values
                )
            return all(
                is_neg_tc_expr(value, chain) or _literal_truth(value) is True
                for value in node.values
            ) and any(is_neg_tc_expr(value, chain) for value in node.values)
        return False

    def syntactic_truth(node: ast.AST, chain: list[_Scope]) -> bool | None:
        if is_tc_expr(node, chain):
            return False
        if is_neg_tc_expr(node, chain):
            return True
        truth = _literal_truth(node)
        if truth is not None:
            return truth
        evaluated = _const_eval(
            node, unbound=lambda name: _taint_unbound(chain, name, getattr(node, "lineno", 0))
        )
        truth = _const_truth_value(evaluated)
        if truth is not None:
            return truth
        return None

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
                if _EXIT_FALL not in _stmt_exits(
                    stmt, suite_chain, lambda test: syntactic_truth(test, suite_chain)
                ):
                    break  # following siblings are unreachable

        if isinstance(node, ast.If):
            truth = syntactic_truth(node.test, chain)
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
            truth = syntactic_truth(node.test, chain)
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
                truth = syntactic_truth(value, chain)
                if (isinstance(node.op, ast.Or) and truth is True) or (
                    isinstance(node.op, ast.And) and truth is False
                ):
                    break
            return
        if isinstance(node, ast.IfExp):
            truth = syntactic_truth(node.test, chain)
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
            if node.msg is not None and syntactic_truth(node.test, chain) is not True:
                walk(node.msg, in_function, chain, declared)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)) and _iter_emptiness(node.iter) is True:
            walk(node.iter, in_function, chain, declared)
            walk_suite(node.orelse, in_function, chain, declared)
            return
        if isinstance(node, ast.Compare):
            # BH26-9: a comparator after a decided comparison
            # never evaluates (``1 == 2 == exec(...)``).
            operands = [node.left, *node.comparators]
            for position, operand in enumerate(operands):
                walk(operand, in_function, chain, declared)
                if position < len(node.ops):
                    held = _compare_held(operand, node.ops[position], operands[position + 1])
                    if held is False or held is _RAISES:
                        break
            return
        if isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            # BH26-9: handlers are reachable only when the try
            # body can raise; the else suite only when it can
            # fall through. Dead exec in either cannot taint.
            truth_fn = lambda test: syntactic_truth(test, chain)  # noqa: E731
            walk_suite(node.body, in_function, chain, declared)
            if _suite_may_raise(node.body, chain, truth_fn):
                for handler in node.handlers:
                    if handler.type is not None:
                        walk(handler.type, in_function, chain, declared)
                    if declared and handler.name in declared:
                        note(handler, in_function)
                    walk_suite(handler.body, in_function, chain, declared)
            if _EXIT_FALL in _suite_exits(node.body, chain, truth_fn):
                walk_suite(node.orelse, in_function, chain, declared)
            walk_suite(node.finalbody, in_function, chain, declared)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            walk(node.iter, in_function, chain, declared)
            walk(node.target, in_function, chain, declared)
            if declared and bound_names(node.target) & declared:
                note(node, in_function)
            if _iter_emptiness(node.iter) is True:
                walk_suite(node.orelse, in_function, chain, declared)
                return
            walk_suite(node.body, in_function, chain, declared)
            # BH26-9: loop-else is dead when a provably non-empty
            # loop body always breaks/returns/raises.
            body_exits = _suite_exits(node.body, chain, lambda test: syntactic_truth(test, chain))
            if body_exits & {_EXIT_FALL, "continue"} or _iter_emptiness(node.iter) is not False:
                walk_suite(node.orelse, in_function, chain, declared)
            return
        if _TYPE_ALIAS is not None and isinstance(node, _TYPE_ALIAS):
            # BH26-9: a type-alias value is lazy; it never
            # evaluates at definition time.
            if node.name in tc_names | typing_aliases:
                note(node, in_function)
            return
        if isinstance(node, ast.Match):
            walk(node.subject, in_function, chain, declared)
            definite = False
            for case in node.cases:
                if definite:
                    break  # unreachable case: pattern/guard/body dead
                walk(case.pattern, in_function, chain, declared)
                guard_truth = syntactic_truth(case.guard, chain) if case.guard is not None else None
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
            # BH26-9: a value-less annotation binds nothing and a
            # deletion cannot flip the proven binding to true
            # (the name/attribute is simply gone afterwards).
            binds = not isinstance(node, ast.Delete) and not (
                isinstance(node, ast.AnnAssign) and node.value is None
            )
            if binds and any(target_mutates(target, assign_value, chain) for target in targets):
                note(node, in_function)
            if (
                isinstance(node, ast.AugAssign)
                and isinstance(node.op, ast.BitOr)
                and is_dict_ref(node.target, chain)
            ):
                # BH27-5: ``d = globals(); d |= {'TYPE_CHECKING': 1}``
                # and ``typing.__dict__ |= {...}`` mutate in place.
                if isinstance(node.value, ast.Dict):
                    if dict_arg_mutates(node.value, "TYPE_CHECKING"):
                        note(node, in_function)
                elif not isinstance(node.value, ast.Constant):
                    note(node, in_function)
            if declared and binds and isinstance(node, (ast.Assign, ast.AnnAssign)):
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
        if isinstance(node, ast.AnnAssign):
            # BH26-9: lazy (future) or local annotations never
            # evaluate; the target/value still do.
            if not future_annotations and not in_function:
                walk(node.annotation, in_function, chain, declared)
            walk(node.target, in_function, chain, declared)
            if node.value is not None:
                walk(node.value, in_function, chain, declared)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in node.decorator_list:
                walk(child, in_function, chain, declared)
            # Defaults evaluate; annotations only without the
            # future import (BH26-9). Type-parameter bounds are
            # lazy and never walked.
            for default in [
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d is not None),
            ]:
                walk(default, in_function, chain, declared)
            if not future_annotations:
                args = node.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                    if arg.annotation is not None:
                        walk(arg.annotation, in_function, chain, declared)
                for extra in (args.vararg, args.kwarg):
                    if extra is not None and extra.annotation is not None:
                        walk(extra.annotation, in_function, chain, declared)
                if node.returns is not None:
                    walk(node.returns, in_function, chain, declared)
            scope = _scope_info(
                "function", list(node.body), _param_names(node.args), _param_defaults(node.args)
            )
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
            for default in [
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d is not None),
            ]:
                walk(default, in_function, chain, declared)
            scope = _scope_info(
                "lambda", [node.body], _param_names(node.args), _param_defaults(node.args)
            )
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
                    if syntactic_truth(condition, comp_chain) is False:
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
            proven_lines = scope.typing_lines if attribute else scope.tc_lines
            import_line = proven_lines.get(name)
            # BH28-9: a star import after the typing import may
            # rebind the proven name (the source module may set
            # TYPE_CHECKING = True); one before it is overwritten
            # by the typing import itself.
            if any(
                star <= use_line and (import_line is None or star > import_line)
                for star in scope.star_lines
            ):
                return False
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
            if scope.kind == "module":
                # BH28-9: ``from typing import TYPE_CHECKING``
                # followed by ``from x import *`` -- the star
                # import may rebind the proven name to True.
                # A star import before the typing import is
                # overwritten by it and keeps the proof.
                proven_lines = scope.typing_lines if attribute else scope.tc_lines
                import_line = proven_lines.get(name)
                if any(
                    use_line == 0 or star <= use_line
                    for star in scope.star_lines
                    if import_line is None or star > import_line
                ):
                    return False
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
# group, evidence line, kind, provably dead, contains effect,
# construct, call count, guard fingerprint, effect weight,
# effect-bearing lines, enclosing-statement component, strong count).
_DeferredEntry = tuple[
    int,
    int,
    int,
    int,
    int,
    int | None,
    str,
    bool,
    bool,
    int,
    int,
    str,
    int,
    tuple[int, ...],
    int,
    int,
]


def _effect_weight(node: ast.AST) -> tuple[int, tuple[int, ...], int]:
    """Packing weight of a deferred region (BH26-7).

    Calls, awaits, and yields are strong effects; subscripts,
    attributes, and arithmetic are weak effects (each may invoke
    user code: ``__getitem__``, a property, a dunder) and count
    beyond a two-effect allowance, so a pack of twenty subscripts
    weighs like a pack of calls while ``FLAG or o.attr`` still
    weighs nothing. An attribute that is merely a call's function
    is not double-counted.
    """
    strong = 0
    weak = 0
    lines: set[int] = set()
    stack: list[tuple[ast.AST, bool]] = [(node, False)]
    while stack:
        child, is_call_func = stack.pop()
        if isinstance(child, (ast.Call, ast.Await, ast.Yield, ast.YieldFrom)):
            strong += 1
            lines.add(getattr(child, "lineno", 0))
        elif not is_call_func and (
            isinstance(child, (ast.Subscript, ast.Attribute, ast.BinOp))
            or (isinstance(child, ast.UnaryOp) and not isinstance(child.op, ast.Not))
        ):
            weak += 1
            # A wrapped BinOp chain shares one lineno (its leftmost
            # operand); the operator's own line is the right
            # operand's, so legitimately wrapped arithmetic spreads
            # its effects over the lines it occupies instead of
            # packing them onto the first (BH26-7 false charge).
            lines.add(
                child.right.lineno if isinstance(child, ast.BinOp) else getattr(child, "lineno", 0)
            )
        for field_name, value in ast.iter_fields(child):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        stack.append((item, False))
            elif isinstance(value, ast.AST):
                stack.append((value, isinstance(child, ast.Call) and field_name == "func"))
    weight = strong + max(0, weak - 2)
    return weight, tuple(sorted(line for line in lines if line)), strong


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
    # This file's own module literals, for cross-file resolution
    # by importers (BH28-2).
    module_literals: dict[str, _Literal] = field(default_factory=dict)
    # Same-line if header -> skip targets (else/elif clause lines):
    # an executed arc from the header to any other target proves
    # the same-line body ran (BH28-13).
    compound_skip: dict[int, frozenset[int]] = field(default_factory=dict)


def _case_line(source_lines: list[str], match: ast.Match, case: ast.match_case) -> int:
    """Line of the ``case`` keyword for a match case (BH28-13).

    The pattern node starts on a later line when the pattern is
    wrapped (``case (\n 1 | 2\n):``), but coverage.py records
    the case statement -- and its branch arcs -- on the keyword
    line. Scan back from the pattern to the match header.
    """
    for line in range(case.pattern.lineno, match.lineno, -1):
        if 1 <= line <= len(source_lines):
            stripped = source_lines[line - 1].strip()
            if stripped == "case" or stripped.startswith(("case ", "case\t", "case(")):
                return line
    return case.pattern.lineno


def _possible_arcs(
    tree: ast.Module, source_lines: list[str] | None = None
) -> tuple[dict[int, set[int]], set[int]]:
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

    def walk_suite(stmts: list[ast.stmt], after: set[int], exit_target: int = -1) -> None:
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
            walk_stmt(stmt, following, exit_target)

    def walk_stmt(node: ast.stmt, after: set[int], exit_target: int = -1) -> None:
        if isinstance(node, ast.If):
            targets = {_stmt_start(node.body[0])}
            if node.orelse:
                # With an else, both arcs enter a suite; the
                # following statement is not a possible target --
                # unless the body shares the header line
                # (``if x: A = 1`` / ``else: A = 2``), where
                # coverage.py arcs header -> after for the taken
                # body and header -> else for the untaken one
                # (BH28-13).
                targets.add(_stmt_start(node.orelse[0]))
                targets |= clause_lines(node.body, node.orelse)
                if node.body[0].lineno == node.lineno:
                    targets |= after
                complete.add(node.lineno)
            else:
                targets |= after
            # BH27-9: a terminating suite sharing the header line
            # (``if not xs: raise ValueError``) arcs from the
            # header straight to the enclosing scope's exit
            # (``if -> -defline``); refusing that genuine arc
            # rejects honest evidence outright.
            if _EXIT_FALL not in _suite_exits(node.body, None, _literal_truth) or (
                node.orelse and _EXIT_FALL not in _suite_exits(node.orelse, None, _literal_truth)
            ):
                targets.add(exit_target)
            add(node.lineno, targets)
            walk_suite(node.body, after, exit_target)
            walk_suite(node.orelse, after, exit_target)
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
                if node.body[0].lineno == node.lineno:
                    targets |= after
            else:
                targets |= after
            if _EXIT_FALL not in _suite_exits(node.body, None, _literal_truth):
                targets.add(exit_target)
            add(node.lineno, targets)
            walk_suite(node.body, {node.lineno}, exit_target)
            walk_suite(node.orelse, after, exit_target)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.lineno, {_stmt_start(node.body[0]), -node.lineno} | after)
            walk_suite(node.body, {-node.lineno}, -node.lineno)
        elif isinstance(node, ast.ClassDef):
            add(node.lineno, {_stmt_start(node.body[0]), -node.lineno} | after)
            walk_suite(node.body, after, -node.lineno)
        elif isinstance(node, ast.Match):
            lines = source_lines or []
            case_lines = [_case_line(lines, node, case) for case in node.cases]
            for index, case in enumerate(node.cases):
                following = {case_lines[index + 1]} if index + 1 < len(node.cases) else set(after)
                case_targets = {_stmt_start(case.body[0])} | following | after
                if _EXIT_FALL not in _suite_exits(case.body, None, _literal_truth):
                    case_targets.add(exit_target)
                add(case_lines[index], case_targets)
                if case.pattern.lineno != case_lines[index]:
                    add(case.pattern.lineno, case_targets)
                complete.add(case_lines[index])
                walk_suite(case.body, after, exit_target)
        elif isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            handler_lines = {handler.lineno for handler in node.handlers}
            body_after = set(after) | handler_lines
            if node.orelse:
                body_after.add(_stmt_start(node.orelse[0]))
            if node.finalbody:
                body_after.add(_stmt_start(node.finalbody[0]))
            walk_suite(node.body, body_after, exit_target)
            for handler in node.handlers:
                walk_suite(handler.body, after, exit_target)
            walk_suite(node.orelse, after, exit_target)
            walk_suite(node.finalbody, after, exit_target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            walk_suite(node.body, after, exit_target)

    walk_suite(tree.body, {-1})
    return possible, complete


def _suites_of(node: ast.AST) -> list[list[ast.stmt]]:
    suites: list[list[ast.stmt]] = []
    for attr in ("body", "orelse", "finalbody"):
        suite = getattr(node, attr, None)
        if isinstance(suite, list) and suite and isinstance(suite[0], ast.stmt):
            suites.append(suite)
    return suites


def _canonical_const(value: object) -> str:
    if isinstance(value, dict):
        items = sorted(
            f"{_canonical_const(key)}:{_canonical_const(item)}" for key, item in value.items()
        )
        return "dict{" + ",".join(items) + "}"
    if isinstance(value, (set, frozenset)):
        return "set{" + ",".join(sorted(_canonical_const(item) for item in value)) + "}"
    if isinstance(value, (list, tuple)):
        kind = "list" if isinstance(value, list) else "tuple"
        return kind + "[" + ",".join(_canonical_const(item) for item in value) + "]"
    return f"{type(value).__name__}:{value!r}"


def _bounded_descriptor(descriptor: str) -> str:
    """Descriptor capped by hashing, never by dropping (BH30-6/9).

    A descriptor longer than 512 chars (a long literal, a wide
    sibling-argument list) is replaced by its SHA-256, so the
    fingerprint stays bounded while distinct values still
    distinguish -- the previous cap returned ``None`` and the
    name silently never resolved. The residual bound is a
    SHA-256 collision, stated rather than assumed away.
    """
    if len(descriptor) <= 512:
        return descriptor
    return f"sha256:{hashlib.sha256(descriptor.encode()).hexdigest()}"


def _literal_program_is_readonly(code: str, mode: str) -> bool:
    """Literal ``eval``/``exec`` program that cannot bind (BH30-8).

    A proven-literal program with no store/delete/import/def/
    walrus and no namespace-mutating builtin name reads the
    namespace exactly like the same expression spelled inline,
    so it must not void every literal in the file the way a
    computed or assigning program does. A call inside it can
    still have side effects, exactly like an ordinary call in
    the file, which the literal maps already tolerate.
    """
    try:
        parsed = ast.parse(code, mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        return False
    for child in ast.walk(parsed):
        if isinstance(
            child,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Import,
                ast.ImportFrom,
                ast.Global,
                ast.Nonlocal,
                ast.NamedExpr,
                ast.Delete,
            ),
        ):
            return False
        if isinstance(child, ast.Name) and (
            isinstance(child.ctx, (ast.Store, ast.Del))
            or child.id
            in {"exec", "eval", "setattr", "delattr", "globals", "vars", "locals", "__import__"}
        ):
            return False
        if isinstance(child, ast.Attribute) and child.attr == "__dict__":
            return False
    return True


# (descriptor, value node or None for a plain reference)
_Literal = tuple[str, "ast.expr | None"]


def _literal_maps(
    tree: ast.Module,
    seed_module: dict[str, _Literal] | None = None,
    seed_attr: dict[tuple[str, str], _Literal] | None = None,
    seed_subscript: dict[tuple[str, object], _Literal] | None = None,
) -> tuple[
    dict[str, _Literal], dict[tuple[str, str], _Literal], dict[tuple[str, object], _Literal]
]:
    """Exactly-once literal bindings in a file (BH27-1/BH28-2).

    Returns module-name, attribute (``(owner, attr)``), and
    subscript (``(owner, key)``) literal maps. A binding resolves
    only when it is bound exactly once, never mutated, and its
    value is a literal, a plain reference, a container of those,
    or an expression over already-resolved literals and
    unshadowed safe builtins (``x = 1 if FLAG else 0``,
    ``FLAG = bool(1)``) -- evaluated to a fixpoint so chains
    resolve in any order. Binding homes: plain/chained/tuple-
    unpack/walrus module assignments, assignments under a
    provably-true ``if`` or in a ``try`` body, ``globals()``
    subscript stores, class attributes (including dataclass
    fields and ``field(default=...)``), properties returning a
    literal, ``__init__`` ``self.x`` literal/default bindings,
    module instance attributes, ``SimpleNamespace`` keywords,
    and module subscript stores (``CFG['on'] = True``).
    Multiply-bound, computed-from-unknown, mutated, or
    function-local names do not resolve: general dataflow stays
    out of scope, and a rename to such a name keeps the stated
    rename exemption.

    BH29-2: ``seed_*`` carries literals proven in another file
    (cross-file constants) into the fixpoint, so importer-side
    derivations (``F = FLAG``, ``CFG = {'on': FLAG}``, a class
    attribute alias, a tuple-unpack alias) resolve exactly like
    their same-file forms instead of being computed before the
    external literals were merged. A seed defeated by a local
    mutation is dropped, never trusted.
    """
    bound_counts: dict[str, int] = {}

    def count_bindings(node: ast.AST, in_scope: bool, global_names: frozenset[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not in_scope:
                bound_counts[node.name] = bound_counts.get(node.name, 0) + 1
            declared = frozenset(
                name
                for stmt in ast.walk(node)
                if isinstance(stmt, ast.Global)
                for name in stmt.names
            )
            for child in [*node.decorator_list, node.args]:
                count_bindings(child, in_scope, global_names)
            for stmt in node.body:
                count_bindings(stmt, True, declared)
            return
        if isinstance(node, ast.ClassDef):
            if not in_scope:
                bound_counts[node.name] = bound_counts.get(node.name, 0) + 1
            for child in [*node.decorator_list, *node.bases]:
                count_bindings(child, in_scope, global_names)
            for stmt in node.body:
                count_bindings(stmt, True, frozenset())
            return
        if isinstance(node, ast.Lambda):
            count_bindings(node.body, True, frozenset())
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if not in_scope or node.id in global_names:
                bound_counts[node.id] = bound_counts.get(node.id, 0) + 1
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if not in_scope or bound in global_names:
                    bound_counts[bound] = bound_counts.get(bound, 0) + 1
        elif (
            isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and node.name
            and not in_scope
        ):
            bound_counts[node.name] = bound_counts.get(node.name, 0) + 1
        elif isinstance(node, ast.MatchMapping) and node.rest and not in_scope:
            bound_counts[node.rest] = bound_counts.get(node.rest, 0) + 1
        for child in ast.iter_child_nodes(node):
            count_bindings(child, in_scope, global_names)

    count_bindings(tree, False, frozenset())
    # BH30-8: operator getter bindings proven by a module-level
    # ``from operator import attrgetter`` (exactly that import).
    getter_bindings: dict[str, str] = {}
    for _import_node in _module_level_imports(tree):
        if (
            isinstance(_import_node, ast.ImportFrom)
            and _import_node.level == 0
            and _import_node.module == "operator"
        ):
            for _alias in _import_node.names:
                if _alias.name in {"attrgetter", "itemgetter"}:
                    getter_bindings[_alias.asname or _alias.name] = _alias.name
    dynamic_namespace = False
    namespace_key_writes: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr in {"exec", "eval"}:
                dynamic_namespace = True
            elif isinstance(func, ast.Name) and func.id in {"exec", "eval"}:
                # BH30-8: a readonly literal program (``eval('FLAG')``)
                # does not void the file's literals; a computed,
                # assigning, or namespace-carrying one still does.
                code = _const_eval(node.args[0]) if len(node.args) == 1 else None
                if not (
                    isinstance(code, str)
                    and not node.keywords
                    and bound_counts.get(func.id, 0) == 0
                    and _literal_program_is_readonly(code, func.id)
                ):
                    dynamic_namespace = True
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            container = node.value
            if (
                isinstance(container, ast.Call)
                and isinstance(container.func, ast.Name)
                and container.func.id in {"globals", "vars", "locals"}
            ) or (isinstance(container, ast.Attribute) and container.attr == "__dict__"):
                key = _const_eval(node.slice)
                if isinstance(key, str):
                    namespace_key_writes[key] = namespace_key_writes.get(key, 0) + 1
                else:
                    dynamic_namespace = True
    if dynamic_namespace:
        return {}, {}, {}

    # Candidate bindings: (key, value expression, defining node id)
    module_candidates: list[tuple[str, ast.expr, int]] = []
    # (key, value, line, priority): the effective binding is the
    # highest priority, then latest line -- an ``__init__``
    # ``self.x`` binding (priority 2) shadows the class attribute,
    # and a later ``C.FLAG = ...`` shadows the class body.
    attr_candidates: list[tuple[tuple[str, str], ast.expr, int, int]] = []
    subscript_candidates: list[tuple[tuple[str, object], ast.expr, int, int]] = []
    defining_attr_stores: set[int] = set()

    def pair_module(target: ast.AST, value: ast.expr, stmt: ast.stmt) -> None:
        if isinstance(target, ast.Name):
            module_candidates.append((target.id, value, id(stmt)))
        elif isinstance(target, ast.Starred):
            pair_module(target.value, value, stmt)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if (
                isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)
                and not any(isinstance(elt, ast.Starred) for elt in target.elts)
            ):
                for target_elt, value_elt in zip(target.elts, value.elts, strict=True):
                    pair_module(target_elt, value_elt, stmt)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
            attr_candidates.append(((target.value.id, target.attr), value, stmt.lineno, 1))
            defining_attr_stores.add(id(target))
        elif isinstance(target, ast.Subscript):
            container = target.value
            if (
                isinstance(container, ast.Call)
                and isinstance(container.func, ast.Name)
                and container.func.id in {"globals", "vars", "locals"}
                and not container.args
            ):
                key = _const_eval(target.slice)
                if isinstance(key, str):
                    module_candidates.append((key, value, id(stmt)))
            elif isinstance(container, ast.Name):
                key = _const_eval(target.slice)
                if isinstance(key, (str, int)) and not isinstance(key, bool):
                    subscript_candidates.append(((container.id, key), value, stmt.lineno, 1))

    def collect_walrus(node: ast.AST, stmt: ast.AST) -> None:
        if isinstance(
            node,
            (
                ast.BoolOp,
                ast.IfExp,
                ast.Lambda,
                ast.ListComp,
                ast.SetComp,
                ast.DictComp,
                ast.GeneratorExp,
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
            ),
        ):
            return
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            module_candidates.append((node.target.id, node.value, id(stmt)))
        for child in ast.iter_child_nodes(node):
            collect_walrus(child, stmt)

    def collect_module(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    pair_module(target, stmt.value, stmt)
                # SimpleNamespace keywords bind attributes.
                if (
                    isinstance(stmt.value, ast.Call)
                    and (
                        (
                            isinstance(stmt.value.func, ast.Name)
                            and stmt.value.func.id == "SimpleNamespace"
                        )
                        or (
                            isinstance(stmt.value.func, ast.Attribute)
                            and stmt.value.func.attr == "SimpleNamespace"
                        )
                    )
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    for keyword in stmt.value.keywords:
                        if keyword.arg is not None:
                            attr_candidates.append(
                                ((stmt.targets[0].id, keyword.arg), keyword.value, stmt.lineno, 1)
                            )
                collect_walrus(stmt.value, stmt)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                pair_module(stmt.target, stmt.value, stmt)
                collect_walrus(stmt.value, stmt)
            elif isinstance(stmt, ast.Expr):
                collect_walrus(stmt.value, stmt)
            elif isinstance(stmt, ast.If):
                truth = _literal_truth(stmt.test)
                if truth is True:
                    collect_module(stmt.body)
                elif truth is False:
                    collect_module(stmt.orelse)
            elif isinstance(stmt, ast.Try) or (
                _TRY_STAR is not None and isinstance(stmt, _TRY_STAR)
            ):
                collect_module(stmt.body)

    collect_module(tree.body)

    # Class-derived attribute candidates.
    for stmt in tree.body:
        if not isinstance(stmt, ast.ClassDef):
            continue
        for class_stmt in stmt.body:
            if isinstance(class_stmt, ast.Assign):
                for target in class_stmt.targets:
                    if isinstance(target, ast.Name):
                        attr_candidates.append(
                            ((stmt.name, target.id), class_stmt.value, class_stmt.lineno, 1)
                        )
                    elif (
                        isinstance(target, (ast.Tuple, ast.List))
                        and isinstance(class_stmt.value, (ast.Tuple, ast.List))
                        and len(target.elts) == len(class_stmt.value.elts)
                    ):
                        for target_elt, value_elt in zip(
                            target.elts, class_stmt.value.elts, strict=True
                        ):
                            if isinstance(target_elt, ast.Name):
                                attr_candidates.append(
                                    ((stmt.name, target_elt.id), value_elt, class_stmt.lineno, 1)
                                )
            elif (
                isinstance(class_stmt, ast.AnnAssign)
                and isinstance(class_stmt.target, ast.Name)
                and class_stmt.value is not None
            ):
                value = class_stmt.value
                # dataclasses.field(default=...) / default_factory
                if isinstance(value, ast.Call) and (
                    (isinstance(value.func, ast.Name) and value.func.id == "field")
                    or (isinstance(value.func, ast.Attribute) and value.func.attr == "field")
                ):
                    for keyword in value.keywords:
                        if keyword.arg == "default":
                            value = keyword.value
                        elif keyword.arg == "default_factory" and isinstance(
                            keyword.value, ast.Lambda
                        ):
                            value = keyword.value.body
                attr_candidates.append(
                    ((stmt.name, class_stmt.target.id), value, class_stmt.lineno, 1)
                )
            elif isinstance(class_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                is_property = any(
                    (isinstance(decorator, ast.Name) and decorator.id == "property")
                    or (isinstance(decorator, ast.Attribute) and decorator.attr == "property")
                    for decorator in class_stmt.decorator_list
                )
                if is_property and len(class_stmt.body) == 1:
                    only = class_stmt.body[0]
                    if isinstance(only, ast.Return) and only.value is not None:
                        attr_candidates.append(
                            ((stmt.name, class_stmt.name), only.value, class_stmt.lineno, 1)
                        )
                if class_stmt.name == "__init__":
                    defaults = _param_defaults(class_stmt.args)
                    for init_stmt in class_stmt.body:
                        targets: list[ast.expr] = []
                        init_value: ast.expr | None = None
                        if isinstance(init_stmt, ast.Assign):
                            targets = list(init_stmt.targets)
                            init_value = init_stmt.value
                        elif isinstance(init_stmt, ast.AnnAssign) and init_stmt.value is not None:
                            targets = [init_stmt.target]
                            init_value = init_stmt.value
                        if init_value is None:
                            continue
                        for target in targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and isinstance(target.value, ast.Name)
                                and target.value.id == "self"
                            ):
                                bound_value = init_value
                                if isinstance(init_value, ast.Name) and init_value.id in defaults:
                                    bound_value = defaults[init_value.id]
                                attr_candidates.append(
                                    ((stmt.name, target.attr), bound_value, init_stmt.lineno, 2)
                                )
                                defining_attr_stores.add(id(target))

    # Mutation defeats: an attribute store/delete/augassign of
    # the same attribute name anywhere but its defining binding,
    # or a setattr naming it, voids attribute resolution for
    # that attribute name (conservative across owners).
    mutated_attrs: set[str] = set()
    unknown_setattr = False
    mutated_mutable_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # BH30-8: a proven pure consumer (safe builtin,
            # operator getter extraction) does not mutate a
            # container passed to it; any other call may.
            pure_consumer = (
                isinstance(node.func, ast.Name)
                and node.func.id in _SAFE_BUILTINS
                and bound_counts.get(node.func.id, 0) == 0
            ) or (
                isinstance(node.func, ast.Call)
                and isinstance(node.func.func, ast.Name)
                and node.func.func.id in getter_bindings
            )
            if not pure_consumer:
                for arg in [*node.args, *(keyword.value for keyword in node.keywords)]:
                    if isinstance(arg, ast.Name):
                        mutated_mutable_names.add(arg.id)
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.attr not in {"get", "keys", "values", "items", "copy"}
            ):
                mutated_mutable_names.add(node.func.value.id)
        if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
            base: ast.AST = node
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name):
                mutated_mutable_names.add(base.id)
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and id(node) not in defining_attr_stores
        ):
            mutated_attrs.add(node.attr)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
        ):
            name = _const_eval(node.args[1])
            if isinstance(name, str):
                mutated_attrs.add(name)
            else:
                unknown_setattr = True
    if unknown_setattr:
        attr_candidates = []
    else:
        attr_candidates = [
            candidate for candidate in attr_candidates if candidate[0][1] not in mutated_attrs
        ]
    # A subscript literal is defeated by any other mutation of
    # its owner: method calls on it, passing it to a call,
    # deleting a key, or an unknown-key store.
    subscript_owners = {candidate[0][0] for candidate in subscript_candidates}
    defeated_owners: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in subscript_owners
            ):
                defeated_owners.add(node.func.value.id)
            for arg in [*node.args, *(keyword.value for keyword in node.keywords)]:
                if isinstance(arg, ast.Name) and arg.id in subscript_owners:
                    defeated_owners.add(arg.id)
        if isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    defeated_owners.add(target.value.id)
    subscript_candidates = [
        candidate for candidate in subscript_candidates if candidate[0][0] not in defeated_owners
    ]

    module_literals: dict[str, _Literal] = dict(seed_module or {})
    attr_literals: dict[tuple[str, str], _Literal] = dict(seed_attr or {})
    subscript_literals: dict[tuple[str, object], _Literal] = dict(seed_subscript or {})
    # Drop seeds a local mutation defeats (BH29-2): an attribute
    # store/delete/setattr naming the attribute, a subscript
    # owner mutation, or a mutable container passed/mutated here.
    if seed_attr:
        for key in list(attr_literals):
            if key in (seed_attr or {}) and (unknown_setattr or key[1] in mutated_attrs):
                del attr_literals[key]
    if seed_subscript:
        for key in list(subscript_literals):
            if key[0] in defeated_owners:
                del subscript_literals[key]
    if seed_module:
        for name, literal in list(module_literals.items()):
            if literal[0].startswith(("list[", "dict{", "set{")) and (
                name in mutated_mutable_names
            ):
                del module_literals[name]
    module_candidate_names = {candidate[0] for candidate in module_candidates}
    attr_candidate_keys = {candidate[0] for candidate in attr_candidates}

    def mutable_mutated(name: str) -> bool:
        return name in mutated_mutable_names

    def substitute(node: ast.AST) -> ast.AST:
        replaced = [False]

        class _Substitute(ast.NodeTransformer):
            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                literal = module_literals.get(name_node.id, (None, None))[1]
                if isinstance(name_node.ctx, ast.Load) and literal is not None:
                    replaced[0] = True
                    return copy.deepcopy(literal)
                return name_node

            def visit_Attribute(self, attr_node: ast.Attribute) -> ast.AST:
                owner = attr_node.value.id if isinstance(attr_node.value, ast.Name) else None
                if owner is not None:
                    literal = attr_literals.get((owner, attr_node.attr), (None, None))[1]
                    if literal is not None:
                        replaced[0] = True
                        return copy.deepcopy(literal)
                return self.generic_visit(attr_node)

            def visit_Subscript(self, sub_node: ast.Subscript) -> ast.AST:
                if isinstance(sub_node.value, ast.Name):
                    key = _const_eval(sub_node.slice)
                    if isinstance(key, (str, int)) and not isinstance(key, bool):
                        literal = subscript_literals.get((sub_node.value.id, key), (None, None))[1]
                        if literal is not None:
                            replaced[0] = True
                            return copy.deepcopy(literal)
                return self.generic_visit(sub_node)

        result: ast.AST = _Substitute().visit(copy.deepcopy(node))
        return result

    def dotted_owner(node: ast.AST) -> str | None:
        parts: list[str] = []
        cursor: ast.AST = node
        while isinstance(cursor, ast.Attribute):
            parts.append(cursor.attr)
            cursor = cursor.value
        if isinstance(cursor, ast.Name):
            return ".".join([cursor.id, *reversed(parts)])
        return None

    def str_key(node: ast.AST) -> str | None:
        """Literal string a key expression denotes in these maps."""
        folded = _const_eval(node)
        if isinstance(folded, str):
            return folded
        if isinstance(node, ast.Name):
            literal = module_literals.get(node.id)
            if (
                literal is not None
                and isinstance(literal[1], ast.Constant)
                and isinstance(literal[1].value, str)
            ):
                return literal[1].value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = str_key(node.left), str_key(node.right)
            if left is not None and right is not None:
                return left + right
        return None

    def evaluate(value: ast.expr, _depth: int = 0) -> _Literal | None:
        """Descriptor/value for a candidate binding, or None."""
        if _depth > 60:
            return None
        if isinstance(value, ast.Constant):
            if not _const_bounded(value.value):
                return None
            descriptor = _bounded_descriptor(_canonical_const(value.value))
            return (descriptor, ast.Constant(value=value.value))
        if isinstance(value, ast.Name):
            if value.id in module_literals:
                return module_literals[value.id]
            if value.id in module_candidate_names:
                return None  # pending a later fixpoint round
            return (f"ref:{value.id}", None)
        if isinstance(value, ast.Attribute):
            owner = dotted_owner(value.value)
            if owner is not None and (owner, value.attr) in attr_literals:
                return attr_literals[(owner, value.attr)]
            if owner is not None and (owner, value.attr) in attr_candidate_keys:
                return None  # pending a later fixpoint round
            parts: list[str] = []
            cursor: ast.AST = value
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            if isinstance(cursor, ast.Name):
                parts.append(cursor.id)
                return ("ref:" + ".".join(reversed(parts)), None)
            return None
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            descriptors = []
            for elt in value.elts:
                if isinstance(elt, ast.Starred):
                    return None
                evaluated = evaluate(elt, _depth + 1)
                if evaluated is None:
                    return None
                descriptors.append(evaluated[0])
            kind = {ast.Tuple: "tuple", ast.List: "list", ast.Set: "set"}[type(value)]
            descriptor = _bounded_descriptor(f"{kind}[{','.join(descriptors)}]")
            substituted = substitute(value)
            folded = _const_eval(substituted)
            return (
                descriptor,
                substituted
                if isinstance(substituted, ast.expr)
                and folded is not _NO_CONST
                and folded is not _RAISES
                else None,
            )
        if isinstance(value, ast.Dict):
            descriptors = []
            for key_node, value_node in zip(value.keys, value.values, strict=True):
                if key_node is None:
                    return None
                key_eval = evaluate(key_node, _depth + 1)
                value_eval = evaluate(value_node, _depth + 1)
                if key_eval is None or value_eval is None:
                    return None
                descriptors.append(f"{key_eval[0]}:{value_eval[0]}")
            descriptor = _bounded_descriptor("dict{" + ",".join(sorted(descriptors)) + "}")
            substituted = substitute(value)
            folded = _const_eval(substituted)
            return (
                descriptor,
                substituted
                if isinstance(substituted, ast.expr)
                and folded is not _NO_CONST
                and folded is not _RAISES
                else None,
            )
        dynamic = _dynamic_evaluate(value, _depth)
        if dynamic is not None:
            return dynamic
        substituted = substitute(value)
        remaining = {
            child.id
            for child in ast.walk(substituted)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }
        if not remaining <= {name for name in _SAFE_BUILTINS if bound_counts.get(name, 0) == 0}:
            return None
        # Attribute/subscript access on a literal was already
        # substituted or folds below; a call to anything but a
        # safe builtin is computed, not a literal.
        if any(
            isinstance(child, (ast.Attribute, ast.Subscript, ast.Call))
            and not (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id in _SAFE_BUILTINS
            )
            for child in ast.walk(substituted)
            if not isinstance(child, ast.Name)
        ) and any(
            isinstance(child, ast.Call)
            and not (isinstance(child.func, ast.Name) and child.func.id in _SAFE_BUILTINS)
            for child in ast.walk(substituted)
        ):
            return None
        folded = _const_eval(
            substituted,
            unbound=lambda name: name in _SAFE_BUILTINS and bound_counts.get(name, 0) == 0,
        )
        if folded is _NO_CONST or folded is _RAISES or not _const_bounded(folded):
            return None
        descriptor = _bounded_descriptor(_canonical_const(folded))
        if isinstance(folded, (bool, int, float, complex, str, bytes, type(None))):
            return (descriptor, ast.Constant(value=folded))
        return (descriptor, substituted if isinstance(substituted, ast.expr) else value)

    def _dynamic_evaluate(value: ast.expr, _depth: int) -> _Literal | None:
        """BH30-8 decidable dynamic consumers over these maps.

        ``getattr(owner, NAME)`` with a literal/local-literal name,
        ``owner.__dict__.get('k')`` / ``vars(owner).get('k')`` /
        ``globals().get('k')``, the subscript spellings,
        ``attrgetter``/``itemgetter`` extraction, and a readonly
        literal ``eval`` program resolve exactly like the plain
        attribute/subscript/name read. A computed name does not.
        """
        if isinstance(value, ast.Subscript):
            key = str_key(value.slice)
            if key is None:
                folded_key = _const_eval(value.slice)
                if isinstance(folded_key, int) and not isinstance(folded_key, bool):
                    owner = dotted_owner(value.value)
                    if owner is not None:
                        return subscript_literals.get((owner, folded_key))
                return None
            container = value.value
            if isinstance(container, ast.Attribute) and container.attr == "__dict__":
                owner = dotted_owner(container.value)
                return attr_literals.get((owner, key)) if owner is not None else None
            if (
                isinstance(container, ast.Call)
                and isinstance(container.func, ast.Name)
                and container.func.id in {"vars", "globals"}
                and bound_counts.get(container.func.id, 0) == 0
            ):
                if container.func.id == "globals" and not container.args:
                    return module_literals.get(key)
                if len(container.args) == 1:
                    owner = dotted_owner(container.args[0])
                    return attr_literals.get((owner, key)) if owner is not None else None
                return None
            owner = dotted_owner(container)
            return subscript_literals.get((owner, key)) if owner is not None else None
        if not isinstance(value, ast.Call):
            return None
        func = value.func
        if (
            isinstance(func, ast.Name)
            and func.id == "getattr"
            and len(value.args) >= 2
            and bound_counts.get("getattr", 0) == 0
        ):
            attr = str_key(value.args[1])
            owner = dotted_owner(value.args[0])
            if attr is not None and owner is not None:
                return attr_literals.get((owner, attr))
            return None
        if (
            isinstance(func, ast.Name)
            and func.id == "eval"
            and len(value.args) == 1
            and not value.keywords
            and bound_counts.get("eval", 0) == 0
        ):
            code = _const_eval(value.args[0])
            if isinstance(code, str) and _literal_program_is_readonly(code, "eval"):
                try:
                    inner = ast.parse(code, mode="eval").body
                except (SyntaxError, ValueError, RecursionError):
                    return None
                return evaluate(inner, _depth + 1)
            return None
        if isinstance(func, ast.Attribute) and func.attr == "get" and value.args:
            key = str_key(value.args[0])
            if key is None:
                return None
            receiver = func.value
            if isinstance(receiver, ast.Attribute) and receiver.attr == "__dict__":
                owner = dotted_owner(receiver.value)
                return attr_literals.get((owner, key)) if owner is not None else None
            if (
                isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Name)
                and receiver.func.id in {"vars", "globals"}
                and bound_counts.get(receiver.func.id, 0) == 0
            ):
                if receiver.func.id == "globals" and not receiver.args:
                    return module_literals.get(key)
                if len(receiver.args) == 1:
                    owner = dotted_owner(receiver.args[0])
                    return attr_literals.get((owner, key)) if owner is not None else None
                return None
            owner = dotted_owner(receiver)
            return subscript_literals.get((owner, key)) if owner is not None else None
        if (
            isinstance(func, ast.Call)
            and isinstance(func.func, ast.Name)
            and func.func.id in getter_bindings
            and bound_counts.get(func.func.id, 0) == 1
            and len(func.args) == 1
            and len(value.args) == 1
        ):
            kind = getter_bindings[func.func.id]
            key = str_key(func.args[0])
            owner = dotted_owner(value.args[0])
            if key is None or owner is None:
                return None
            if kind == "attrgetter":
                parts = key.split(".")
                return attr_literals.get((".".join([owner, *parts[:-1]]), parts[-1]))
            return subscript_literals.get((owner, key))
        return None

    effective_attr: dict[tuple[str, str], tuple[ast.expr, int, int]] = {}
    for key, value, line, priority in attr_candidates:
        current = effective_attr.get(key)
        if current is None or (priority, line) >= (current[2], current[1]):
            effective_attr[key] = (value, line, priority)
    effective_subscript: dict[tuple[str, object], tuple[ast.expr, int]] = {}
    for key, value, line, _priority in subscript_candidates:
        current_sub = effective_subscript.get(key)
        if current_sub is None or line >= current_sub[1]:
            effective_subscript[key] = (value, line)
    # Fixpoint (BH30-7): candidates may read literals bound
    # later in the file or in another map (``x = 1 if FLAG else
    # 0``), through derivation cycles of any length
    # (module -> attribute -> subscript -> module ...). A
    # dependency worklist replaces the old 8-round cap, which
    # silently stopped resolving past eight cycles: each
    # candidate is re-evaluated only when a key it reads
    # changes, so total evaluations are O(candidates + edges),
    # never rounds x candidates. A key whose value keeps
    # changing (an oscillating derivation) is poisoned --
    # dropped, never trusted -- after a few changes, which
    # also bounds the worklist.
    _candidates: list[tuple[tuple[Any, ...], ast.expr]] = []
    for name, value, _stmt in module_candidates:
        if name in module_literals:
            continue
        if bound_counts.get(name, 0) > 1:
            continue
        if bound_counts.get(name, 0) == 0 and namespace_key_writes.get(name, 0) != 1:
            continue
        if bound_counts.get(name, 0) == 1 and namespace_key_writes.get(name, 0):
            continue
        _candidates.append((("m", name), value))
    for key, (value, _line, _priority) in effective_attr.items():
        if bound_counts.get(key[0], 0) > 1 and key[0] not in {"self", "cls"}:
            continue
        _candidates.append((("a", key[0], key[1]), value))
    for key, (value, _line) in effective_subscript.items():
        if bound_counts.get(key[0], 0) != 1:
            continue
        _candidates.append((("s", key[0], key[1]), value))

    def _deps_of(value: ast.AST, _depth: int = 0) -> set[tuple[Any, ...]]:
        deps: set[tuple[Any, ...]] = set()
        if _depth > 8:
            return deps
        for child in ast.walk(value):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                deps.add(("m", child.id))
            elif isinstance(child, ast.Attribute):
                owner = dotted_owner(child.value)
                if owner is not None:
                    deps.add(("a", owner, child.attr))
            elif isinstance(child, ast.Subscript):
                key = _const_eval(child.slice)
                owner = dotted_owner(child.value)
                if owner is not None and isinstance(key, (str, int)) and not isinstance(key, bool):
                    deps.add(("s", owner, key))
            elif isinstance(child, ast.Call):
                func = child.func
                if isinstance(func, ast.Name) and func.id == "getattr" and len(child.args) >= 2:
                    attr = _const_eval(child.args[1])
                    owner = dotted_owner(child.args[0])
                    if isinstance(attr, str) and owner is not None:
                        deps.add(("a", owner, attr))
                elif isinstance(func, ast.Name) and func.id == "eval" and len(child.args) == 1:
                    code = _const_eval(child.args[0])
                    if isinstance(code, str) and _literal_program_is_readonly(code, "eval"):
                        try:
                            inner = ast.parse(code, mode="eval").body
                        except (SyntaxError, ValueError, RecursionError):
                            inner = None
                        if inner is not None:
                            deps |= _deps_of(inner, _depth + 1)
                elif isinstance(func, ast.Attribute) and func.attr == "get" and child.args:
                    key = _const_eval(child.args[0])
                    receiver = func.value
                    if isinstance(receiver, ast.Attribute) and receiver.attr == "__dict__":
                        owner = dotted_owner(receiver.value)
                        if isinstance(key, str) and owner is not None:
                            deps.add(("a", owner, key))
                    elif (
                        isinstance(receiver, ast.Call)
                        and isinstance(receiver.func, ast.Name)
                        and receiver.func.id == "vars"
                        and len(receiver.args) == 1
                    ):
                        owner = dotted_owner(receiver.args[0])
                        if isinstance(key, str) and owner is not None:
                            deps.add(("a", owner, key))
                    else:
                        owner = dotted_owner(receiver)
                        if (
                            owner is not None
                            and isinstance(key, (str, int))
                            and not isinstance(key, bool)
                        ):
                            deps.add(("s", owner, key))
                elif (
                    isinstance(func, ast.Call)
                    and isinstance(func.func, ast.Name)
                    and func.func.id in getter_bindings
                    and len(func.args) == 1
                    and len(child.args) == 1
                ):
                    key = _const_eval(func.args[0])
                    owner = dotted_owner(child.args[0])
                    if isinstance(key, str) and owner is not None:
                        if getter_bindings[func.func.id] == "attrgetter":
                            parts = key.split(".")
                            deps.add(("a", ".".join([owner, *parts[:-1]]), parts[-1]))
                        else:
                            deps.add(("s", owner, key))
        return deps

    _dependents: dict[tuple[Any, ...], list[int]] = {}
    for _index, (_key, _value) in enumerate(_candidates):
        for _dep in _deps_of(_value):
            if _dep != _key:
                _dependents.setdefault(_dep, []).append(_index)

    def _map_for(key: tuple[Any, ...]) -> dict[Any, _Literal]:
        if key[0] == "m":
            return module_literals
        if key[0] == "a":
            return attr_literals
        return subscript_literals

    def _map_key(key: tuple[Any, ...]) -> Any:
        return key[1] if key[0] == "m" else (key[1], key[2])

    _queue: list[int] = list(range(len(_candidates)))
    _in_queue: set[int] = set(_queue)
    _changes: dict[tuple[Any, ...], int] = {}
    _poisoned: set[tuple[Any, ...]] = set()
    _head = 0
    while _head < len(_queue):
        _index = _queue[_head]
        _head += 1
        _in_queue.discard(_index)
        key, value = _candidates[_index]
        if key in _poisoned:
            continue
        evaluated = evaluate(value)
        if evaluated is None:
            continue
        if key[0] == "m":
            folded = _const_eval(evaluated[1]) if evaluated[1] is not None else None
            if isinstance(folded, (list, dict, set)) and mutable_mutated(key[1]):
                continue
        target_map = _map_for(key)
        map_key = _map_key(key)
        if target_map.get(map_key) == evaluated:
            continue
        _changes[key] = _changes.get(key, 0) + 1
        if _changes[key] > 4:
            _poisoned.add(key)
            target_map.pop(map_key, None)
        else:
            target_map[map_key] = evaluated
        for _dependent in _dependents.get(key, ()):
            if _dependent not in _in_queue:
                _in_queue.add(_dependent)
                _queue.append(_dependent)
    return module_literals, attr_literals, subscript_literals


_LITERAL_DESCRIPTOR_RE = re.compile(
    r"=(?:bool|int|float|complex|str|bytes|bytearray|NoneType|sha256|ref|list|dict|set|tuple)"
    r"[^;,\]\)]*"
)


def _context_without_literals(context: tuple[str, ...]) -> tuple[str, ...]:
    """Call-site context with literal values abstracted (BH30-5).

    A dynamic/alias reference under ``if FLAG:`` must not make
    the callee body's signature flip with the literal: the
    guarded call line already charges as suite context, so
    carrying the value would double-charge one deadening (and
    charge an executed body through a ``global`` line coverage
    never records). The guard's presence and shape stay, so
    wrapping the call in a condition still changes the
    fingerprint; swapping one literal guard for another is the
    stated bound, charged at the call line itself.
    """
    return tuple(_LITERAL_DESCRIPTOR_RE.sub("=LIT", entry) for entry in context)


def _parent_descriptor_with(
    parents: list[tuple[ast.AST, str]],
    node: ast.AST,
    shape_fn: Any,
    cache: dict[Any, str] | None = None,
    cache_key: tuple[Any, ...] = (),
) -> str:
    """Reference fingerprint from its syntactic parents (BH28-3).

    BH30-9: sibling shapes of a wide call are computed once per
    call node (``cache``, keyed also by the caller's resolver
    identity) and the retained fingerprint is hash-bounded, so
    fingerprint volume is linear in references, never
    O(refs x args) strings. The position stays explicit; a
    changed sibling changes the cached shape string and hence
    its hash, exactly like the unbounded spelling.
    """
    parts: list[str] = []
    current: ast.AST = node
    for parent, field_name in reversed(parents[-3:]):
        if isinstance(parent, ast.Call):
            if current is parent.func:
                args = ",".join(shape_fn(arg, exact_consts=True) for arg in parent.args)
                kwargs = ",".join(
                    f"{keyword.arg}={shape_fn(keyword.value, exact_consts=True)}"
                    for keyword in parent.keywords
                )
                parts.append(_bounded_descriptor(f"call({args};{kwargs})"))
            else:
                position = next(
                    (index for index, arg in enumerate(parent.args) if arg is current), -1
                )
                keyword_name = next((kw.arg for kw in parent.keywords if kw.value is current), None)
                sibling_key = (id(parent), cache_key)
                siblings = cache.get(sibling_key) if cache is not None else None
                if siblings is None:
                    siblings = (
                        ",".join(shape_fn(arg, exact_consts=True) for arg in parent.args)
                        + ";"
                        + ",".join(
                            f"{kw.arg}={shape_fn(kw.value, exact_consts=True)}"
                            for kw in parent.keywords
                        )
                    )
                    if cache is not None:
                        cache[sibling_key] = siblings
                sibling_fp = _bounded_descriptor(siblings)
                func_fp = _bounded_descriptor(
                    shape_fn(parent.func, exact_names=True, exact_consts=True)
                )
                parts.append(
                    f"arg:{func_fp}"
                    f":{keyword_name if keyword_name is not None else position}"
                    f"({sibling_fp})"
                )
        elif isinstance(parent, ast.Attribute):
            parts.append(f"attr:{parent.attr}")
        elif isinstance(parent, ast.Subscript):
            if current is parent.value:
                parts.append(f"sub[{shape_fn(parent.slice, exact_consts=True)}]")
            else:
                parts.append(f"slice-of:{shape_fn(parent.value, exact_names=True)}")
        elif isinstance(parent, ast.Dict):
            key = next(
                (
                    key_node
                    for key_node, value_node in zip(parent.keys, parent.values, strict=True)
                    if value_node is current
                ),
                None,
            )
            parts.append(f"dict:{shape_fn(key, exact_consts=True) if key is not None else 'key'}")
        elif isinstance(parent, (ast.List, ast.Tuple, ast.Set)):
            parts.append(type(parent).__name__.lower())
        elif isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            parts.append(
                "assign:" + ",".join(shape_fn(target, exact_names=True) for target in targets)
            )
        elif isinstance(parent, ast.BoolOp):
            boolop_key = (id(parent), cache_key, "boolop")
            operands = cache.get(boolop_key) if cache is not None else None
            if operands is None:
                operands = ",".join(shape_fn(value, exact_consts=True) for value in parent.values)
                if cache is not None:
                    cache[boolop_key] = operands
            operand_position = next(
                (index for index, value in enumerate(parent.values) if value is current), -1
            )
            parts.append(
                f"boolop:{type(parent.op).__name__}:{operand_position}:"
                f"{_bounded_descriptor(operands)}"
            )
        elif isinstance(parent, ast.IfExp):
            branch = "body" if current is parent.body else "orelse"
            parts.append(f"ifexp:{branch}:{shape_fn(parent.test, exact_consts=True)}")
        elif isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(f"{field_name}-of:{parent.name}")
        elif isinstance(parent, ast.keyword):
            parts.append(f"keyword:{parent.arg}")
        elif isinstance(parent, ast.Starred):
            parts.append("starred")
        elif isinstance(parent, (ast.Return, ast.Yield, ast.YieldFrom, ast.Await, ast.Expr)):
            parts.append(type(parent).__name__.lower())
        elif isinstance(parent, ast.comprehension):
            parts.append(f"comp-{field_name}")
        else:
            parts.append(type(parent).__name__)
        current = parent
    return ">".join(parts)


def _classify_added_impl(
    path: str,
    source: bytes,
    added: set[int],
    executed: set[int],
    missing_lines: set[int],
    external_literals: dict[str, _Literal] | None = None,
    external_attributes: dict[tuple[str, str], _Literal] | None = None,
    external_subscripts: dict[tuple[str, object], _Literal] | None = None,
    external_callsites: dict[str, str] | None = None,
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
    except (UnicodeDecodeError, LookupError, ValueError) as error:
        raise ValueError(f"changed package file does not parse at head: {path}") from error
    parsed_tree = _parse_source(source)
    if parsed_tree is None:
        raise ValueError(f"changed package file does not parse at head: {path}")
    tree = parsed_tree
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
    deferred: list[_DeferredEntry] = []
    stmt_stack: list[int] = []
    case_prefix: dict[int, str] = {}
    handler_prefix: dict[int, str] = {}
    lambda_assign: dict[int, str] = {}
    for assign in ast.walk(tree):
        if isinstance(assign, (ast.Assign, ast.AnnAssign)):
            targets = assign.targets if isinstance(assign, ast.Assign) else [assign.target]
            target_fp = ",".join(_shape(t, exact_names=True) for t in targets)
            value = assign.value
            if value is not None:
                for child in ast.walk(value):
                    if isinstance(child, ast.Lambda):
                        lambda_assign[id(child)] = target_fp
    _taint_entry = _TAINT_CACHE.get(id(tree))
    if _taint_entry is not None and _taint_entry[0] is tree:
        taint = _taint_entry[1]
    else:
        taint = _tc_taint(tree)
        if len(_TAINT_CACHE) >= 64:
            _TAINT_CACHE.clear()
        _TAINT_CACHE[id(tree)] = (tree, taint)

    # BH27-1/BH28-2: exactly-once literal bindings (see
    # _literal_maps), plus cross-file constants imported from
    # another package file whose literal changed in this diff.
    module_literals, attr_literals, subscript_literals = _literal_maps(
        tree, external_literals, external_attributes, external_subscripts
    )
    own_module_literals = module_literals
    # Generic attribute resolution for ``self.x``: only when
    # every attribute binding of that name in the file agrees.
    generic_attr_literals: dict[str, _Literal] = {}
    for (_owner, _attr), _literal in attr_literals.items():
        existing = generic_attr_literals.get(_attr)
        if existing is None:
            generic_attr_literals[_attr] = _literal
        elif existing[0] != _literal[0]:
            generic_attr_literals[_attr] = ("", None)
    generic_attr_literals = {
        attr: literal for attr, literal in generic_attr_literals.items() if literal[0]
    }
    # Instance variables bound once to a local class constructor
    # resolve attribute literals through their class.
    _class_names = {stmt.name for stmt in tree.body if isinstance(stmt, ast.ClassDef)} | {
        owner for owner, _attr in (external_attributes or {})
    }
    instance_class: dict[str, str] = {}
    _instance_assignments: dict[str, int] = {}
    for _stmt in tree.body:
        if isinstance(_stmt, ast.Assign) and len(_stmt.targets) == 1:
            _target = _stmt.targets[0]
            if isinstance(_target, ast.Name):
                _instance_assignments[_target.id] = _instance_assignments.get(_target.id, 0) + 1
                if (
                    isinstance(_stmt.value, ast.Call)
                    and isinstance(_stmt.value.func, ast.Name)
                    and _stmt.value.func.id in _class_names
                ):
                    instance_class[_target.id] = _stmt.value.func.id
    instance_class = {
        name: class_name
        for name, class_name in instance_class.items()
        if _instance_assignments.get(name) == 1
    }
    # A module-level decorator definition carries the resolved
    # literals its body reads (``MODE`` inside ``deco``), so
    # flipping one conditionalizes the decorated body (BH27-1).
    module_def_descriptors: dict[str, str] = {}
    _top_level_bindings: dict[str, int] = {}
    for _stmt in tree.body:
        if isinstance(_stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _top_level_bindings[_stmt.name] = _top_level_bindings.get(_stmt.name, 0) + 1
        elif isinstance(_stmt, ast.Assign):
            for _target in _stmt.targets:
                for _child in ast.walk(_target):
                    if isinstance(_child, ast.Name) and isinstance(_child.ctx, ast.Store):
                        _top_level_bindings[_child.id] = _top_level_bindings.get(_child.id, 0) + 1
        elif isinstance(_stmt, (ast.Import, ast.ImportFrom)):
            for _alias in _stmt.names:
                _bound = _alias.asname or _alias.name.split(".")[0]
                _top_level_bindings[_bound] = _top_level_bindings.get(_bound, 0) + 1

    def _callable_descriptor(
        _node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    ) -> str | None:
        _reads = sorted(
            {
                _child.id
                for _child in ast.walk(_node)
                if isinstance(_child, ast.Name)
                and isinstance(_child.ctx, ast.Load)
                and _child.id in module_literals
            }
        )
        _defaults = []
        for _param, _default in sorted(_param_defaults(_node.args).items()):
            if isinstance(_default, ast.Name) and _default.id in module_literals:
                _defaults.append(f"{_param}={module_literals[_default.id][0]}")
            elif isinstance(_default, ast.Attribute):
                _owner = _default.value.id if isinstance(_default.value, ast.Name) else None
                if _owner is not None and (_owner, _default.attr) in attr_literals:
                    _defaults.append(f"{_param}={attr_literals[(_owner, _default.attr)][0]}")
        if not _reads and not _defaults:
            return None
        return (
            "def["
            + ",".join(f"{_read}={module_literals[_read][0]}" for _read in _reads)
            + "|defaults:"
            + ",".join(_defaults)
            + "]"
        )

    for _stmt in tree.body:
        if isinstance(_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            _top_level_bindings.get(_stmt.name, 0) == 1
        ):
            _descriptor = _callable_descriptor(_stmt)
            if _descriptor is not None:
                module_def_descriptors[_stmt.name] = _descriptor
        elif (
            isinstance(_stmt, ast.Assign)
            and len(_stmt.targets) == 1
            and isinstance(_stmt.targets[0], ast.Name)
            and isinstance(_stmt.value, ast.Lambda)
            and _top_level_bindings.get(_stmt.targets[0].id, 0) == 1
        ):
            _descriptor = _callable_descriptor(_stmt.value)
            if _descriptor is not None:
                module_def_descriptors[_stmt.targets[0].id] = _descriptor

    def _shadowed(name: str, chain: list[_Scope] | None) -> bool:
        if chain is None:
            return False
        for index, scope in enumerate(chain[1:], start=1):
            if scope.kind == "class" and index != len(chain) - 1:
                continue
            if name in scope.global_names:
                return False
            if (
                name in scope.bound_other
                or name in scope.tc_names
                or name in scope.typing_modules
                or scope.star_other
            ):
                return True
        return False

    # BH29-3: parameter defaults proven at every same-file call
    # site. A top-level definition whose every reference is a
    # direct call that never binds the parameter (no positional,
    # keyword, starred, or ** argument for it, no decorator, no
    # callback reference) reads its default exactly, so renaming
    # a call argument between two such parameters is decidable
    # like renaming between literal-bound module names. Any
    # other reference shape abstains and the rename exemption
    # for unproven arguments stands.
    _parent_map: dict[int, ast.AST] = {}
    for _node in ast.walk(tree):
        for _child in ast.iter_child_nodes(_node):
            _parent_map[id(_child)] = _node
    _all_def_spans: list[tuple[int, int, int]] = [
        (_node.lineno, _node.end_lineno or _node.lineno, id(_node))
        for _node in ast.walk(tree)
        if isinstance(_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
    ]
    _proven_param_defaults: list[tuple[int, int, int, str, _Literal]] = []
    for _stmt in tree.body:
        if not isinstance(_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if _top_level_bindings.get(_stmt.name, 0) != 1 or _stmt.decorator_list:
            continue
        _positional = [*_stmt.args.posonlyargs, *_stmt.args.args]
        _defaults = _param_defaults(_stmt.args)
        if not _defaults:
            continue
        _unbound_params = set(_defaults)
        for _node in ast.walk(tree):
            if not (
                isinstance(_node, ast.Name)
                and isinstance(_node.ctx, ast.Load)
                and _node.id == _stmt.name
            ):
                continue
            _parent = _parent_map.get(id(_node))
            if not (isinstance(_parent, ast.Call) and _parent.func is _node):
                _unbound_params = set()
                break
            if any(isinstance(_arg, ast.Starred) for _arg in _parent.args) or any(
                _keyword.arg is None for _keyword in _parent.keywords
            ):
                _unbound_params = set()
                break
            for _index, _arg in enumerate(_positional):
                if _index < len(_parent.args):
                    _unbound_params.discard(_arg.arg)
            for _keyword in _parent.keywords:
                if _keyword.arg is not None:
                    _unbound_params.discard(_keyword.arg)
        for _param in sorted(_unbound_params):
            _default = _defaults[_param]
            _param_literal: _Literal | None = None
            if isinstance(_default, ast.Name) and _default.id in module_literals:
                _param_literal = module_literals[_default.id]
            elif isinstance(_default, ast.Attribute) and isinstance(_default.value, ast.Name):
                _param_literal = attr_literals.get((_default.value.id, _default.attr))
            else:
                _folded = _const_eval(_default)
                if _folded is not _NO_CONST and _folded is not _RAISES and _const_bounded(_folded):
                    _param_literal = (
                        _bounded_descriptor(_canonical_const(_folded)),
                        ast.Constant(value=_folded)
                        if isinstance(_folded, (bool, int, float, complex, str, bytes, type(None)))
                        else None,
                    )
            if _param_literal is not None:
                _proven_param_defaults.append(
                    (
                        _stmt.lineno,
                        _stmt.end_lineno or _stmt.lineno,
                        id(_stmt),
                        _param,
                        _param_literal,
                    )
                )

    def _dotted_owner(node: ast.AST) -> str | None:
        parts: list[str] = []
        cursor: ast.AST = node
        while isinstance(cursor, ast.Attribute):
            parts.append(cursor.attr)
            cursor = cursor.value
        if isinstance(cursor, ast.Name):
            return ".".join([cursor.id, *reversed(parts)])
        return None

    def _dynamic_consumer_literal(
        node: ast.AST, chain: list[_Scope] | None, _depth: int
    ) -> _Literal | None:
        """BH30-8 decidable dynamic constant consumers.

        ``getattr(owner, NAME)`` with an exactly-once local
        literal name, ``owner.__dict__.get('k')`` /
        ``vars(owner).get('k')``, a readonly literal
        ``eval('FLAG')``, ``attrgetter``/``itemgetter``
        extraction, and ``sys.modules['pkg.mod'].FLAG`` (or the
        literal ``import_module`` spelling) resolve exactly like
        the plain read. A computed name does not resolve: that
        is the stated bound.
        """
        if _depth > 8:
            return None

        def str_key(expr: ast.AST) -> str | None:
            resolved = _resolve_str_const(expr, chain)
            if resolved is not None:
                return resolved
            folded = _const_eval(expr)
            return folded if isinstance(folded, str) else None

        def dynamic_module(expr: ast.AST) -> str | None:
            """Literal package module a dynamic reference names."""
            if isinstance(expr, ast.Subscript):
                module = _const_eval(expr.slice)
                if not isinstance(module, str):
                    return None
                container = expr.value
                if (
                    isinstance(container, ast.Attribute)
                    and container.attr == "modules"
                    and _module_ref(container.value, chain) == "sys"
                ) or (
                    isinstance(container, ast.Name)
                    and _from_import(chain, container.id) == ("sys", "modules")
                ):
                    return module
                return None
            if isinstance(expr, ast.Call) and expr.args:
                module = _const_eval(expr.args[0])
                if not isinstance(module, str):
                    return None
                func = expr.func
                if isinstance(func, ast.Name) and (
                    _from_import(chain, func.id) == ("importlib", "import_module")
                    or (
                        func.id == "__import__"
                        and (chain is None or _is_unbound_builtin(chain, "__import__"))
                    )
                ):
                    return module
                if (
                    isinstance(func, ast.Attribute)
                    and func.attr == "import_module"
                    and _module_ref(func.value, chain) == "importlib"
                ):
                    return module
            return None

        def owner_literal(owner: ast.AST, attr: str) -> _Literal | None:
            module = dynamic_module(owner)
            if module is not None:
                return attr_literals.get((module, attr))
            dotted = _dotted_owner(owner)
            if dotted is None:
                return None
            if dotted in {"self", "cls"}:
                return generic_attr_literals.get(attr)
            if _shadowed(dotted.split(".")[0], chain):
                return None
            literal = attr_literals.get((dotted, attr))
            if literal is not None:
                return literal
            if dotted in instance_class:
                return attr_literals.get((instance_class[dotted], attr))
            return None

        def container_element(dotted: str, key: str) -> _Literal | None:
            """``CFG['on']`` over a proven container literal."""
            literal = subscript_literals.get((dotted, key))
            if literal is not None:
                return literal
            if "." in dotted:
                return None
            container = module_literals.get(dotted)
            if container is None or not isinstance(container[1], ast.Dict):
                return None
            for key_node, value_node in zip(container[1].keys, container[1].values, strict=True):
                if key_node is not None and _const_eval(key_node) == key:
                    resolved = resolve_value(value_node, chain, _depth + 1)
                    if resolved is not None:
                        return resolved
                    folded = _const_eval(value_node)
                    if folded is not _NO_CONST and folded is not _RAISES:
                        return (_bounded_descriptor(_canonical_const(folded)), None)
            return None

        if isinstance(node, ast.Attribute):
            # ``sys.modules['pkg.mod'].C.FLAG``: collect the
            # attribute chain down to the dynamic module root.
            parts = [node.attr]
            cursor: ast.AST = node.value
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            module = dynamic_module(cursor)
            if module is not None:
                parts.reverse()
                return attr_literals.get((".".join([module, *parts[:-1]]), parts[-1]))
            return None
        if isinstance(node, ast.Subscript):
            key = str_key(node.slice)
            if key is None:
                return None
            container = node.value
            if isinstance(container, ast.Attribute) and container.attr == "__dict__":
                return owner_literal(container.value, key)
            if (
                isinstance(container, ast.Call)
                and isinstance(container.func, ast.Name)
                and container.func.id in {"vars", "globals"}
                and (chain is None or _is_unbound_builtin(chain, container.func.id))
            ):
                if container.func.id == "globals" and not container.args:
                    return module_literals.get(key)
                if len(container.args) == 1:
                    return owner_literal(container.args[0], key)
                return None
            dotted = _dotted_owner(container)
            if dotted is not None and not _shadowed(dotted.split(".")[0], chain):
                return container_element(dotted, key)
            return None
        if not isinstance(node, ast.Call):
            return None
        func = node.func
        if (
            isinstance(func, ast.Name)
            and func.id == "getattr"
            and len(node.args) >= 2
            and (chain is None or _is_unbound_builtin(chain, "getattr"))
        ):
            attr = str_key(node.args[1])
            return owner_literal(node.args[0], attr) if attr is not None else None
        if (
            isinstance(func, ast.Name)
            and func.id == "eval"
            and len(node.args) == 1
            and not node.keywords
            and (chain is None or _is_unbound_builtin(chain, "eval"))
        ):
            code = _const_eval(node.args[0])
            if isinstance(code, str) and _literal_program_is_readonly(code, "eval"):
                try:
                    inner = ast.parse(code, mode="eval").body
                except (SyntaxError, ValueError, RecursionError):
                    return None
                for child in ast.walk(inner):
                    if hasattr(child, "lineno"):
                        child.lineno = node.lineno
                return resolve_value(inner, chain, _depth + 1)
            return None
        if isinstance(func, ast.Attribute) and func.attr == "get" and node.args:
            key = str_key(node.args[0])
            if key is None:
                return None
            receiver = func.value
            if isinstance(receiver, ast.Attribute) and receiver.attr == "__dict__":
                return owner_literal(receiver.value, key)
            if (
                isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Name)
                and receiver.func.id in {"vars", "globals"}
                and (chain is None or _is_unbound_builtin(chain, receiver.func.id))
            ):
                if receiver.func.id == "globals" and not receiver.args:
                    return module_literals.get(key)
                if len(receiver.args) == 1:
                    return owner_literal(receiver.args[0], key)
                return None
            dotted = _dotted_owner(receiver)
            if dotted is not None and not _shadowed(dotted.split(".")[0], chain):
                return container_element(dotted, key)
            return None
        if isinstance(func, ast.Call) and len(func.args) == 1 and len(node.args) == 1:
            getter: str | None = None
            factory = func.func
            if isinstance(factory, ast.Name):
                imported = _from_import(chain, factory.id)
                if imported is not None and imported[0] == "operator":
                    getter = imported[1]
            elif (
                isinstance(factory, ast.Attribute)
                and _module_ref(factory.value, chain) == "operator"
            ):
                getter = factory.attr
            if getter in {"attrgetter", "itemgetter"}:
                key = str_key(func.args[0])
                if key is None:
                    return None
                if getter == "attrgetter":
                    parts = key.split(".")
                    owner: ast.AST = node.args[0]
                    for part in parts[:-1]:
                        owner = ast.Attribute(
                            value=cast(ast.expr, owner), attr=part, ctx=ast.Load()
                        )
                    return owner_literal(owner, parts[-1])
                dotted = _dotted_owner(node.args[0])
                if dotted is not None and not _shadowed(dotted.split(".")[0], chain):
                    return container_element(dotted, key)
        return None

    def resolve_value(
        node: ast.AST, chain: list[_Scope] | None, _depth: int = 0
    ) -> _Literal | None:
        """Resolved literal for a name/attribute/subscript use."""
        if _depth > 8:
            return None
        dynamic = _dynamic_consumer_literal(node, chain, _depth)
        if dynamic is not None:
            return dynamic
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                return None
            # BH29-3: exactly-once local literal and proven
            # parameter default resolution, before shadowing.
            if chain is not None:
                for start, end, def_id, param, proven_literal in _proven_param_defaults:
                    if param == node.id and start <= node.lineno <= end:
                        if any(
                            other_id != def_id
                            and other_start <= node.lineno <= other_end
                            and (other_end - other_start) < (end - start)
                            for other_start, other_end, other_id in _all_def_spans
                        ):
                            continue
                        return proven_literal
                for index in range(len(chain) - 1, 0, -1):
                    scope = chain[index]
                    if scope.kind == "class" and index != len(chain) - 1:
                        continue
                    if node.id in scope.global_names:
                        break
                    aliases = scope.alias_values.get(node.id, [])
                    if aliases:
                        if len(aliases) != 1:
                            return None
                        alias_line, alias_value = aliases[0]
                        if alias_line == 0 or alias_line > node.lineno:
                            return None
                        if any(
                            alias_line < rebound <= node.lineno
                            for rebound in scope.rebound_all.get(node.id, [])
                        ):
                            return None
                        if isinstance(alias_value, ast.Name) and alias_value.id == node.id:
                            return None
                        resolved_alias = resolve_value(alias_value, chain[: index + 1], _depth + 1)
                        if resolved_alias is not None:
                            return resolved_alias
                        folded = _const_eval(alias_value)
                        if (
                            folded is not _NO_CONST
                            and folded is not _RAISES
                            and _const_bounded(folded)
                        ):
                            return (
                                _bounded_descriptor(_canonical_const(folded)),
                                ast.Constant(value=folded)
                                if isinstance(
                                    folded, (bool, int, float, complex, str, bytes, type(None))
                                )
                                else None,
                            )
                        return None
                    if node.id in scope.bound_other or scope.star_other:
                        return None
            if _shadowed(node.id, chain):
                return None
            if node.id in module_literals:
                return module_literals[node.id]
            if node.id in module_def_descriptors:
                return (module_def_descriptors[node.id], None)
            return None
        if isinstance(node, ast.Attribute):
            owner = node.value
            if isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name):
                if _shadowed(owner.func.id, chain):
                    return None
                return attr_literals.get((owner.func.id, node.attr))
            parts: list[str] = []
            cursor: ast.AST = owner
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            if not isinstance(cursor, ast.Name):
                return None
            root = cursor.id
            if root in {"self", "cls"} and not parts:
                return generic_attr_literals.get(node.attr)
            if _shadowed(root, chain):
                return None
            owner_dotted = ".".join([root, *reversed(parts)])
            attr_literal = attr_literals.get((owner_dotted, node.attr))
            if attr_literal is not None:
                return attr_literal
            if not parts and root in instance_class:
                return attr_literals.get((instance_class[root], node.attr))
            return None
        if isinstance(node, ast.Subscript):
            key = _const_eval(node.slice)
            if not (isinstance(key, (str, int)) and not isinstance(key, bool)):
                return None
            container = node.value
            # BH29-2 consumers: ``constants.__dict__['FLAG']`` and
            # ``vars(constants)['FLAG']`` / ``globals()['FLAG']``.
            if (
                isinstance(container, ast.Attribute)
                and container.attr == "__dict__"
                and isinstance(key, str)
            ):
                dotted_owner_name: str | None = _dotted_owner(container.value)
                if dotted_owner_name is not None and not _shadowed(
                    dotted_owner_name.split(".")[0], chain
                ):
                    return attr_literals.get((dotted_owner_name, key))
                return None
            if (
                isinstance(container, ast.Call)
                and isinstance(container.func, ast.Name)
                and container.func.id in {"vars", "globals"}
                and (chain is None or _is_unbound_builtin(chain, container.func.id))
                and isinstance(key, str)
            ):
                if container.func.id == "globals" and not container.args:
                    return module_literals.get(key)
                if len(container.args) == 1:
                    dotted_owner_name = _dotted_owner(container.args[0])
                    if dotted_owner_name is not None:
                        return attr_literals.get((dotted_owner_name, key))
                return None
            dotted_owner_name = _dotted_owner(container)
            if dotted_owner_name is None or _shadowed(dotted_owner_name.split(".")[0], chain):
                return None
            return subscript_literals.get((dotted_owner_name, key))
        if isinstance(node, ast.Call):
            func = node.func
            # BH29-2 consumer: ``getattr(constants, 'FLAG')``.
            if (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= 2
                and (chain is None or _is_unbound_builtin(chain, "getattr"))
            ):
                attr = _const_eval(node.args[1])
                if isinstance(attr, str):
                    dotted_owner_name = _dotted_owner(node.args[0])
                    if dotted_owner_name is not None:
                        if dotted_owner_name in {"self", "cls"}:
                            return generic_attr_literals.get(attr)
                        if not _shadowed(dotted_owner_name.split(".")[0], chain):
                            getattr_literal = attr_literals.get((dotted_owner_name, attr))
                            if getattr_literal is not None:
                                return getattr_literal
                            if dotted_owner_name in instance_class:
                                return attr_literals.get((instance_class[dotted_owner_name], attr))
                return None
            # ``CFG.get('on')`` over a proven subscript home.
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and node.args
                and not node.keywords
            ):
                key = _const_eval(node.args[0])
                if isinstance(key, (str, int)) and not isinstance(key, bool):
                    dotted_owner_name = _dotted_owner(func.value)
                    if dotted_owner_name is not None and not _shadowed(
                        dotted_owner_name.split(".")[0], chain
                    ):
                        return subscript_literals.get((dotted_owner_name, key))
            return None
        return None

    def resolve_name(node: ast.AST, chain: list[_Scope] | None) -> str | None:
        resolved = resolve_value(node, chain)
        return resolved[0] if resolved is not None else None

    def shape(
        node: ast.AST | None,
        chain: list[_Scope] | None = None,
        *,
        exact_names: bool = False,
        exact_consts: bool = False,
    ) -> str:
        return _shape(
            node,
            exact_names=exact_names,
            exact_consts=exact_consts,
            resolver=lambda expr_node: resolve_name(expr_node, chain),
        )

    def substitute_literals(node: ast.AST, chain: list[_Scope] | None) -> ast.AST | None:
        """Node with resolvable literals inlined, or None.

        Abstains when the expression binds names itself (lambda /
        comprehension / walrus), where inlining could capture.
        """
        if any(
            isinstance(
                _child,
                (
                    ast.Lambda,
                    ast.NamedExpr,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                ),
            )
            for _child in ast.walk(node)
        ):
            return None
        replaced = [False]

        class _Substitute(ast.NodeTransformer):
            def _inline(self, expr_node: ast.AST) -> ast.AST | None:
                resolved = resolve_value(expr_node, chain)
                if resolved is not None and resolved[1] is not None:
                    replaced[0] = True
                    return copy.deepcopy(resolved[1])
                return None

            def visit_Name(self, name_node: ast.Name) -> ast.AST:
                return self._inline(name_node) or name_node

            def visit_Attribute(self, attr_node: ast.Attribute) -> ast.AST:
                inlined = self._inline(attr_node)
                return inlined if inlined is not None else self.generic_visit(attr_node)

            def visit_Subscript(self, sub_node: ast.Subscript) -> ast.AST:
                inlined = self._inline(sub_node)
                return inlined if inlined is not None else self.generic_visit(sub_node)

            def visit_Call(self, call_node: ast.Call) -> ast.AST:
                inlined = self._inline(call_node)
                return inlined if inlined is not None else self.generic_visit(call_node)

        result = _Substitute().visit(copy.deepcopy(node))
        return result if replaced[0] else None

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
    case_line_by_id: dict[int, int] = {}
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
        weight, effect_lines, strong = _effect_weight(node)
        deferred.append(
            (
                *region,
                group_counter[0],
                evidence,
                kind,
                dead,
                weight > 0,
                construct if construct is not None else group_counter[0],
                call_count,
                fingerprint,
                weight,
                effect_lines,
                stmt_stack[-1] if stmt_stack else group_counter[0],
                strong,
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
        # BH27-1: a guard over single-assignment module literals
        # (``if FLAG:``, ``if CFG['on']:``, ``if n > LIMIT:``)
        # folds with the literals inlined.
        substituted = substitute_literals(node, chain)
        if substituted is not None:
            truth = _literal_truth(substituted)
            if truth is not None:
                return truth
            if chain is not None:
                evaluated = _const_eval(
                    substituted, unbound=lambda name: _is_unbound_builtin(chain, name)
                )
                truth = _const_truth_value(evaluated)
                if truth is not None:
                    return truth
        # BH26-8: builtin calls on literal arguments decide the
        # guard (``all([]) or pack``, ``sum([]) and pack``) when
        # the builtin name is unshadowed in this scope chain.
        if chain is not None:
            evaluated = _const_eval(node, unbound=lambda name: _is_unbound_builtin(chain, name))
            truth = _const_truth_value(evaluated)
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
        substituted = substitute_literals(node, chain)
        if substituted is not None and empty_iter(substituted, chain):
            return True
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

    def handler_shape(node: ast.AST | None, chain: list[_Scope] | None = None) -> str:
        # ``except ValueError`` -> ``except (ValueError,)`` is the
        # same handler (BH24-15); unwrap a one-element tuple type.
        while isinstance(node, ast.Tuple) and len(node.elts) == 1:
            node = node.elts[0]
        return shape(node, chain, exact_names=True)

    def try_surface(body: list[ast.stmt], chain: list[_Scope]) -> str:
        """Exception surface of a try body (BH27-2).

        Handler reachability depends on what the try body can
        raise and on nested handlers that may intercept it first:
        widening an inner handler, retyping a raise, or changing
        a subscript/call that determines the exception type masks
        the outer handler exactly like broadening the outer
        handler itself. The fingerprint therefore carries every
        raise type, nested handler type, call identity (with
        exact constants), subscript, attribute, and operator in
        the try body, without descending into nested
        function/class/lambda bodies (their headers evaluate
        here; their bodies do not).
        """
        descriptors: list[tuple[int, int, str]] = []
        stack: list[ast.AST] = list(reversed(body))
        while stack:
            node = stack.pop()
            line = getattr(node, "lineno", 0)
            col = getattr(node, "col_offset", 0)
            if isinstance(node, ast.Raise):
                descriptors.append(
                    (
                        line,
                        col,
                        f"raise:{shape(node.exc, chain, exact_names=True, exact_consts=True)}",
                    )
                )
            elif isinstance(node, ast.ExceptHandler):
                descriptors.append((line, col, f"except:{handler_shape(node.type, chain)}"))
            elif isinstance(node, ast.Call):
                args = ",".join(shape(arg, chain, exact_consts=True) for arg in node.args)
                kwargs = ",".join(
                    f"{keyword.arg}={shape(keyword.value, chain, exact_consts=True)}"
                    for keyword in node.keywords
                )
                descriptors.append(
                    (
                        line,
                        col,
                        f"call:{shape(node.func, chain, exact_names=True, exact_consts=True)}"
                        f"({args};{kwargs})",
                    )
                )
            elif isinstance(node, ast.Subscript):
                descriptors.append(
                    (
                        line,
                        col,
                        f"sub:{shape(node.value, chain, exact_names=True, exact_consts=True)}"
                        f"[{shape(node.slice, chain, exact_consts=True)}]",
                    )
                )
            elif isinstance(node, ast.Attribute):
                descriptors.append(
                    (line, col, f"attr:{shape(node.value, chain, exact_names=True)}.{node.attr}")
                )
            elif isinstance(node, (ast.BinOp, ast.UnaryOp, ast.BoolOp)):
                descriptors.append((line, col, f"op:{type(node.op).__name__}"))
            elif isinstance(node, ast.Compare):
                descriptors.append(
                    (line, col, "cmp:" + ",".join(type(op).__name__ for op in node.ops))
                )
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                children: list[ast.AST] = [
                    *node.decorator_list,
                    *node.args.defaults,
                    *(d for d in node.args.kw_defaults if d is not None),
                ]
            elif isinstance(node, ast.ClassDef):
                children = [
                    *node.decorator_list,
                    *node.bases,
                    *(keyword.value for keyword in node.keywords),
                ]
            elif isinstance(node, ast.Lambda):
                children = [
                    *node.args.defaults,
                    *(d for d in node.args.kw_defaults if d is not None),
                ]
            else:
                children = list(ast.iter_child_nodes(node))
            stack.extend(reversed(children))
        descriptors.sort()
        return ";".join(descriptor for _line, _col, descriptor in descriptors)

    def args_fp(args: ast.arguments, chain: list[_Scope] | None = None) -> str:
        """Parameter identity fingerprint (BH26-3).

        Names, positional/keyword-only markers, and default
        presence/values are part of a callable's identity: renaming
        a parameter, adding a required one, dropping a default, or
        flipping a default value redirects every unchanged body
        line that the call site no longer reaches as written.
        """
        positional = [*args.posonlyargs, *args.args]
        defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(
            args.defaults
        )

        def param_fp(arg: ast.arg, default: ast.expr | None) -> str:
            default_shape = (
                shape(default, chain, exact_names=True, exact_consts=True)
                if default is not None
                else "-"
            )
            return f"{arg.arg}={default_shape}"

        parts = [param_fp(arg, default) for arg, default in zip(positional, defaults, strict=True)]
        if args.posonlyargs:
            parts.insert(len(args.posonlyargs), "/")
        if args.vararg is not None:
            parts.append(f"*{args.vararg.arg}")
        elif args.kwonlyargs:
            parts.append("*")
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
            parts.append(param_fp(arg, default))
        if args.kwarg is not None:
            parts.append(f"**{args.kwarg.arg}")
        return "(" + ",".join(parts) + ")"

    # BH28-3: call-site context. A function/method/lambda body
    # signature carries the fingerprint of every same-file
    # reference that can reach it -- call arguments, wrapper
    # (``list(g())`` vs ``g()``, ``asyncio.run(f())`` vs
    # ``f()``), dispatch-table/callback position, enclosing
    # conditional context, and rebinding (``f = lambda: None``)
    # -- so removing/redirecting the only call conditionalizes
    # the unchanged body exactly like wrapping it in a guard.
    # References from other files/tests are not visible here;
    # they prove themselves through execution evidence, and a
    # body that executed pays nothing. Renaming an unproven
    # call argument keeps the rename exemption (literal and
    # literal-bound arguments are exact).
    _callsites: dict[int, list[str]] = {}
    _class_bases: dict[str, list[str]] = {}
    _class_methods: dict[str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for _node in ast.walk(tree):
        if isinstance(_node, ast.ClassDef):
            _class_bases.setdefault(_node.name, []).extend(
                base.id for base in _node.bases if isinstance(base, ast.Name)
            )
            _methods = _class_methods.setdefault(_node.name, {})
            for _stmt in _node.body:
                if isinstance(_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _methods[_stmt.name] = _stmt
    _method_qualname: dict[int, str] = {}

    def _collect_qualnames(stmts: list[ast.stmt], prefix: str) -> None:
        for _stmt in stmts:
            if isinstance(_stmt, ast.ClassDef):
                _collect_qualnames(_stmt.body, f"{prefix}{_stmt.name}.")
            elif isinstance(_stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and prefix:
                _method_qualname[id(_stmt)] = f"{prefix}{_stmt.name}"

    _collect_qualnames(tree.body, "")

    def _external_callsite_fp(name: str) -> str:
        return (external_callsites or {}).get(name, "")

    _var_classes: dict[str, set[str]] = {}
    for _node in ast.walk(tree):
        if isinstance(_node, ast.Assign):
            for _target in _node.targets:
                if isinstance(_target, ast.Name):
                    if (
                        isinstance(_node.value, ast.Call)
                        and isinstance(_node.value.func, ast.Name)
                        and _node.value.func.id in _class_bases
                    ):
                        _var_classes.setdefault(_target.id, set()).add(_node.value.func.id)
                    else:
                        _var_classes.setdefault(_target.id, set()).add("")
    _instance_var_class = {
        name: next(iter(classes))
        for name, classes in _var_classes.items()
        if len(classes) == 1 and "" not in classes
    }
    for _name, _cls in _instance_var_class.items():
        instance_class.setdefault(_name, _cls)

    def _defining_class(class_name: str, method: str) -> str | None:
        seen: set[str] = set()
        queue = [class_name]
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            if method in _class_methods.get(current, {}):
                return current
            queue.extend(_class_bases.get(current, []))
        return None

    def _callable_bindings(stmts: list[ast.stmt]) -> dict[str, int]:
        bindings: dict[str, int] = {}
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bindings[stmt.name] = id(stmt)
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Lambda):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        bindings[target.id] = id(stmt.value)
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and isinstance(stmt.value, ast.Lambda)
            ):
                bindings[stmt.target.id] = id(stmt.value)
        return bindings

    class _Frame:
        __slots__ = ("kind", "scope", "callables", "class_name")

        def __init__(
            self,
            kind: str,
            scope: _Scope,
            callables: dict[str, int],
            class_name: str | None = None,
        ) -> None:
            self.kind = kind
            self.scope = scope
            self.callables = callables
            self.class_name = class_name

    _sibling_cache: dict[Any, str] = {}

    def _parent_descriptor(
        parents: list[tuple[ast.AST, str]], node: ast.AST, chain: list[_Scope]
    ) -> str:
        return _parent_descriptor_with(
            parents,
            node,
            lambda expr, exact_names=False, exact_consts=False: shape(
                expr, chain, exact_names=exact_names, exact_consts=exact_consts
            ),
            cache=_sibling_cache,
            cache_key=tuple(id(scope) for scope in chain),
        )

    def _note_callsite(
        key: int,
        parents: list[tuple[ast.AST, str]],
        node: ast.AST,
        frames: list[_Frame],
        context: tuple[str, ...],
        extra: str = "",
    ) -> None:
        chain = [frame.scope for frame in frames]
        descriptor = "|".join(context) + "#" + _parent_descriptor(parents, node, chain)
        if extra:
            descriptor += "#" + extra
        _callsites.setdefault(key, []).append(descriptor)

    def _resolve_callable(name: str, frames: list[_Frame]) -> int | None:
        crossed_function = False
        for index in range(len(frames) - 1, -1, -1):
            frame = frames[index]
            if frame.kind == "class" and crossed_function:
                continue
            if name in frame.callables:
                return frame.callables[name]
            if frame.kind in {"function", "lambda"} and name in frame.scope.global_names:
                return frames[0].callables.get(name)
            if name in frame.scope.bound_other or frame.scope.star_other:
                return None
            if frame.kind in {"function", "lambda", "comprehension"}:
                crossed_function = True
        return None

    def _receiver_class(node: ast.AST, frames: list[_Frame]) -> str | None:
        if isinstance(node, ast.Name):
            if node.id in {"self", "cls"}:
                for frame in reversed(frames):
                    if frame.class_name is not None:
                        return frame.class_name
                return None
            if node.id in _class_bases:
                return node.id
            return _instance_var_class.get(node.id) or instance_class.get(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id if node.func.id in _class_bases else None
        return None

    def _callable_key_of_expr(
        expr: ast.AST, frames: list[_Frame], module_only: bool = False
    ) -> int | None:
        if isinstance(expr, ast.Name):
            if module_only:
                return frames[0].callables.get(expr.id)
            return _resolve_callable(expr.id, frames)
        if isinstance(expr, ast.Lambda):
            return id(expr)
        if isinstance(expr, ast.Attribute):
            receiver_class = _receiver_class(expr.value, frames)
            if receiver_class is not None:
                defining = _defining_class(receiver_class, expr.attr)
                if defining is not None:
                    return id(_class_methods[defining][expr.attr])
        return None

    # BH30-5: exactly-once module-level callable aliases
    # (``g = f`` / ``g = C.m``); a load of the alias notes the
    # aliased body exactly like a load of the callable itself.
    # A multiply-bound alias does not resolve (stated bound).
    _module_callable_aliases: dict[str, ast.expr] = {}
    for _stmt in tree.body:
        _alias_target: ast.expr | None = None
        _alias_value: ast.expr | None = None
        if isinstance(_stmt, ast.Assign) and len(_stmt.targets) == 1:
            _alias_target, _alias_value = _stmt.targets[0], _stmt.value
        elif isinstance(_stmt, ast.AnnAssign):
            _alias_target, _alias_value = _stmt.target, _stmt.value
        if (
            isinstance(_alias_target, ast.Name)
            and _alias_value is not None
            and isinstance(_alias_value, (ast.Name, ast.Attribute))
            and _top_level_bindings.get(_alias_target.id, 0) == 1
        ):
            _module_callable_aliases[_alias_target.id] = _alias_value

    def _module_alias_key(name: str, frames: list[_Frame]) -> int | None:
        if name not in _module_callable_aliases:
            return None
        for frame in frames[1:]:
            if name in frame.scope.global_names:
                break
            if name in frame.scope.bound_other or frame.scope.star_other:
                return None
        seen: set[str] = set()
        current = name
        while current in _module_callable_aliases and current not in seen:
            seen.add(current)
            value = _module_callable_aliases[current]
            if isinstance(value, ast.Name):
                resolved = _resolve_callable(value.id, frames)
                if resolved is not None:
                    return resolved
                current = value.id
                continue
            return _callable_key_of_expr(value, frames)
        return None

    def _is_self_module_expr(node: ast.AST, chain: list[_Scope]) -> bool:
        """``sys.modules[__name__]`` denoting this very module."""
        if not isinstance(node, ast.Subscript):
            return False
        if not (isinstance(node.value, ast.Attribute) and node.value.attr == "modules"):
            return False
        if _module_ref(node.value.value, chain) != "sys":
            return False
        if isinstance(node.slice, ast.Name) and node.slice.id == "__name__":
            return True
        value = _const_eval(node.slice)
        return isinstance(value, str) and value == _module_name_for_path(path)

    def _namespace_kind(node: ast.AST, frames: list[_Frame]) -> str | None:
        """``globals``/``locals``/``vars`` namespace call kind, if proven."""
        chain = [frame.scope for frame in frames]
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"globals", "locals", "vars"}
            and _is_unbound_builtin(chain, node.func.id)
        ):
            return None
        if node.func.id == "globals" and not node.args:
            return "globals"
        if node.func.id == "locals" and not node.args and len(frames) == 1:
            return "globals"
        if (
            node.func.id == "vars"
            and len(node.args) == 1
            and _is_self_module_expr(node.args[0], chain)
        ):
            return "globals"
        if node.func.id == "vars" and not node.args and len(frames) == 1:
            return "globals"
        return None

    def _note_dynamic_callsite(
        node: ast.AST,
        frames: list[_Frame],
        context: tuple[str, ...],
        parents: list[tuple[ast.AST, str]],
        current_function: int | None,
    ) -> None:
        """BH29-3: dispatch/dynamic/monkeypatch call-site forms.

        A dispatch-table key swap, a ``globals()``/``getattr``/
        ``eval`` call, and a namespace ``setattr``/``update``
        monkeypatch all redirect a body exactly like removing
        its plain call; each form notes a fingerprint on the
        callable it reaches (or replaces), so losing or
        redirecting it conditionalizes the unchanged body.
        """
        chain = [frame.scope for frame in frames]
        use_line = getattr(node, "lineno", 0)

        def note(key: int | None, extra: str) -> None:
            if key is not None and key != current_function:
                _note_callsite(key, parents, node, frames, context, extra=extra)

        def element_key(container: ast.AST, key: object) -> int | None:
            if isinstance(container, ast.Name):
                found_element = _container_element(container.id, key, chain, use_line)
                if found_element is not None:
                    value, prefix = found_element
                    return _callable_key_of_expr(value, frames, module_only=len(prefix) == 1)
                return None
            if isinstance(container, ast.Dict):
                matched = [
                    value
                    for key_node, value in zip(container.keys, container.values, strict=True)
                    if key_node is not None and _const_eval(key_node) == key
                ]
                return _callable_key_of_expr(matched[-1], frames) if matched else None
            if (
                isinstance(container, (ast.List, ast.Tuple))
                and type(key) is int
                and -len(container.elts) <= key < len(container.elts)
            ):
                return _callable_key_of_expr(container.elts[key], frames)
            return None

        def call_args_fp(call: ast.Call) -> str:
            args = ",".join(shape(arg, chain, exact_consts=True) for arg in call.args)
            kwargs = ",".join(
                f"{keyword.arg}={shape(keyword.value, chain, exact_consts=True)}"
                for keyword in call.keywords
            )
            return f"({args};{kwargs})"

        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            value = getattr(node, "value", None)
            value_shape = (
                shape(value, chain, exact_names=True, exact_consts=True)
                if value is not None
                else ""
            )
            for target in targets:
                if not isinstance(target, ast.Subscript):
                    continue
                key = _const_eval(target.slice)
                if not (isinstance(key, (str, int)) and not isinstance(key, bool)):
                    continue
                if _namespace_kind(target.value, frames) == "globals" and isinstance(key, str):
                    note(
                        frames[0].callables.get(key),
                        f"rebind:namespace:{value_shape}",
                    )
                else:
                    note(
                        element_key(target.value, key),
                        f"dispatch-store:{value_shape}",
                    )
            return
        if not isinstance(node, ast.Call):
            return
        func = node.func
        # Dispatch extraction: ``H['a']()`` / ``H.get('a', d)()``.
        if isinstance(func, ast.Subscript):
            key = _const_eval(func.slice)
            if isinstance(key, (str, int)) and not isinstance(key, bool):
                if _namespace_kind(func.value, frames) == "globals" and isinstance(key, str):
                    note(
                        frames[0].callables.get(key),
                        f"dynamic:namespace-call{call_args_fp(node)}",
                    )
                else:
                    note(
                        element_key(func.value, key),
                        f"dispatch:call{call_args_fp(node)}",
                    )
            return
        if (
            isinstance(func, ast.Call)
            and isinstance(func.func, ast.Attribute)
            and func.func.attr == "get"
            and func.args
        ):
            key = _const_eval(func.args[0])
            if isinstance(key, (str, int)) and not isinstance(key, bool):
                receiver = func.func.value
                if _namespace_kind(receiver, frames) == "globals" and isinstance(key, str):
                    note(
                        frames[0].callables.get(key),
                        f"dynamic:namespace-call{call_args_fp(node)}",
                    )
                else:
                    found = element_key(receiver, key)
                    if found is None and len(func.args) >= 2:
                        found = _callable_key_of_expr(func.args[1], frames)
                    note(found, f"dispatch:call{call_args_fp(node)}")
            return
        # ``getattr(c, 'm')()`` / ``getattr(sys.modules[__name__], 'f')()``.
        if (
            isinstance(func, ast.Call)
            and isinstance(func.func, ast.Name)
            and func.func.id == "getattr"
            and len(func.args) >= 2
            and _is_unbound_builtin(chain, "getattr")
        ):
            attr = _const_eval(func.args[1])
            if isinstance(attr, str):
                if _is_self_module_expr(func.args[0], chain):
                    note(
                        frames[0].callables.get(attr),
                        f"dynamic:getattr-call{call_args_fp(node)}",
                    )
                else:
                    receiver_class = _receiver_class(func.args[0], frames)
                    if receiver_class is not None:
                        defining = _defining_class(receiver_class, attr)
                        if defining is not None:
                            note(
                                id(_class_methods[defining][attr]),
                                f"dispatch:getattr-call{call_args_fp(node)}",
                            )
            return
        if not isinstance(func, ast.Name):
            # ``globals().update(f=...)`` / ``H.update(a=...)``.
            if isinstance(func, ast.Attribute) and func.attr == "update":
                entries: list[tuple[object, ast.expr]] = [
                    (keyword.arg, keyword.value)
                    for keyword in node.keywords
                    if keyword.arg is not None
                ]
                if node.args and isinstance(node.args[0], ast.Dict):
                    entries.extend(
                        (_const_eval(key_node), value)
                        for key_node, value in zip(
                            node.args[0].keys, node.args[0].values, strict=True
                        )
                        if key_node is not None
                    )
                if _namespace_kind(func.value, frames) == "globals":
                    for key, value in entries:
                        if isinstance(key, str):
                            note(
                                frames[0].callables.get(key),
                                "rebind:namespace:"
                                + shape(value, chain, exact_names=True, exact_consts=True),
                            )
                else:
                    for key, value in entries:
                        if isinstance(key, (str, int)) and not isinstance(key, bool):
                            note(
                                element_key(func.value, key),
                                "dispatch-store:"
                                + shape(value, chain, exact_names=True, exact_consts=True),
                            )
            return
        # ``eval('f()')`` / ``exec('f()')`` literal programs.
        if func.id in {"eval", "exec"} and node.args and _is_unbound_builtin(chain, func.id):
            resolved = _resolve_code_const(node.args[0], chain)
            if resolved is not None:
                code, compile_mode = resolved
                try:
                    parsed = ast.parse(
                        code, mode="eval" if (compile_mode or func.id) == "eval" else "exec"
                    )
                except SyntaxError:
                    return
                for child in ast.walk(parsed):
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                        note(
                            frames[0].callables.get(child.id),
                            f"dynamic:{func.id}:{code}",
                        )
                    elif isinstance(child, ast.Attribute) and isinstance(child.ctx, ast.Load):
                        receiver_class = _receiver_class(child.value, frames)
                        if receiver_class is not None:
                            defining = _defining_class(receiver_class, child.attr)
                            if defining is not None:
                                note(
                                    id(_class_methods[defining][child.attr]),
                                    f"dynamic:{func.id}:{code}",
                                )
            return
        # ``setattr(module_or_class, 'name', value)`` monkeypatch.
        if func.id == "setattr" and len(node.args) >= 3 and _is_unbound_builtin(chain, "setattr"):
            attr = _const_eval(node.args[1])
            if isinstance(attr, str):
                value_shape = shape(node.args[2], chain, exact_names=True, exact_consts=True)
                if _is_self_module_expr(node.args[0], chain):
                    note(frames[0].callables.get(attr), f"rebind:setattr:{value_shape}")
                else:
                    receiver_class = _receiver_class(node.args[0], frames)
                    if receiver_class is not None:
                        defining = _defining_class(receiver_class, attr)
                        if defining is not None:
                            note(
                                id(_class_methods[defining][attr]),
                                f"rebind:setattr:{value_shape}",
                            )

    def _walk_callsites(
        node: ast.AST,
        frames: list[_Frame],
        context: tuple[str, ...],
        parents: list[tuple[ast.AST, str]],
        current_function: int | None,
    ) -> None:
        chain = [frame.scope for frame in frames]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in [*node.decorator_list, *node.args.defaults]:
                _walk_callsites(
                    child, frames, context, [*parents, (node, "decorator")], current_function
                )
            for child in (d for d in node.args.kw_defaults if d is not None):
                _walk_callsites(
                    child, frames, context, [*parents, (node, "default")], current_function
                )
            scope = _scope_info(
                "function", list(node.body), _param_names(node.args), _param_defaults(node.args)
            )
            frame = _Frame("function", scope, _callable_bindings(node.body))
            inner_context = (*context, f"def:{node.name}{args_fp(node.args, chain)}")
            for stmt in node.body:
                _walk_callsites(stmt, [*frames, frame], inner_context, [(node, "body")], id(node))
            return
        if isinstance(node, ast.ClassDef):
            for child in [*node.decorator_list, *node.bases]:
                _walk_callsites(
                    child, frames, context, [*parents, (node, "base")], current_function
                )
            for keyword in node.keywords:
                _walk_callsites(
                    keyword.value, frames, context, [*parents, (node, "keyword")], current_function
                )
            scope = _scope_info("class", list(node.body), [])
            callables = {
                stmt.name: id(stmt)
                for stmt in node.body
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            frame = _Frame("class", scope, callables, class_name=node.name)
            for base in node.bases:
                if isinstance(base, ast.Name):
                    for method in callables:
                        defining = _defining_class(base.id, method)
                        if defining is not None and defining != node.name:
                            base_method = _class_methods[defining][method]
                            _callsites.setdefault(id(base_method), []).append(
                                f"subclass-override:{node.name}:{method}"
                            )
            for stmt in node.body:
                _walk_callsites(
                    stmt,
                    [*frames, frame],
                    (*context, f"class:{node.name}"),
                    [(node, "body")],
                    current_function,
                )
            return
        if isinstance(node, ast.Lambda):
            for child in [
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d is not None),
            ]:
                _walk_callsites(
                    child, frames, context, [*parents, (node, "default")], current_function
                )
            scope = _scope_info(
                "lambda", [node.body], _param_names(node.args), _param_defaults(node.args)
            )
            frame = _Frame("lambda", scope, {})
            _walk_callsites(
                node.body,
                [*frames, frame],
                (*context, f"lambda{args_fp(node.args, chain)}"),
                [(node, "body")],
                id(node),
            )
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            targets: list[str] = []
            for generator in node.generators:
                targets.extend(
                    child.id for child in ast.walk(generator.target) if isinstance(child, ast.Name)
                )
            scope = _scope_info("comprehension", [], targets)
            frame = _Frame("comprehension", scope, {})
            for index, generator in enumerate(node.generators):
                _walk_callsites(
                    generator.iter,
                    frames if index == 0 else [*frames, frame],
                    context,
                    [*parents, (node, "iter")],
                    current_function,
                )
                for condition in generator.ifs:
                    _walk_callsites(
                        condition,
                        [*frames, frame],
                        context,
                        [*parents, (node, "if")],
                        current_function,
                    )
            parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for part in parts:
                _walk_callsites(
                    part, [*frames, frame], context, [*parents, (node, "elt")], current_function
                )
            return
        inner_context = context
        if isinstance(node, ast.If):
            inner_context = (*context, f"if:{shape(node.test, chain, exact_consts=True)}")
        elif isinstance(node, ast.While):
            inner_context = (*context, f"while:{shape(node.test, chain, exact_consts=True)}")
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            inner_context = (
                *context,
                f"for:{shape(node.target, chain, exact_names=True)}"
                f" in {shape(node.iter, chain, exact_consts=True)}",
            )
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            items = ",".join(
                shape(item.context_expr, chain, exact_names=True, exact_consts=True)
                for item in node.items
            )
            inner_context = (*context, f"with:{items}")
        elif isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            handlers = ",".join(handler_shape(handler.type, chain) for handler in node.handlers)
            inner_context = (*context, f"try:{handlers}")
        elif isinstance(node, ast.Match):
            inner_context = (
                *context,
                f"match:{shape(node.subject, chain, exact_names=True, exact_consts=True)}",
            )
        elif isinstance(node, ast.match_case):
            inner_context = (
                *context,
                f"case:{shape(node.pattern, chain, exact_consts=True)}"
                f" if {shape(node.guard, chain, exact_consts=True)}",
            )
        elif isinstance(node, ast.ExceptHandler):
            inner_context = (*context, f"except:{handler_shape(node.type, chain)}")
        _note_dynamic_callsite(node, frames, context, parents, current_function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            key = _resolve_callable(node.id, frames)
            note_context = context
            if key is None:
                alias_key = _module_alias_key(node.id, frames)
                key = alias_key
                note_context = _context_without_literals(context)
            if key is not None and key != current_function:
                _note_callsite(key, parents, node, frames, note_context)
            elif node.id in _class_bases and parents and isinstance(parents[-1][0], ast.Call):
                defining = _defining_class(node.id, "__init__")
                if defining is not None:
                    init = _class_methods[defining]["__init__"]
                    if id(init) != current_function:
                        _note_callsite(id(init), parents, node, frames, context)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            at_module = len(frames) == 1 or any(
                node.id in frame.scope.global_names for frame in frames[1:]
            )
            if at_module and node.id in frames[0].callables:
                parent = parents[-1][0] if parents else None
                value_shape = ""
                if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is not None:
                    value_shape = shape(parent.value, chain, exact_names=True, exact_consts=True)
                _note_callsite(
                    frames[0].callables[node.id],
                    parents,
                    node,
                    frames,
                    context,
                    extra=f"rebind:{value_shape}",
                )
        elif isinstance(node, ast.Attribute):
            receiver_class = _receiver_class(node.value, frames)
            if receiver_class is not None:
                defining = _defining_class(receiver_class, node.attr)
                if defining is not None:
                    method_node = _class_methods[defining][node.attr]
                    if isinstance(node.ctx, ast.Load) and id(method_node) != current_function:
                        _note_callsite(id(method_node), parents, node, frames, context)
                    elif isinstance(node.ctx, (ast.Store, ast.Del)):
                        parent = parents[-1][0] if parents else None
                        value_shape = ""
                        if (
                            isinstance(parent, (ast.Assign, ast.AnnAssign))
                            and parent.value is not None
                        ):
                            value_shape = shape(
                                parent.value, chain, exact_names=True, exact_consts=True
                            )
                        _note_callsite(
                            id(method_node),
                            parents,
                            node,
                            frames,
                            context,
                            extra=f"rebind:{value_shape}",
                        )
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and len(frames) == 1:
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound in frames[0].callables:
                    _callsites.setdefault(frames[0].callables[bound], []).append(
                        f"rebind:import:{alias.name}"
                    )
        for field_name, value in ast.iter_fields(node):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        _walk_callsites(
                            item,
                            frames,
                            inner_context,
                            [*parents, (node, field_name)],
                            current_function,
                        )
            elif isinstance(value, ast.AST):
                _walk_callsites(
                    value, frames, inner_context, [*parents, (node, field_name)], current_function
                )

    _module_frame = _Frame(
        "module", _scope_info("module", list(tree.body), []), _callable_bindings(tree.body)
    )
    for _stmt in tree.body:
        _walk_callsites(_stmt, [_module_frame], (), [], None)

    def callsite_fp(node_id: int) -> str:
        return ";".join(sorted(_callsites.get(node_id, [])))

    def visit(node: ast.AST, chain: list[_Scope], in_function: bool) -> None:
        if isinstance(node, ast.stmt):
            stmt_stack.append(id(node))
            try:
                visit_body(node, chain, in_function)
            finally:
                stmt_stack.pop()
        else:
            visit_body(node, chain, in_function)

    def visit_body(node: ast.AST, chain: list[_Scope], in_function: bool) -> None:
        # The suite's own scope decides alias/terminating proofs
        # for its statements (BH26-4: ``import sys as s`` and a
        # nested ``def _g(): raise`` bind in the function scope,
        # not the enclosing one the visit arrived with).
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            suite_chain = [item for item in chain if item.kind != "class"] + [
                _scope_info(
                    "function", list(node.body), _param_names(node.args), _param_defaults(node.args)
                )
            ]
        elif isinstance(node, ast.ClassDef):
            suite_chain = [*chain, _scope_info("class", list(node.body), [])]
        else:
            suite_chain = chain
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
                    stmt, suite_chain, lambda test: const_truth(test, suite_chain)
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
                add_deferred(
                    node.body,
                    kind="lambda",
                    dead=True,
                    fingerprint=(
                        f"lambda:{args_fp(node.args, chain)}:{lambda_assign.get(id(node), '')}"
                        f":calls[{callsite_fp(id(node))}]"
                        f":xcalls[{_external_callsite_fp(lambda_assign.get(id(node), ''))}]"
                    ),
                )
        elif isinstance(node, ast.IfExp):
            truth = const_truth(node.test, chain)
            # Exactly one branch evaluates; the construct costs at
            # most one same-line unit, not one per branch.
            fingerprint = f"ifexp:{shape(node.test, chain, exact_consts=True)}"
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
                    f"{shape(operand, chain, exact_consts=True)}={const_truth(operand, chain)}"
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
                if _provably_raises(value, chain):
                    decided = True
            # The first operand may itself decide the chain.
            first_truth = const_truth(node.values[0], chain)
            if (
                (isinstance(node.op, ast.Or) and first_truth)
                or (isinstance(node.op, ast.And) and first_truth is False)
                or _provably_raises(node.values[0], chain)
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
                        f"{shape(operand, chain, exact_consts=True)}:{type(op).__name__}"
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
                kind="assert-msg",
                dead=const_truth(node.test, chain) is True,
                fingerprint=f"assert:{shape(node.test, chain, exact_consts=True)}",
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
                f"{'async-' if gen.is_async else ''}"
                + shape(gen.target, chain, exact_names=True)
                + " in "
                + shape(gen.iter, chain, exact_consts=True)
                + "|"
                + ",".join(shape(cond, chain, exact_consts=True) for cond in gen.ifs)
                for gen in node.generators
            )
            for gen in node.generators:
                comp_constructs[id(gen)] = id(node)
            if isinstance(node, ast.DictComp):
                add_deferred(
                    node.key,
                    kind="comp-elt",
                    dead=dead,
                    construct=id(node),
                    fingerprint=fingerprint,
                )
                add_deferred(
                    node.value,
                    kind="comp-elt",
                    dead=dead,
                    construct=id(node),
                    fingerprint=fingerprint,
                )
            else:
                add_deferred(
                    node.elt,
                    kind="comp-elt",
                    dead=dead,
                    construct=id(node),
                    fingerprint=fingerprint,
                )
        elif isinstance(node, ast.comprehension):
            decided = empty_iter(node.iter, chain)
            for condition in node.ifs:
                add_deferred(
                    condition,
                    dead=decided,
                    construct=comp_constructs.get(id(node)),
                    fingerprint=f"compcond:{shape(node.iter, chain, exact_consts=True)}",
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
                fingerprint=f"handler:{handler_shape(node.type, chain)}",
            )
            add_suite_region(
                node.body,
                1,
                "handler-suite",
                id(node),
                handler_prefix.get(
                    id(node), f"handler:{handler_shape(node.type, chain)}:{node.name or '-'}"
                ),
            )
            add_header_body_deferred(node.body, node.lineno, first_is_conditional=False)
        elif isinstance(node, ast.match_case):
            # The pattern evaluates when its case line executes;
            # only its continuations are deferred. The guard is
            # conditional on the pattern matching.
            subject = match_subjects[-1] if match_subjects else ""
            case_fingerprint = (
                f"match:{subject}|{case_prefix.get(id(node), '')}"
                f"|{shape(node.pattern, chain, exact_consts=True)}"
                f"|{shape(node.guard, chain, exact_consts=True)}"
            )
            # BH28-13: the case keyword line is the evidence
            # line for a wrapped pattern; coverage.py records
            # neither the pattern continuation lines nor arcs
            # from them.
            add_deferred(
                node.pattern,
                evidence=case_line_by_id.get(id(node), node.pattern.lineno),
                kind="pattern",
                fingerprint=case_fingerprint,
            )
            add_deferred(
                node.guard,
                dead=node.guard is not None and const_truth(node.guard, chain) is False,
                fingerprint=case_fingerprint,
            )
            header_end = max(
                node.pattern.end_lineno or node.pattern.lineno,
                node.guard.end_lineno or 0 if node.guard is not None else 0,
            )
            add_header_body_deferred(
                node.body,
                node.body[0].lineno if node.body and node.body[0].lineno <= header_end else -1,
                first_is_conditional=True,
                kind="match-case",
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
        if isinstance(node, ast.If):
            truth = const_truth(node.test, chain)
            body_level = (
                3
                if _is_type_checking_test(node.test, chain, taint)
                else (2 if truth is False else 1)
            )
            fingerprint = f"If:{shape(node.test, chain, exact_consts=True)}"
            add_suite_region(node.body, body_level, "suite", id(node), fingerprint)
            add_suite_region(node.orelse, 2 if truth is True else 1, "suite", id(node), fingerprint)
        elif isinstance(node, ast.While):
            truth = const_truth(node.test, chain)
            body_level = (
                3
                if _is_type_checking_test(node.test, chain, taint)
                else (2 if truth is False else 1)
            )
            fingerprint = f"While:{shape(node.test, chain, exact_consts=True)}"
            add_suite_region(node.body, body_level, "suite", id(node), fingerprint)
            # BH26-1: a break inserted in the body makes the else
            # suite unreachable; its fingerprint carries the body's
            # exit set, and a provably-true test makes it dead.
            body_exits = _suite_exits(node.body, chain, lambda test: const_truth(test, chain))
            add_suite_region(
                node.orelse,
                2 if truth is True else 1,
                "suite",
                id(node),
                f"{fingerprint}:else:{sorted(body_exits)}",
            )
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            body_level = 2 if empty_iter(node.iter, chain) else 1
            fingerprint = (
                f"{'async-for' if isinstance(node, ast.AsyncFor) else 'for'}:"
                + shape(node.target, chain, exact_names=True)
                + " in "
                + shape(node.iter, chain, exact_consts=True)
            )
            add_suite_region(node.body, body_level, "suite", id(node), fingerprint)
            # BH26-1: loop-else reachability depends on the body's
            # exits (an inserted break) and on iter emptiness.
            body_exits = _suite_exits(node.body, chain, lambda test: const_truth(test, chain))
            else_dead = (
                not (body_exits & {_EXIT_FALL, "continue"}) and _iter_emptiness(node.iter) is False
            )
            add_suite_region(
                node.orelse,
                2 if else_dead else 1,
                "suite",
                id(node),
                f"{fingerprint}:else:{sorted(body_exits)}",
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decorators = ",".join(
                shape(decorator, chain, exact_names=True, exact_consts=True)
                for decorator in node.decorator_list
            )
            kind = "async-def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            if _is_generator_function(node):
                # A yield anywhere in the function's own scope
                # makes calling it return a generator without
                # running the body (BH25-8), like async-ness.
                kind = f"{kind}+gen"
            add_suite_region(
                node.body,
                1,
                "function-suite",
                id(node),
                f"{kind}:{node.name}{args_fp(node.args, chain)}:{decorators}"
                f":calls[{callsite_fp(id(node))}]"
                f":xcalls[{_external_callsite_fp(_method_qualname.get(id(node), node.name))}]",
            )
        elif isinstance(node, ast.ClassDef):
            header = ",".join(
                [
                    *(
                        shape(decorator, chain, exact_names=True, exact_consts=True)
                        for decorator in node.decorator_list
                    ),
                    *(
                        shape(base, chain, exact_names=True, exact_consts=True)
                        for base in node.bases
                    ),
                    *(
                        (keyword.arg or "**")
                        + "="
                        + shape(keyword.value, chain, exact_names=True, exact_consts=True)
                        for keyword in node.keywords
                    ),
                ]
            )
            add_suite_region(node.body, 1, "class-suite", id(node), f"class:{node.name}:{header}")
        elif isinstance(node, (ast.With, ast.AsyncWith)):

            def item_fp(item: ast.withitem) -> str:
                target = (
                    shape(item.optional_vars, chain, exact_names=True)
                    if item.optional_vars is not None
                    else "-"
                )
                return (
                    shape(item.context_expr, chain, exact_names=True, exact_consts=True)
                    + " as "
                    + target
                )

            items = ",".join(item_fp(item) for item in node.items)
            kind = "async-with" if isinstance(node, ast.AsyncWith) else "with"
            # BH28-5: a context manager whose __enter__ provably
            # raises makes the with body provably dead.
            body_level = (
                2 if any(_enter_terminating(item.context_expr, chain) for item in node.items) else 1
            )
            add_suite_region(node.body, body_level, "with-suite", id(node), f"{kind}:{items}")
        elif isinstance(node, ast.Match):
            # BH26-1: an earlier case widened or inserted masks
            # every later case; each case's fingerprint carries the
            # full prefix of earlier patterns/guards, not only its
            # own header.
            prefix_parts: list[str] = []
            case_lines = [_case_line(source_lines, node, case) for case in node.cases]
            for index, case in enumerate(node.cases):
                case_line_by_id[id(case)] = case_lines[index]
                next_case = case_lines[index + 1] if index + 1 < len(node.cases) else None
                for key in {case_lines[index], case.pattern.lineno}:
                    match_next[key] = next_case
                if case.body:
                    match_next.setdefault(case.body[0].lineno, next_case)
                guard_dead = case.guard is not None and const_truth(case.guard, chain) is False
                case_prefix[id(case)] = ";".join(prefix_parts)
                fingerprint = (
                    "match:"
                    # BH28-10: the subject identity is exact --
                    # unlike if/for/while, no branch arc leaves
                    # the subject line, so an abstracted rename
                    # charged nothing at all.
                    + shape(node.subject, chain, exact_names=True, exact_consts=True)
                    + "|"
                    + ";".join(prefix_parts)
                    + "|"
                    + shape(case.pattern, chain, exact_consts=True)
                    + "|"
                    + shape(case.guard, chain, exact_consts=True)
                )
                prefix_parts.append(
                    shape(case.pattern, chain, exact_consts=True)
                    + " if "
                    + shape(case.guard, chain, exact_consts=True)
                )
                add_suite_region(
                    case.body, 2 if guard_dead else 1, "match-suite", id(case), fingerprint
                )
                if (
                    case.guard is None
                    and isinstance(case.pattern, ast.MatchAs)
                    and (case.pattern.pattern is None)
                ):
                    for key in {case_lines[index], case.pattern.lineno}:
                        match_irrefutable[key] = node.lineno if index == 0 else None
                    if case.body:
                        match_irrefutable.setdefault(
                            case.body[0].lineno, node.lineno if index == 0 else None
                        )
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
            scope = _scope_info(
                "function", list(node.body), _param_names(node.args), _param_defaults(node.args)
            )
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
            scope = _scope_info(
                "lambda", [node.body], _param_names(node.args), _param_defaults(node.args)
            )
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
            # BH26-1: handler reachability depends on earlier
            # handlers and on whether the try body can raise;
            # try-else reachability depends on the body's exits
            # and may-raise. Neither was in any fingerprint, so
            # broadening an earlier handler or turning ``pass``
            # into ``raise`` masked the unchanged suite behind it.
            try_exits = _suite_exits(node.body, chain, lambda test: const_truth(test, chain))
            may_raise = _suite_may_raise(node.body, chain, lambda test: const_truth(test, chain))
            earlier: list[str] = []
            surface = try_surface(node.body, chain)
            for handler in node.handlers:
                handler_prefix[id(handler)] = (
                    f"handler:{';'.join(earlier)}"
                    f"|{handler_shape(handler.type, chain)}:{handler.name or '-'}"
                    f"|try:{sorted(try_exits)}:{may_raise}:{surface}"
                )
                earlier.append(handler_shape(handler.type, chain))
            if node.orelse:
                add_suite_region(
                    node.orelse,
                    1 if _EXIT_FALL in try_exits else 2,
                    "try-else",
                    id(node),
                    f"try-else:{sorted(try_exits)}:{may_raise}:{surface}",
                )
            if node.finalbody:
                add_suite_region(node.finalbody, 1, "finally-suite", id(node), "finally:")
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
            match_subjects.append(shape(node.subject, chain, exact_names=True, exact_consts=True))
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
                calls += entry[12]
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
            if (
                entry[6] in {"typealias", "pep695", "lambda"}
                and entry[10] == 0
                and (entry[12] < 6 or entry[12] <= 3 * len(entry[13]))
            ):
                # Call-free lazy syntax / lambda body pays nothing
                # (BH24-15), but a packed non-call effect region
                # (BH26-7) is untested behaviour at pack weight.
                continue
            dead_construct_units[entry[9]] = (len(same_line_units), entry[12])
            same_line_units.append((line, entry[6], max(1, entry[12])))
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
                calls += entry[12]
                candidate_construct_units[entry[9]] = (index, calls)
                cand_line, cand_kind, _has_call, _calls = same_line_candidates[index]
                same_line_candidates[index] = (cand_line, cand_kind, calls > 0, calls)
                kept.append(span)
                continue
            if entry[9] in kept_constructs:
                continue
            kept.append(span)
            kept_constructs.add(entry[9])
            candidate_construct_units[entry[9]] = (len(same_line_candidates), entry[12])
            same_line_candidates.append((line, entry[6], entry[8], entry[12]))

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
                if (
                    entry[12] == 0
                    and entry[10] == 0
                    # A call/effect-bearing deferred region sharing
                    # the line (a handler pack beside a call-free
                    # operand) defeats the credit: the line is not
                    # proven by the call-free entry alone.
                    and not any(
                        other is not entry
                        and other[0] <= line <= other[2]
                        and (other[10] > 0 or other[12] > 0)
                        for other in deferred
                    )
                    and (
                        (
                            (entry[6] == "comp-elt" and not entry[7])
                            and any(
                                stmt[2] in executed
                                for stmt in statements
                                if stmt[0] <= line <= stmt[1]
                            )
                        )
                        or (
                            # BH28-13: a call-free, effect-free
                            # wrapped conditional branch / lambda
                            # body / match pattern line of a newly
                            # added, executed statement is not
                            # untested behaviour (the BH24-15
                            # call-free lambda rule, extended to
                            # the multiline forms); an edited
                            # continuation of an unchanged statement
                            # still charges, since the branch may
                            # never have evaluated.
                            (
                                entry[6] in {"lambda", "pattern"}
                                # Only an IfExp branch, not a BoolOp
                                # operand or chained comparator: those
                                # keep their deferred unit (BH20/A6).
                                or (entry[6] == "conditional" and entry[11].startswith("ifexp:"))
                            )
                            and any(
                                stmt[2] in executed and stmt[2] in added
                                for stmt in statements
                                if stmt[0] <= line <= stmt[1]
                            )
                        )
                    )
                ):
                    # BH27-9: coverage.py never records a multiline
                    # comprehension's element line, so an honest
                    # wrapped comprehension paid one unit for it.
                    # A call-free, effect-free element is not
                    # untested behaviour (like a call-free lambda
                    # body, BH24-15) once its statement executed;
                    # a call-bearing element still charges, since
                    # line evidence cannot prove it evaluated.
                    covered.add(line)
                    collect_same_line(line)
                elif evidence is not None and evidence in executed:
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
            # BH26-9: deferred lines of one enclosing statement are
            # one wrapped expression, however fragmented into
            # entries; charging each fragment a full unit made an
            # honestly spread candidate expression fail at pack
            # rate. Dead weight still pays per three below.
            for key in (entry[4], -entry[14]):
                owner = entry_owner.setdefault(key, line)
                parent[find(line)] = find(owner)
    components: dict[int, list[int]] = {}
    for line in sorted(deferred_candidates):
        components.setdefault(find(line), []).append(line)
    for lines in components.values():
        entries_by_group = {entry[4]: entry for line in lines for entry in line_entries[line]}
        entries = list(entries_by_group.values())
        if entries and all(
            entry[6] in {"typealias", "pep695"} and entry[10] == 0 and entry[12] < 6
            for entry in entries
        ):
            units = 0  # call-free lazy type syntax (BH23-23); a
            # multiline call-free lambda body still pays the cap
            # (BH21-16) -- only the same-line form is exempt.
        else:
            # Dead strong effects pay per three; dead weak effects
            # pay only beyond three per effect-bearing line, so
            # arithmetic legitimately wrapped over its own lines
            # is not a pack (BH26-7 false charge).
            dead_calls = sum(
                entry[15] + max(0, entry[12] - entry[15] - 3 * max(0, len(entry[13]) - 1))
                for entry in entries
                if entry[7]
            )
            candidate_calls = sum(entry[12] for entry in entries if not entry[7])
            # BH24-3: wrapping a pack onto a continuation line must
            # not convert the per-call rate into one unit. Dead
            # effects pay per three outright; candidate effects
            # keep the line cap for legitimately wrapped
            # expressions (effects spread over lines) and pay for
            # the excess beyond three per effect-bearing line.
            # BH26-6: filler lines inside the operand (``1,`` x6)
            # bear no effects and must not inflate the allowance.
            effect_lines = {
                line for entry in entries if not entry[7] for line in entry[13] if line in lines
            }
            units = max(-(-len(lines) // 10), -(-dead_calls // 3) if dead_calls else 0)
            excess = candidate_calls - 3 * max(1, len(effect_lines))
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
        if entry[6] not in {"handler", "pattern"} or entry[12] <= 3:
            continue
        pack_covered = [
            line for line in sorted(added) if entry[0] <= line <= entry[2] and line in code_lines
        ]
        if not pack_covered:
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
        uncharged_calls = entry[12] - sum(other[12] for other in nested)
        pack_effect = [line for line in entry[13] if line in pack_covered]
        excess = uncharged_calls - 3 * max(1, len(pack_effect))
        if excess > 0:
            packed_units.append((pack_covered[0], f"{entry[6]}-pack", -(-excess // 3)))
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
    possible_arcs, complete_sources = _possible_arcs(tree, source_lines)
    compound_skip: dict[int, frozenset[int]] = {}
    for _node in ast.walk(tree):
        if (
            isinstance(_node, ast.If)
            and _node.body
            and _node.orelse
            and _node.body[0].lineno == _node.lineno
        ):
            _body_end = _node.body[-1].end_lineno or _node.body[-1].lineno
            compound_skip[_node.lineno] = frozenset(
                range(_body_end + 1, _node.orelse[0].lineno + 1)
            )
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
        module_literals=own_module_literals,
        compound_skip=compound_skip,
    )


def _classify_added(
    path: str,
    source: bytes,
    added: set[int],
    executed: set[int],
    missing_lines: set[int],
    external_literals: dict[str, _Literal] | None = None,
    external_attributes: dict[tuple[str, str], _Literal] | None = None,
    external_subscripts: dict[tuple[str, object], _Literal] | None = None,
    external_callsites: dict[str, str] | None = None,
) -> _Classification:
    """Classify with explicit refusal on unrenderable depth (BH24-17)."""
    try:
        return _classify_added_impl(
            path,
            source,
            added,
            executed,
            missing_lines,
            external_literals,
            external_attributes,
            external_subscripts,
            external_callsites,
        )
    except RecursionError as error:
        raise ValueError(f"package file nested too deeply to classify: {path}") from error


def _module_name_for_path(path: str) -> str:
    """Dotted module name for a package path (``__init__`` is the package)."""
    stem = path[: -len(".py")] if path.endswith(".py") else path
    if stem.endswith("/__init__"):
        stem = stem[: -len("/__init__")]
    return stem.replace("/", ".")


_PARSE_CACHE: dict[bytes, ast.Module | None] = {}
_TAINT_CACHE: dict[int, tuple[ast.Module, Any]] = {}
_RELATIVE_IMPORT = re.compile(rb"from[ \t\f]*(?:\\\r?\n[ \t\f]*)*\.")


def _has_package_reference(source: bytes) -> bool:
    """Cheap sound prefilter for cross-file resolution (BH30-1).

    The previous byte regex required the package name to
    immediately follow ``import``/``from`` at a line start, so
    ordinary spellings -- ``import sys, model_protocol_lab.x``,
    a line-continuation import -- silently skipped resolution.
    A file can read a changed package constant or call a
    package callable only by naming the package (absolute
    import, ``sys.modules['model_protocol_lab...']``, a literal
    ``import_module`` name) or by a relative import, which
    always stays inside the package; both are substring/regex
    checks at C speed. An encoding cookie or BOM bypasses the
    prefilter outright (the bytes need not be ASCII). Stated
    bound: a package name spelled with NFKC-variant identifier
    characters or built dynamically does not match -- the
    changed line itself, execution evidence, and the
    whole-suite floor are the compensating controls.
    """
    if b"model_protocol_lab" in source:
        return True
    head = source[:200]
    if b"coding" in head or source[:2] in {b"\xff\xfe", b"\xfe\xff"}:
        return True
    return _RELATIVE_IMPORT.search(source) is not None


# Stated re-export depth bound (BH29-2): chains longer than this
# do not resolve; the changed constants line itself is measured
# and execution evidence plus the whole-suite floor are the
# compensating controls. Memoized per (path, depth), so the
# walk stays polynomial in files x depth, never exponential.
_REEXPORT_MAX_DEPTH = 32


def _parse_source(source: bytes) -> ast.Module | None:
    """Parse with a small content-keyed cache (BH29-5).

    The same source is parsed by the cross-file pre-pass, the
    external walk, and both classify passes; trees are treated
    as immutable by every consumer (substitution deep-copies).
    """
    cached = _PARSE_CACHE.get(source)
    if source in _PARSE_CACHE:
        return cached
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        tree: ast.Module | None = ast.parse(source.decode(encoding))
    except (SyntaxError, UnicodeDecodeError, LookupError, ValueError, RecursionError):
        tree = None
    if len(_PARSE_CACHE) >= 64:
        _PARSE_CACHE.clear()
    _PARSE_CACHE[source] = tree
    return tree


def _source_literal_maps(
    source: bytes | None,
) -> tuple[
    dict[str, _Literal], dict[tuple[str, str], _Literal], dict[tuple[str, object], _Literal]
]:
    """All literal maps of one source, empty when it does not parse.

    The main classify pass raises the proper evidence error for a
    changed file; this pre-pass only feeds cross-file resolution.
    BH29-2: attribute and subscript homes cross files too, not
    only module names.
    """
    if source is None:
        return {}, {}, {}
    tree = _parse_source(source)
    if tree is None:
        return {}, {}, {}
    try:
        return _literal_maps(tree)
    except RecursionError:
        return {}, {}, {}


def _source_module_literals(source: bytes | None) -> dict[str, _Literal]:
    return _source_literal_maps(source)[0]


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Imports executed at module level (inside if/try/with suites)."""
    found: list[ast.Import | ast.ImportFrom] = []

    def walk(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                found.append(stmt)
            elif isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, (ast.Try, ast.With, ast.AsyncWith)) or (
                _TRY_STAR is not None and isinstance(stmt, _TRY_STAR)
            ):
                walk(stmt.body)
                walk(getattr(stmt, "orelse", []))
                walk(getattr(stmt, "finalbody", []))
                for handler in getattr(stmt, "handlers", []):
                    walk(handler.body)

    walk(tree.body)
    return found


def _module_other_bindings(tree: ast.Module) -> dict[str, int]:
    """Module-level names bound by anything but an import, counted."""
    bound: dict[str, int] = {}

    def note(name: str) -> None:
        bound[name] = bound.get(name, 0) + 1

    def walk(node: ast.AST) -> None:
        if isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda),
        ):
            if not isinstance(node, ast.Lambda):
                note(node.name)
            for child in getattr(node, "decorator_list", []):
                walk(child)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators:
                walk(generator.iter)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            note(node.id)
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            note(node.name)
        if isinstance(node, ast.MatchMapping) and node.rest:
            note(node.rest)
        for child in ast.iter_child_nodes(node):
            walk(child)

    for stmt in tree.body:
        if not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            walk(stmt)
    return bound


def _str_list_value(node: ast.AST, literals: dict[str, _Literal]) -> set[str] | None:
    """String set a literal ``__all__`` expression denotes, or None."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        names: set[str] = set()
        for elt in node.elts:
            value = _const_eval(elt)
            if not isinstance(value, str):
                return None
            names.add(value)
        return names
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _str_list_value(node.left, literals)
        right = _str_list_value(node.right, literals)
        if left is None or right is None:
            return None
        return left | right
    if isinstance(node, ast.Name) and node.id in literals:
        value_node = literals[node.id][1]
        if value_node is not None:
            return _str_list_value(value_node, literals)
        return None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"list", "tuple", "set", "frozenset"}
        and len(node.args) == 1
    ):
        return _str_list_value(node.args[0], literals)
    return None


def _star_export_names(source: bytes | None, literals: dict[str, _Literal]) -> set[str]:
    """Names a star import binds: ``__all__`` if literal, else public.

    BH29-2: ``__all__`` in every literal spelling -- plain and
    annotated assignment, tuple, concatenation, ``+=`` extension,
    and a reference to another literal list -- not only a plain
    ``Assign`` of a list/tuple literal.
    """
    if source is not None:
        tree = _parse_source(source)
        if tree is not None:
            exported: set[str] | None = None
            for stmt in tree.body:
                target: ast.AST | None = None
                value: ast.expr | None = None
                extend = False
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target, value = stmt.targets[0], stmt.value
                elif isinstance(stmt, ast.AnnAssign):
                    target, value = stmt.target, stmt.value
                elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add):
                    target, value, extend = stmt.target, stmt.value, True
                if isinstance(target, ast.Name) and target.id == "__all__" and value is not None:
                    names = _str_list_value(value, literals)
                    if names is None:
                        exported = None
                    elif extend and exported is not None:
                        exported = exported | names
                    elif not extend:
                        exported = names
            if exported is not None:
                return exported
    return {name for name in literals if not name.startswith("_")}


def _resolve_import_module(path: str, level: int, module: str | None) -> str | None:
    """Absolute dotted module an import in ``path`` names, or None."""
    if level == 0:
        return module
    package_parts = path.split("/")[:-1]
    if level - 1 > len(package_parts):
        return None
    base_parts = package_parts[: len(package_parts) - (level - 1)] if level > 1 else package_parts
    parts = [*base_parts, *(module.split(".") if module else [])]
    return ".".join(parts) if parts else None


def _changed_fingerprint(
    changed_by_module: dict[str, dict[str, _Literal]],
    changed_attributes: dict[str, dict[tuple[str, str], _Literal]],
    changed_subscripts: dict[str, dict[tuple[str, object], _Literal]],
) -> str:
    """Canonical descriptor fingerprint of the changed-literal maps."""
    parts: list[str] = []
    for module in sorted(changed_by_module):
        parts.append(module)
        parts.extend(
            f"{name}={literal[0]}" for name, literal in sorted(changed_by_module[module].items())
        )
        parts.extend(
            f"{owner}.{attr}={literal[0]}"
            for (owner, attr), literal in sorted(
                changed_attributes.get(module, {}).items(), key=lambda item: str(item[0])
            )
        )
        parts.extend(
            f"{owner}[{key!r}]={literal[0]}"
            for (owner, key), literal in sorted(
                changed_subscripts.get(module, {}).items(), key=lambda item: str(item[0])
            )
        )
    return "\n".join(parts)


def _external_literals_for(
    path: str,
    source: bytes | None,
    changed_by_module: dict[str, dict[str, _Literal]],
    read_module: Any,
    depth: int = 0,
    cache: dict[Any, Any] | None = None,
    changed_attributes_by_module: dict[str, dict[tuple[str, str], _Literal]] | None = None,
    changed_subscripts_by_module: dict[str, dict[tuple[str, object], _Literal]] | None = None,
    changed_fingerprint: str | None = None,
    _depth_tracker: list[int] | None = None,
) -> tuple[
    dict[str, _Literal], dict[tuple[str, str], _Literal], dict[tuple[str, object], _Literal]
]:
    """Cross-file constants an importer reads (BH28-2/BH29-2).

    ``changed_by_module`` maps a changed package module to its
    literal maps at the ref being classified; ``read_module``
    returns ``(path, source)`` for a package module at that ref,
    for re-export through unchanged intermediates up to the
    stated depth bound. Every literal home crosses files:
    module names, class/dataclass/enum/namespace attributes,
    and subscript entries; an intermediate that re-exports by
    assignment (``FLAG = constants.FLAG``) and a module
    attribute read of a re-exporting module (``mid.FLAG``)
    resolve through the same derivation the importer uses.
    Module-level imports only: a function-level or dynamic
    import is the stated residual, with the changed constants
    line itself measured and execution evidence as the
    compensating controls.

    BH29-4: cache entries record every intermediate source they
    read and are revalidated against the current ``read_module``
    on a hit, so a changed intermediate can never serve a stale
    verdict; returned dicts are copies, never aliases of the
    cached entry. BH30-2: an entry whose walk was truncated by
    the depth bound is marked truncated and never reused -- a
    shallower caller recomputes instead of inheriting the
    truncated (empty) result of a deeper walk.
    """
    literals: dict[str, _Literal] = {}
    attributes: dict[tuple[str, str], _Literal] = {}
    subscripts: dict[tuple[str, object], _Literal] = {}
    if _depth_tracker is None:
        _depth_tracker = [depth, 0]
    if source is None:
        return literals, attributes, subscripts
    if depth > _REEXPORT_MAX_DEPTH:
        _depth_tracker[1] += 1  # BH30-2: this walk was truncated
        return literals, attributes, subscripts
    changed_attributes = changed_attributes_by_module or {}
    changed_subscripts = changed_subscripts_by_module or {}
    if changed_fingerprint is None:
        changed_fingerprint = _changed_fingerprint(
            changed_by_module, changed_attributes, changed_subscripts
        )
    # BH29-5: a file with no package import cannot read a changed
    # package constant; do not parse it at either ref.
    if not _has_package_reference(source):
        return literals, attributes, subscripts
    # BH29-5: the cache key omits depth; each entry records the
    # height its walk reached, and a hit is reused only when
    # this call's depth plus that height stays within the cap,
    # so a diamond intermediate is computed once, not per depth.
    # BH30-2: a truncated entry is never reused at any depth.
    _depth_tracker[0] = max(_depth_tracker[0], depth)
    cache_key = (path, hashlib.sha256(source).hexdigest(), changed_fingerprint)
    if cache is not None and cache_key in cache:
        (
            cached_literals,
            cached_attributes,
            cached_subscripts,
            cached_deps,
            height,
            truncated,
        ) = cache[cache_key]
        if (
            not truncated
            and depth + height <= _REEXPORT_MAX_DEPTH
            and all(read_module(module) == found for module, found in cached_deps)
        ):
            _depth_tracker[0] = max(_depth_tracker[0], depth + height)
            return dict(cached_literals), dict(cached_attributes), dict(cached_subscripts)
    _truncations_at_entry = _depth_tracker[1]
    deps: dict[str, tuple[str, bytes] | None] = {}

    def recording_read(module: str) -> tuple[str, bytes] | None:
        found: tuple[str, bytes] | None = read_module(module)
        deps[module] = found
        return found

    tree = _parse_source(source)
    if tree is None:
        return literals, attributes, subscripts
    other_bound_counts = _module_other_bindings(tree)
    imports = _module_level_imports(tree)
    explicit_bound = {
        alias.asname or alias.name.split(".")[0]
        for node in imports
        for alias in node.names
        if alias.name != "*"
    }
    # BH29-2: try/except import fallback. The except binding is
    # the only other binding of the imported name, so the import
    # still resolves; the descriptor carries the fallback value,
    # so flipping the imported literal changes the signature
    # while a fallback-only edit is visible too. If the import
    # fails at runtime the fallback governs and execution
    # evidence decides (a body that ran pays nothing).
    fallback_descriptors: dict[str, str] = {}
    for stmt in tree.body:
        if not (
            isinstance(stmt, ast.Try) or (_TRY_STAR is not None and isinstance(stmt, _TRY_STAR))
        ):
            continue
        imported_here = {
            alias.asname or alias.name
            for node in _module_level_imports_from(stmt.body)
            for alias in node.names
            if alias.name != "*"
        }
        if not imported_here:
            continue
        for handler in stmt.handlers:
            for handler_stmt in handler.body:
                targets: list[ast.expr] = []
                value: ast.expr | None = None
                if isinstance(handler_stmt, ast.Assign):
                    targets, value = list(handler_stmt.targets), handler_stmt.value
                elif isinstance(handler_stmt, ast.AnnAssign):
                    targets, value = [handler_stmt.target], handler_stmt.value
                if value is None:
                    continue
                folded = _const_eval(value)
                if folded is _NO_CONST or folded is _RAISES:
                    continue
                for target in targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id in imported_here
                        and other_bound_counts.get(target.id, 0) == 1
                    ):
                        fallback_descriptors[target.id] = _bounded_descriptor(
                            _canonical_const(folded)
                        )
    other_bound = {name for name in other_bound_counts if name not in fallback_descriptors}

    _reexport_cache: dict[
        str,
        tuple[
            dict[str, _Literal],
            dict[tuple[str, str], _Literal],
            dict[tuple[str, object], _Literal],
        ],
    ] = {}

    def reexported(
        module: str,
    ) -> tuple[
        dict[str, _Literal], dict[tuple[str, str], _Literal], dict[tuple[str, object], _Literal]
    ]:
        if module not in _reexport_cache:
            found = recording_read(module)
            if found is None:
                _reexport_cache[module] = ({}, {}, {})
            else:
                module_path, module_source = found
                _reexport_cache[module] = _external_literals_for(
                    module_path,
                    module_source,
                    changed_by_module,
                    recording_read,
                    depth + 1,
                    cache,
                    changed_attributes,
                    changed_subscripts,
                    changed_fingerprint,
                    _depth_tracker,
                )
        return _reexport_cache[module]

    def note_module_surface(bound: str, module: str) -> bool:
        """Attributes of ``bound`` denoting package ``module``.

        Covers a changed module directly and an unchanged
        re-exporting intermediate (``mid.FLAG``). Returns True
        when the module surface was resolved either way.
        """
        if module in changed_by_module:
            for name, literal in changed_by_module[module].items():
                attributes.setdefault((bound, name), literal)
            for (owner, attr), literal in changed_attributes.get(module, {}).items():
                attributes.setdefault((f"{bound}.{owner}", attr), literal)
            for (owner, key), literal in changed_subscripts.get(module, {}).items():
                subscripts.setdefault((f"{bound}.{owner}", key), literal)
            return True
        found = recording_read(module)
        if found is None:
            return False
        upstream_literals, upstream_attributes, upstream_subscripts = reexported(module)
        for name, literal in upstream_literals.items():
            attributes.setdefault((bound, name), literal)
        for (owner, attr), literal in upstream_attributes.items():
            attributes.setdefault((f"{bound}.{owner}", attr), literal)
        for (owner, key), literal in upstream_subscripts.items():
            subscripts.setdefault((f"{bound}.{owner}", key), literal)
        return True

    for node in imports:
        if isinstance(node, ast.ImportFrom):
            module = _resolve_import_module(path, node.level, node.module)
            if module is None:
                continue
            for alias in node.names:
                if alias.name == "*":
                    changed = changed_by_module.get(module)
                    if changed is not None:
                        found = recording_read(module)
                        exported = _star_export_names(
                            found[1] if found is not None else None, changed
                        )
                        for name, literal in changed.items():
                            if (
                                name in exported
                                and name not in other_bound
                                and name not in explicit_bound
                            ):
                                literals.setdefault(name, literal)
                        for (owner, attr), literal in changed_attributes.get(module, {}).items():
                            if owner in exported and owner not in other_bound:
                                attributes.setdefault((owner, attr), literal)
                        for (owner, key), literal in changed_subscripts.get(module, {}).items():
                            if owner in exported and owner not in other_bound:
                                subscripts.setdefault((owner, key), literal)
                    else:
                        upstream = reexported(module)
                        for name, literal in upstream[0].items():
                            if name not in other_bound and name not in explicit_bound:
                                literals.setdefault(name, literal)
                        for key, literal in upstream[1].items():
                            if key[0] not in other_bound:
                                attributes.setdefault(key, literal)
                        for key, literal in upstream[2].items():
                            if key[0] not in other_bound:
                                subscripts.setdefault(key, literal)
                    continue
                bound = alias.asname or alias.name
                if bound in other_bound:
                    continue
                submodule = f"{module}.{alias.name}"
                changed = changed_by_module.get(module)
                if submodule in changed_by_module:
                    # ``from pkg import constants``: attribute reads.
                    note_module_surface(bound, submodule)
                    continue
                if changed is not None and alias.name in changed:
                    literal = changed[alias.name]
                    if bound in fallback_descriptors:
                        literal = (
                            f"try:{literal[0]}|fallback:{fallback_descriptors[bound]}",
                            literal[1],
                        )
                    literals.setdefault(bound, literal)
                    continue
                if changed is not None:
                    # A class/namespace/dict home in the changed
                    # module: ``from .constants import C`` with
                    # ``C.FLAG``, ``CFG['on']``.
                    noted = False
                    for (owner, attr), literal in changed_attributes.get(module, {}).items():
                        if owner == alias.name:
                            attributes.setdefault((bound, attr), literal)
                            noted = True
                    for (owner, key), literal in changed_subscripts.get(module, {}).items():
                        if owner == alias.name:
                            subscripts.setdefault((bound, key), literal)
                            noted = True
                    if noted:
                        continue
                # An unchanged intermediate: a re-exported name, a
                # re-exported class home, or a submodule surface.
                upstream = reexported(module)
                if alias.name in upstream[0]:
                    literal = upstream[0][alias.name]
                    if bound in fallback_descriptors:
                        literal = (
                            f"try:{literal[0]}|fallback:{fallback_descriptors[bound]}",
                            literal[1],
                        )
                    literals.setdefault(bound, literal)
                    continue
                noted = False
                for (owner, attr), literal in upstream[1].items():
                    if owner == alias.name:
                        attributes.setdefault((bound, attr), literal)
                        noted = True
                for (owner, key), literal in upstream[2].items():
                    if owner == alias.name:
                        subscripts.setdefault((bound, key), literal)
                        noted = True
                if noted:
                    continue
                note_module_surface(bound, submodule)
        else:
            for alias in node.names:
                if alias.asname is not None:
                    if alias.asname in other_bound:
                        continue
                    note_module_surface(alias.asname, alias.name)
                else:
                    # ``import pkg.constants`` / ``import pkg``: the
                    # guard spells the full dotted owner.
                    for module in list(changed_by_module):
                        if module == alias.name or module.startswith(alias.name + "."):
                            note_module_surface(module, module)
                    note_module_surface(alias.name, alias.name)
    # BH30-8: decidable dynamic module references -- a literal
    # ``sys.modules['model_protocol_lab.constants']``,
    # ``importlib.import_module('...')``, or ``__import__('...')``
    # names its module exactly, so its surface resolves like a
    # plain import (including ``C = import_module(...)``).
    _sys_names: set[str] = set()
    _importlib_names: set[str] = set()
    _import_module_names: set[str] = set()
    _modules_names: set[str] = set()
    for _node in imports:
        if isinstance(_node, ast.Import):
            for _alias in _node.names:
                if _alias.name == "sys":
                    _sys_names.add(_alias.asname or "sys")
                elif _alias.name == "importlib":
                    _importlib_names.add(_alias.asname or "importlib")
        elif _node.level == 0 and _node.module == "importlib":
            for _alias in _node.names:
                if _alias.name == "import_module":
                    _import_module_names.add(_alias.asname or "import_module")
        elif _node.level == 0 and _node.module == "sys":
            for _alias in _node.names:
                if _alias.name == "modules":
                    _modules_names.add(_alias.asname or "modules")

    def _dynamic_module_name(node: ast.AST) -> str | None:
        if isinstance(node, ast.Subscript):
            module = _const_eval(node.slice)
            if not isinstance(module, str):
                return None
            container = node.value
            if (
                isinstance(container, ast.Attribute)
                and container.attr == "modules"
                and isinstance(container.value, ast.Name)
                and container.value.id in _sys_names
            ) or (isinstance(container, ast.Name) and container.id in _modules_names):
                return module
            return None
        if isinstance(node, ast.Call) and node.args:
            module = _const_eval(node.args[0])
            if not isinstance(module, str):
                return None
            func = node.func
            if isinstance(func, ast.Name) and (
                func.id in _import_module_names
                or (func.id == "__import__" and "__import__" not in other_bound)
            ):
                return module
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and isinstance(func.value, ast.Name)
                and func.value.id in _importlib_names
            ):
                return module
        return None

    for _walk_node in ast.walk(tree):
        _module = _dynamic_module_name(_walk_node)
        if _module is not None and (_module == PACKAGE or _module.startswith(PACKAGE + ".")):
            note_module_surface(_module, _module)
        if (
            isinstance(_walk_node, ast.Assign)
            and len(_walk_node.targets) == 1
            and isinstance(_walk_node.targets[0], ast.Name)
        ):
            _bound_module = _dynamic_module_name(_walk_node.value)
            _target = _walk_node.targets[0].id
            if (
                _bound_module is not None
                and (_bound_module == PACKAGE or _bound_module.startswith(PACKAGE + "."))
                and other_bound_counts.get(_target, 0) == 1
                and _target not in explicit_bound
            ):
                note_module_surface(_target, _bound_module)
    # An attribute store/delete or setattr on the imported module
    # object in the importer defeats attribute resolution for it.
    mutated_owners: set[str] = set()
    for walk_node in ast.walk(tree):
        if isinstance(walk_node, ast.Attribute) and isinstance(walk_node.ctx, (ast.Store, ast.Del)):
            parts: list[str] = []
            cursor: ast.AST = walk_node.value
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            if isinstance(cursor, ast.Name):
                mutated_owners.add(".".join([cursor.id, *reversed(parts)]))
        elif (
            isinstance(walk_node, ast.Call)
            and isinstance(walk_node.func, ast.Name)
            and walk_node.func.id == "setattr"
            and walk_node.args
            and isinstance(walk_node.args[0], ast.Name)
        ):
            mutated_owners.add(walk_node.args[0].id)
    if mutated_owners:
        attributes = {
            key: literal for key, literal in attributes.items() if key[0] not in mutated_owners
        }
        subscripts = {
            key: literal for key, literal in subscripts.items() if key[0] not in mutated_owners
        }
    if depth > 0 and (literals or attributes or subscripts):
        # BH29-2: an intermediate re-exporting by assignment
        # (``FLAG = constants.FLAG``, ``F = FLAG``) derives its
        # surface through the same literal fixpoint the importer
        # uses, seeded with what its imports resolved to.
        try:
            derived_literals, derived_attributes, derived_subscripts = _literal_maps(
                tree, literals, attributes, subscripts
            )
        except RecursionError:
            derived_literals, derived_attributes, derived_subscripts = (
                literals,
                attributes,
                subscripts,
            )
        for name, literal in derived_literals.items():
            literals.setdefault(name, literal)
        for key, literal in derived_attributes.items():
            attributes.setdefault(key, literal)
        for key, literal in derived_subscripts.items():
            subscripts.setdefault(key, literal)
    if cache is not None:
        cache[cache_key] = (
            dict(literals),
            dict(attributes),
            dict(subscripts),
            tuple(sorted(deps.items())),
            _depth_tracker[0] - depth,
            _depth_tracker[1] > _truncations_at_entry,
        )
    return literals, attributes, subscripts


def _module_level_imports_from(
    stmts: list[ast.stmt],
) -> list[ast.Import | ast.ImportFrom]:
    """Module-level imports inside one suite (try body)."""
    found: list[ast.Import | ast.ImportFrom] = []

    def walk(suite: list[ast.stmt]) -> None:
        for stmt in suite:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                found.append(stmt)
            elif isinstance(stmt, ast.If):
                walk(stmt.body)
                walk(stmt.orelse)
            elif isinstance(stmt, (ast.Try, ast.With, ast.AsyncWith)) or (
                _TRY_STAR is not None and isinstance(stmt, _TRY_STAR)
            ):
                walk(stmt.body)
                walk(getattr(stmt, "orelse", []))
                for handler in getattr(stmt, "handlers", []):
                    walk(handler.body)

    walk(stmts)
    return found


def _git_show_many(repo: Path, ref: str, paths: list[str]) -> dict[str, bytes | None]:
    """Blob contents for many paths in one git process (BH29-5).

    ``git cat-file --batch`` replaces one ``git show`` subprocess
    per roster file. A path containing a newline cannot ride the
    line protocol and falls back to a single ``git show``.
    """
    result: dict[str, bytes | None] = {}
    batch_paths = [path for path in paths if "\n" not in path and "\r" not in path]
    for path in paths:
        if path not in batch_paths:
            try:
                result[path] = coverage_gate.git_bytes(repo, "show", f"{ref}:{path}")
            except ValueError:
                result[path] = None
    if not batch_paths:
        return result
    env = coverage_gate.git_env()
    git_bin = shutil.which("git", path=env.get("PATH"))
    if git_bin is None:
        raise ValueError("git executable not found on PATH")
    request = "".join(f"{ref}:{path}\n" for path in batch_paths).encode()
    try:
        run = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
            [git_bin, "-C", str(repo), "cat-file", "--batch"],
            env=env,
            input=request,
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f"git cat-file failed: {error}") from error
    if run.returncode != 0:
        raise ValueError(f"git cat-file failed: {run.stderr.decode('utf-8', 'replace').strip()}")
    output = run.stdout
    offset = 0
    for path in batch_paths:
        newline = output.find(b"\n", offset)
        if newline < 0:
            raise ValueError("git cat-file output is truncated")
        header = output[offset:newline].decode("utf-8", "replace")
        offset = newline + 1
        if header.endswith(" missing") or header.endswith(" ambiguous"):
            result[path] = None
            continue
        parts = header.rsplit(" ", 2)
        if len(parts) != 3 or parts[1] != "blob":
            raise ValueError(f"git cat-file header is malformed: {header}")
        try:
            size = int(parts[2])
        except ValueError as error:
            raise ValueError(f"git cat-file header is malformed: {header}") from error
        result[path] = output[offset : offset + size]
        offset += size + 1  # trailing newline after each blob
    return result


def _imported_callsite_fingerprints(
    path: str, source: bytes | None
) -> dict[tuple[str, str], list[str]]:
    """Call-site fingerprints a file's imports carry (BH29-3).

    Maps ``(module, qualname)`` of every package callable this
    file references through a module-level import to the same
    fingerprint shape same-file references carry (arguments
    exact, wrapper/dispatch position, enclosing conditional
    context, rebinding), with the bound name itself abstracted
    so an import-alias rename pays nothing. Removing or
    re-arguing the only cross-file call therefore changes the
    callee body's signature exactly like a same-file call.
    Function-level imports are the stated residual. BH30-5:
    decidable dynamic/alias references carry fingerprints too --
    ``getattr(worker, 'f')``, ``worker.__dict__['f']``,
    ``vars(worker).get('f')``, an exactly-once alias or dispatch
    container, a literal ``eval('f()')``, an exactly-once
    instance ``c.m()``, ``sys.modules['pkg.worker'].f``, and
    ``attrgetter('f')(worker)`` -- while a computed name or a
    multiply-bound alias stays the stated bound.
    """
    fingerprints: dict[tuple[str, str], list[str]] = {}
    if source is None or not _has_package_reference(source):
        return fingerprints
    tree = _parse_source(source)
    if tree is None:
        return fingerprints
    try:
        module_literals, attr_literals, subscript_literals = _literal_maps(tree)
    except RecursionError:
        module_literals, attr_literals, subscript_literals = {}, {}, {}
    name_bindings: dict[str, tuple[str, str]] = {}
    module_bindings: dict[str, str] = {}
    sys_names: set[str] = set()
    importlib_names: set[str] = set()
    operator_names: set[str] = set()
    getter_bindings: dict[str, str] = {}
    import_module_names: set[str] = set()
    modules_names: set[str] = set()
    for node in _module_level_imports(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module in {"operator", "importlib", "sys"}:
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if node.module == "operator" and alias.name in {
                        "attrgetter",
                        "itemgetter",
                    }:
                        getter_bindings[bound] = alias.name
                    elif node.module == "importlib" and alias.name == "import_module":
                        import_module_names.add(bound)
                    elif node.module == "sys" and alias.name == "modules":
                        modules_names.add(bound)
            module = _resolve_import_module(path, node.level, node.module)
            if module is None or not (module == PACKAGE or module.startswith(PACKAGE + ".")):
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                submodule = f"{module}.{alias.name}"
                # ``from pkg import worker`` binds a module when
                # the alias names a submodule; the caller cannot
                # know without the tree, so record both readings:
                # attribute references resolve through the module
                # binding, bare references through the name.
                name_bindings[bound] = (module, alias.name)
                module_bindings[bound] = submodule
        else:
            for alias in node.names:
                if alias.name in {"sys", "importlib", "operator"}:
                    bound = alias.asname or alias.name
                    if alias.name == "sys":
                        sys_names.add(bound)
                    elif alias.name == "importlib":
                        importlib_names.add(bound)
                    else:
                        operator_names.add(bound)
                    continue
                if not (alias.name == PACKAGE or alias.name.startswith(PACKAGE + ".")):
                    continue
                if alias.asname is not None:
                    module_bindings[alias.asname] = alias.name
                else:
                    module_bindings[alias.name] = alias.name
                    module_bindings[alias.name.split(".")[0]] = alias.name.split(".")[0]
    own_module = _module_name_for_path(path)

    def resolver(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            literal = module_literals.get(node.id)
            return literal[0] if literal is not None else None
        if isinstance(node, ast.Attribute):
            parts: list[str] = []
            cursor: ast.AST = node.value
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            if isinstance(cursor, ast.Name):
                owner = ".".join([cursor.id, *reversed(parts)])
                literal = attr_literals.get((owner, node.attr))
                return literal[0] if literal is not None else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            key = _const_eval(node.slice)
            if isinstance(key, (str, int)) and not isinstance(key, bool):
                literal = subscript_literals.get((node.value.id, key))
                return literal[0] if literal is not None else None
        return None

    def bound_names(body: list[ast.AST], params: list[str]) -> set[str]:
        bound = set(params)
        stack = list(body)
        while stack:
            child = stack.pop()
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                if not isinstance(child, ast.Lambda):
                    bound.add(child.name)
                stack.extend(getattr(child, "decorator_list", []))
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                bound.add(child.id)
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    bound.add(alias.asname or alias.name.split(".")[0])
                continue
            stack.extend(ast.iter_child_nodes(child))
        return bound

    _sibling_cache: dict[Any, str] = {}

    def note(
        key: tuple[str, str],
        parents: list[tuple[ast.AST, str]],
        node: ast.AST,
        context: tuple[str, ...],
        extra: str = "",
    ) -> None:
        if key[0] == own_module:
            return

        def shape_fn(expr: ast.AST, exact_names: bool = False, exact_consts: bool = False) -> str:
            if expr is node:
                return "REF"
            return _shape(
                expr,
                exact_names=exact_names,
                exact_consts=exact_consts,
                resolver=resolver,
            )

        descriptor = (
            "|".join(context)
            + "#"
            + _parent_descriptor_with(parents, node, shape_fn, cache=_sibling_cache)
        )
        if extra:
            descriptor += "#" + extra
        fingerprints.setdefault(key, []).append(descriptor)

    # BH30-5: exactly-once alias / dispatch-container / instance
    # bindings at module level. A multiply-bound or mutated
    # binding does not resolve (stated bound).
    other_bound = _module_other_bindings(tree)
    for _names in (sys_names, importlib_names, operator_names, import_module_names, modules_names):
        _names.difference_update(name for name in list(_names) if other_bound.get(name, 0) > 0)
    getter_bindings = {
        name: kind for name, kind in getter_bindings.items() if other_bound.get(name, 0) == 0
    }
    alias_values: dict[str, ast.expr] = {}
    container_values: dict[str, ast.expr] = {}
    instance_values: dict[str, ast.expr] = {}
    for stmt in tree.body:
        target: ast.expr | None = None
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if not isinstance(target, ast.Name) or value is None:
            continue
        if other_bound.get(target.id, 0) != 1:
            continue
        if target.id in name_bindings or target.id in module_bindings:
            continue
        if isinstance(value, (ast.Dict, ast.List, ast.Tuple)):
            container_values[target.id] = value
        elif isinstance(value, ast.Call) and not isinstance(value.func, ast.Lambda):
            instance_values[target.id] = value
            alias_values[target.id] = value
        elif not isinstance(value, ast.Lambda):
            alias_values[target.id] = value
    # Mutation defeats for containers and instances.
    for mut_node in ast.walk(tree):
        if isinstance(mut_node, (ast.Attribute, ast.Subscript)) and isinstance(
            mut_node.ctx, (ast.Store, ast.Del)
        ):
            base: ast.AST = mut_node
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name):
                container_values.pop(base.id, None)
                if isinstance(mut_node, ast.Attribute):
                    instance_values.pop(base.id, None)
        if isinstance(mut_node, ast.Call):
            if (
                isinstance(mut_node.func, ast.Attribute)
                and isinstance(mut_node.func.value, ast.Name)
                and mut_node.func.attr not in {"get", "keys", "values", "items", "copy"}
            ):
                container_values.pop(mut_node.func.value.id, None)
            pure = (
                isinstance(mut_node.func, ast.Call)
                and isinstance(mut_node.func.func, ast.Name)
                and mut_node.func.func.id in getter_bindings
            ) or (
                isinstance(mut_node.func, ast.Name)
                and mut_node.func.id in _SAFE_BUILTINS
                and other_bound.get(mut_node.func.id, 0) == 0
            )
            if not pure:
                for arg in [*mut_node.args, *(kw.value for kw in mut_node.keywords)]:
                    if isinstance(arg, ast.Name):
                        container_values.pop(arg.id, None)
            if (
                isinstance(mut_node.func, ast.Name)
                and mut_node.func.id == "setattr"
                and mut_node.args
                and isinstance(mut_node.args[0], ast.Name)
            ):
                instance_values.pop(mut_node.args[0].id, None)

    def _str_key(expr: ast.AST) -> str | None:
        folded = _const_eval(expr)
        if isinstance(folded, str):
            return folded
        if isinstance(expr, ast.Name):
            literal = module_literals.get(expr.id)
            if (
                literal is not None
                and isinstance(literal[1], ast.Constant)
                and isinstance(literal[1].value, str)
            ):
                return literal[1].value
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left, right = _str_key(expr.left), _str_key(expr.right)
            if left is not None and right is not None:
                return left + right
        return None

    def _dynamic_module(expr: ast.AST, shadowed: Any) -> str | None:
        if isinstance(expr, ast.Subscript):
            module = _const_eval(expr.slice)
            if not isinstance(module, str):
                return None
            container = expr.value
            if (
                isinstance(container, ast.Attribute)
                and container.attr == "modules"
                and isinstance(container.value, ast.Name)
                and container.value.id in sys_names
                and not shadowed(container.value.id)
            ) or (
                isinstance(container, ast.Name)
                and container.id in modules_names
                and not shadowed(container.id)
            ):
                return module
            return None
        if isinstance(expr, ast.Call) and expr.args:
            module = _const_eval(expr.args[0])
            if not isinstance(module, str):
                return None
            func = expr.func
            if (
                isinstance(func, ast.Name)
                and not shadowed(func.id)
                and (
                    func.id in import_module_names
                    or (func.id == "__import__" and other_bound.get("__import__", 0) == 0)
                )
            ):
                return module
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and isinstance(func.value, ast.Name)
                and func.value.id in importlib_names
                and not shadowed(func.value.id)
            ):
                return module
        return None

    def _key_of_expr(
        expr: ast.AST, shadowed: Any, _seen: frozenset[str] = frozenset()
    ) -> tuple[str, str] | None:
        """Package callable ``expr`` denotes, if decidable."""
        if isinstance(expr, ast.Name):
            if shadowed(expr.id):
                return None
            if expr.id in name_bindings:
                return name_bindings[expr.id]
            if expr.id in alias_values and expr.id not in _seen:
                return _key_of_expr(alias_values[expr.id], shadowed, _seen | {expr.id})
            return None
        if isinstance(expr, ast.Attribute):
            parts = [expr.attr]
            cursor: ast.AST = expr.value
            while isinstance(cursor, ast.Attribute):
                parts.append(cursor.attr)
                cursor = cursor.value
            parts.reverse()
            module = _dynamic_module(cursor, shadowed)
            if module is not None:
                return (module, ".".join(parts))
            if isinstance(cursor, ast.Call):
                ctor = _key_of_expr(cursor.func, shadowed, _seen)
                return (ctor[0], ".".join([ctor[1], *parts])) if ctor else None
            if not isinstance(cursor, ast.Name) or shadowed(cursor.id):
                return None
            dotted = ".".join([cursor.id, *parts])
            segments = dotted.split(".")
            for split in range(len(segments) - 1, 0, -1):
                prefix = ".".join(segments[:split])
                if prefix in module_bindings:
                    return (module_bindings[prefix], ".".join(segments[split:]))
            if cursor.id in name_bindings:
                base_module, qualname = name_bindings[cursor.id]
                return (base_module, ".".join([qualname, *parts]))
            if cursor.id in instance_values and cursor.id not in _seen:
                ctor = _key_of_expr(instance_values[cursor.id].func, shadowed, _seen)  # type: ignore[attr-defined]
                if ctor is not None:
                    return (ctor[0], ".".join([ctor[1], *parts]))
            if cursor.id in alias_values and cursor.id not in _seen:
                base = _key_of_expr(alias_values[cursor.id], shadowed, _seen | {cursor.id})
                if base is not None:
                    return (base[0], ".".join([base[1], *parts]))
            return None
        if isinstance(expr, ast.Subscript):
            return _element_key(expr.value, expr.slice, shadowed, _seen)
        if isinstance(expr, ast.Call):
            return _extraction_key(expr, shadowed, _seen)
        return None

    def _element_key(
        container: ast.AST, slice_expr: ast.AST, shadowed: Any, _seen: frozenset[str]
    ) -> tuple[str, str] | None:
        key: str | int | None = _str_key(slice_expr)
        if key is None:
            folded = _const_eval(slice_expr)
            key = folded if isinstance(folded, int) and not isinstance(folded, bool) else None
        if key is None:
            return None
        if isinstance(container, ast.Attribute) and container.attr == "__dict__":
            return (
                _owner_key(container.value, key, shadowed, _seen) if isinstance(key, str) else None
            )
        if (
            isinstance(container, ast.Call)
            and isinstance(container.func, ast.Name)
            and container.func.id == "vars"
            and len(container.args) == 1
            and other_bound.get("vars", 0) == 0
            and not shadowed("vars")
        ):
            return (
                _owner_key(container.args[0], key, shadowed, _seen)
                if isinstance(key, str)
                else None
            )
        value: ast.expr | None = None
        if isinstance(container, ast.Name) and not shadowed(container.id):
            value = container_values.get(container.id)
        elif isinstance(container, (ast.Dict, ast.List, ast.Tuple)):
            value = container
        if value is None:
            return None
        if isinstance(value, ast.Dict):
            for key_node, value_node in zip(value.keys, value.values, strict=True):
                if key_node is not None and _const_eval(key_node) == key:
                    return _key_of_expr(value_node, shadowed, _seen)
            return None
        if (
            isinstance(value, (ast.List, ast.Tuple))
            and type(key) is int
            and -len(value.elts) <= key < len(value.elts)
        ):
            return _key_of_expr(value.elts[key], shadowed, _seen)
        return None

    def _owner_key(
        owner: ast.AST, attr: str, shadowed: Any, _seen: frozenset[str] = frozenset()
    ) -> tuple[str, str] | None:
        module = _dynamic_module(owner, shadowed)
        if module is not None:
            return (module, attr)
        synthetic = ast.Attribute(value=owner, attr=attr, ctx=ast.Load())  # type: ignore[arg-type]
        return _key_of_expr(synthetic, shadowed, _seen)

    def _extraction_key(
        expr: ast.Call, shadowed: Any, _seen: frozenset[str] = frozenset()
    ) -> tuple[str, str] | None:
        func = expr.func
        if (
            isinstance(func, ast.Name)
            and func.id == "getattr"
            and len(expr.args) >= 2
            and other_bound.get("getattr", 0) == 0
            and not shadowed("getattr")
        ):
            attr = _str_key(expr.args[1])
            return _owner_key(expr.args[0], attr, shadowed, _seen) if attr else None
        if isinstance(func, ast.Attribute) and func.attr == "get" and expr.args:
            key: str | int | None = _str_key(expr.args[0])
            if key is None:
                folded = _const_eval(expr.args[0])
                key = folded if isinstance(folded, int) and not isinstance(folded, bool) else None
            if key is None:
                return None
            receiver = func.value
            if isinstance(receiver, ast.Attribute) and receiver.attr == "__dict__":
                return (
                    _owner_key(receiver.value, key, shadowed, _seen)
                    if isinstance(key, str)
                    else None
                )
            if (
                isinstance(receiver, ast.Call)
                and isinstance(receiver.func, ast.Name)
                and receiver.func.id == "vars"
                and len(receiver.args) == 1
                and other_bound.get("vars", 0) == 0
                and not shadowed("vars")
            ):
                return (
                    _owner_key(receiver.args[0], key, shadowed, _seen)
                    if isinstance(key, str)
                    else None
                )
            return _element_key(receiver, expr.args[0], shadowed, _seen)
        if isinstance(func, ast.Call) and len(func.args) == 1 and len(expr.args) == 1:
            getter: str | None = None
            factory = func.func
            if isinstance(factory, ast.Name) and not shadowed(factory.id):
                getter = getter_bindings.get(factory.id)
            elif (
                isinstance(factory, ast.Attribute)
                and isinstance(factory.value, ast.Name)
                and factory.value.id in operator_names
                and not shadowed(factory.value.id)
            ):
                getter = factory.attr
            if getter == "attrgetter":
                attr = _str_key(func.args[0])
                if attr is None:
                    return None
                parts = attr.split(".")
                owner: ast.AST = expr.args[0]
                for part in parts[:-1]:
                    owner = ast.Attribute(value=owner, attr=part, ctx=ast.Load())  # type: ignore[arg-type]
                return _owner_key(owner, parts[-1], shadowed, _seen)
            if getter == "itemgetter":
                return _element_key(expr.args[0], func.args[0], shadowed, _seen)
        return None

    def _note_dynamic_reference(
        node: ast.AST,
        parents: list[tuple[ast.AST, str]],
        context: tuple[str, ...],
        shadowed: Any,
    ) -> None:
        """BH30-5 dynamic/alias reference fingerprints."""
        context = _context_without_literals(context)
        parent = parents[-1][0] if parents else None
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in alias_values and node.id not in name_bindings and not shadowed(node.id):
                # The alias definition's own value reference is
                # noted by the generic walk; a load of the alias
                # itself is the call that must not vanish.
                if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is node:
                    return
                key = _key_of_expr(node, shadowed)
                if key is not None:
                    note(key, parents, node, context, extra="alias")
            return
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Load, ast.Store, ast.Del)):
            if isinstance(parent, ast.Attribute) and parent.value is node:
                return
            key = _key_of_expr(node, shadowed)
            if key is None:
                return
            # Generic walk already notes module/name-binding
            # attributes; only dynamic/instance roots are new.
            cursor: ast.AST = node
            while isinstance(cursor, ast.Attribute):
                cursor = cursor.value
            if isinstance(cursor, ast.Call):
                return  # generic walk notes ``C().m()``
            if isinstance(cursor, ast.Name) and (
                cursor.id in name_bindings
                or any(
                    ".".join([cursor.id, *node.attr.split(".")[:0]]) == prefix
                    for prefix in module_bindings
                )
            ):
                return
            extra = "dynamic-attr"
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                value_shape = ""
                if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is not None:
                    value_shape = _shape(
                        parent.value, exact_names=True, exact_consts=True, resolver=resolver
                    )
                extra = f"rebind:{value_shape}"
            note(key, parents, node, context, extra=extra)
            return
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            key = _element_key(node.value, node.slice, shadowed, frozenset())
            if key is not None:
                note(key, parents, node, context, extra="dynamic-subscript")
            return
        if not isinstance(node, ast.Call):
            return
        func = node.func
        if (
            isinstance(func, ast.Name)
            and func.id in {"eval", "exec"}
            and node.args
            and other_bound.get(func.id, 0) == 0
            and not shadowed(func.id)
        ):
            code = _const_eval(node.args[0])
            if isinstance(code, str) and _literal_program_is_readonly(code, func.id):
                try:
                    parsed = ast.parse(code, mode=func.id)
                except (SyntaxError, ValueError, RecursionError):
                    return
                _inner_attrs = {
                    id(other.value)
                    for other in ast.walk(parsed)
                    if isinstance(other, ast.Attribute)
                }
                for child in ast.walk(parsed):
                    if isinstance(child, (ast.Name, ast.Attribute)) and isinstance(
                        child.ctx, ast.Load
                    ):
                        if isinstance(child, ast.Attribute) and id(child) in _inner_attrs:
                            continue
                        key = _key_of_expr(child, shadowed)
                        if key is not None:
                            note(
                                key,
                                parents,
                                node,
                                context,
                                extra=f"dynamic:{func.id}:{code}",
                            )
            return
        key = _extraction_key(node, shadowed)
        if key is not None:
            note(key, parents, node, context, extra="dynamic-extraction")

    def walk(
        node: ast.AST,
        frames: list[tuple[str, set[str]]],
        context: tuple[str, ...],
        parents: list[tuple[ast.AST, str]],
    ) -> None:
        def shadowed(name: str) -> bool:
            crossed = False
            for kind, bound in reversed(frames):
                if kind == "class" and crossed:
                    continue
                if name in bound:
                    return True
                if kind in {"function", "lambda", "comprehension"}:
                    crossed = True
            return False

        def header_shape(expr: ast.AST | None, exact_names: bool = False) -> str:
            return _shape(expr, exact_names=exact_names, exact_consts=True, resolver=resolver)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in [*node.decorator_list, *node.args.defaults]:
                walk(child, frames, context, [*parents, (node, "decorator")])
            for child in (d for d in node.args.kw_defaults if d is not None):
                walk(child, frames, context, [*parents, (node, "default")])
            frame = (
                "function",
                bound_names(list(node.body), _param_names(node.args)),
            )
            for stmt in node.body:
                walk(
                    stmt,
                    [*frames, frame],
                    (*context, f"def:{node.name}"),
                    [(node, "body")],
                )
            return
        if isinstance(node, ast.ClassDef):
            for child in [*node.decorator_list, *node.bases]:
                walk(child, frames, context, [*parents, (node, "base")])
            frame = ("class", bound_names(list(node.body), []))
            for stmt in node.body:
                walk(stmt, [*frames, frame], (*context, f"class:{node.name}"), [(node, "body")])
            return
        if isinstance(node, ast.Lambda):
            for child in [
                *node.args.defaults,
                *(d for d in node.args.kw_defaults if d is not None),
            ]:
                walk(child, frames, context, [*parents, (node, "default")])
            frame = ("lambda", bound_names([node.body], _param_names(node.args)))
            walk(node.body, [*frames, frame], (*context, "lambda"), [(node, "body")])
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            targets = {
                child.id
                for generator in node.generators
                for child in ast.walk(generator.target)
                if isinstance(child, ast.Name)
            }
            frame = ("comprehension", targets)
            for index, generator in enumerate(node.generators):
                walk(
                    generator.iter,
                    frames if index == 0 else [*frames, frame],
                    context,
                    [*parents, (node, "iter")],
                )
                for condition in generator.ifs:
                    walk(condition, [*frames, frame], context, [*parents, (node, "if")])
            parts = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for part in parts:
                walk(part, [*frames, frame], context, [*parents, (node, "elt")])
            return
        inner_context = context
        if isinstance(node, ast.If):
            inner_context = (*context, f"if:{header_shape(node.test)}")
        elif isinstance(node, ast.While):
            inner_context = (*context, f"while:{header_shape(node.test)}")
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            inner_context = (
                *context,
                f"for:{header_shape(node.target, exact_names=True)} in {header_shape(node.iter)}",
            )
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            items = ",".join(
                header_shape(item.context_expr, exact_names=True) for item in node.items
            )
            inner_context = (*context, f"with:{items}")
        elif isinstance(node, ast.Try) or (_TRY_STAR is not None and isinstance(node, _TRY_STAR)):
            handlers = ",".join(header_shape(handler.type) for handler in node.handlers)
            inner_context = (*context, f"try:{handlers}")
        elif isinstance(node, ast.Match):
            inner_context = (*context, f"match:{header_shape(node.subject, exact_names=True)}")
        elif isinstance(node, ast.match_case):
            inner_context = (
                *context,
                f"case:{header_shape(node.pattern)} if {header_shape(node.guard)}",
            )
        elif isinstance(node, ast.ExceptHandler):
            inner_context = (*context, f"except:{header_shape(node.type)}")
        _note_dynamic_reference(node, parents, context, shadowed)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in name_bindings and not shadowed(node.id):
                note(name_bindings[node.id], parents, node, context)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id in name_bindings and not frames:
                parent = parents[-1][0] if parents else None
                value_shape = ""
                if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is not None:
                    value_shape = header_shape(parent.value, exact_names=True)
                note(
                    name_bindings[node.id],
                    parents,
                    node,
                    context,
                    extra=f"rebind:{value_shape}",
                )
        elif isinstance(node, ast.Attribute) and isinstance(
            node.ctx, (ast.Load, ast.Store, ast.Del)
        ):
            parent = parents[-1][0] if parents else None
            if isinstance(node.value, ast.Call) and isinstance(node.ctx, ast.Load):
                # ``C().m()`` / ``worker.C().m()``: the method of
                # an imported class constructed inline.
                func = node.value.func
                ctor_key: tuple[str, str] | None = None
                if (
                    isinstance(func, ast.Name)
                    and func.id in name_bindings
                    and not shadowed(func.id)
                ):
                    ctor_key = name_bindings[func.id]
                elif isinstance(func, ast.Attribute):
                    ctor_parts: list[str] = []
                    ctor_cursor: ast.AST = func
                    while isinstance(ctor_cursor, ast.Attribute):
                        ctor_parts.append(ctor_cursor.attr)
                        ctor_cursor = ctor_cursor.value
                    if isinstance(ctor_cursor, ast.Name) and not shadowed(ctor_cursor.id):
                        dotted_ctor = ".".join([ctor_cursor.id, *reversed(ctor_parts)])
                        segments = dotted_ctor.split(".")
                        for split in range(len(segments) - 1, 0, -1):
                            prefix = ".".join(segments[:split])
                            if prefix in module_bindings:
                                ctor_key = (
                                    module_bindings[prefix],
                                    ".".join(segments[split:]),
                                )
                                break
                if ctor_key is not None:
                    note(
                        (ctor_key[0], f"{ctor_key[1]}.{node.attr}"),
                        parents,
                        node,
                        context,
                    )
            elif not (isinstance(parent, ast.Attribute) and parent.value is node):
                attr_parts: list[str] = []
                cursor: ast.AST = node
                while isinstance(cursor, ast.Attribute):
                    attr_parts.append(cursor.attr)
                    cursor = cursor.value
                if isinstance(cursor, ast.Name) and not shadowed(cursor.id):
                    dotted = ".".join([cursor.id, *reversed(attr_parts)])
                    # Longest module-binding prefix wins:
                    # ``worker.f``, ``pkg.worker.f``, ``C.m``.
                    resolved_key: tuple[str, str] | None = None
                    segments = dotted.split(".")
                    for split in range(len(segments) - 1, 0, -1):
                        prefix = ".".join(segments[:split])
                        if prefix in module_bindings:
                            resolved_key = (
                                module_bindings[prefix],
                                ".".join(segments[split:]),
                            )
                            break
                    if resolved_key is None and cursor.id in name_bindings:
                        module, qualname = name_bindings[cursor.id]
                        resolved_key = (module, ".".join([qualname, *reversed(attr_parts)]))
                    if resolved_key is not None:
                        extra = ""
                        if isinstance(node.ctx, (ast.Store, ast.Del)):
                            value_shape = ""
                            if (
                                isinstance(parent, (ast.Assign, ast.AnnAssign))
                                and parent.value is not None
                            ):
                                value_shape = header_shape(parent.value, exact_names=True)
                            extra = f"rebind:{value_shape}"
                        note(resolved_key, parents, node, context, extra=extra)
        for field_name, value in ast.iter_fields(node):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        walk(item, frames, inner_context, [*parents, (node, field_name)])
            elif isinstance(value, ast.AST):
                walk(value, frames, inner_context, [*parents, (node, field_name)])

    for stmt in tree.body:
        walk(stmt, [], (), [])
    return fingerprints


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
    # BH28-2 cross-file constants: a changed module's literal flip
    # conditionalizes unchanged importers, so classify importers
    # with the constants they import resolved at each ref.
    changed_paths = sorted(set(added) | set(hunks))
    # BH29-5: one cat-file batch per ref, not one git show per file.
    head_batch = _git_show_many(repo, head, changed_paths)
    head_sources: dict[str, bytes] = {}
    for _path in changed_paths:
        _source = head_batch.get(_path)
        if _source is None:
            raise ValueError(f"changed package file is absent at head: {_path}")
        head_sources[_path] = _source
    base_batch = _git_show_many(
        repo, base, [base_paths.get(_path, _path) for _path in changed_paths]
    )
    base_sources: dict[str, bytes | None] = {
        _path: base_batch.get(base_paths.get(_path, _path)) for _path in changed_paths
    }
    # BH28-2/BH29-2 cross-file constants: a changed module's
    # literal flip in any home (module, attribute, subscript)
    # conditionalizes unchanged importers.
    changed_literals_head: dict[str, dict[str, _Literal]] = {}
    changed_literals_base: dict[str, dict[str, _Literal]] = {}
    changed_attributes_head: dict[str, dict[tuple[str, str], _Literal]] = {}
    changed_attributes_base: dict[str, dict[tuple[str, str], _Literal]] = {}
    changed_subscripts_head: dict[str, dict[tuple[str, object], _Literal]] = {}
    changed_subscripts_base: dict[str, dict[tuple[str, object], _Literal]] = {}
    for _path in changed_paths:
        _module = _module_name_for_path(_path)
        _head_maps = _source_literal_maps(head_sources[_path])
        _base_maps = _source_literal_maps(base_sources[_path])
        if any(
            {k: v[0] for k, v in _head_maps[_index].items()}
            != {k: v[0] for k, v in _base_maps[_index].items()}
            for _index in range(3)
        ):
            changed_literals_head[_module] = _head_maps[0]
            changed_literals_base[_module] = _base_maps[0]
            changed_attributes_head[_module] = _head_maps[1]
            changed_attributes_base[_module] = _base_maps[1]
            changed_subscripts_head[_module] = _head_maps[2]
            changed_subscripts_base[_module] = _base_maps[2]
    _fingerprint_head = _changed_fingerprint(
        changed_literals_head, changed_attributes_head, changed_subscripts_head
    )
    _fingerprint_base = _changed_fingerprint(
        changed_literals_base, changed_attributes_base, changed_subscripts_base
    )
    roster_sources: dict[str, bytes] = {}
    _module_source_cache: dict[tuple[str, str], tuple[str, bytes] | None] = {}

    def read_module(ref: str, module: str) -> tuple[str, bytes] | None:
        if module != PACKAGE and not module.startswith(PACKAGE + "."):
            return None
        key = (ref, module)
        if key not in _module_source_cache:
            stem = module.replace(".", "/")
            candidates = [f"{stem}.py", f"{stem}/__init__.py"]
            found: tuple[str, bytes] | None = None
            for candidate in candidates:
                known: bytes | None = None
                if ref == head:
                    known = head_sources.get(candidate, roster_sources.get(candidate))
                elif ref == base:
                    known = base_sources.get(candidate)
                    if (
                        known is None
                        and candidate in roster_sources
                        and candidate not in changed_paths
                    ):
                        known = roster_sources[candidate]
                if known is not None:
                    found = (candidate, known)
                    break
            if found is None:
                batch = _git_show_many(repo, ref, candidates)
                for candidate in candidates:
                    _batch_source = batch.get(candidate)
                    if _batch_source is not None:
                        found = (candidate, _batch_source)
                        break
            _module_source_cache[key] = found
        return _module_source_cache[key]

    _external_cache: dict[Any, Any] = {}

    def external_for(
        path: str, source: bytes | None, ref: str
    ) -> tuple[
        dict[str, _Literal], dict[tuple[str, str], _Literal], dict[tuple[str, object], _Literal]
    ]:
        if ref == head:
            changed, attributes, subscripts, fingerprint = (
                changed_literals_head,
                changed_attributes_head,
                changed_subscripts_head,
                _fingerprint_head,
            )
        else:
            changed, attributes, subscripts, fingerprint = (
                changed_literals_base,
                changed_attributes_base,
                changed_subscripts_base,
                _fingerprint_base,
            )
        if not changed:
            return {}, {}, {}
        return _external_literals_for(
            path,
            source,
            changed,
            lambda module: read_module(ref, module),
            cache=_external_cache,
            changed_attributes_by_module=attributes,
            changed_subscripts_by_module=subscripts,
            changed_fingerprint=fingerprint,
        )

    # BH29-3 cross-file call sites: fingerprints from changed
    # callers, aggregated per callee module/qualname at each ref.
    def _aggregate_callsites(ref: str) -> dict[tuple[str, str], str]:
        aggregated: dict[tuple[str, str], list[str]] = {}
        for _path in changed_paths:
            if ref == head:
                _source: bytes | None = head_sources[_path]
                _caller_path = _path
            else:
                _source = base_sources.get(_path)
                _caller_path = base_paths.get(_path, _path)
            for _key, _descriptors in _imported_callsite_fingerprints(
                _caller_path, _source
            ).items():
                aggregated.setdefault(_key, []).extend(
                    f"{_caller_path}#{_descriptor}" for _descriptor in _descriptors
                )
        return {_key: ";".join(sorted(_descriptors)) for _key, _descriptors in aggregated.items()}

    _callsites_head = _aggregate_callsites(head)
    _callsites_base = _aggregate_callsites(base)
    external_callsites_head: dict[str, dict[str, str]] = {}
    external_callsites_base: dict[str, dict[str, str]] = {}
    for _module, _qualname in set(_callsites_head) | set(_callsites_base):
        if _callsites_head.get((_module, _qualname)) == _callsites_base.get((_module, _qualname)):
            continue
        _stem = _module.replace(".", "/")
        _callee_path = next(
            (
                candidate
                for candidate in (f"{_stem}.py", f"{_stem}/__init__.py")
                if candidate in roster or candidate in changed_paths
            ),
            None,
        )
        if _callee_path is None:
            continue
        external_callsites_head.setdefault(_callee_path, {})[_qualname] = _callsites_head.get(
            (_module, _qualname), ""
        )
        external_callsites_base.setdefault(_callee_path, {})[_qualname] = _callsites_base.get(
            (_module, _qualname), ""
        )

    covered_lines = executable_lines = covered_branches = branch_arcs = 0
    excluded_total = capped_total = 0
    same_line_total = capped_same_line_total = 0
    context_total = capped_context_total = 0
    missing: list[str] = []
    # Files with hunks but no added lines (deletion-only header
    # edits) are visited too: they can conditionalize context.
    for path in changed_paths:
        lines = added.get(path, set())
        record = files.get(path)
        if not isinstance(record, dict):
            raise ValueError(f"changed package file is absent from coverage evidence: {path}")
        executed = _line_set(record, "executed_lines", path)
        missing_lines = _line_set(record, "missing_lines", path)
        if executed & missing_lines:
            raise ValueError(f"coverage lines for {path} are both executed and missing")
        source = head_sources[path]
        line_count = len(source.splitlines())
        classified = executed | missing_lines
        if classified and max(classified) > line_count:
            raise ValueError(
                f"coverage lines for {path} exceed the head source "
                f"({max(classified)} > {line_count}); stale evidence"
            )
        if lines and max(lines) > line_count:
            raise ValueError(f"diff added lines for {path} exceed the head source")
        head_external, head_external_attrs, head_external_subs = external_for(path, source, head)
        try:
            result = _classify_added(
                path,
                source,
                lines,
                executed,
                missing_lines,
                head_external,
                head_external_attrs,
                head_external_subs,
                external_callsites_head.get(path),
            )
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
        base_source = base_sources.get(path)
        if base_source is not None:
            base_external, base_external_attrs, base_external_subs = external_for(
                base_path, base_source, base
            )
            try:
                base_result = _classify_added(
                    base_path,
                    base_source,
                    set(),
                    set(),
                    set(),
                    base_external,
                    base_external_attrs,
                    base_external_subs,
                    external_callsites_base.get(path),
                )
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
            if (
                unit[1] == "compound"
                and unit[0] in result.compound_skip
                and any(
                    source == unit[0]
                    and target not in result.compound_skip[unit[0]]
                    and target != unit[0]
                    for source, target in executed_arcs
                )
            ):
                # BH28-13: ``if x: A = 1`` / ``else: A = 2`` (and
                # elif chains) -- the header arcs to the else
                # clause when the body is skipped and past the
                # whole construct when it ran, so a non-skip
                # executed arc proves the same-line body.
                return True
            if unit[1] == "compound" and (unit[0], -unit[0]) in executed_arcs:
                # BH28-13: ``def f(): return 1`` -- the executed
                # exit arc proves the same-line body ran and
                # returned; an uncalled def reports it missing.
                # If/for/while same-line bodies emit no such arc
                # and keep their stated charge.
                return True
            if unit[1] != "match-case":
                return False
            next_case = result.match_next.get(unit[0])
            if next_case is not None and any(
                # BH28-13: a wrapped pattern arcs from the case
                # keyword line, not the body line; every key
                # mapping to the same next case is this case.
                result.match_next.get(source) == next_case
                and target != next_case
                and target != source
                and target != unit[0]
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
    # BH28-2: unchanged importers of a changed constants module.
    # Their lines are not in the diff, but a flipped literal
    # conditionalizes the guarded body exactly like an in-file
    # flip; charge context for non-executed lines whose
    # signature changed between the base and head constants.
    if changed_literals_head or changed_literals_base or external_callsites_head:
        unchanged_paths = sorted(roster - set(changed_paths))
        # BH29-5: batch-read the roster once; read_module reuses it.
        for _path, _source in _git_show_many(repo, head, unchanged_paths).items():
            if _source is not None:
                roster_sources[_path] = _source
        for path in unchanged_paths:
            record = files.get(path)
            if not isinstance(record, dict):
                raise ValueError(f"package file is absent from coverage evidence: {path}")
            _roster_source = roster_sources.get(path)
            if _roster_source is None:
                raise ValueError(f"package file is absent at head: {path}")
            source = _roster_source
            head_external, head_external_attrs, head_external_subs = external_for(
                path, source, head
            )
            base_external, base_external_attrs, base_external_subs = external_for(
                path, source, base
            )
            head_xcalls = external_callsites_head.get(path)
            base_xcalls = external_callsites_base.get(path)
            if not (
                head_external
                or head_external_attrs
                or head_external_subs
                or base_external
                or base_external_attrs
                or base_external_subs
                or head_xcalls
                or base_xcalls
            ):
                continue
            if (
                {k: v[0] for k, v in head_external.items()}
                == {k: v[0] for k, v in base_external.items()}
                and {k: v[0] for k, v in head_external_attrs.items()}
                == {k: v[0] for k, v in base_external_attrs.items()}
                and {k: v[0] for k, v in head_external_subs.items()}
                == {k: v[0] for k, v in base_external_subs.items()}
                and head_xcalls == base_xcalls
            ):
                continue
            executed = _line_set(record, "executed_lines", path)
            missing_lines = _line_set(record, "missing_lines", path)
            result = _classify_added(
                path,
                source,
                set(),
                executed,
                missing_lines,
                head_external,
                head_external_attrs,
                head_external_subs,
                head_xcalls,
            )
            base_result = _classify_added(
                path,
                source,
                set(),
                set(),
                set(),
                base_external,
                base_external_attrs,
                base_external_subs,
                base_xcalls,
            )
            context_groups = {}
            for line in sorted(result.code_lines):
                signature = result.signatures.get(line)
                if signature is None or signature[0] < 1:
                    continue
                if line in executed and signature[0] < 3:
                    continue
                base_signature = base_result.signatures.get(line, (0, "plain", 0, ""))
                if (signature[0], signature[1], signature[3]) == (
                    base_signature[0],
                    base_signature[1],
                    base_signature[3],
                ):
                    continue
                context_groups.setdefault(signature[2], []).append(line)
            for group_lines in context_groups.values():
                units = -(-len(group_lines) // 10)
                executable_lines += units
                context_total += units
                capped_context_total += len(group_lines) - units
                missing.extend(
                    f"{path}:{line} (conditionalized context)" for line in group_lines[:units]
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
    except Exception as error:  # noqa: BLE001 -- BH29-1: fail closed, never crash
        # Any internal error is an evidence error (exit 2), never
        # a traceback with no verdict: CI must see a named refusal
        # it can act on, and a gate bug must not read as a pass.
        print(
            f"Diff coverage evidence error: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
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
