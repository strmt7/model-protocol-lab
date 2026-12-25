#!/usr/bin/env python3
"""Gate coverage of the package lines and branch arcs a change touched.

The whole-suite floor can hold arithmetically while a cycle's new
branches go unexercised. This gate measures the added package lines
in ``base..head`` against the branch-enabled coverage JSON from the
exact CI suite run. The 90% threshold is derived from cycles
261-280, whose lowest nonzero combined result was 92.3077% (see
CHANGELOG cycle 281); it is a floor, not a target.

Denominator integrity rules (wave-19 repairs BH19-1/2/3/4/8/9/12/13/
14/27/28/29): coverage.py's executed/missing classification is
evidence about a line, never the definition of the denominator.

- Every added package ``.py`` line is a denominator unit unless it is
  provably non-executable in the head source (blank/comment-only,
  docstring, ``TYPE_CHECKING`` body, ``global``/``nonlocal``).
- A line coverage.py does not classify (continuation, ``# pragma:
  no cover``, ``exclude_lines``, stale report) is covered only when
  it is a continuation of a statement whose first line executed and
  the line is not inside a deferred/conditional sub-expression
  (lambda body, ternary branch, short-circuit operand, assert
  message, comprehension element, handler type, match guard/pattern,
  lazy annotation excluded as typing-only). Otherwise it is an uncovered unit.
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
from dataclasses import dataclass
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
        return (
            f"Diff coverage gate {result} ({self.covered}/{self.total} combined units; "
            f"lines {self.covered_lines}/{self.executable_lines}, "
            f"branches {self.covered_branches}/{self.branch_arcs}; "
            f"excluded {self.excluded_lines} provably non-executable added lines; "
            f"threshold {MINIMUM}%; base {self.base}, head {self.head})"
        )


def _git(repo: Path, *args: str) -> str:
    raw = coverage_gate.git_bytes(repo, *args)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("git diff evidence is not UTF-8") from None


def _resolve(repo: Path, ref: str, label: str) -> str:
    return coverage_gate.resolve_commit(repo, ref, label)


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
                if target.endswith("\t"):
                    target = target[:-1]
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


def _classify_added(
    path: str,
    source: bytes,
    added: set[int],
    executed: set[int],
    missing_lines: set[int],
) -> tuple[set[int], set[int], set[int]]:
    """Split added lines into (covered, uncovered, excluded).

    Excluded means provably non-executable in the head source.
    Unclassified code lines are uncovered unless they continue an
    executed statement outside any deferred sub-expression.
    """
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        text = source.decode(encoding)
        tree = ast.parse(text, filename=path)
    except (SyntaxError, UnicodeDecodeError, LookupError, ValueError) as error:
        raise ValueError(f"changed package file does not parse at head: {path}") from error
    source_lines = text.splitlines()

    code_lines: set[int] = set()
    non_code = {
        token.COMMENT,
        token.NL,
        token.NEWLINE,
        token.INDENT,
        token.DEDENT,
        token.ENCODING,
        token.ENDMARKER,
    }
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type not in non_code:
                code_lines.update(range(tok.start[0], tok.end[0] + 1))
    except (tokenize.TokenError, IndentationError, SyntaxError) as error:
        raise ValueError(f"changed package file does not tokenize at head: {path}") from error

    future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )

    excluded_spans: list[tuple[int, int]] = []
    deferred_spans: list[tuple[int, int]] = []
    statements: list[tuple[int, int, int]] = []  # (span start, span end, coverage start)

    def add_span(spans: list[tuple[int, int]], node: ast.AST | None) -> None:
        if node is not None:
            span = _span(node)
            if span is not None:
                spans.append(span)

    for node in ast.walk(tree):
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
                add_span(excluded_spans, first)
        if isinstance(node, ast.If):
            test = node.test
            is_type_checking = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute)
                and test.attr == "TYPE_CHECKING"
                and isinstance(test.value, ast.Name)
                and test.value.id == "typing"
            )
            if is_type_checking:
                excluded_spans.append((node.lineno, node.lineno))
                for stmt in node.body:
                    add_span(excluded_spans, stmt)
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            add_span(excluded_spans, node)
        if isinstance(node, ast.Lambda):
            add_span(deferred_spans, node.body)
        elif isinstance(node, ast.IfExp):
            add_span(deferred_spans, node.body)
            add_span(deferred_spans, node.orelse)
        elif isinstance(node, ast.BoolOp):
            for value in node.values[1:]:
                add_span(deferred_spans, value)
        elif isinstance(node, ast.Assert):
            add_span(deferred_spans, node.msg)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            add_span(deferred_spans, node.elt)
        elif isinstance(node, ast.DictComp):
            add_span(deferred_spans, node.key)
            add_span(deferred_spans, node.value)
        elif isinstance(node, ast.comprehension):
            for condition in node.ifs:
                add_span(deferred_spans, condition)
        elif isinstance(node, ast.ExceptHandler):
            add_span(deferred_spans, node.type)
        elif isinstance(node, ast.match_case):
            add_span(deferred_spans, node.pattern)
            add_span(deferred_spans, node.guard)
        elif isinstance(node, ast.AnnAssign):
            if future_annotations:
                add_span(excluded_spans, node.annotation)
            else:
                # Local annotations never evaluate; module/class
                # ones do, but the fail direction is one unit.
                add_span(deferred_spans, node.annotation)
        if future_annotations and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                add_span(excluded_spans, arg.annotation)
            if args.vararg is not None:
                add_span(excluded_spans, args.vararg.annotation)
            if args.kwarg is not None:
                add_span(excluded_spans, args.kwarg.annotation)
            add_span(excluded_spans, node.returns)
        if _TYPE_ALIAS is not None and isinstance(node, _TYPE_ALIAS):
            add_span(deferred_spans, node.value)
        if isinstance(node, ast.stmt):
            span = _span(node)
            if span is None:
                continue
            start, end = span
            coverage_start = start
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for decorator in node.decorator_list:
                    deco_span = _span(decorator)
                    if deco_span is not None:
                        start = min(start, deco_span[0])
                        coverage_start = min(coverage_start, deco_span[0])
            statements.append((start, end, coverage_start))
    # Comprehension generators after the first are deferred too; the
    # outermost iterable evaluates with the enclosing statement.
    for node in ast.walk(tree):
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for generator in node.generators[1:]:
                add_span(deferred_spans, generator.iter)
                add_span(deferred_spans, generator.target)

    def in_spans(line: int, spans: list[tuple[int, int]]) -> bool:
        return any(start <= line <= end for start, end in spans)

    covered: set[int] = set()
    uncovered: set[int] = set()
    excluded: set[int] = set()
    for line in sorted(added):
        if line not in code_lines or in_spans(line, excluded_spans):
            excluded.add(line)
        elif line in executed:
            covered.add(line)
        elif line in missing_lines:
            uncovered.add(line)
        elif 1 <= line <= len(source_lines) and _CLAUSE_HEADER.match(
            source_lines[line - 1].strip()
        ):
            # else:/try:/finally: headers are unrecorded by coverage
            # and redirect existing bodies; count them uncovered.
            uncovered.add(line)
        elif in_spans(line, deferred_spans):
            uncovered.add(line)
        else:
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
            else:
                uncovered.add(line)
    return covered, uncovered, excluded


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
    excluded_total = 0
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
        covered, uncovered, excluded = _classify_added(path, source, lines, executed, missing_lines)
        changed = covered | uncovered
        executed_arcs = _arc_set(record, "executed_branches", path)
        missing_arcs = _arc_set(record, "missing_branches", path)
        if executed_arcs & missing_arcs:
            raise ValueError(f"coverage branches for {path} are both executed and missing")
        for arc in executed_arcs | missing_arcs:
            if arc[0] > line_count or abs(arc[1]) > line_count + 1:
                raise ValueError(f"coverage arc {arc} for {path} exceeds the head source")
        changed_arcs = {arc for arc in executed_arcs | missing_arcs if arc[0] in changed}
        covered_arcs = changed_arcs & executed_arcs
        executable_lines += len(changed)
        covered_lines += len(covered)
        branch_arcs += len(changed_arcs)
        covered_branches += len(covered_arcs)
        excluded_total += len(excluded)
        missing.extend(
            f"{path}:{line}" + (" (unclassified)" if line not in missing_lines else "")
            for line in sorted(uncovered)
        )
        missing.extend(
            f"{path}:{source_line}->{target}"
            for source_line, target in sorted(changed_arcs - covered_arcs)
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
