"""Diff-coverage gate wave-20 plants (BH20-1/2/3/7/8/9/18/19/26/27).

Spec: wave-20 lane A reproduced, against real coverage.py where the
finding depends on it, that excluded spans trumped missing evidence
(BH20-1), compound-header one-liner bodies counted covered by the
header (BH20-2), TYPE_CHECKING exclusion was spelling-only (BH20-3)
and missed alias/decorator shapes (BH20-18), chained comparisons
were not deferred (BH20-7), ``.coveragerc.toml`` escaped the config
pin (BH20-8), deferred continuations falsely refused wrapped
comprehensions without bound (BH20-9), ``# pragma: no branch``
broke both gates with a generic evidence error (BH20-19),
fabricated/omitted branch arcs were unbound to source structure
(BH20-26), and quoted filenames / non-UTF-8 source failed closed
with exit 2 (BH20-27). Denominators are asserted exactly,
including excluded and capped counts, never just pass/fail.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests._test_conventions import nonempty_glob
from tools import coverage_gate, diff_coverage_gate

ROOT = Path(__file__).resolve().parents[1]
_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
_BRANCHY_RECORD = ([1, 2], [4], [[1, 2]], [[1, 4]])
Record = tuple[list[int], list[int], list[list[int]], list[list[int]]]


def _records_coverage(records: dict[str, Record]) -> bytes:
    files = {}
    totals = [0, 0, 0, 0]
    for path, (executed, missing, arcs_e, arcs_m) in records.items():
        files[path] = {
            "executed_lines": executed,
            "missing_lines": missing,
            "executed_branches": arcs_e,
            "missing_branches": arcs_m,
        }
        totals[0] += len(executed)
        totals[1] += len(executed) + len(missing)
        totals[2] += len(arcs_e)
        totals[3] += len(arcs_e) + len(arcs_m)
    return json.dumps(
        {
            "meta": {"branch_coverage": True},
            "files": files,
            "totals": {
                "covered_lines": totals[0],
                "num_statements": totals[1],
                "covered_branches": totals[2],
                "num_branches": totals[3],
            },
        }
    ).encode()


def _std_records(
    example: Record,
    extra: dict[str, Record] | None = None,
) -> dict[str, Record]:
    records: dict[str, Record] = {
        "model_protocol_lab/__init__.py": ([], [], [], []),
        "model_protocol_lab/branchy.py": _BRANCHY_RECORD,
        "model_protocol_lab/example.py": example,
    }
    if extra:
        records.update(extra)
    return records


class Wave20PlantTests(unittest.TestCase):
    def _repo(self, example: str | bytes) -> tuple[Path, str]:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        repo = Path(directory.name)
        self._git(repo, "init", "-q")
        self._git(repo, "config", "user.email", "gate@example.invalid")
        self._git(repo, "config", "user.name", "Gate Plant")
        self._write(repo, "model_protocol_lab/__init__.py", "")
        self._write(repo, "model_protocol_lab/branchy.py", _BRANCHY)
        self._write(repo, "model_protocol_lab/example.py", example)
        return repo, self._commit(repo)

    def _git(self, repo: Path, *args: str) -> str:
        return subprocess.run(
            [shutil.which("git") or "git", "-C", str(repo), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout

    def _write(self, repo: Path, path: str, content: str | bytes) -> None:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")

    def _commit(self, repo: Path) -> str:
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "change")
        return self._git(repo, "rev-parse", "HEAD").strip()

    def _evaluate(
        self, repo: Path, base: str, head: str, records: dict[str, Record]
    ) -> diff_coverage_gate.DiffCoverage:
        return diff_coverage_gate.evaluate(repo, base, head, _records_coverage(records))

    def _added(self, before: str, after: str, record: Record) -> diff_coverage_gate.DiffCoverage:
        repo, base = self._repo(before)
        self._write(repo, "model_protocol_lab/example.py", after)
        return self._evaluate(repo, base, self._commit(repo), _std_records(record))

    # BH20-1: excluded-span overlap must not trump missing evidence.

    def test_annassign_future_missing_lines_are_measured(self) -> None:
        body = "".join(f"    x{i}: int = compute{i}()\n" for i in range(10))
        result = self._added(
            "X = 1\n",
            "from __future__ import annotations\ndef f():\n" + body + "    return 1\n",
            ([1, 2], list(range(3, 14)), [], []),
        )
        # Only the future import and def line executed; the ten
        # annotated assignments and the return are missing units,
        # none excluded.
        self.assertEqual((result.covered_lines, result.executable_lines), (2, 13))
        self.assertEqual(result.excluded_lines, 0)
        self.assertFalse(result.passes)

    def test_semicolon_code_sharing_excluded_line_is_measured(self) -> None:
        # Docstring-semicolon: coverage.py leaves the line
        # unclassified in an uncalled function; it is still a unit.
        result = self._added(
            "X = 1\n",
            "def f():\n    'doc'; evil()\n    return 1\n",
            ([1], [3], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (1, 3, 0))
        self.assertIn("model_protocol_lab/example.py:2 (unclassified)", result.missing)
        # Global-semicolon, missing-classified by coverage.py.
        result = self._added(
            "X = 1\n",
            "X = 1\ndef f():\n    global X; evil()\n    return X\n",
            ([1, 2], [3, 4], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (1, 3, 0))
        # Control: a lone global/docstring stays excluded and stated.
        result = self._added(
            "X = 1\n",
            "X = 1\ndef f():\n    'doc'\n    global X\n    return X\n",
            ([1, 2, 5], [], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (2, 2, 2))
        self.assertTrue(result.passes)

    def test_missing_classification_wins_over_soft_exclusion(self) -> None:
        # Even a token-contained docstring line counts when the
        # evidence classifies it missing.
        result = self._added(
            "X = 1\n",
            "def f():\n    'doc'\n    return 1\n",
            ([1], [2, 3], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (1, 3, 0))
        # Annotation-only lines under future annotations are the
        # provably non-executable control: excluded, stated.
        result = self._added(
            "X = 1\n",
            "from __future__ import annotations\ndef f():\n    x: int\n    return 1\n",
            ([1, 2], [4], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (2, 3, 1))

    # BH20-2: compound-header one-liner body continuations.

    def test_compound_header_oneliner_body_continuation_is_deferred(self) -> None:
        cases = [
            # (after, record) -- header executed, body never ran;
            # continuation lines are one uncovered unit plus capped.
            (
                "def f(): return (\n    1 +\n    2 +\n    3)\nY = 1\n",
                ([1, 5], [], [[1, 5]], [[1, -1]]),
                (3, 5, 2),
            ),
            (
                "X = 2\nif X == 1: x = (\n    1 +\n    2)\nY = 1\n",
                ([1, 2, 5], [], [], []),
                (3, 4, 1),
            ),
            (
                "while False: x = (\n    1)\nY = 1\n",
                ([1, 3], [], [], []),
                (2, 3, 0),
            ),
            (
                "for i in []: x = (\n    1)\nY = 1\n",
                ([1, 3], [], [], []),
                (2, 3, 0),
            ),
            (
                "match 2:\n    case 1: x = (\n        1)\n    case _: y = 3\nZ = 4\n",
                ([1, 2, 4, 5], [], [[2, 4]], [[2, 5]]),
                (5, 7, 0),
            ),
        ]
        for after, record, expected in cases:
            with self.subTest(after=after.splitlines()[0]):
                result = self._added("X = 1\n", after, record)
                self.assertEqual(
                    (result.covered, result.total, result.capped_deferred_lines), expected
                )
                self.assertFalse(result.passes)

    def test_entry_proven_oneliner_body_continuation_is_covered(self) -> None:
        # else:/try:/except: headers are classified exactly when the
        # body is entered, so the first body statement's continuation
        # is covered by that evidence (control, no false refusal).
        cases = [
            (
                "if False:\n    y = 1\nelse: x = (\n    2)\nz = 3\n",
                ([1, 3, 5], [2], [[1, 3]], [[1, 2]]),
            ),
            (
                "try: x = (\n    1)\nexcept ValueError:\n    y = 2\nz = 3\n",
                ([1, 5], [3, 4], [], []),
            ),
            (
                "try:\n    raise ValueError\nexcept ValueError: x = (\n    2)\nz = 3\n",
                ([1, 2, 3, 5], [], [], []),
            ),
        ]
        for after, record in cases:
            with self.subTest(after=after.splitlines()[0]):
                result = self._added("X = 1\n", after, record)
                self.assertNotIn("(unclassified)", " ".join(result.missing))
                self.assertEqual(result.capped_deferred_lines, 0)

    # BH20-3 / BH20-18: TYPE_CHECKING binding, aliases, decorators.

    def test_type_checking_shadow_is_measured(self) -> None:
        cases = [
            # Parameter shadow, body never ran.
            (
                "def f(TYPE_CHECKING):\n    if TYPE_CHECKING:\n        evil()\n    return 1\n",
                ([1], [2, 3, 4], [], []),
                (1, 4, 0),
            ),
            # Module assignment shadow, module never imported.
            (
                "TYPE_CHECKING = True\nif TYPE_CHECKING:\n    evil()\nY = 1\n",
                ([], [1, 2, 3, 4], [], []),
                (0, 4, 0),
            ),
            # Rebound after a genuine typing import.
            (
                "from typing import TYPE_CHECKING\nTYPE_CHECKING = True\n"
                "if TYPE_CHECKING:\n    evil()\nY = 1\n",
                ([1, 2, 3, 4, 5], [], [[3, 4]], [[3, 5]]),
                (6, 7, 0),
            ),
            # Fake typing module.
            (
                "import faketyping as typing\nif typing.TYPE_CHECKING:\n    evil()\nY = 1\n",
                ([1, 2, 4], [3], [[2, 4]], [[2, 3]]),
                (4, 6, 0),
            ),
            # No import at all: spelling alone proves nothing.
            (
                "if TYPE_CHECKING:\n    evil()\nY = 1\n",
                ([3], [1, 2], [[1, 3]], [[1, 2]]),
                (2, 5, 0),
            ),
        ]
        for after, record, expected in cases:
            with self.subTest(after=after.splitlines()[0]):
                result = self._added("X = 1\n", after, record)
                self.assertEqual((result.covered, result.total, result.excluded_lines), expected)

    def test_type_checking_alias_and_decorator_are_excluded(self) -> None:
        cases = [
            # Alias form: coverage.py marks the body missing because
            # it only recognises the TYPE_CHECKING spelling; the
            # binding-proven region still excludes it.
            (
                "from typing import TYPE_CHECKING as TC\nif TC:\n    x = 1\nY = 2\n",
                ([1, 2, 4], [3], [[2, 4]], [[2, 3]]),
                (2, 2, 2),
            ),
            (
                "import typing as t\nif t.TYPE_CHECKING:\n    x = 1\nY = 2\n",
                ([1, 2, 4], [3], [[2, 4]], [[2, 3]]),
                (2, 2, 2),
            ),
            # Decorator inside a real TYPE_CHECKING block.
            (
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n"
                "    @property\n    def f(self) -> int: ...\nY = 1\n",
                ([1, 5], [], [], []),
                (2, 2, 3),
            ),
            # Control: canonical spelling.
            (
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    x = 1\nY = 2\n",
                ([1, 2, 4], [], [], []),
                (2, 2, 2),
            ),
        ]
        for after, record, expected in cases:
            with self.subTest(after=after.splitlines()[0]):
                result = self._added("X = 1\n", after, record)
                self.assertEqual((result.covered, result.total, result.excluded_lines), expected)
                self.assertTrue(result.passes)

    # BH20-7: chained comparisons.

    def test_chained_comparison_comparators_are_deferred(self) -> None:
        result = self._added(
            "X = 1\n",
            "a = 1\nok = (a < 0 < (\n      5 +\n      6))\nY = 1\n",
            ([1, 2, 5], [], [], []),
        )
        # Comparator continuation: one uncovered unit, one capped.
        self.assertEqual((result.covered, result.total), (3, 4))
        self.assertEqual(result.capped_deferred_lines, 1)
        self.assertFalse(result.passes)
        # Control: a non-chained comparison's comparator always
        # evaluates with the statement, so its continuation covers.
        result = self._added(
            "X = 1\n",
            "a = 1\nok = (a < (\n    5))\nY = 1\n",
            ([1, 2, 4], [], [], []),
        )
        self.assertEqual((result.covered, result.total), (4, 4))
        self.assertTrue(result.passes)

    # BH20-8: coverage config pin completeness.

    def test_coveragerc_toml_is_not_present(self) -> None:
        # coverage.py tries .coveragerc.toml before pyproject.toml;
        # the cycle-281 pin bans it, this asserts the tree state.
        self.assertFalse((ROOT / ".coveragerc.toml").exists())

    # BH20-9: deferred continuation false refusal is bounded.

    def test_wrapped_comprehension_costs_one_unit_and_is_stated(self) -> None:
        elt = "".join(f"    i + {i} +\n" for i in range(8))
        after = (
            "x = [(\n"
            + elt
            + "    0) for i in range(3)]\n"
            + "".join(f"V{i} = {i}\n" for i in range(10))
        )
        executed = [1, *range(11, 21)]
        result = self._added("X = 1\n", after, (executed, [], [], []))
        # 11 covered statement lines, one deferred unit, eight
        # capped lines stated in the summary: a legit wrapped
        # comprehension passes inside a real cycle.
        self.assertEqual((result.covered, result.total), (11, 12))
        self.assertEqual(result.capped_deferred_lines, 8)
        self.assertIn("capped 8 deferred-continuation lines", result.summary())
        self.assertTrue(result.passes)

    def test_never_evaluated_deferred_expression_still_fails_alone(self) -> None:
        body = "".join(f"    x + {i} +\n" for i in range(8))
        result = self._added(
            "X = 1\n",
            "F = lambda x: (\n" + body + "    0)\n",
            ([1], [], [], []),
        )
        # The cap bounds the cost; it does not erase it.
        self.assertEqual((result.covered, result.total), (1, 2))
        self.assertEqual(result.capped_deferred_lines, 8)
        self.assertFalse(result.passes)

    def test_except_type_and_annotation_evidence(self) -> None:
        # Handler type evaluated when the handler was entered.
        result = self._added(
            "X = 1\n",
            "try:\n    raise ValueError\nexcept (\n    ValueError):\n    y = 1\n",
            ([1, 2, 3, 5], [], [], []),
        )
        self.assertEqual((result.covered, result.total), (5, 5))
        self.assertTrue(result.passes)
        # Module annotation without future annotations evaluates.
        result = self._added(
            "X = 1\n",
            "x: (\n    int) = 1\nY = 2\n",
            ([1, 3], [], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (3, 3, 0))
        # Local annotation never evaluates: excluded and stated.
        result = self._added(
            "X = 1\n",
            "def f():\n    x: (\n        int\n    ) = 1\n    return x\nY = f()\n",
            ([1, 2, 5, 6], [], [], []),
        )
        self.assertEqual((result.covered, result.total, result.excluded_lines), (5, 5, 1))
        self.assertTrue(result.passes)

    # BH20-19: pragma: no branch named refusal + source pin.

    def test_pragma_no_branch_is_named_not_generic(self) -> None:
        payload = {
            "meta": {"branch_coverage": True},
            "files": {
                "model_protocol_lab/example.py": {
                    "executed_lines": [1, 2, 3, 4],
                    "missing_lines": [],
                    "executed_branches": [[2, 3]],
                    "missing_branches": [],
                    "summary": {
                        "covered_lines": 4,
                        "num_statements": 4,
                        "covered_branches": 2,
                        "num_branches": 2,
                    },
                }
            },
            "totals": {
                "covered_lines": 4,
                "num_statements": 4,
                "covered_branches": 2,
                "num_branches": 2,
            },
        }
        with self.assertRaisesRegex(ValueError, "pragma: no branch"):
            coverage_gate.CoverageTotals.from_report(json.dumps(payload).encode())
        # Totals-level shape (summaries absent) is named too.
        del payload["files"]["model_protocol_lab/example.py"]["summary"]
        with self.assertRaisesRegex(ValueError, "pragma: no branch"):
            coverage_gate.CoverageTotals.from_report(json.dumps(payload).encode())
        # A plain summary lie stays a generic disagreement.
        payload["totals"]["covered_branches"] = 1
        payload["totals"]["num_branches"] = 1
        payload["files"]["model_protocol_lab/example.py"]["summary"] = {
            "covered_lines": 3,
            "num_statements": 4,
            "covered_branches": 1,
            "num_branches": 1,
        }
        with self.assertRaisesRegex(ValueError, "disagrees with its evidence"):
            coverage_gate.CoverageTotals.from_report(json.dumps(payload).encode())

    def test_package_source_has_no_pragma_no_branch(self) -> None:
        pattern = re.compile(r"#\s*pragma:\s*no branch")
        offenders = [
            path.name
            for path in nonempty_glob(ROOT / "model_protocol_lab", "*.py")
            if pattern.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])

    # BH20-26: branch arcs bound to source structure.

    def test_fabricated_arcs_are_refused(self) -> None:
        # Dilution shape: invented executed arcs from a changed line.
        repo, base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/example.py", "X = 1\nY = 2\n")
        head = self._commit(repo)
        with self.assertRaisesRegex(ValueError, "no branch structure"):
            self._evaluate(
                repo,
                base,
                head,
                _std_records(([1], [2], [[2, 1]], [])),
            )
        # Arc from a branch line to a structurally impossible target.
        repo, base = self._repo("X = 1\n")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            "if X:\n    Y = 2\nelse:\n    Y = 3\nZ = 4\n",
        )
        head = self._commit(repo)
        with self.assertRaisesRegex(ValueError, "no branch structure"):
            self._evaluate(
                repo,
                base,
                head,
                _std_records(([1, 2, 5], [4], [[1, 2], [1, 5]], [])),
            )

    def test_incomplete_else_arcs_are_refused(self) -> None:
        # Exactly one of an if/else pair's arcs: omission shape.
        repo, base = self._repo("X = 1\n")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            "if X:\n    Y = 2\nelse:\n    Y = 3\n",
        )
        head = self._commit(repo)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self._evaluate(
                repo,
                base,
                head,
                _std_records(([1, 2], [4], [[1, 2]], [])),
            )
        # Control: both arcs present, measured exactly.
        result = self._evaluate(
            repo,
            base,
            head,
            _std_records(([1, 2], [4], [[1, 2]], [[1, 4]])),
        )
        self.assertEqual((result.covered_branches, result.branch_arcs), (1, 2))

    # BH20-27: quoted filenames and non-UTF-8 source.

    def test_quoted_filenames_are_measured(self) -> None:
        for name in ("a\tb.py", "a\nb.py", 'a"b.py', "a\\b.py"):
            with self.subTest(name=repr(name)):
                repo, base = self._repo("X = 1\n")
                path = f"model_protocol_lab/{name}"
                self._write(repo, path, "Y = 2\nZ = 3\n")
                result = self._evaluate(
                    repo,
                    base,
                    self._commit(repo),
                    _std_records(([1], [], [], []), extra={path: ([], [1, 2], [], [])}),
                )
                self.assertEqual((result.covered, result.total), (0, 2))
                self.assertFalse(result.passes)

    def test_quoted_path_parser_octal_and_malformed(self) -> None:
        patch = (
            'diff --git "a/model_protocol_lab/caf\\303\\251.py" '
            '"b/model_protocol_lab/caf\\303\\251.py"\n'
            '--- "a/model_protocol_lab/caf\\303\\251.py"\n'
            '+++ "b/model_protocol_lab/caf\\303\\251.py"\n'
            "@@ -0,0 +1 @@\n+X = 1\n"
        )
        self.assertEqual(
            diff_coverage_gate.parse_added_lines(patch),
            {"model_protocol_lab/café.py": {1}},
        )
        with self.assertRaisesRegex(ValueError, "malformed"):
            diff_coverage_gate.parse_added_lines(
                '+++ "b/model_protocol_lab/a\\qb.py"\n@@ -0,0 +1 @@\n+X = 1\n'
            )

    def test_latin1_source_is_measured(self) -> None:
        repo, base = self._repo("X = 1\n")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            b"# -*- coding: latin-1 -*-\nX = 'caf\xe9'\nY = 2\n",
        )
        result = self._evaluate(repo, base, self._commit(repo), _std_records(([2], [3], [], [])))
        # Coding-cookie comment excluded; the latin-1 line covered,
        # the added missing line uncovered. No exit-2 crash.
        self.assertEqual((result.covered, result.total, result.excluded_lines), (1, 2, 1))
        self.assertFalse(result.passes)


if __name__ == "__main__":
    unittest.main()
