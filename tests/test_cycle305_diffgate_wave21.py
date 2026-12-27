"""Diff-coverage gate wave-21 plants (BH21-6/7/16, A-4/A-5/A-6).

Same-line deferred regions are charged (provably-not-evaluated
outright, runtime-conditional call-bearing one unit per started
three per file), TYPE_CHECKING walrus-in-comprehension binds the
enclosing scope so the body is measured, and the deferred cap
itself is capped at one unit per ten lines. Denominators exact.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import diff_coverage_gate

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


class Wave21PlantTests(unittest.TestCase):
    def _repo(self, example: str) -> tuple[Path, str]:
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

    def _write(self, repo: Path, path: str, content: str) -> None:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def _commit(self, repo: Path) -> str:
        self._git(repo, "add", "-A")
        self._git(repo, "commit", "-qm", "change")
        return self._git(repo, "rev-parse", "HEAD").strip()

    def _added(self, before: str, after: str, record: Record) -> diff_coverage_gate.DiffCoverage:
        repo, base = self._repo(before)
        self._write(repo, "model_protocol_lab/example.py", after)
        records: dict[str, Record] = {
            "model_protocol_lab/__init__.py": ([], [], [], []),
            "model_protocol_lab/branchy.py": _BRANCHY_RECORD,
            "model_protocol_lab/example.py": record,
        }
        return diff_coverage_gate.evaluate(
            repo, base, self._commit(repo), _records_coverage(records)
        )

    def _sole(self, line: str) -> diff_coverage_gate.DiffCoverage:
        return self._added("X = 1\n", "X = 1\n" + line + "\n", ([1, 2], [], [], []))

    # BH21-6: same-line deferred regions charged.
    def test_same_line_deferred_shapes_charged(self) -> None:
        for line in (
            "Y = True or evil()",
            "Y = FLAG or evil()",
            "Y = FLAG and evil()",
            "Y = 1 if True else evil()",
            "Y = 1 if FLAG else evil()",
            "Y = [evil() for _ in []]",
            "Y = [evil() for _ in ITEMS]",
            "register(lambda: evil())",
            "f = lambda: evil()",
            "assert True, evil()",
            "Y = 1 > 2 < evil()",
            "if FLAG: evil()",
        ):
            with self.subTest(line=line):
                result = self._sole(line)
                self.assertEqual((result.covered, result.total), (1, 2))
                self.assertFalse(result.passes)

    def test_same_line_packing_tax(self) -> None:
        lines = "".join(f"Y{i} = FLAG or evil{i}()\n" for i in range(20))
        result = self._added("X = 1\n", "X = 1\n" + lines, (list(range(1, 22)), [], [], []))
        self.assertEqual((result.covered, result.total), (20, 27))
        lines = "".join(f"Y{i} = FLAG or evil{i}()\n" for i in range(3))
        result = self._added("X = 1\n", "X = 1\n" + lines, ([1, 2, 3, 4], [], [], []))
        self.assertEqual((result.covered, result.total), (3, 4))

    def test_same_line_no_call_capped_and_stated(self) -> None:
        result = self._sole("Y = FLAG or 2")
        self.assertEqual((result.covered, result.total), (1, 1))
        self.assertEqual(result.capped_same_line_deferred_units, 1)

    # BH21-7: walrus in comprehension binds enclosing scope.
    def test_type_checking_walrus_comprehension_measured(self) -> None:
        for body in (
            "    Y = [(TYPE_CHECKING := True) for _ in ITEMS]\n",
            "    Y = [1 for _ in ITEMS if (TYPE_CHECKING := True)]\n",
            "    Y = [1 for _ in A for _ in (TYPE_CHECKING := B)]\n",
        ):
            with self.subTest(body=body):
                result = self._added(
                    "X = 1\n",
                    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n" + body,
                    ([1, 2], [3], [], []),
                )
                self.assertEqual(result.excluded_lines, 0)
                self.assertFalse(result.passes)

    def test_type_checking_walrus_lambda_body_control(self) -> None:
        result = self._added(
            "X = 1\n",
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    Y = lambda: (TYPE_CHECKING := True)\n",
            ([1, 2], [], [], []),
        )
        self.assertEqual(result.excluded_lines, 2)

    def test_def_annotation_walrus_measured(self) -> None:
        result = self._added(
            "X = 1\n",
            "from typing import TYPE_CHECKING\n"
            "def g(x: (TYPE_CHECKING := True)):\n"
            "    return x\n"
            "if TYPE_CHECKING:\n"
            "    Y = 1\n",
            ([1, 2, 4], [3, 5], [], []),
        )
        self.assertEqual(result.excluded_lines, 0)

    # BH21-16: cap dilution bounded.
    def test_lambda_cap_per_ten_lines(self) -> None:
        body = "\n".join(f"    + {i}" for i in range(20))
        covered = "".join(f"C{i} = {i}\n" for i in range(9))
        after = "X = 1\nf = lambda: (\n" + body + "\n)\n" + covered
        executed = [1, 2] + list(range(23, 32))
        result = self._added("X = 1\n", after, (executed, [], [], []))
        self.assertEqual((result.covered, result.total), (10, 13))
        self.assertEqual(result.capped_deferred_lines, 18)

    # A-4: after-terminator semicolon statements deferred.
    def test_after_terminator_semicolon_charged(self) -> None:
        result = self._added(
            "X = 1\n",
            "def f():\n    return 1; evil()\n",
            ([1, 2], [], [], []),
        )
        self.assertEqual((result.covered, result.total), (2, 3))

    # A-6: negated / while / equality TYPE_CHECKING forms.
    def test_type_checking_negated_forms_excluded(self) -> None:
        for source, executed in (
            (
                "from typing import TYPE_CHECKING\n"
                "if not TYPE_CHECKING:\n"
                "    Y = 1\n"
                "else:\n"
                "    Y = 2\n",
                [1, 2, 3],
            ),
            (
                "from typing import TYPE_CHECKING\nwhile TYPE_CHECKING:\n    Y = 1\n",
                [1, 2],
            ),
            (
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING == True:\n    Y = 1\n",
                [1, 2],
            ),
        ):
            with self.subTest(source=source):
                result = self._added("X = 1\n", source, (executed, [], [], []))
                self.assertGreaterEqual(result.excluded_lines, 1)

    @unittest.skipUnless(sys.version_info >= (3, 12), "PEP 695 syntax")
    def test_pep695_bound_charged(self) -> None:
        result = self._sole("type X = evil()")
        self.assertEqual((result.covered, result.total), (1, 2))


if __name__ == "__main__":
    unittest.main()
