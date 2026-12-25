"""Diff-coverage gate plants (cycle 281).

Spec: the Dec 16 test-integrity audit measured 89.0% diff coverage
while the whole-suite floor held arithmetically; cycles 261-280 then
measured a 92.3077% lowest nonzero combined result. The gate therefore
requires 90% of changed executable lines plus branch arcs from changed
lines, states its denominator even when zero, and fails closed on
missing or malformed diff/coverage evidence.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools import diff_coverage_gate

ROOT = Path(__file__).resolve().parents[1]


def _coverage(executed: list[int], missing: list[int]) -> bytes:
    return json.dumps(
        {
            "meta": {"branch_coverage": True},
            "files": {
                "model_protocol_lab/example.py": {
                    "executed_lines": executed,
                    "missing_lines": missing,
                    "executed_branches": [[2, 3]] if 2 in executed else [],
                    "missing_branches": [[2, 4]] if 2 in executed else [[2, 3], [2, 4]],
                }
            },
            "totals": {
                "covered_lines": len(executed),
                "num_statements": len(executed) + len(missing),
                "covered_branches": 1 if 2 in executed else 0,
                "num_branches": 2,
            },
        }
    ).encode()


class DiffCoverageGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.repo = Path(self.directory.name)
        self._git("init", "-q")
        self._git("config", "user.email", "gate@example.invalid")
        self._git("config", "user.name", "Gate Test")
        package = self.repo / "model_protocol_lab"
        package.mkdir()
        self.module = package / "example.py"
        self.module.write_text("VALUE = 1\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-qm", "base")
        self.base = self._git("rev-parse", "HEAD").strip()
        self.module.write_text(
            "VALUE = 1\nif VALUE:\n    VALUE = 2\nelse:\n    VALUE = 3\n",
            encoding="utf-8",
        )
        self._git("add", ".")
        self._git("commit", "-qm", "change")
        self.head = self._git("rev-parse", "HEAD").strip()

    def _git(self, *args: str) -> str:
        return subprocess.run(
            [shutil.which("git") or "git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout

    def test_threshold_is_the_measured_ninety_percent_floor(self) -> None:
        self.assertEqual(diff_coverage_gate.MINIMUM, 90)
        passing = diff_coverage_gate.DiffCoverage("b", "h", 8, 9, 1, 1, ())
        failing = diff_coverage_gate.DiffCoverage("b", "h", 7, 9, 1, 1, ())
        self.assertTrue(passing.passes)  # 9/10 combined units
        self.assertFalse(failing.passes)  # 8/10 combined units

    def test_changed_lines_and_branch_arcs_form_the_denominator(self) -> None:
        result = diff_coverage_gate.evaluate(
            self.repo, self.base, self.head, _coverage([1, 2, 3], [5])
        )
        self.assertEqual((result.covered_lines, result.executable_lines), (2, 3))
        self.assertEqual((result.covered_branches, result.branch_arcs), (1, 2))
        # 3/5 is below the floor: the branch arc and else line are real
        # denominator units, not decoration around the line ratio.
        self.assertFalse(result.passes)

    def test_uncovered_plant_fails_through_cli_with_denominator(self) -> None:
        report = self.repo / "coverage.json"
        report.write_bytes(_coverage([1], [2, 3, 5]))
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = diff_coverage_gate.main(
                [str(report), "--base", self.base, "--head", self.head, "--repo", str(self.repo)]
            )
        self.assertEqual(code, 1)
        self.assertIn("0/5 combined units", stdout.getvalue())
        self.assertIn("model_protocol_lab/example.py:2", stderr.getvalue())

    def test_empty_diff_passes_only_with_zero_denominator_stated(self) -> None:
        result = diff_coverage_gate.evaluate(
            self.repo, self.head, self.head, _coverage([1, 2, 3], [5])
        )
        self.assertTrue(result.passes)
        self.assertIn("0/0 combined units", result.summary())
        self.assertIn("lines 0/0, branches 0/0", result.summary())

    def test_missing_base_is_evidence_error_not_a_pass(self) -> None:
        report = self.repo / "coverage.json"
        report.write_bytes(_coverage([1, 2, 3], [5]))
        with contextlib.redirect_stderr(io.StringIO()):
            code = diff_coverage_gate.main(
                [str(report), "--base", "0" * 40, "--head", self.head, "--repo", str(self.repo)]
            )
        self.assertEqual(code, 2)

    def test_changed_file_absent_from_coverage_fails_closed(self) -> None:
        payload = json.loads(_coverage([1, 2, 3], [5]))
        payload["files"] = {"model_protocol_lab/other.py": payload["files"].popitem()[1]}
        with self.assertRaisesRegex(ValueError, "absent from coverage evidence"):
            diff_coverage_gate.evaluate(
                self.repo, self.base, self.head, json.dumps(payload).encode()
            )

    def test_overlapping_coverage_evidence_fails_closed(self) -> None:
        payload = json.loads(_coverage([1, 2, 3], [5]))
        record = payload["files"]["model_protocol_lab/example.py"]
        record["missing_lines"] = [2, 5]
        with self.assertRaisesRegex(ValueError, "both executed and missing"):
            diff_coverage_gate.evaluate(
                self.repo, self.base, self.head, json.dumps(payload).encode()
            )

    def test_malformed_hunk_cannot_shrink_denominator(self) -> None:
        patch = """diff --git a/model_protocol_lab/example.py b/model_protocol_lab/example.py
--- a/model_protocol_lab/example.py
+++ b/model_protocol_lab/example.py
@@ -1 +1 @@
 VALUE = 1
+VALUE = 2
"""
        with self.assertRaisesRegex(ValueError, "outside its declared hunks"):
            diff_coverage_gate.parse_added_lines(patch)

    def test_multi_hunk_package_file_is_measured_not_an_error(self) -> None:
        # BH19-1: two edits separated by unchanged lines form two
        # hunks in one file; the parser must reopen content lines at
        # the second @@ header instead of erroring on the whole diff.
        self.module.write_text("A = 1\nB = 2\nC = 3\nD = 4\nE = 5\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-qm", "five lines")
        base = self._git("rev-parse", "HEAD").strip()
        self.module.write_text("A = 10\nB = 2\nC = 3\nD = 4\nE = 50\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-qm", "two sites")
        head = self._git("rev-parse", "HEAD").strip()

        def payload(executed: list[int], missing: list[int]) -> bytes:
            return json.dumps(
                {
                    "meta": {"branch_coverage": True},
                    "files": {
                        "model_protocol_lab/example.py": {
                            "executed_lines": executed,
                            "missing_lines": missing,
                            # Arc source is an unchanged line: branch
                            # evidence exists without entering the diff.
                            "executed_branches": [[2, 3]],
                            "missing_branches": [[2, 4]],
                        }
                    },
                    "totals": {
                        "covered_lines": len(executed),
                        "num_statements": len(executed) + len(missing),
                        "covered_branches": 1,
                        "num_branches": 2,
                    },
                }
            ).encode()

        result = diff_coverage_gate.evaluate(self.repo, base, head, payload([1, 2, 3, 4, 5], []))
        self.assertEqual((result.covered_lines, result.executable_lines), (2, 2))
        self.assertTrue(result.passes)
        result = diff_coverage_gate.evaluate(self.repo, base, head, payload([1, 2, 3, 4], [5]))
        self.assertEqual((result.covered_lines, result.executable_lines), (1, 2))
        self.assertFalse(result.passes)

    def test_ci_and_local_ci_wire_the_gate(self) -> None:
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        test_job = ci.split("\n  test:\n", 1)[1].split("\n  security:\n", 1)[0]
        self.assertIn("fetch-depth: 0", test_job)
        self.assertIn("python tools/diff_coverage_gate.py", test_job)
        self.assertIn("github.event.pull_request.base.sha", test_job)
        self.assertIn("github.event.before", test_job)
        local_ci = (ROOT / "tools/local_ci.py").read_text(encoding="utf-8")
        self.assertIn("diff_coverage_gate.evaluate", local_ci)
        self.assertIn('"--diff-base"', local_ci)


if __name__ == "__main__":
    unittest.main()
