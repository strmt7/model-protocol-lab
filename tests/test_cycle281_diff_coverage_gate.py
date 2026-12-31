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
import os
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import coverage_gate, diff_coverage_gate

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
        # The added else: header (line 4) is a denominator unit even
        # though coverage.py records no line for it: adding a clause
        # redirects an existing body (BH19-2 denominator rule).
        self.assertEqual((result.covered_lines, result.executable_lines), (2, 4))
        self.assertEqual((result.covered_branches, result.branch_arcs), (1, 2))
        self.assertEqual(result.excluded_lines, 0)
        self.assertIn("model_protocol_lab/example.py:4 (unclassified)", result.missing)
        # 3/6 is below the floor: the branch arc and else line are real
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
        self.assertIn("0/6 combined units", stdout.getvalue())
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
        # Roster equality fires first: the report names a file that is
        # not in the package at head and omits the changed one (BH19-9).
        with self.assertRaisesRegex(ValueError, "coverage roster does not match"):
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
        # Line 2 is a real branch so the synthetic arcs below are
        # bound to the source structure (BH20-26).
        self.module.write_text("A = 1\nif A:\n    C = 3\nD = 4\nE = 5\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-qm", "five lines")
        base = self._git("rev-parse", "HEAD").strip()
        self.module.write_text("A = 10\nif A:\n    C = 3\nD = 4\nE = 50\n", encoding="utf-8")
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
        # BH19-8: PR diffs run from the merge-base, not main's head.
        self.assertIn("github.event.pull_request.head.sha", test_job)
        self.assertIn('git merge-base "$DIFF_BASE_SHA" "$PR_HEAD_SHA"', test_job)
        # BH19-9: the floor gate binds its roster to the measured head.
        self.assertIn(
            'python tools/coverage_gate.py "$RUNNER_TEMP/coverage.json" '
            '--repo . --head "$GITHUB_SHA"',
            test_job,
        )
        local_ci = (ROOT / "tools/local_ci.py").read_text(encoding="utf-8")
        self.assertIn("diff_coverage_gate.evaluate", local_ci)
        self.assertIn('"--diff-base"', local_ci)
        self.assertIn("coverage_gate.package_roster(runner.source, runner.sha)", local_ci)
        self.assertIn("excluded_lines=diff.excluded_lines", local_ci)


_BRANCHY = "if True:\n    A = 1\nelse:\n    A = 2\n"
# branchy record: executed 1,2 missing 4, arcs 1->2 executed, 1->4 missing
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
    omit: tuple[str, ...] = (),
) -> dict[str, Record]:
    records: dict[str, Record] = {
        "model_protocol_lab/__init__.py": ([], [], [], []),
        "model_protocol_lab/branchy.py": _BRANCHY_RECORD,
        "model_protocol_lab/example.py": example,
    }
    if extra:
        records.update(extra)
    for path in omit:
        records.pop(path, None)
    return records


class DenominatorPlantTests(unittest.TestCase):
    """Wave-19 denominator-integrity plants (BH19-1/2/3/4/8/9/12/13/14/27/28/29).

    Each plant is a named mutant-killer for its mechanism: removing
    ``--text`` reopens the .gitattributes plant, removing the tab
    strip reopens the space-filename plant, intersection-only
    accounting reopens the continuation/pragma/omission plants, and
    dropping roster equality reopens the rename/fake-report plants.
    Denominators are asserted exactly, including the stated zero and
    the excluded count, never just pass/fail.
    """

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

    def test_continuation_lines_are_denominator_units(self) -> None:
        # BH19-2: coverage records only a statement's first line; an
        # edited continuation is covered only when its statement ran
        # and the line is outside deferred sub-expressions.
        cases = [
            # (before, after, example record, covered, total, excluded)
            # BH26-3: an unexecuted header default is its own unit
            # beside the continuation line.
            (
                "def f(\n    a=1,\n):\n    return a\n",
                "def f(\n    a=999,\n):\n    return a\n",
                ([], [1, 4], [], []),
                0,
                2,
                0,
            ),
            (
                "def f(\n    a=1,\n):\n    return a\n",
                "def f(\n    a=999,\n):\n    return a\n",
                ([1, 4], [], [], []),
                1,
                1,
                0,
            ),
            (
                "F = lambda x: (\n    x + 1\n)\n",
                "F = lambda x: (\n    x + 999\n)\n",
                ([1], [], [], []),
                0,
                1,
                0,
            ),
            (
                "X = (1 if True else\n     2)\n",
                "X = (1 if True else\n     999)\n",
                ([1], [], [], []),
                0,
                1,
                0,
            ),
            ("X = True or (\n    2)\n", "X = True or (\n    999)\n", ([1], [], [], []), 0, 1, 0),
            (
                "assert True, (\n    'a')\n",
                "assert True, (\n    'b')\n",
                ([1], [], [], []),
                0,
                1,
                0,
            ),
            ("D = {\n    'a': 1,\n}\n", "D = {\n    'a': 999,\n}\n", ([1], [], [], []), 1, 1, 0),
            (
                "from __future__ import annotations\ndef f(x: (\n    int)) -> None:\n    pass\n",
                "from __future__ import annotations\ndef f(x: (\n    str)) -> None:\n    pass\n",
                ([1, 2, 4], [], [], []),
                0,
                0,
                1,
            ),
        ]
        for before, after, record, covered, total, excluded in cases:
            with self.subTest(after=after.splitlines()[1] if "\n" in after else after):
                repo, base = self._repo(before)
                self._write(repo, "model_protocol_lab/example.py", after)
                result = self._evaluate(repo, base, self._commit(repo), _std_records(record))
                self.assertEqual((result.covered, result.total), (covered, total))
                self.assertEqual(result.excluded_lines, excluded)
                self.assertIs(result.passes, covered == total)

    def test_pragma_and_config_omission_do_not_shrink_denominator(self) -> None:
        # BH19-4/29: lines coverage.py omits (pragma, exclude_lines,
        # stale report) are uncovered units, not invisible.
        repo, base = self._repo("X = 1\n")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            "X = 1\nif X:  # pragma: no cover\n    Y = 2\n    Z = 3\n",
        )
        result = self._evaluate(repo, base, self._commit(repo), _std_records(([1], [], [], [])))
        self.assertEqual((result.covered, result.total), (0, 3))
        self.assertFalse(result.passes)
        self.assertIn("model_protocol_lab/example.py:2 (unclassified)", result.missing)

        repo, base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/example.py", "X = 1\nY = 2\nZ = 3\n")
        result = self._evaluate(repo, base, self._commit(repo), _std_records(([1], [], [], [])))
        self.assertEqual((result.covered, result.total), (0, 2))
        self.assertFalse(result.passes)

    def test_coverage_config_is_pinned(self) -> None:
        # BH19-4 floor side: exclude_lines/omit in config would deflate
        # the whole-suite floor for unchanged lines; changing the
        # coverage config requires a deliberate pin edit in the same push.
        config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        coverage = config["tool"]["coverage"]
        # BH20-8: no extra coverage sections (paths/html/aliases/...)
        # may ride along unpinned.
        self.assertEqual(set(coverage), {"run", "report"})
        self.assertEqual(coverage["run"], {"source": ["model_protocol_lab"], "branch": True})
        self.assertEqual(coverage["report"], {"show_missing": True, "skip_covered": False})

        def keys(node: object) -> set[str]:
            if isinstance(node, dict):
                return set(node) | set().union(*(keys(value) for value in node.values()), set())
            if isinstance(node, list):
                return set().union(*(keys(item) for item in node), set())
            return set()

        self.assertNotIn("exclude_lines", keys(config))
        # A .coveragerc would take precedence over pyproject entirely;
        # coverage.py 7.x tries .coveragerc.toml next, before
        # setup.cfg/tox.ini/pyproject (BH20-8).
        for name in (".coveragerc", ".coveragerc.toml", "setup.cfg", "tox.ini"):
            self.assertFalse((ROOT / name).exists(), name)

    def test_gitattributes_binary_cannot_erase_hunks(self) -> None:
        # BH19-3: --text makes the binary/-diff attribute irrelevant.
        repo, base = self._repo("X = 1\n")
        self._write(repo, ".gitattributes", "model_protocol_lab/*.py binary\n")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            "X = 1\n" + "".join(f"V{i} = {i}\n" for i in range(10)),
        )
        result = self._evaluate(
            repo,
            base,
            self._commit(repo),
            _std_records(([1], list(range(2, 12)), [], [])),
        )
        self.assertEqual((result.covered, result.total), (0, 10))
        self.assertFalse(result.passes)

    def test_space_in_filename_is_measured(self) -> None:
        # BH19-12: git appends a tab after +++ paths containing a space.
        repo, base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/has space.py", "Y = 2\nZ = 3\n")
        result = self._evaluate(
            repo,
            base,
            self._commit(repo),
            _std_records(
                ([1], [], [], []),
                extra={"model_protocol_lab/has space.py": ([], [1, 2], [], [])},
            ),
        )
        self.assertEqual((result.covered, result.total), (0, 2))
        self.assertFalse(result.passes)

    def test_symlink_and_payload_entries_are_evidence_errors(self) -> None:
        # BH19-13/14: head-tree census, not diff census.
        repo, base = self._repo("X = 1\n")
        self._write(repo, "payload_dir/evil.py", "Y = 2\n")
        base = self._commit(repo)
        try:
            os.symlink("../payload_dir", repo / "model_protocol_lab/sub")
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "symlink under the package"):
            self._evaluate(repo, base, self._commit(repo), _std_records(([1], [], [], [])))

        repo, base = self._repo("X = 1\n")
        self._write(repo, "payload.py", "Y = 2\n")
        base = self._commit(repo)
        os.symlink("../payload.py", repo / "model_protocol_lab/evil.py")
        with self.assertRaisesRegex(ValueError, "symlink under the package"):
            self._evaluate(
                repo,
                base,
                self._commit(repo),
                _std_records(
                    ([1], [], [], []),
                    extra={"model_protocol_lab/evil.py": ([1], [], [], [])},
                ),
            )

        for name, content, pattern in (
            ("evil.pyc", b"\x00" * 32, "non-Python payload"),
            ("payload.zip", b"PK\x03\x04" + b"\x00" * 32, "non-Python payload"),
            ("data.json", "{}\n", "non-Python payload"),
        ):
            with self.subTest(name=name):
                repo, base = self._repo("X = 1\n")
                self._write(repo, f"model_protocol_lab/{name}", content)
                with self.assertRaisesRegex(ValueError, pattern):
                    self._evaluate(repo, base, self._commit(repo), _std_records(([1], [], [], [])))

        repo, base = self._repo("X = 1\n")
        self._git(
            repo,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{base},model_protocol_lab/sub",
        )
        self._git(repo, "commit", "-qm", "gitlink")
        head = self._git(repo, "rev-parse", "HEAD").strip()
        with self.assertRaisesRegex(ValueError, "gitlink under the package"):
            self._evaluate(repo, base, head, _std_records(([1], [], [], [])))

        # py.typed is the one allowlisted non-Python package file.
        repo, base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/py.typed", "")
        result = self._evaluate(repo, base, self._commit(repo), _std_records(([1], [], [], [])))
        self.assertEqual((result.covered, result.total), (0, 0))
        self.assertTrue(result.passes)

    def test_rename_delete_and_roster_binding(self) -> None:
        # BH19-27/9: pure rename/delete pass with a stated 0/0 only
        # when the coverage roster names exactly the head package.
        repo, _base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/orphan.py", "Y = 2\n")
        base = self._commit(repo)
        self._git(repo, "mv", "model_protocol_lab/orphan.py", "model_protocol_lab/renamed.py")
        self._git(repo, "commit", "-qm", "rename")
        head = self._git(repo, "rev-parse", "HEAD").strip()
        result = self._evaluate(
            repo,
            base,
            head,
            _std_records(
                ([1], [], [], []),
                extra={"model_protocol_lab/renamed.py": ([], [1], [], [])},
            ),
        )
        self.assertEqual((result.covered, result.total), (0, 0))
        self.assertTrue(result.passes)
        with self.assertRaisesRegex(ValueError, "coverage roster does not match"):
            self._evaluate(repo, base, head, _std_records(([1], [], [], [])))

        repo, base = self._repo("X = 1\n")
        self._git(repo, "rm", "-q", "model_protocol_lab/example.py")
        self._git(repo, "commit", "-qm", "delete")
        head = self._git(repo, "rev-parse", "HEAD").strip()
        result = self._evaluate(
            repo,
            base,
            head,
            _std_records(([1], [], [], []), omit=("model_protocol_lab/example.py",)),
        )
        self.assertEqual((result.covered, result.total), (0, 0))
        self.assertTrue(result.passes)

        repo, base = self._repo("X = 1\nY = 2\n")
        self._git(repo, "mv", "model_protocol_lab/example.py", "model_protocol_lab/moved.py")
        self._write(repo, "model_protocol_lab/moved.py", "X = 1\nY = 2\nZ = 3\n")
        result = self._evaluate(
            repo,
            base,
            self._commit(repo),
            _std_records(
                ([1], [], [], []),
                extra={"model_protocol_lab/moved.py": ([1, 2], [3], [], [])},
                omit=("model_protocol_lab/example.py",),
            ),
        )
        self.assertEqual((result.covered, result.total), (0, 1))
        self.assertFalse(result.passes)

    def test_fake_only_floor_report_refuses_when_roster_bound(self) -> None:
        # BH19-9: 95% over a fabricated roster is not evidence.
        fake = _records_coverage(
            {
                "fake.py": (
                    list(range(1, 96)),
                    list(range(96, 101)),
                    [[1, i] for i in range(2, 97)],
                    [[1, i] for i in range(97, 102)],
                )
            }
        )
        roster = {"model_protocol_lab/__init__.py", "model_protocol_lab/example.py"}
        with self.assertRaisesRegex(ValueError, "coverage roster does not match"):
            coverage_gate.CoverageTotals.from_report(fake, expected_files=roster)

    def test_coverage_cli_roster_binding(self) -> None:
        repo, base = self._repo("X = 1\n")
        report = repo / "coverage.json"
        report.write_bytes(
            _records_coverage(
                {
                    "model_protocol_lab/__init__.py": ([], [], [], []),
                    "model_protocol_lab/branchy.py": ([1, 2, 4], [], [[1, 2], [1, 4]], []),
                    "model_protocol_lab/example.py": ([1], [], [], []),
                }
            )
        )
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = coverage_gate.main([str(report), "--repo", str(repo), "--head", base])
        self.assertEqual(code, 0)
        self.assertIn("roster bound to head", stdout.getvalue())
        # Half a binding is a usage error, never a silent unbound pass.
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(coverage_gate.main([str(report), "--repo", str(repo)]), 2)
        # Unbound verdicts say so.
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(coverage_gate.main([str(report)]), 0)
        self.assertIn("roster UNBOUND", stdout.getvalue())

    def test_git_config_environment_cannot_redirect_evidence(self) -> None:
        # BH19-28: GIT_CONFIG_GLOBAL attributesFile reproduced BH19-3
        # through the environment; the gate pins global/system config.
        repo, base = self._repo("X = 1\n")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            "X = 1\n" + "".join(f"V{i} = {i}\n" for i in range(10)),
        )
        head = self._commit(repo)
        with tempfile.TemporaryDirectory() as cfg:
            attrs = Path(cfg) / "attrs"
            attrs.write_text("model_protocol_lab/*.py binary\n", encoding="utf-8")
            global_cfg = Path(cfg) / "gitconfig"
            global_cfg.write_text(f"[core]\n\tattributesFile = {attrs}\n", encoding="utf-8")
            with patch.dict(os.environ, {"GIT_CONFIG_GLOBAL": str(global_cfg)}):
                result = self._evaluate(
                    repo,
                    base,
                    head,
                    _std_records(([1], list(range(2, 12)), [], [])),
                )
        self.assertEqual((result.covered, result.total), (0, 10))
        self.assertFalse(result.passes)

    def test_stale_and_unparseable_evidence_refuse(self) -> None:
        # BH19-29: records beyond the head source, and a head file
        # that does not parse, are evidence errors.
        repo, base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/example.py", "X = 1\nY = 2\n")
        with self.assertRaisesRegex(ValueError, "stale evidence"):
            self._evaluate(repo, base, self._commit(repo), _std_records(([1, 2, 500], [], [], [])))

        repo, base = self._repo("X = 1\n")
        self._write(repo, "model_protocol_lab/example.py", "X = 1\ndef broken(:\n")
        with self.assertRaisesRegex(ValueError, "does not parse at head"):
            self._evaluate(repo, base, self._commit(repo), _std_records(([1, 2], [], [], [])))

    def test_provably_non_executable_additions_are_excluded_and_stated(self) -> None:
        cases = [
            (
                "X = 1\n",
                "X = 1\n\n# a comment\n   \n",
                ([1], [], [], []),
                (0, 0, 3),
            ),
            (
                '"""Module."""\nX = 1\n',
                '"""Module.\n\nMore docs.\n"""\nX = 1\n\n\ndef f():\n'
                '    """Doc.\n\n    Details.\n    """\n    return X\n',
                ([1, 5, 8, 13], [], [], []),
                (2, 2, 10),
            ),
            (
                "X = 1\n",
                "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n"
                "    from os import path\n\nX = 1\n",
                ([1, 6], [], [], []),
                (1, 1, 4),
            ),
            (
                "X = 1\n\n\ndef f():\n    return X\n",
                "X = 1\n\n\ndef f():\n    global X\n    return X\n",
                ([1, 4, 6], [], [], []),
                (0, 0, 1),
            ),
        ]
        for before, after, record, expected in cases:
            with self.subTest(after=after[:30]):
                repo, base = self._repo(before)
                self._write(repo, "model_protocol_lab/example.py", after)
                result = self._evaluate(repo, base, self._commit(repo), _std_records(record))
                self.assertEqual((result.covered, result.total, result.excluded_lines), expected)
                self.assertTrue(result.passes)
                self.assertIn(
                    f"excluded {expected[2]} provably non-executable added lines",
                    result.summary(),
                )

    def test_clause_header_addition_counts_uncovered(self) -> None:
        # Deliberate harshness (design decision): an added else:
        # redirects an existing body; arc accounting cannot see it.
        repo, base = self._repo("X = 1\nif X:\n    Y = 2\n")
        self._write(
            repo, "model_protocol_lab/example.py", "X = 1\nif X:\n    Y = 2\nelse:\n    Y = 3\n"
        )
        result = self._evaluate(
            repo,
            base,
            self._commit(repo),
            _std_records(([1, 2, 3, 5], [], [[2, 3]], [[2, 5]])),
        )
        self.assertEqual((result.covered, result.total), (1, 2))
        self.assertFalse(result.passes)

    def test_merge_base_base_measures_authored_lines(self) -> None:
        # BH19-8: diffing against main's head (two-dot) dilutes the
        # authored denominator with lines main deleted; the workflow
        # therefore diffs from the merge-base (pinned in the wiring
        # test). The gate itself measures whatever base it is given.
        repo, branch_point = self._repo("X = 1\n" + "".join(f"C{i} = {i}\n" for i in range(20)))
        self._git(repo, "checkout", "-qb", "pr")
        self._write(
            repo,
            "model_protocol_lab/example.py",
            "X = 1\n" + "".join(f"C{i} = {i}\n" for i in range(20)) + "U1 = 1\nU2 = 2\n",
        )
        pr_head = self._commit(repo)
        self._git(repo, "checkout", "-q", "-")
        self._write(repo, "model_protocol_lab/example.py", "X = 1\n")
        main_head = self._commit(repo)
        records = _std_records((list(range(1, 22)), [22, 23], [], []))
        authored = self._evaluate(repo, branch_point, pr_head, records)
        self.assertEqual((authored.covered, authored.total), (0, 2))
        self.assertFalse(authored.passes)
        two_dot = self._evaluate(repo, main_head, pr_head, records)
        self.assertEqual((two_dot.covered, two_dot.total), (20, 22))
        self.assertTrue(two_dot.passes)


if __name__ == "__main__":
    unittest.main()
