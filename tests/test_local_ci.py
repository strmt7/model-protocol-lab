"""Rehearsal controls for source binding, executed gates, and partial evidence.

Spec sources (test-integrity audit, 2026-12-16): the eight-lane
readiness contract and fail-closed evidence rules live in
``tools/local_ci.py``'s module docstring and ``Lane.receipt``;
the release fence they feed is ``tools/release_policy.py``
(required workflows/jobs, native-dependency scope); analyzer
evidence rules (quota skip is never zero findings) come from
``docs/SECURITY.md`` "DeepSource analysis". Methods below cite
the specific contract they pin; expected values are literals
or independently derived, never producer output re-read
through the producer (M22/M24 class).
"""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tests.test_cycle217_deepsource_inventory import COMMIT, REPOSITORY, page
from tests.test_release_policy import _bundle, _job, _run
from tools import (
    coverage_gate,
    deepsource_inventory,
    diff_coverage_gate,
    findings_guard,
    hosted_codeql,
    hosted_native_precision,
    local_ci,
    local_ci_checks,
    native_precision_evidence,
    release_policy,
)

SHA = "a" * 40
OTHER = "b" * 40
ROOT = Path(__file__).resolve().parents[1]


def _process(*, stdout=b"", stderr=b"", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def _coverage(covered):
    executed = list(range(1, covered + 1)) if type(covered) is int else []
    return {
        "meta": {"branch_coverage": True},
        "files": {
            "model_protocol_lab/example.py": {
                "executed_lines": executed,
                "missing_lines": list(range(len(executed) + 1, 901)),
                "executed_branches": [[line, line + 1] for line in range(1, 101)],
                "missing_branches": [],
            }
        },
        "totals": {
            "covered_lines": covered,
            "num_statements": 900,
            "covered_branches": 100,
            "num_branches": 100,
            "percent_covered_display": "95",
        },
    }


def _suite_probe(origin):
    bin_dir = Path(sys.executable).absolute().parent
    scripts = {name: str(bin_dir / name) for name in local_ci.TEST_SCRIPTS}
    return _process(stdout=json.dumps({"origin": str(origin), "scripts": scripts}).encode())


class SourceAndVerdictTests(unittest.TestCase):
    def test_requires_exact_clean_checkout(self):
        for responses, match in (
            ([ROOT.as_posix(), OTHER], "HEAD differs"),
            ([ROOT.as_posix(), SHA, "?? local.txt"], "changes"),
            ([ROOT.parent.as_posix()], "checkout root"),
        ):
            with (
                self.subTest(match=match),
                patch.object(local_ci, "_git", side_effect=responses),
                self.assertRaisesRegex(local_ci.SourceError, match),
            ):
                local_ci.source_identity(ROOT, SHA)

    def test_only_all_eight_exact_lanes_can_pass(self):
        lanes = {name: local_ci.Lane(name, SHA) for name in local_ci.LANES}

        def receipt():
            return local_ci._readiness_receipt(SHA, OTHER, "0.2.0", lanes)

        self.assertEqual(receipt()["overall"], "not-ready")
        for lane in lanes.values():
            lane.add("executed", "pass")
        self.assertEqual(receipt()["overall"], "ready")
        # The eight lane identities are the contract (module docstring:
        # eight evidence lanes); assert the literal tuple, never the
        # producer's own LANES constant on both sides (M22: dropping
        # a lane must turn this red).
        self.assertEqual(
            [row["id"] for row in receipt()["lanes"]],
            [
                "static",
                "suite",
                "docs",
                "security",
                "analyzers",
                "artifacts",
                "platforms",
                "ci-readback",
            ],
        )
        self.assertEqual(len(receipt()["lanes"]), 8)
        lanes["suite"].sha = OTHER
        self.assertEqual(receipt()["overall"], "not-ready")
        lanes["suite"].sha = SHA
        lanes["analyzers"].add("provider pending", "blocked")
        self.assertEqual(receipt()["overall"], "not-ready")

    def test_failure_retains_the_other_check_statuses(self):
        lane = local_ci.Lane("security", SHA)
        lane.add("first", "blocked")
        lane.add("second", "fail")
        lane.add("third", "pass")
        record = lane.receipt()
        self.assertEqual(record["status"], "fail")
        self.assertEqual([row["status"] for row in record["evidence"]], ["blocked", "fail", "pass"])

    def test_receipt_write_preserves_full_newline_terminated_json(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "receipt.json"
            path.write_text('{"old": true}\n', encoding="utf-8")
            local_ci._write_receipt(path, '{"overall": "not-ready"}\n')
            self.assertEqual(path.read_bytes(), b'{"overall": "not-ready"}\n')
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_receipt_protects_worktree_and_shared_git_metadata(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            checkout, common = root / "checkout", root / "git-common"
            git_dir = common / "worktrees" / "checkout"
            for path in (checkout / ".git", git_dir / "index", common / "config"):
                with (
                    self.subTest(path=path.name),
                    patch.object(local_ci, "_git", side_effect=[str(git_dir), str(common)]),
                    self.assertRaisesRegex(local_ci.SourceError, "inside Git metadata"),
                ):
                    local_ci._receipt_destination(checkout, path)

    def test_private_scope_diagnostics_are_bounded_and_outside_checkout(self):
        """Retain only bounded local tails and reject source or reused paths."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = local_ci._new_diagnostics_directory(ROOT, root / "diagnostics")
            if os.name == "posix":
                self.assertEqual(destination.stat().st_mode & 0o777, 0o700)
            with self.assertRaisesRegex(local_ci.SourceError, "must be new"):
                local_ci._new_diagnostics_directory(ROOT, destination)
            with self.assertRaisesRegex(local_ci.SourceError, "outside the checkout"):
                local_ci._new_diagnostics_directory(ROOT, ROOT / "mpl-private-diagnostics")
            work = root / "scope"
            invocation = work / "scope-fixture"
            invocation.mkdir(parents=True)
            (invocation / "sdist-run-failure.log").write_bytes(b"private fixture\n")
            local_ci._retain_scope_diagnostics(work, destination, b"x" * 70000)
            self.assertEqual(
                (destination / "sdist-run-failure.log").read_bytes(), b"private fixture\n"
            )
            self.assertEqual((destination / "sdist-scope.stderr").stat().st_size, 65536)
            self.assertFalse((destination / "sdist-collection-failure.log").exists())

    def test_child_environment_ignores_checkout_and_pycache_overrides(self):
        with patch.dict(
            "os.environ",
            {
                "GIT_INDEX_FILE": "wrong-index",
                "GIT_WORK_TREE": "other",
                "PYTHONPYCACHEPREFIX": "new",
            },
        ):
            environment = local_ci._environment(ROOT, ROOT.parent)
        for key in ("GIT_INDEX_FILE", "GIT_WORK_TREE", "PYTHONPYCACHEPREFIX"):
            self.assertNotIn(key, environment)
        self.assertEqual(environment["GIT_NO_REPLACE_OBJECTS"], "1")


class LocalExecutionTests(unittest.TestCase):
    def setUp(self):
        """Create fresh report paths and a fixture checkout."""
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.work = Path(self.directory.name).resolve()
        self.source = self.work / "source"
        self.source.mkdir()
        self.runner = local_ci.Runner(self.source, self.work, SHA, {})
        self.lane = local_ci.Lane("suite", SHA)

    def _invoke_suite(self, coverage, diff_result=None, expect_diff=True):
        (self.work / "coverage.json").write_text(json.dumps(coverage), encoding="utf-8")
        init = self.source / "model_protocol_lab/__init__.py"
        commands = [
            _suite_probe(init),
            _process(),
            _process(),
            _process(stdout=b"18 passed, 1 skipped in 4.12s\n"),
            _process(stderr=b"Ran 19 tests in 4.9s\n\nOK (skipped=1)\n"),
            _process(),
            _process(),
        ]
        if diff_result is None:
            diff_result = diff_coverage_gate.DiffCoverage(
                OTHER, SHA, 9, 10, 0, 0, (), excluded_lines=3
            )
        with (
            patch.object(local_ci, "_toolchain", return_value=True),
            patch.object(self.runner, "require_clean", return_value=True),
            patch.object(self.runner, "command", side_effect=commands) as observed,
            patch.object(
                local_ci.coverage_gate,
                "package_roster",
                return_value=frozenset({"model_protocol_lab/example.py"}),
            ),
            patch.object(
                local_ci.diff_coverage_gate, "evaluate", return_value=diff_result
            ) as evaluate,
        ):
            local_ci._suite(self.runner, self.lane, OTHER)
        if expect_diff:
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[:3], (self.source, OTHER, SHA))
        else:
            evaluate.assert_not_called()
        return observed

    def test_display_rounding_cannot_override_the_exact_floor(self):
        calls = self._invoke_suite(_coverage(849))
        self.assertEqual(self.lane.receipt()["status"], "fail")
        self.assertAlmostEqual(self.lane.evidence[-2]["percent_covered"], 94.9)
        self.assertEqual(self.lane.evidence[-1]["check"], "diff coverage floor")
        self.assertEqual(self.lane.evidence[-1]["status"], "pass")
        self.assertEqual(
            calls.call_args_list[4].args[2],
            [
                sys.executable,
                "-m",
                "coverage",
                "run",
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-t",
                ".",
            ],
        )

    def test_exact_floor_passes_on_executed_counts(self):
        self._invoke_suite(_coverage(850))
        self.assertEqual(self.lane.receipt()["status"], "pass")
        self.assertEqual(self.lane.evidence[-2]["percent_covered"], 95)
        self.assertEqual(self.lane.evidence[-1]["total_units"], 10)
        # The receipt states the provably-non-executable exclusions too.
        self.assertEqual(self.lane.evidence[-1]["excluded_lines"], 3)

    def test_diff_coverage_failure_blocks_suite_lane(self):
        self._invoke_suite(
            _coverage(850),
            diff_coverage_gate.DiffCoverage(OTHER, SHA, 0, 10, 0, 0, ("x.py:1",)),
        )
        self.assertEqual(self.lane.receipt()["status"], "fail")
        self.assertEqual(self.lane.evidence[-1]["check"], "diff coverage floor")
        self.assertEqual(self.lane.evidence[-1]["missing"], ["x.py:1"])

    def test_diff_coverage_evidence_error_is_missing_not_pass(self):
        # Reuse the suite harness, then replace its evaluator outcome by
        # invoking the lane tail through a second mocked run is overkill;
        # the evaluator contract itself is pinned in cycle 281. Here the
        # lane must record missing when evaluation raises.
        (self.work / "coverage.json").write_text(json.dumps(_coverage(850)), encoding="utf-8")
        init = self.source / "model_protocol_lab/__init__.py"
        commands = [
            _suite_probe(init),
            _process(),
            _process(),
            _process(stdout=b"18 passed, 1 skipped in 4.12s\n"),
            _process(stderr=b"Ran 19 tests in 4.9s\n\nOK (skipped=1)\n"),
            _process(),
            _process(),
        ]
        with (
            patch.object(local_ci, "_toolchain", return_value=True),
            patch.object(self.runner, "require_clean", return_value=True),
            patch.object(self.runner, "command", side_effect=commands),
            patch.object(
                local_ci.coverage_gate,
                "package_roster",
                return_value=frozenset({"model_protocol_lab/example.py"}),
            ),
            patch.object(
                local_ci.diff_coverage_gate, "evaluate", side_effect=ValueError("bad diff")
            ),
        ):
            local_ci._suite(self.runner, self.lane, OTHER)
        self.assertEqual(self.lane.receipt()["status"], "missing")
        self.assertEqual(self.lane.evidence[-1]["check"], "diff coverage floor")

    def test_hosted_floor_uses_the_same_exact_counts(self):
        path = self.work / "coverage.json"
        for covered, exit_code in ((849, 1), (850, 0), (True, 2)):
            path.write_text(json.dumps(_coverage(covered)), encoding="utf-8")
            with (
                self.subTest(covered=covered),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(coverage_gate.main([str(path)]), exit_code)

    def test_missing_branches_are_not_coverage_evidence(self):
        payload = _coverage(850)
        payload["totals"]["num_branches"] = 0
        self._invoke_suite(payload, expect_diff=False)
        self.assertEqual(self.lane.receipt()["status"], "missing")

    def test_unittest_subprocess_output_cannot_hide_a_failed_outer_run(self):
        with self.assertRaises(local_ci_checks.EvidenceError):
            local_ci_checks.unittest_counts(
                b"Ran 1 test in 0.1s\n\nOK\nRan 100 tests in 1.0s\n\nFAILED (failures=1)\n"
            )

    def test_all_skipped_suites_are_unproven(self):
        for read, output in (
            (local_ci_checks.pytest_counts, b"8 skipped, 2 subtests passed in 2s\n"),
            (local_ci_checks.pytest_counts, b"1 passed, 999 deselected in 2s\n"),
            (local_ci_checks.unittest_counts, b"Ran 8 tests in 0.1s\n\nOK (skipped=8)\n"),
        ):
            with self.subTest(read=read.__name__), self.assertRaises(local_ci_checks.EvidenceError):
                read(output)

    def test_import_from_original_checkout_stops_suite(self):
        with (
            patch.object(local_ci, "_toolchain", return_value=True),
            patch.object(self.runner, "require_clean", return_value=True),
            patch.object(
                self.runner, "command", return_value=_suite_probe(self.work / "other/__init__.py")
            ) as run,
        ):
            local_ci._suite(self.runner, self.lane)
        self.assertEqual(self.lane.receipt()["status"], "fail")
        self.assertEqual(run.call_count, 1)

    def test_skipped_gitleaks_control_cannot_pass(self):
        binary = self.work / "gitleaks"
        binary.touch()
        with (
            patch.dict("os.environ", {"MPL_GITLEAKS_BIN": str(binary)}),
            patch.object(
                self.runner,
                "command",
                return_value=_process(stderr=b"Ran 6 tests in 0.1s\n\nOK (skipped=1)\n"),
            ) as run,
        ):
            local_ci._scanner(self.runner, self.lane)
        self.assertEqual(self.lane.receipt()["status"], "missing")
        self.assertEqual(run.call_count, 1)

    def test_artifact_receipts_require_the_requested_commit_epoch(self):
        output = self.work / "dist"
        output.mkdir()
        wheel = output / "fixture.whl"
        sdist = output / "fixture.tar.gz"
        paths = {"wheel": wheel, "sdist": sdist}
        for kind, path in paths.items():
            path.write_text(kind, encoding="utf-8")
        smoke = {
            "tool": "artifact_smoke",
            "result": "passed",
            "artifact": {"name": wheel.name, "sha256": local_ci_checks.sha256(wheel)},
        }
        (self.work / "smoke-result.json").write_text(json.dumps(smoke), encoding="utf-8")
        sbom = output / "sbom.cdx.json"
        sbom.write_bytes(b"{}\n")
        for epoch, phase, commit, scope_state, expected in (
            (300, "run", SHA, "passed", "pass"),
            (299, "run", SHA, "passed", "fail"),
            (300, "collect", SHA, "passed", "fail"),
            (300, "run", OTHER, "passed", "fail"),
            (300, "run", SHA, "failed", "fail"),
        ):
            scope = {
                "tool": "sdist_scope",
                "result": scope_state,
                "phase": phase,
                "artifact": {"name": sdist.name, "sha256": local_ci_checks.sha256(sdist)},
                "report": ["collection: zero errors", "run: green"],
            }
            scope_failure = {"stage": "install dev-hf lock", "reason": "insufficient disk space"}
            if scope_state == "failed":
                scope["failure"] = scope_failure
            manifest = {
                "source": {
                    "repository": local_ci.REPOSITORY,
                    "commit": commit,
                    "source_date_epoch": epoch,
                },
                "package": {"version": "0.2.0"},
                "sbom": {"file": sbom.name, "sha256": local_ci_checks.sha256(sbom)},
            }
            (self.work / "scope-result.json").write_text(json.dumps(scope), encoding="utf-8")
            (output / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            record = {
                "tool": "release_build",
                "version": "0.2.0",
                "epoch": epoch,
                "verdict": "identical",
            }
            for kind, path in paths.items():
                digest = local_ci_checks.sha256(path)
                record[kind] = {"name": path.name, "sha256_run1": digest, "sha256_run2": digest}
            (self.work / "build-record.json").write_text(json.dumps(record), encoding="utf-8")
            lane = local_ci.Lane("artifacts", SHA)

            diagnostic = scope_state == "failed"
            self.runner.diagnostics_dir = self.work / "private" if diagnostic else None
            if diagnostic:
                self.runner.diagnostics_dir.mkdir(mode=0o700)

            def command(_lane, label, args, failed=diagnostic, **kwargs):
                if label == "executed sdist scope" and failed:
                    self.assertEqual(
                        Path(args[args.index("--work") + 1]), Path(kwargs["env"]["TMPDIR"])
                    )
                    return _process(code=1, stderr=b"private install details")
                return _process()

            with (
                self.subTest(epoch=epoch, phase=phase, commit=commit, scope=scope_state),
                patch.object(local_ci, "_toolchain", return_value=True),
                patch.object(local_ci, "_git", return_value="300"),
                patch.object(self.runner, "require_clean", return_value=True),
                patch.object(self.runner, "command", side_effect=command) as run,
            ):
                local_ci._artifacts(self.runner, lane, "0.2.0")
            self.assertEqual(lane.receipt()["status"], expected)
            for call in run.call_args_list:
                if call.args[1] == "executed sdist scope":
                    self.assertFalse(Path(call.kwargs["env"]["TMPDIR"]).exists())
            if scope_state == "failed":
                self.assertEqual(
                    (self.runner.diagnostics_dir / "sdist-scope.stderr").read_bytes(),
                    b"private install details",
                )
                self.assertNotIn("private install details", json.dumps(lane.receipt()))
                self.assertEqual(
                    lane.evidence[-1],
                    {
                        "check": "sdist evidence",
                        "status": "fail",
                        "artifact": scope["artifact"],
                        "phase": "run",
                        **scope_failure,
                    },
                )

    def test_timeout_terminates_the_command_group_before_returning(self):
        with (
            patch.object(local_ci.subprocess, "Popen") as start,
            patch.object(local_ci.os, "killpg", create=True) as kill,
            patch.object(local_ci.signal, "SIGKILL", 9, create=True),
        ):
            process = start.return_value
            process.pid = 415
            process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 1), -9]
            self.assertIsNone(self.runner.command(self.lane, "fixture", ["fixture"], timeout=1))
            self.assertTrue(start.call_args.kwargs["start_new_session"])
            kill.assert_called_once_with(415, 9)
            self.assertEqual(process.wait.call_count, 2)
        self.assertEqual(self.lane.receipt()["status"], "missing")

    def test_exited_command_with_surviving_children_is_missing(self):
        with (
            patch.object(local_ci.subprocess, "Popen") as start,
            patch.object(local_ci, "_kill_group", return_value=True) as kill,
        ):
            start.return_value.pid = 415
            start.return_value.wait.return_value = 0
            self.assertIsNone(self.runner.command(self.lane, "fixture", ["fixture"]))
            kill.assert_called_once_with(415)
        self.assertEqual(self.lane.receipt()["status"], "missing")


class DependencyEvidenceTests(unittest.TestCase):
    def test_inventory_includes_alternative_platform_versions(self):
        """Spec (dependency_inventory docstring): the inventory
        projects ALL declared pins, including pins for other
        platforms/Python lines. The expected numpy versions are
        read here from the lock's raw text with a literal
        pattern -- never via the producer's own lock parser, so
        a parser mutant dropping a platform-split pin drops it
        from the inventory alone and this test goes red."""
        import re

        _inputs, pairs = local_ci_checks.dependency_inventory(ROOT)
        lock_text = (ROOT / "tools/requirements/dev-hf.txt").read_text(encoding="utf-8")
        numpy = set(re.findall(r"^numpy==([0-9][^;\s\\]*)", lock_text, flags=re.MULTILINE))
        self.assertEqual(numpy, {"2.5.5", "2.4.6"})
        self.assertTrue(all(("numpy", version) in pairs for version in numpy))

    def test_skipped_or_incomplete_audit_is_missing(self):
        good = {"name": "example", "version": "1.2", "vulns": []}
        skipped = {"name": "example", "skip_reason": "not on the index"}
        expected = {("example", "1.2")}
        for rows in ([], [skipped], [good, good], [{**good, "version": "1.3"}]):
            with self.subTest(rows=rows), self.assertRaises(local_ci_checks.EvidenceError):
                local_ci_checks.audit_findings(
                    json.dumps({"dependencies": rows}).encode(), expected
                )

    def test_audit_reports_advisories_without_treating_the_records_as_missing(self):
        raw = b'{"dependencies":[{"name":"Example","version":"1.2","vulns":[{"id":"TEST-1"}]}]}'
        self.assertEqual(
            local_ci_checks.audit_findings(raw, {("example", "1.2")}),
            [{"name": "example", "version": "1.2", "advisories": ["TEST-1"]}],
        )


class CodeQLArchiveTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "observation.zip"
        repo = {"id": 838, "full_name": local_ci.REPOSITORY}
        time = "2026-12-01T10:01:14Z"
        self.run = {
            "id": 748,
            "run_attempt": 2,
            "head_sha": SHA,
            "head_branch": "main",
            "event": "push",
            "status": "completed",
            "conclusion": "failure",
            "created_at": time,
            "path": ".github/workflows/findings-guard.yml",
            "repository": repo,
            "head_repository": repo,
        }
        self.job = {
            "id": 481,
            "name": release_policy.FINDINGS_GUARD_JOB,
            "status": "completed",
            "conclusion": "failure",
            "run_id": 748,
            "run_attempt": 2,
            "head_sha": SHA,
            "steps": [
                {
                    "name": release_policy.FINDINGS_GUARD_STEP,
                    "status": "completed",
                    "conclusion": "failure",
                    "started_at": "2026-12-01T10:00:00Z",
                    "completed_at": time,
                },
                {
                    "name": "Upload the CodeQL observation",
                    "status": "completed",
                    "conclusion": "success",
                },
            ],
        }
        self.artifact = {
            "id": 198,
            "name": "codeql-receipt-2",
            "created_at": time,
            "expired": False,
            "workflow_run": {
                "id": 748,
                "head_sha": SHA,
                "head_branch": "main",
                "repository_id": 838,
                "head_repository_id": 838,
            },
        }
        self.receipt = {
            "schema": findings_guard.CODEQL_RECEIPT_SCHEMA,
            "repository": local_ci.REPOSITORY,
            "commit": SHA,
            "run_id": 748,
            "run_attempt": 2,
            "open_alerts": 3,
            "observed_at": "2026-12-01T10:01:14.512+00:00",
            "analysis": {
                "id": 71,
                "commit_sha": SHA,
                "ref": findings_guard.MAIN_REF,
                "category": None,
                "analysis_key": findings_guard.CODEQL_ANALYSIS_KEY,
                "sarif_id": "419eff89-42a3",
                "error": "",
                "processing_status": "complete",
            },
        }
        self.root = f"https://api.github.com/repos/{local_ci.REPOSITORY}/actions"
        self.runs_url = (
            f"{self.root}/workflows/findings-guard.yml/runs?branch=main&head_sha={SHA}&per_page=100"
        )
        self.responses = {
            self.runs_url: {"workflow_runs": [self.run], "total_count": 1},
            f"{self.root}/runs/748/attempts/2/jobs?per_page=100": {
                "jobs": [self.job],
                "total_count": 1,
            },
            f"{self.root}/runs/748/artifacts?name=codeql-receipt-2&per_page=100": {
                "artifacts": [self.artifact],
                "total_count": 1,
            },
        }
        self.write_zip(json.dumps(self.receipt))
        api_patch = patch.object(release_policy, "_api_get", side_effect=self.api)
        self.addCleanup(api_patch.stop)
        self.read = api_patch.start()

    def write_zip(self, payload, *, extra=False):
        with zipfile.ZipFile(self.path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("codeql-receipt.json", payload)
            if extra:
                archive.writestr("another.json", "{}")
        raw = self.path.read_bytes()
        self.artifact["size_in_bytes"] = len(raw)
        self.artifact["digest"] = f"sha256:{hashlib.sha256(raw).hexdigest()}"

    def api(self, url, token):
        self.assertEqual(token, "fixture")
        return self.responses[url]

    def test_authenticates_the_observation_of_a_failed_guard(self):
        lane = local_ci.Lane("analyzers", SHA)
        local_ci._archived_codeql(lane, self.path, "fixture")
        self.assertEqual(
            [call.args[0] for call in self.read.call_args_list], [*self.responses, self.runs_url]
        )
        evidence = lane.evidence[0]
        self.assertEqual(
            (evidence["status"], evidence["artifact_id"], evidence["guard_job_id"]),
            ("pass", 198, 481),
        )
        self.assertEqual(evidence["archive_sha256"], self.artifact["digest"])
        self.assertEqual(evidence["observed_at"], self.receipt["observed_at"])
        self.assertEqual(evidence["open_alerts"], 3)
        self.assertFalse(evidence["within_limit"])

    def test_tampered_zip_has_no_authenticated_observation(self):
        raw = self.path.read_bytes()
        self.path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        lane = local_ci.Lane("analyzers", SHA)
        local_ci._archived_codeql(lane, self.path, "fixture")
        self.assertEqual(lane.receipt()["status"], "missing")
        self.assertIn("size and digest", lane.evidence[0]["reason"])
        self.assertNotIn("open_alerts", lane.evidence[0])

    def test_refuses_bad_archive_members_or_json(self):
        for payload, extra, reason in (
            (json.dumps(self.receipt), True, "single CodeQL receipt"),
            ('{"run_id":1,"run_id":2}', False, "unreadable"),
            (" " * (17 * 1024), False, "bounded regular"),
        ):
            with self.subTest(reason=reason):
                self.write_zip(payload, extra=extra)
                with self.assertRaisesRegex(hosted_codeql.ArchiveEvidenceError, reason):
                    hosted_codeql.read_archive(self.path, SHA, "fixture")

    def test_refuses_inconsistent_analysis_count_or_observation_time(self):
        for change, reason in (
            ({"commit": OTHER}, "exact guard attempt"),
            ({"open_alerts": True}, "exact guard attempt"),
            (
                {"analysis": {**self.receipt["analysis"], "processing_status": "pending"}},
                "processed candidate",
            ),
            ({"observed_at": "2026-12-01T10:01:15Z"}, "outside the guard step"),
        ):
            with self.subTest(change=change):
                self.write_zip(json.dumps({**self.receipt, **change}))
                with self.assertRaisesRegex(hosted_codeql.ArchiveEvidenceError, reason):
                    hosted_codeql.read_archive(self.path, SHA, "fixture")

    def test_refuses_job_from_an_earlier_attempt(self):
        self.job["run_attempt"] = 1
        with self.assertRaisesRegex(hosted_codeql.ArchiveEvidenceError, "job does not match"):
            hosted_codeql.read_archive(self.path, SHA, "fixture")

    def test_refuses_expired_duplicate_or_foreign_artifact(self):
        for change, reason in (
            ({"expired": True}, "expired"),
            (
                {"workflow_run": {**self.artifact["workflow_run"], "head_repository_id": 1}},
                "different workflow run",
            ),
        ):
            with (
                self.subTest(change=change),
                patch.dict(self.artifact, change),
                self.assertRaisesRegex(hosted_codeql.ArchiveEvidenceError, reason),
            ):
                hosted_codeql.read_archive(self.path, SHA, "fixture")
        self.responses[f"{self.root}/runs/748/artifacts?name=codeql-receipt-2&per_page=100"][
            "total_count"
        ] = 2
        with self.assertRaisesRegex(hosted_codeql.ArchiveEvidenceError, "no unique CodeQL archive"):
            hosted_codeql.read_archive(self.path, SHA, "fixture")

    def test_refuses_a_guard_attempt_superseded_during_readback(self):
        runs = iter((self.run, {**self.run, "run_attempt": 3}))

        def recheck(url, token):
            if url == self.runs_url:
                return {"workflow_runs": [next(runs)], "total_count": 1}
            return self.api(url, token)

        self.read.side_effect = recheck
        with self.assertRaisesRegex(
            hosted_codeql.ArchiveEvidenceError, "changed during verification"
        ):
            hosted_codeql.read_archive(self.path, SHA, "fixture")


class RemoteEvidenceTests(unittest.TestCase):
    def test_job_from_another_run_or_commit_is_missing(self):
        run = _run(101, head_sha=SHA)
        for job in (_job("required", run_id=102, head_sha=SHA), _job("required", head_sha=OTHER)):
            lane = local_ci.Lane("platforms", SHA)
            local_ci._job(lane, "required", run, [job])
            self.assertEqual(lane.receipt()["status"], "missing")

    def test_platform_job_can_pass_with_an_unrelated_ci_failure(self):
        run = _run(101, conclusion="failure", head_sha=SHA)
        lane = local_ci.Lane("platforms", SHA)
        local_ci._job(lane, "required", run, [_job("required", head_sha=SHA)])
        self.assertEqual(lane.receipt()["status"], "pass")

    def test_release_policy_failure_survives_other_successes(self):
        bundle = _bundle()
        bundle["runs"]["findings_guard"]["conclusion"] = "failure"
        lane = local_ci.Lane("ci-readback", bundle["sha"])
        local_ci._ci_readback(lane, bundle)
        self.assertEqual(lane.receipt()["status"], "fail")
        self.assertTrue(any("findings_guard" in reason for reason in lane.evidence[0]["reasons"]))

    def test_native_dependency_blocker_survives_green_workflows(self):
        """Local readiness cannot turn green while native package scope is blocked."""
        scope = release_policy._native_dependency_scope(
            '[project]\n[project.optional-dependencies]\nserve = ["vllm==0.33.0"]\n'
        )
        bundle = _bundle(native_runtime=scope)
        lane = local_ci.Lane("ci-readback", bundle["sha"])
        local_ci._ci_readback(lane, bundle)
        self.assertEqual(lane.receipt()["status"], "fail")
        self.assertEqual(lane.evidence[0]["native_runtime"], scope)
        self.assertTrue(
            any(
                reason.startswith("native-dependency-blocked:")
                for reason in lane.evidence[0]["reasons"]
            )
        )

    def test_partial_run_inventory_is_refused(self):
        for inventory in ({}, {"total_count": False}, {"total_count": 1}):
            with (
                self.subTest(inventory=inventory),
                patch.object(
                    release_policy, "_api_get", return_value={"workflow_runs": [], **inventory}
                ),
                self.assertRaisesRegex(release_policy.PolicyError, "incomplete run list"),
            ):
                release_policy.read_candidate_run(local_ci.REPOSITORY, SHA, "ci.yml", None)

    def test_alert_inventory_remains_missing_without_exact_analysis(self):
        lane = local_ci.Lane("security", SHA)
        with patch.object(
            local_ci.findings_guard,
            "read_codeql_inventory",
            side_effect=local_ci.findings_guard.CodeQLEvidenceError("analysis missing"),
        ) as read:
            local_ci._codeql_inventory(lane, "fixture")
        read.assert_called_once_with(local_ci.REPOSITORY, "fixture", SHA)
        self.assertEqual(lane.receipt()["status"], "missing")
        self.assertNotIn("open_alerts", lane.evidence[0])

    def test_local_alert_receipt_identifies_processed_analysis(self):
        lane = local_ci.Lane("security", SHA)
        analysis = {"id": 71, "commit_sha": SHA}
        with patch.object(
            local_ci.findings_guard, "read_codeql_inventory", return_value=(analysis, [])
        ):
            local_ci._codeql_inventory(lane, "fixture")
        self.assertEqual(lane.receipt()["status"], "pass")
        self.assertEqual(lane.evidence[0]["analysis"], analysis)
        self.assertEqual(lane.evidence[0]["open_alerts"], 0)

    def test_analyzer_pause_is_explicit(self):
        """Spec: with no analyzer evidence at all, the lane is
        blocked and each check names why -- DeepSource blocked
        on the missing exact-commit inventory (RR-05), CodeQL
        missing its workflow run. A bare "blocked" would also
        pass if the reasons were swapped or dropped."""
        lane = local_ci.Lane("analyzers", SHA)
        local_ci._analyzers(None, lane, None, None)
        receipt = lane.receipt()
        self.assertEqual(receipt["status"], "blocked")
        by_check = {row["check"]: row for row in receipt["evidence"]}
        self.assertEqual(by_check["DeepSource"]["status"], "blocked")
        self.assertIn("exact-commit inventory is required", by_check["DeepSource"]["reason"])
        self.assertIsNone(by_check["DeepSource"]["github"])
        self.assertEqual(by_check["CodeQL (Python)"]["status"], "missing")
        self.assertIn(
            "no completed exact-commit workflow run", by_check["CodeQL (Python)"]["reason"]
        )

    def test_analyzer_quota_reports_provider_skip_without_inventory_read(self):
        lane = local_ci.Lane("analyzers", SHA)
        observation = {
            "repository": local_ci.REPOSITORY,
            "commit": SHA,
            "analysis": "quota-exhausted",
            "access": "observed",
        }
        with patch.object(local_ci_checks, "read_deepsource_capture") as inventory:
            local_ci._analyzers(None, lane, None, Path("unused"), observation)
        inventory.assert_not_called()
        self.assertEqual(lane.receipt()["status"], "blocked")
        self.assertIn("quota exhausted", lane.evidence[-1]["reason"])
        self.assertEqual(lane.evidence[-1]["github"], observation)

    def test_local_capture_replays_the_native_pages_and_checks_the_manifest(self):
        record = page(range(0), 0)
        record["data"]["run"]["status"] = "SUCCESS"
        raw = json.dumps(record).encode()

        def fetch(_query, path):
            path.write_bytes(raw)
            return raw

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            capture = root / "capture"
            deepsource_inventory.capture(fetch, REPOSITORY, COMMIT, capture)
            evidence = local_ci_checks.read_deepsource_capture(
                capture, root / "valid", REPOSITORY, COMMIT
            )
            self.assertEqual(evidence["total_count"], 0)
            self.assertEqual(evidence["analysis_status"], "SUCCESS")
            with self.assertRaises(local_ci_checks.EvidenceError):
                local_ci_checks.read_deepsource_capture(capture, root / "stale", REPOSITORY, OTHER)
            findings = capture / "findings.json"
            self.assertEqual(findings.read_bytes(), b"[]\n")
            findings.write_bytes(b"{}\n")
            with self.assertRaisesRegex(local_ci_checks.EvidenceError, "hash differs"):
                local_ci_checks.read_deepsource_capture(
                    capture, root / "altered", REPOSITORY, COMMIT
                )

            legacy = b"[]\r\n"
            findings.write_bytes(legacy)
            manifest_path = capture / "manifest.json"
            manifest = json.loads(manifest_path.read_bytes())
            manifest["findings_sha256"] = hashlib.sha256(legacy).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            result = local_ci_checks.read_deepsource_capture(
                capture, root / "legacy", REPOSITORY, COMMIT
            )
            self.assertEqual(result["findings_sha256"], manifest["findings_sha256"])


class NativePrecisionArchiveTests(unittest.TestCase):
    """Verify exact staged native evidence without running a model or the network."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "precision.zip"
        self.tree = "c" * 40
        repo = {"id": 838, "full_name": local_ci.REPOSITORY}
        self.run = {
            "id": 748,
            "run_attempt": 2,
            "head_sha": SHA,
            "head_branch": "main",
            "event": "push",
            "status": "completed",
            "conclusion": "success",
            "created_at": "2026-12-01T10:00:00Z",
            "path": ".github/workflows/windows.yml",
            "repository": repo,
            "head_repository": repo,
        }
        self.job = {
            "id": 481,
            "name": hosted_native_precision.JOB,
            "status": "completed",
            "conclusion": "success",
            "run_id": 748,
            "run_attempt": 2,
            "head_sha": SHA,
            "steps": [
                {
                    "name": name,
                    "status": "completed",
                    "conclusion": "success",
                    "started_at": f"2026-12-01T10:0{index}:00Z",
                    "completed_at": f"2026-12-01T10:0{index + 1}:00Z",
                }
                for index, name in enumerate(
                    (
                        hosted_native_precision.NATIVE_STEP,
                        hosted_native_precision.COLLECT_STEP,
                        hosted_native_precision.BASE_STEP,
                        hosted_native_precision.UPLOAD_STEP,
                    )
                )
            ],
        }
        self.artifact = {
            "id": 198,
            "name": "windows-native-precision-py3.12-attempt2",
            "created_at": "2026-12-01T10:03:30Z",
            "expired": False,
            "workflow_run": {
                "id": 748,
                "head_sha": SHA,
                "head_branch": "main",
                "repository_id": 838,
                "head_repository_id": 838,
            },
        }
        self.capabilities = {
            "architecture": "x86_64",
            "torch": "2.15.0+cpu",
            "torch_dispatch": "AVX512",
            "onednn": True,
            "flags": dict.fromkeys(native_precision_evidence.FLAGS, False),
        }
        self.capabilities["flags"]["avx512_bf16"] = True
        self.logs = {
            "capabilities.log": json.dumps(self.capabilities).encode(),
            "fp32.log": b"1 passed in 1.00s\n",
            "bf16.log": b"1 passed in 1.00s\n",
        }
        self.receipt = {
            "schema": 1,
            "commit": SHA,
            "tree": self.tree,
            "capabilities": self.capabilities,
            "probe": self.row("capabilities.log"),
            "controls": {name: self.row(f"{name}.log") for name in ("fp32", "bf16")},
            "verdict": "pass",
        }
        root = f"https://api.github.com/repos/{local_ci.REPOSITORY}"
        self.runs_url = (
            f"{root}/actions/workflows/windows.yml/runs?branch=main&head_sha={SHA}&per_page=100"
        )
        self.artifacts_url = (
            f"{root}/actions/runs/748/artifacts?"
            "name=windows-native-precision-py3.12-attempt2&per_page=100"
        )
        self.responses = {
            self.runs_url: {"workflow_runs": [self.run], "total_count": 1},
            f"{root}/git/commits/{SHA}": {"sha": SHA, "tree": {"sha": self.tree}},
            f"{root}/actions/runs/748/attempts/2/jobs?per_page=100": {
                "jobs": [self.job],
                "total_count": 1,
            },
            self.artifacts_url: {"artifacts": [self.artifact], "total_count": 1},
        }
        reader = patch.object(release_policy, "_api_get", side_effect=self.api)
        self.read = reader.start()
        self.addCleanup(reader.stop)
        self.write_zip()

    def api(self, url, token):
        self.assertEqual(token, "fixture")
        return self.responses[url]

    def row(self, name, *, status="pass", code=0):
        raw = self.logs[name]
        return {
            "status": status,
            "returncode": code,
            "log": name,
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    def write_zip(self, *, receipt=None, logs=None):
        payload = self.receipt if receipt is None else receipt
        data = self.logs if logs is None else logs
        with zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("receipt.json", json.dumps(payload))
            for name, raw in data.items():
                archive.writestr(name, raw)
        raw = self.path.read_bytes()
        self.artifact["size_in_bytes"] = len(raw)
        self.artifact["digest"] = "sha256:" + hashlib.sha256(raw).hexdigest()

    def verified(self):
        return hosted_native_precision.read_archive(self.path, SHA, "fixture")

    def test_authenticates_native_and_base_results(self):
        result = self.verified()
        self.assertEqual(result["tree"], self.tree)
        self.assertEqual(result["run_attempt"], 2)
        self.assertEqual(result["artifact_id"], 198)
        self.assertEqual(result["archive_sha256"], self.artifact["digest"])
        self.assertEqual(result["base_status"], "pass")
        self.assertEqual(result["receipt"], self.receipt)
        lane = local_ci.Lane("platforms", SHA)
        local_ci._archived_native_precision(lane, self.path, "fixture")
        self.assertEqual(lane.receipt()["status"], "pass")

    def test_standalone_verdict_distinguishes_invalid_and_measured_failure(self):
        argv = ["--sha", SHA, "--archive", str(self.path)]
        with patch.dict(os.environ, {"GITHUB_TOKEN": "fixture"}):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(hosted_native_precision.main(argv), 0)
            self.assertEqual(json.loads(output.getvalue())["base_status"], "pass")
            self.run["conclusion"] = self.job["conclusion"] = "failure"
            self.job["steps"][2]["conclusion"] = "failure"
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(hosted_native_precision.main(argv), 1)
            self.assertEqual(json.loads(output.getvalue())["base_status"], "execution_failed")
            self.path.write_bytes(b"not the official archive")
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(hosted_native_precision.main(argv), 2)
            self.assertIn("size and digest", error.getvalue())

    def test_verified_native_failure_does_not_become_a_passing_lane(self):
        self.run["conclusion"] = self.job["conclusion"] = "failure"
        self.job["steps"][0]["conclusion"] = "failure"
        self.logs["bf16.log"] = b"ordinary native control ended abnormally"
        self.receipt["controls"]["bf16"] = self.row(
            "bf16.log", status="nonzero_exit", code=3221225501
        )
        self.receipt["verdict"] = "fail"
        self.write_zip()
        result = self.verified()
        self.assertEqual(result["base_status"], "pass")
        self.assertEqual(result["receipt"]["controls"]["bf16"]["returncode"], 3221225501)
        lane = local_ci.Lane("platforms", SHA)
        local_ci._archived_native_precision(lane, self.path, "fixture")
        self.assertEqual(lane.receipt()["status"], "fail")

    def test_verified_unobserved_capabilities_do_not_invent_flags(self):
        self.run["conclusion"] = self.job["conclusion"] = "failure"
        self.job["steps"][0]["conclusion"] = "failure"
        for status, code, raw in (
            ("timeout", None, b""),
            ("launch_failed", None, b""),
            ("invalid_evidence", 0, b"invalid capability observation"),
        ):
            with self.subTest(status=status):
                self.logs["capabilities.log"] = raw
                self.receipt["probe"] = self.row("capabilities.log", status=status, code=code)
                self.receipt["capabilities"] = None
                self.receipt["verdict"] = "fail"
                self.write_zip()
                result = self.verified()
                self.assertIsNone(result["receipt"]["capabilities"])
                self.assertEqual(result["receipt"]["probe"]["status"], status)
                self.assertEqual(result["base_status"], "pass")

    def test_refuses_a_native_failure_that_suppressed_base_collection(self):
        self.run["conclusion"] = self.job["conclusion"] = "failure"
        self.job["steps"][0]["conclusion"] = "failure"
        self.job["steps"][1]["conclusion"] = "skipped"
        with self.assertRaisesRegex(
            hosted_native_precision.ArchiveEvidenceError, "did not complete"
        ):
            self.verified()

    def test_failed_base_collection_is_separate_from_a_native_pass(self):
        self.run["conclusion"] = self.job["conclusion"] = "failure"
        self.job["steps"][1]["conclusion"] = "failure"
        self.job["steps"][2]["conclusion"] = "skipped"
        result = self.verified()
        self.assertEqual(result["receipt"]["verdict"], "pass")
        self.assertEqual(result["base_status"], "collection_failed")

    def test_declared_pass_requires_executed_summary_and_valid_flags(self):
        self.logs["bf16.log"] = b"1 skipped in 1.00s\n"
        self.receipt["controls"]["bf16"] = self.row("bf16.log")
        self.write_zip()
        with self.assertRaisesRegex(hosted_native_precision.ArchiveEvidenceError, "summary"):
            self.verified()
        self.logs["bf16.log"] = b"1 passed in 1.00s\n"
        self.receipt["controls"]["bf16"] = self.row("bf16.log")
        self.receipt["capabilities"] = {**self.capabilities, "onednn": 1}
        self.write_zip()
        with self.assertRaisesRegex(hosted_native_precision.ArchiveEvidenceError, "capability"):
            self.verified()

    def test_exact_source_and_child_digests_are_mandatory(self):
        for change, reason in (
            ({"tree": OTHER}, "commit and tree"),
            ({"schema": True}, "commit and tree"),
            ({"probe": {**self.receipt["probe"], "bytes": True}}, "log does not match"),
            ({"probe": {**self.receipt["probe"], "returncode": True}}, "exit status"),
        ):
            with self.subTest(change=change):
                self.write_zip(receipt={**self.receipt, **change})
                with self.assertRaisesRegex(hosted_native_precision.ArchiveEvidenceError, reason):
                    self.verified()
        self.write_zip()
        raw = self.path.read_bytes()
        self.path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        lane = local_ci.Lane("platforms", SHA)
        local_ci._archived_native_precision(lane, self.path, "fixture")
        self.assertEqual(lane.receipt()["status"], "missing")
        self.assertIn("size and digest", lane.evidence[0]["reason"])

    def test_refuses_incomplete_unexpected_or_unbounded_members(self):
        for logs, reason in (
            ({"fp32.log": self.logs["fp32.log"]}, "four exact"),
            ({**self.logs, "extra.log": b""}, "four exact"),
            ({"../fp32.log": b"", "bf16.log": b"", "capabilities.log": b""}, "unexpected"),
            ({**self.logs, "bf16.log": b"x" * (hosted_native_precision.MAX_LOG + 1)}, "unbounded"),
        ):
            with self.subTest(reason=reason):
                self.write_zip(logs=logs)
                with self.assertRaisesRegex(hosted_native_precision.ArchiveEvidenceError, reason):
                    self.verified()

    def test_refuses_wrong_attempt_or_upload_time(self):
        with (
            patch.dict(self.job, {"run_attempt": 1}),
            self.assertRaisesRegex(
                hosted_native_precision.ArchiveEvidenceError, "job does not match"
            ),
        ):
            self.verified()
        with (
            patch.dict(self.artifact, {"created_at": "2026-12-01T10:04:01Z"}),
            self.assertRaisesRegex(
                hosted_native_precision.ArchiveEvidenceError, "outside its upload"
            ),
        ):
            self.verified()
        with (
            patch.dict(self.artifact, {"expired": True}),
            self.assertRaisesRegex(hosted_native_precision.ArchiveEvidenceError, "expired"),
        ):
            self.verified()

    def test_refuses_a_superseded_exact_attempt(self):
        runs = iter((self.run, {**self.run, "run_attempt": 3}))

        def recheck(url, token):
            if url == self.runs_url:
                return {"workflow_runs": [next(runs)], "total_count": 1}
            return self.api(url, token)

        self.read.side_effect = recheck
        with self.assertRaisesRegex(hosted_native_precision.ArchiveEvidenceError, "changed during"):
            self.verified()


if __name__ == "__main__":
    unittest.main()
