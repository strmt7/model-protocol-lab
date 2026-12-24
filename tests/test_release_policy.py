"""Release-policy verifier contracts: exact-SHA evidence or rejection.

The bundles are recorded fixtures in the exact reduced shape the
GitHub API returns and tools/release_policy.py consumes. The fixtures
preserve the repository, workflow, SHA, and run and job identities
used by the live verifier. The CLI uses these fixtures in recorded
evidence mode.
"""

import base64
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import release_policy
from tools.release_policy import REQUIRED_CI_JOB, evaluate_evidence, main

SHA = "0123456789abcdef0123456789abcdef01234567"
OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"
REPO = "strmt7/model-protocol-lab"
INGESTION_STEP = "enforce findings thresholds after CodeQL processing"

# Required job display names from the shipped workflows, independent of the verifier tables.
WORKFLOW_FIXTURES = {
    "ci": (
        "ci.yml",
        (
            "lint and typecheck (no optional deps)",
            "dependency and static security audit",
            "build and twine check",
            "tests (Python 3.11, hashed dev-hf lock)",
            "tests (Python 3.12, hashed dev-hf lock)",
            "tests (Python 3.13, hashed dev-hf lock)",
        ),
    ),
    "secret_scan": ("gitleaks.yml", ("gitleaks (history scan)",)),
    "codeql": ("codeql.yml", ("CodeQL (Python)",)),
    "findings_guard": (
        "findings-guard.yml",
        ("findings guard (CodeQL + DeepSource thresholds)",),
    ),
    "windows": ("windows.yml", ("windows base layer (Python 3.12)",)),
    "smoke": (
        "smoke.yml",
        ("smoke (ubuntu-latest)", "smoke (macos-latest)", "smoke (windows-latest)"),
    ),
    "docs": ("docs.yml", ("build site (mkdocs --strict)",)),
    "scorecard": ("scorecard.yml", ("Scorecard analysis",)),
    "zizmor": ("zizmor.yml", ("zizmor (workflow security lint)",)),
}


def _run(run_id, conclusion="success", status="completed", head_sha=SHA, workflow="ci.yml"):
    return {
        "id": run_id,
        "run_attempt": 1,
        "status": status,
        "conclusion": conclusion,
        "head_sha": head_sha,
        "workflow": workflow,
        "head_branch": "main",
        "event": "push",
        "repository": REPO,
    }


def _job(name, run_id=101, conclusion="success", status="completed", head_sha=SHA):
    job = {
        "id": 1000 + run_id,
        "run_attempt": 1,
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "run_id": run_id,
        "head_sha": head_sha,
    }
    if name == "findings guard (CodeQL + DeepSource thresholds)":
        job["steps"] = [{"name": INGESTION_STEP, "status": "completed", "conclusion": "success"}]
    return job


def _bundle(**overrides):
    runs = {}
    jobs = {}
    for run_id, (key, (workflow, names)) in enumerate(WORKFLOW_FIXTURES.items(), start=101):
        runs[key] = _run(run_id, workflow=workflow)
        jobs[key] = [
            {**_job(name, run_id), "id": run_id * 100 + index}
            for index, name in enumerate(names, start=1)
        ]
    bundle = {
        "sha": SHA,
        "repository": REPO,
        "main_merge_base_sha": SHA,
        "expected_version": "0.2.0",
        "version_at_sha": "0.2.0",
        "project_version_at_sha": "0.2.0",
        "runs": runs,
        "ci_jobs": jobs.pop("ci"),
        "workflow_jobs": jobs,
        "native_runtime": {
            "status": "excluded",
            "release": None,
            "detail": "native_dependency_not_shipped",
        },
    }
    bundle.update(overrides)
    return bundle


def _reasons(bundle):
    return evaluate_evidence(bundle)


class EvaluateEvidenceTests(unittest.TestCase):
    """The pure policy core: one test per acceptance/rejection mode."""

    def test_accepts_complete_exact_sha_evidence(self):
        """Purpose: a complete, successful, exact-SHA bundle is accepted.
        Inputs: the recorded all-success bundle. Outputs: no reasons.
        """
        self.assertEqual(_reasons(_bundle()), [])

    def test_failed_findings_guard_prevents_acceptance(self):
        bundle = _bundle()
        bundle["runs"]["findings_guard"] = _run(
            104, conclusion="failure", workflow="findings-guard.yml"
        )
        self.assertTrue(any("failed: findings_guard" in reason for reason in _reasons(bundle)))

    def test_guard_success_without_ingestion_step_rejects(self):
        bundle = _bundle()
        guard = bundle["workflow_jobs"]["findings_guard"][0]
        del guard["steps"]
        release_policy._validate_bundle_shape(bundle)
        self.assertTrue(any("absent: findings_guard needs step" in r for r in _reasons(bundle)))

    def test_guard_ingestion_step_must_pass_once(self):
        for reason in ("skipped", "failure", "duplicate"):
            with self.subTest(reason=reason):
                bundle = _bundle()
                steps = bundle["workflow_jobs"]["findings_guard"][0]["steps"]
                if reason == "duplicate":
                    steps.append(steps[0].copy())
                else:
                    steps[0]["conclusion"] = reason
                self.assertTrue(
                    any("step-not-success: findings_guard" in r for r in _reasons(bundle))
                )

    def test_missing_platform_cell_prevents_acceptance(self):
        bundle = _bundle()
        bundle["runs"]["windows"] = None
        self.assertTrue(any("absent: no windows" in reason for reason in _reasons(bundle)))

    def test_rejects_candidate_outside_current_main_history(self):
        bundle = _bundle(main_merge_base_sha=OTHER_SHA)
        self.assertTrue(any(reason.startswith("not-on-main:") for reason in _reasons(bundle)))

    def test_rejects_successful_ci_without_a_required_python_leg(self):
        bundle = _bundle()
        required = "tests (Python 3.13, hashed dev-hf lock)"
        bundle["ci_jobs"] = [job for job in bundle["ci_jobs"] if job["name"] != required]
        self.assertTrue(any(required in reason for reason in _reasons(bundle)))

    def test_rejects_successful_workflow_with_skipped_required_job(self):
        bundle = _bundle()
        bundle["workflow_jobs"]["windows"][0]["conclusion"] = "skipped"
        self.assertTrue(any("job-not-success: windows" in reason for reason in _reasons(bundle)))

    def test_job_run_and_head_must_match(self):
        bundle = _bundle()
        bundle["workflow_jobs"]["docs"][0]["head_sha"] = OTHER_SHA
        self.assertTrue(any("unbound: docs" in reason for reason in _reasons(bundle)))

    def test_rejects_duplicated_required_job(self):
        bundle = _bundle()
        bundle["ci_jobs"].append(bundle["ci_jobs"][1].copy())
        self.assertTrue(any("duplicate: ci" in reason for reason in _reasons(bundle)))

    def test_old_receipt_inputs_remain_readable_but_are_insufficient(self):
        bundle = _bundle()
        for key in ("repository", "main_merge_base_sha", "workflow_jobs"):
            del bundle[key]
        bundle["runs"] = {key: bundle["runs"][key] for key in ("ci", "secret_scan", "codeql")}
        release_policy._validate_bundle_shape(bundle)
        self.assertTrue(any("absent: no findings_guard" in reason for reason in _reasons(bundle)))

    def test_rejects_absent_run(self):
        """Purpose: a workflow with no run for the SHA rejects as absent.
        Inputs: secret_scan run None. Outputs: an absent reason naming it.
        """
        bundle = _bundle()
        bundle["runs"]["secret_scan"] = None
        reasons = _reasons(bundle)
        self.assertTrue(
            any(r.startswith("absent:") and "secret_scan" in r for r in reasons),
            reasons,
        )

    def test_rejects_failed_run(self):
        """Purpose: a failed CI run rejects as failed.
        Inputs: ci conclusion failure. Outputs: a failed reason.
        """
        bundle = _bundle()
        bundle["runs"]["ci"] = _run(101, conclusion="failure")
        self.assertTrue(any(r.startswith("failed:") for r in _reasons(bundle)))

    def test_rejects_cancelled_run(self):
        """Purpose: a cancelled CodeQL run rejects as cancelled.
        Inputs: codeql conclusion cancelled. Outputs: a cancelled reason.
        """
        bundle = _bundle()
        bundle["runs"]["codeql"] = _run(103, conclusion="cancelled", workflow="codeql.yml")
        self.assertTrue(any(r.startswith("cancelled:") for r in _reasons(bundle)))

    def test_rejects_skipped_run(self):
        """Purpose: a skipped secret-scan run rejects as skipped.
        Inputs: secret_scan conclusion skipped. Outputs: a skipped reason.
        """
        bundle = _bundle()
        bundle["runs"]["secret_scan"] = _run(102, conclusion="skipped", workflow="gitleaks.yml")
        self.assertTrue(any(r.startswith("skipped:") for r in _reasons(bundle)))

    def test_rejects_incomplete_run(self):
        """Purpose: a still-running workflow rejects as incomplete.
        Inputs: ci status in_progress, conclusion None.
        Outputs: an incomplete reason.
        """
        bundle = _bundle()
        bundle["runs"]["ci"] = _run(101, conclusion=None, status="in_progress")
        self.assertTrue(any(r.startswith("incomplete:") for r in _reasons(bundle)))

    def test_rejects_wrong_sha_run(self):
        """Purpose: evidence bound to another commit rejects as wrong-sha.
        Inputs: ci run head_sha OTHER_SHA. Outputs: a wrong-sha reason.
        """
        bundle = _bundle()
        bundle["runs"]["ci"] = _run(101, head_sha=OTHER_SHA)
        self.assertTrue(any(r.startswith("wrong-sha:") for r in _reasons(bundle)))

    def test_rejects_missing_audit_job(self):
        """Purpose: a CI run without the audit job rejects as absent.
        Inputs: ci_jobs without REQUIRED_CI_JOB.
        Outputs: an absent reason naming the job.
        """
        bundle = _bundle(ci_jobs=[_job("tests")])
        reasons = _reasons(bundle)
        self.assertTrue(
            any(r.startswith("absent:") and REQUIRED_CI_JOB in r for r in reasons),
            reasons,
        )

    def test_rejects_failed_audit_job(self):
        """Purpose: a failed audit job rejects even when its run succeeded.
        Inputs: audit job conclusion failure. Outputs: job-not-success.
        """
        bundle = _bundle()
        bundle["ci_jobs"][1] = _job(REQUIRED_CI_JOB, conclusion="failure")
        self.assertTrue(any(r.startswith("job-not-success:") for r in _reasons(bundle)))

    def test_rejects_unavailable_job_list(self):
        """Purpose: an unreadable CI job list rejects as absent.
        Inputs: ci_jobs None. Outputs: an absent reason.
        """
        self.assertTrue(any(r.startswith("absent:") for r in _reasons(_bundle(ci_jobs=None))))

    def test_rejects_wrong_version(self):
        """Purpose: a tree version differing from the claim rejects.
        Inputs: version_at_sha 0.1.0 vs expected 0.2.0.
        Outputs: a wrong-version reason.
        """
        reasons = _reasons(_bundle(version_at_sha="0.1.0"))
        self.assertTrue(any(r.startswith("wrong-version:") for r in reasons), reasons)

    def test_rejects_distribution_metadata_version_mismatch(self):
        reasons = _reasons(_bundle(project_version_at_sha="0.1.0"))
        self.assertTrue(
            any(r.startswith("wrong-version:") and "pyproject.toml" in r for r in reasons)
        )

    def test_rejects_unreadable_version(self):
        """Purpose: an unreadable tree version rejects as absent.
        Inputs: version_at_sha None. Outputs: an absent reason.
        """
        self.assertTrue(
            any(r.startswith("absent:") for r in _reasons(_bundle(version_at_sha=None)))
        )

    def test_rejects_substituted_ci_run_id_t07(self):
        """Purpose (T07): a stale/foreign CI run ID substituted into a
        recorded bundle rejects, because the CI job list is still bound
        to the run it was fetched for.
        Inputs: ci run id 999 while every CI job records run_id 101.
        Outputs: an unbound reason naming the mismatch.
        """
        bundle = _bundle()
        bundle["runs"]["ci"] = _run(999)
        reasons = _reasons(bundle)
        self.assertTrue(any(r.startswith("unbound:") for r in reasons), reasons)

    def test_rejects_job_list_recorded_for_another_run(self):
        """Purpose: a CI job list fetched for a different run rejects
        as unbound even when the run entries are untouched.
        Inputs: all CI jobs record run_id 555, ci run id is 101.
        Outputs: an unbound reason.
        """
        bundle = _bundle()
        bundle["ci_jobs"] = [
            _job("lint and typecheck (no optional deps)", run_id=555),
            _job(REQUIRED_CI_JOB, run_id=555),
        ]
        reasons = _reasons(bundle)
        self.assertTrue(any(r.startswith("unbound:") for r in reasons), reasons)

    def test_rejects_run_from_wrong_workflow(self):
        """Purpose: a run produced by a different workflow file than
        the one its evidence key requires rejects as wrong-workflow.
        Inputs: secret_scan run recorded with workflow docs.yml.
        Outputs: a wrong-workflow reason naming secret_scan.
        """
        bundle = _bundle()
        bundle["runs"]["secret_scan"] = _run(102, workflow="docs.yml")
        reasons = _reasons(bundle)
        self.assertTrue(
            any(r.startswith("wrong-workflow:") and "secret_scan" in r for r in reasons),
            reasons,
        )


class CliRecordedEvidenceTests(unittest.TestCase):
    """The CLI against recorded evidence files (no network)."""

    def _write_bundle(self, directory, bundle):
        path = Path(directory) / "evidence.json"
        path.write_text(json.dumps(bundle), encoding="utf-8")
        return path

    def test_cli_accepts_recorded_bundle(self):
        """Purpose: the CLI accepts a complete recorded bundle.
        Inputs: evidence file + matching --sha/--version.
        Outputs: exit 0 and an accept receipt naming the evidence file.
        """
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_bundle(temp, _bundle())
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["--sha", SHA, "--version", "0.2.0", "--evidence-json", str(path)])
            self.assertEqual(code, 0)
            receipt = json.loads(out.getvalue())
            self.assertEqual(receipt["verdict"], "accept")
            self.assertTrue(receipt["evidence_source"].startswith("evidence-file:"))
            self.assertEqual(
                receipt["runs"], {key: run["id"] for key, run in _bundle()["runs"].items()}
            )

    def test_cli_rejects_bundle_for_other_sha(self):
        """Purpose: a bundle recorded for another commit rejects.
        Inputs: --sha OTHER_SHA against the SHA bundle.
        Outputs: exit 1 with a wrong-sha reason.
        """
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_bundle(temp, _bundle())
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(
                    [
                        "--sha",
                        OTHER_SHA,
                        "--version",
                        "0.2.0",
                        "--evidence-json",
                        str(path),
                    ]
                )
            self.assertEqual(code, 1)
            receipt = json.loads(out.getvalue())
            self.assertEqual(receipt["verdict"], "reject")
            self.assertTrue(any(r.startswith("wrong-sha:") for r in receipt["reasons"]))

    def test_cli_refuses_duplicate_bundle_properties(self):
        """Duplicate JSON properties fail closed, never last-wins.

        Movement review 2026-12-16: a bundle carrying two "sha"
        properties silently evaluated the second. The loader now
        refuses ambiguous JSON with exit 2.
        """
        text = json.dumps(_bundle())
        duplicated = text.replace('"sha":', '"sha": "' + OTHER_SHA + '", "sha":', 1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.json"
            path.write_text(duplicated, encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                code = main(["--sha", SHA, "--version", "0.2.0", "--evidence-json", str(path)])
            self.assertEqual(code, 2)

    def test_failed_extra_bound_job_rejects(self):
        """A failed non-required bound job is evidence, not noise.

        Movement review 2026-12-16: continue-on-error jobs can
        fail inside a successful run and were ignored. A skipped
        extra stays admissible (conditional jobs).
        """
        bundle = _bundle()
        bundle["workflow_jobs"]["docs"].append(
            _job("optional docs probe", 107, conclusion="failure")
        )
        reasons = _reasons(bundle)
        self.assertTrue(any("optional docs probe" in reason for reason in reasons), reasons)
        bundle = _bundle()
        bundle["workflow_jobs"]["docs"].append(
            _job("conditional docs probe", 107, conclusion="skipped")
        )
        self.assertEqual(_reasons(bundle), [])

    def test_cli_rejects_failed_bundle(self):
        """Purpose: the CLI rejects when recorded evidence failed.
        Inputs: bundle with a failed secret-scan run. Outputs: exit 1.
        """
        bundle = _bundle()
        bundle["runs"]["secret_scan"] = _run(102, conclusion="failure", workflow="gitleaks.yml")
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_bundle(temp, bundle)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["--sha", SHA, "--version", "0.2.0", "--evidence-json", str(path)])
            self.assertEqual(code, 1)
            receipt = json.loads(out.getvalue())
            self.assertTrue(any(r.startswith("failed:") for r in receipt["reasons"]))

    def test_cli_rejects_substituted_run_id_t07(self):
        """Purpose (T07): the lane's executed attack — a genuine bundle
        whose CI run ID is replaced by another run's ID — rejects
        through the CLI, because the job list stays bound to the
        original run.
        Inputs: recorded bundle with ci run id 45358577365 substituted.
        Outputs: exit 1 and an unbound reason in the receipt.
        """
        bundle = _bundle()
        bundle["runs"]["ci"] = _run(45358577365)
        with tempfile.TemporaryDirectory() as temp:
            path = self._write_bundle(temp, bundle)
            out = io.StringIO()
            with redirect_stdout(out):
                code = main(["--sha", SHA, "--version", "0.2.0", "--evidence-json", str(path)])
            self.assertEqual(code, 1)
            receipt = json.loads(out.getvalue())
            self.assertEqual(receipt["verdict"], "reject")
            self.assertTrue(any(r.startswith("unbound:") for r in receipt["reasons"]), receipt)


class CliMalformedEvidenceTests(unittest.TestCase):
    """T28: malformed recorded evidence fails closed with exit 2.

    Every malformed class — unreadable file, bad JSON, wrong types,
    missing keys, hostile values — must end in the tool's documented
    "evidence could not be obtained" exit 2 with a named reason on
    stderr, never a traceback and never an accept.
    """

    def _run_cli(self, path):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--sha", SHA, "--version", "0.2.0", "--evidence-json", str(path)])
        return code, out.getvalue(), err.getvalue()

    def _assert_fails_closed(self, path):
        code, _out, err = self._run_cli(path)
        self.assertEqual(code, 2, err)
        self.assertTrue(err.startswith("release-policy:"), err)
        self.assertNotIn("Traceback", err)

    def test_missing_evidence_file_fails_closed(self):
        """Purpose: a nonexistent evidence path exits 2, no traceback.
        Inputs: a path that does not exist. Outputs: exit 2.
        """
        with tempfile.TemporaryDirectory() as temp:
            self._assert_fails_closed(Path(temp) / "absent.json")

    def test_evidence_directory_fails_closed(self):
        """Purpose: a directory as the evidence path exits 2.
        Inputs: the temp directory itself. Outputs: exit 2.
        """
        with tempfile.TemporaryDirectory() as temp:
            self._assert_fails_closed(Path(temp))

    def test_invalid_utf8_evidence_fails_closed(self):
        """Purpose: non-UTF-8 evidence bytes exit 2, no traceback.
        Inputs: raw 0xff bytes. Outputs: exit 2.
        """
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.json"
            path.write_bytes(b"\xff\xfe{")
            self._assert_fails_closed(path)

    def test_malformed_bundle_sweep_fails_closed(self):
        """Purpose: a hostile sweep over the bundle grammar — bad JSON,
        non-object roots, missing keys, wrong types, bool-as-int,
        missing binding fields — each exits 2 with a named reason.
        Inputs: the payload list below. Outputs: exit 2 for every one.
        """
        valid = _bundle()

        def mutated(fn):
            bundle = json.loads(json.dumps(valid))
            fn(bundle)
            return json.dumps(bundle)

        payloads = {
            "not json": "this is not json {",
            "empty file": "",
            "json list root": "[]",
            "json scalar root": "42",
            "json null root": "null",
            "empty object": "{}",
            "missing runs": mutated(lambda b: b.pop("runs")),
            "missing ci_jobs": mutated(lambda b: b.pop("ci_jobs")),
            "missing version_at_sha": mutated(lambda b: b.pop("version_at_sha")),
            "sha wrong type": mutated(lambda b: b.update(sha=42)),
            "runs wrong type": mutated(lambda b: b.update(runs=[])),
            "run wrong type": mutated(lambda b: b["runs"].update(ci="run-101")),
            "run id wrong type": mutated(lambda b: b["runs"]["ci"].update(id="101")),
            "run id bool": mutated(lambda b: b["runs"]["ci"].update(id=True)),
            "run missing id": mutated(lambda b: b["runs"]["ci"].pop("id")),
            "run missing workflow": mutated(lambda b: b["runs"]["ci"].pop("workflow")),
            "run workflow wrong type": mutated(lambda b: b["runs"]["ci"].update(workflow=7)),
            "run head_sha wrong type": mutated(lambda b: b["runs"]["ci"].update(head_sha=42)),
            "run event wrong type": mutated(lambda b: b["runs"]["ci"].update(event=[])),
            "merge base wrong type": mutated(lambda b: b.update(main_merge_base_sha=0)),
            "workflow jobs wrong type": mutated(lambda b: b.update(workflow_jobs=[])),
            "docs jobs wrong type": mutated(lambda b: b["workflow_jobs"].update(docs="done")),
            "ci_jobs wrong type": mutated(lambda b: b.update(ci_jobs={})),
            "job wrong type": mutated(lambda b: b.update(ci_jobs=["audit"])),
            "job missing run_id": mutated(lambda b: b["ci_jobs"][0].pop("run_id")),
            "job run_id wrong type": mutated(lambda b: b["ci_jobs"][0].update(run_id="101")),
            "job run_id bool": mutated(lambda b: b["ci_jobs"][0].update(run_id=True)),
            "version_at_sha wrong type": mutated(lambda b: b.update(version_at_sha=2.0)),
            "deeply nested json": "[" * 2000 + "]" * 2000,
            "oversized json integer": "9" * 5000,
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.json"
            for name, payload in payloads.items():
                with self.subTest(payload=name):
                    path.write_text(payload, encoding="utf-8")
                    self._assert_fails_closed(path)


class BuildBundleTests(unittest.TestCase):
    """Fetch and bind legitimate exact-SHA workflow and job records."""

    def _payloads(self):
        init_b64 = base64.b64encode(b'__version__ = "0.2.0"\n').decode("ascii")
        project_b64 = base64.b64encode(b'[project]\nversion = "0.2.0"\n').decode("ascii")
        payloads = {
            f"compare/{SHA}...main": {"merge_base_commit": {"sha": SHA}},
            "contents/model_protocol_lab/__init__.py": {"content": init_b64},
            "contents/pyproject.toml": {"content": project_b64},
        }
        for run_id, (workflow, names) in enumerate(WORKFLOW_FIXTURES.values(), start=101):
            run = {
                "id": run_id,
                "run_attempt": 1,
                "status": "completed",
                "conclusion": "success",
                "head_sha": SHA,
                "head_branch": "main",
                "head_repository": {"full_name": REPO},
                "path": f".github/workflows/{workflow}",
                "event": "push",
                "created_at": "2026-01-01T00:00:00Z",
            }
            payloads[f"workflows/{workflow}/runs"] = {
                "total_count": 1,
                "workflow_runs": [run],
            }
            payloads[f"actions/runs/{run_id}/jobs"] = {
                "total_count": len(names),
                "jobs": [
                    {**_job(name, run_id), "id": 100 * run_id + index, "run_attempt": 1}
                    for index, name in enumerate(names)
                ],
            }
            payloads[f"actions/runs/{run_id}"] = dict(run)
        return payloads

    def _build_bundle(self, payloads):
        def fake_api_get(url, token):
            for marker, payload in payloads.items():
                if marker in url:
                    return payload
            raise AssertionError(f"unexpected API URL: {url}")

        with patch.object(release_policy, "_api_get", fake_api_get):
            return release_policy.build_bundle(REPO, SHA, "0.2.0", None)

    def test_build_bundle_records_bindings_and_evaluates_clean(self):
        """Purpose: build_bundle's output carries the workflow file on
        each run and the run_id on each job, and the recorded bundle
        the rehearsal consumes evaluates to an accept.
        Inputs: the recorded API payloads above.
        Outputs: workflow/run_id fields present; no rejection reasons.
        """
        bundle = self._build_bundle(self._payloads())
        self.assertEqual(bundle["runs"]["ci"]["workflow"], "ci.yml")
        self.assertEqual(bundle["runs"]["secret_scan"]["workflow"], "gitleaks.yml")
        self.assertEqual(bundle["runs"]["codeql"]["workflow"], "codeql.yml")
        self.assertEqual(bundle["runs"]["ci"]["run_attempt"], 1)
        self.assertTrue(all(job["run_id"] == 101 for job in bundle["ci_jobs"]))
        self.assertTrue(all(job["run_attempt"] == 1 for job in bundle["ci_jobs"]))
        self.assertEqual(evaluate_evidence(bundle), [])
        self.assertEqual(bundle["native_runtime"]["status"], "excluded")

    def test_api_candidate_native_dependency_is_a_release_blocker(self):
        """Exact candidate metadata adds a rejection even when all workflows pass."""
        payloads = self._payloads()
        project = (
            b'[project]\nversion = "0.2.0"\n'
            b'[project.optional-dependencies]\nserve = ["vllm==0.33.0"]\n'
        )
        payloads["contents/pyproject.toml"] = {"content": base64.b64encode(project).decode("ascii")}
        bundle = self._build_bundle(payloads)
        self.assertEqual(bundle["native_runtime"]["status"], "blocked")
        self.assertEqual(bundle["native_runtime"]["release"], "0.33.0")
        reasons = evaluate_evidence(bundle)
        self.assertEqual(len(reasons), 1)
        self.assertTrue(reasons[0].startswith("native-dependency-blocked:"))

    def test_api_ignores_runs_outside_the_main_workflow(self):
        payloads = self._payloads()
        runs = payloads["workflows/ci.yml/runs"]["workflow_runs"]
        push = runs[0]
        for index, fields in enumerate(
            (
                {"head_sha": OTHER_SHA},
                {"head_branch": "development"},
                {"head_repository": {"full_name": "example/fork"}},
                {"event": "pull_request"},
                {"path": ".github/workflows/other.yml"},
            ),
            start=300,
        ):
            runs.append({**push, "id": index, "created_at": "2026-01-02T00:00:00Z", **fields})
        payloads["workflows/ci.yml/runs"]["total_count"] = len(runs)
        bundle = self._build_bundle(payloads)
        self.assertEqual(bundle["runs"]["ci"]["id"], push["id"])
        self.assertEqual(evaluate_evidence(bundle), [])

    def test_latest_main_scheduled_run_is_authoritative_while_pending(self):
        payloads = self._payloads()
        runs = payloads["workflows/ci.yml/runs"]["workflow_runs"]
        runs.append(
            {
                **runs[0],
                "id": 300,
                "event": "schedule",
                "created_at": "2026-01-02T00:00:00Z",
                "status": "in_progress",
                "conclusion": None,
            }
        )
        payloads["workflows/ci.yml/runs"]["total_count"] = len(runs)
        bundle = self._build_bundle(payloads)
        self.assertEqual(bundle["runs"]["ci"]["id"], 300)
        self.assertTrue(any("incomplete: ci" in reason for reason in _reasons(bundle)))

    def test_api_refuses_incomplete_job_list(self):
        payloads = self._payloads()
        payloads["actions/runs/101/jobs"]["jobs"].pop()
        with self.assertRaisesRegex(release_policy.PolicyError, "incomplete job list"):
            self._build_bundle(payloads)

    def test_api_requires_typed_complete_job_counts(self):
        for value in (None, 1.0, True):
            with self.subTest(value=value):
                payloads = self._payloads()
                jobs = payloads["actions/runs/102/jobs"]
                self.assertEqual(len(jobs["jobs"]), 1)
                if value is None:
                    jobs.pop("total_count")
                else:
                    jobs["total_count"] = value
                with self.assertRaisesRegex(release_policy.PolicyError, "incomplete job list"):
                    self._build_bundle(payloads)

    def test_api_refuses_duplicate_job_ids(self):
        payloads = self._payloads()
        jobs = payloads["actions/runs/101/jobs"]["jobs"]
        jobs[1]["id"] = jobs[0]["id"]
        with self.assertRaisesRegex(release_policy.PolicyError, "invalid job IDs"):
            self._build_bundle(payloads)

    def test_api_refuses_undated_eligible_workflow_run(self):
        for value in (None, 123, "invalid", "2026-01-02T00:00:00"):
            with self.subTest(value=value):
                payloads = self._payloads()
                inventory = payloads["workflows/ci.yml/runs"]
                runs = inventory["workflow_runs"]
                pending = {**runs[0], "id": 999, "status": "in_progress", "conclusion": None}
                if value is None:
                    pending.pop("created_at")
                else:
                    pending["created_at"] = value
                runs.append(pending)
                inventory["total_count"] = len(runs)
                with self.assertRaisesRegex(release_policy.PolicyError, "invalid creation time"):
                    self._build_bundle(payloads)

    def test_api_refuses_run_that_changes_attempt_during_readback(self):
        payloads = self._payloads()
        payloads["actions/runs/101"]["run_attempt"] = 2
        with self.assertRaisesRegex(release_policy.PolicyError, "attempt changed"):
            self._build_bundle(payloads)

    def test_api_refuses_run_identity_changes_during_readback(self):
        for fields in (
            {"id": 101.0},
            {"run_attempt": 1.0},
            {"run_attempt": True},
            {"head_branch": "development"},
            {"event": "schedule"},
            {"path": ".github/workflows/other.yml"},
            {"head_repository": {"full_name": "example/fork"}},
        ):
            with self.subTest(fields=fields):
                payloads = self._payloads()
                payloads["actions/runs/101"].update(fields)
                with self.assertRaisesRegex(release_policy.PolicyError, "attempt changed"):
                    self._build_bundle(payloads)

    def test_api_rechecks_the_projected_run_used_by_platform_readback(self):
        payloads = self._payloads()
        bundle = self._build_bundle(payloads)
        with patch.object(
            release_policy,
            "_api_get",
            side_effect=[payloads["actions/runs/101/jobs"], payloads["actions/runs/101"]],
        ):
            jobs = release_policy.read_candidate_jobs(REPO, bundle["runs"]["ci"], None)
        self.assertEqual(jobs, bundle["ci_jobs"])


class NativeDependencyReleaseFenceTests(unittest.TestCase):
    """Keep the optional native dependency gate separate from functional evidence."""

    def test_known_cpu_release_pins_are_blocked(self):
        """Both official CPU source pins exclude their reported fixed dependencies."""
        for version in ("0.33.0", "0.34.0"):
            with self.subTest(version=version):
                scope = release_policy._native_dependency_scope(
                    f'[project]\n[project.optional-dependencies]\nserve = ["vllm=={version}"]\n'
                )
                self.assertEqual(scope["status"], "blocked")
                self.assertEqual(scope["release"], version)
                reasons = evaluate_evidence(_bundle(native_runtime=scope))
                self.assertEqual(len(reasons), 1)
                self.assertIn("setuptools 78.1.1", reasons[0])

    def test_dependency_scope_checks_all_declared_groups(self):
        """A future native version or renamed dependency group is not implicitly qualified."""
        for text in (
            '[project]\ndependencies = ["vllm==0.35.0"]\n',
            '[project]\n[project.optional-dependencies]\nother = ["VLLM >= 0.35"]\n',
            '[project]\ndependencies = ["vllm @ https://example.invalid/wheel.whl"]\n',
            "[project]\n[project.optional-dependencies]\n"
            'serve = ["vllm==0.33.0", "vllm==0.34.0"]\n',
        ):
            with self.subTest(text=text):
                scope = release_policy._native_dependency_scope(text)
                self.assertEqual(scope["status"], "unqualified")
                self.assertTrue(
                    evaluate_evidence(_bundle(native_runtime=scope))[0].startswith(
                        "native-dependency-unqualified:"
                    )
                )

    def test_excluded_or_unavailable_native_scope(self):
        """No native package dependency is excluded; missing metadata is not evidence."""
        excluded = release_policy._native_dependency_scope(
            '[project]\ndependencies = ["numpy"]\n[project.optional-dependencies]\nhf = ["torch"]\n'
        )
        self.assertEqual(excluded["status"], "excluded")
        self.assertEqual(evaluate_evidence(_bundle(native_runtime=excluded)), [])
        missing = release_policy._native_dependency_scope(None)
        self.assertEqual(missing["status"], "unavailable")
        self.assertTrue(
            evaluate_evidence(_bundle(native_runtime=missing))[0].startswith(
                "native-dependency-unqualified:"
            )
        )
        invalid = release_policy._native_dependency_scope(
            '[project]\ndependencies = "not a list"\n'
        )
        self.assertEqual(invalid["status"], "unqualified")
        dynamic = release_policy._native_dependency_scope(
            '[project]\ndynamic = ["optional-dependencies"]\n'
        )
        self.assertEqual(dynamic["status"], "unqualified")

    def test_invalid_native_scope_is_rejected(self):
        """Malformed current scope evidence cannot assert unreviewed qualification."""
        invalid = {"status": "qualified", "release": "0.35.0", "detail": "unreviewed"}
        with self.assertRaisesRegex(release_policy.PolicyError, "native_runtime"):
            release_policy._validate_bundle_shape(_bundle(native_runtime=invalid))
        self.assertTrue(
            evaluate_evidence(_bundle(native_runtime=invalid))[0].startswith(
                "native-dependency-unqualified:"
            )
        )

    def test_historical_evidence_receipt_names_missing_native_scope(self):
        """A bundle without the native scope observation is rejected by name.

        Movement review 2026-12-16: omission previously skipped
        the native fence and accepted. Historical bundles stay
        readable, but the current fence rejects them with the
        missing observation named.
        """
        bundle = _bundle()
        del bundle["native_runtime"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "evidence.json"
            path.write_text(json.dumps(bundle), encoding="utf-8")
            with redirect_stdout(io.StringIO()) as out:
                status = main(["--sha", SHA, "--version", "0.2.0", "--evidence-json", str(path)])
            self.assertEqual(status, 1)
            receipt = json.loads(out.getvalue())
            self.assertEqual(receipt["native_runtime"], {"status": "not_recorded"})
            self.assertTrue(
                any("native_runtime" in reason for reason in receipt["reasons"]),
                receipt["reasons"],
            )


if __name__ == "__main__":
    unittest.main()
