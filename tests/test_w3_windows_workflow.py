"""W3-6 / RR-18 — the Windows portable workflow keeps its shape.

The workflow is evidence, not decoration: it is the only mechanism
that turns the W3 support matrix's Windows cells (hashed dev-hf
install, `pip check`, native mypy, base-layer collection and —
since the RR-18 Phase-2 promotion — base-layer execution) from
proxy-proven into CI-executed. These pins hold the workflow to the
scope it claims — one job, Windows, Python 3.12, the CI test job's
exact hashed install route, native mypy, a collect-only base-layer
step followed by a run of that same layer — and to what it must
never become: the gate. The full suite and its coverage floor stay
Linux-only in ci.yml; a run step here must never invoke coverage
or unittest discovery.
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import native_precision_check as precision_check

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "windows.yml"


def _load_yaml(path: Path) -> dict:
    """Load a YAML file (the workflow under audit) with yaml.safe_load."""
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _run_steps(doc: dict) -> list[str]:
    """Return the job's run-step scripts, in order."""
    job = doc["jobs"]["windows-base"]
    return [step["run"] for step in job["steps"] if "run" in step]


def _steps(doc: dict) -> list[dict]:
    """Return the job's step dicts, in order."""
    return doc["jobs"]["windows-base"]["steps"]


class TestWindowsPortableWorkflow(unittest.TestCase):
    """The windows.yml shape, pinned (Phase 1 + the RR-18 run)."""

    def setUp(self) -> None:
        """Load the workflow document once per test."""
        self.doc = _load_yaml(WORKFLOW)

    def test_parses_with_expected_name_and_single_job(self) -> None:
        """Purpose: The workflow exists, parses, and carries one job
        Inputs: .github/workflows/windows.yml
        Outputs: Name "Windows portable"; jobs == {windows-base}.
        """
        self.assertEqual(self.doc["name"], "Windows portable")
        self.assertEqual(set(self.doc["jobs"]), {"windows-base"})

    def test_job_platform_timeout_and_matrix(self) -> None:
        """Purpose: The cell is Windows, 3.12 only, and time-bounded
        Inputs: The windows-base job
        Outputs: windows-latest, timeout-minutes 120, matrix ["3.12"].
            The Phase-1 cell ran in 60; the RR-18 run step executes
            the whole base layer, whose timed local reference run
            (the promotion precondition in STABILITY_CONTRACT
            §1.5.1) took 1,850 s on this project's throttled
            1.5-CPU Linux host before the hashed install, native
            mypy and collection are counted. 120 is the cap that
            measurement supports with headroom for a first-of-kind
            platform run; it is a cap, not a target.
        """
        job = self.doc["jobs"]["windows-base"]
        self.assertEqual(job["runs-on"], "windows-latest")
        self.assertEqual(job["timeout-minutes"], 120)
        self.assertEqual(job["strategy"]["matrix"]["python-version"], ["3.12"])

    def test_permissions_are_read_only(self) -> None:
        """Purpose: Least privilege — the job needs no write grant
        Inputs: The workflow's top-level permissions
        Outputs: Exactly {contents: read}.
        """
        self.assertEqual(self.doc["permissions"], {"contents": "read"})

    def test_install_steps_are_the_ci_hashed_route(self) -> None:
        """Purpose: Installation is the CI test job's exact route
        Inputs: The job's run steps
        Outputs: pip.txt + dev-hf.txt under --require-hashes, the
            --no-deps editable install, and a pip check step.
        """
        runs = "\n".join(_run_steps(self.doc))
        self.assertIn("--require-hashes -r tools/requirements/pip.txt", runs)
        self.assertIn("--require-hashes -r tools/requirements/dev-hf.txt", runs)
        self.assertIn("--no-deps -e .", runs)
        self.assertIn("pip check", runs)

    def test_native_mypy_and_base_layer_collect_steps(self) -> None:
        """Purpose: The evidence steps are present and collect-only
        Inputs: The job's run steps
        Outputs: A native mypy step and a pytest --collect-only step
            whose file list comes from tools/layer_paths.py --layer base.
        """
        runs = _run_steps(self.doc)
        joined = "\n".join(runs)
        self.assertIn("python -m mypy model_protocol_lab", joined)
        self.assertIn("python -m mypy -p tools", joined)
        collect = [step for step in runs if "--collect-only" in step]
        self.assertEqual(len(collect), 1)
        self.assertIn("tools/layer_paths.py --layer base", collect[0])
        self.assertIn("pytest", collect[0])

    def test_collect_step_shell_is_bash(self) -> None:
        """Purpose: The collect step runs under bash, not pwsh
        Inputs: The job's steps
        Outputs: The single --collect-only step declares
            shell: bash. Its script is bash ($RUNNER_TEMP
            expansion, a tee pipeline); under PowerShell the step
            dies before collecting anything (wave-11 mutant).
            The shell choice is also what makes the pipeline's
            exit status honest: GitHub's bash shell already runs
            -eo pipefail, so the script's own `set -o pipefail`
            line is deliberately NOT pinned -- removing it is
            behaviourally neutral on a real runner, and pinning
            it would bind the test to text, not semantics
            (wave-11 adjudication).
        """
        collect = [s for s in _steps(self.doc) if "--collect-only" in s.get("run", "")]
        self.assertEqual(len(collect), 1)
        self.assertEqual(collect[0].get("shell"), "bash")

    def test_run_step_executes_base_layer(self) -> None:
        """Purpose: Phase 2 (RR-18) — the layer is run, not just
            collected
        Inputs: The job's steps
        Outputs: Exactly one run step that executes the base layer:
            it invokes pytest over the tools/layer_paths.py
            --layer base expansion WITHOUT --collect-only, runs
            under shell: bash (the same command-substitution shape
            as the collect step; under PowerShell the expansion
            dies before pytest starts), and captures its output to
            the windows-base-run chunk logs the upload step ships.
            A run step that kept --collect-only (the Phase-1
            mutant) would re-prove collection and execute nothing.
        """
        runs = [
            s
            for s in _steps(self.doc)
            if "layer_paths.py --layer base" in s.get("run", "")
            and "--collect-only" not in s.get("run", "")
        ]
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertIn("pytest", run["run"])
        self.assertIn("windows-base-run", run["run"])
        self.assertEqual(run.get("shell"), "bash")

    def test_run_step_is_chunked_with_junit_evidence(self) -> None:
        """Purpose: A failed or interrupted run still names its
            failures (RR-18 follow-up)
        Inputs: The job's run step
        Outputs: The single base-layer run step (a) expands
            tools/layer_paths.py --layer base into an addressable
            list (mapfile) and executes the layer in sequential
            chunks instead of one invocation, (b) passes
            --junitxml and -rf to every chunk's pytest so the
            failing tests are named with tracebacks in files the
            upload ships, even when a chunk's stream dies
            mid-run, and (c) accumulates chunk failures into a
            status variable it finally exits with, so one bad
            chunk neither aborts the remaining chunks nor lets
            the step pass. The first Phase-2 run (2026-11-23)
            proved the need: a single -q invocation was
            interrupted at 88% and its bare dot stream named no
            failure and no cause.
        """
        runs = [
            s
            for s in _steps(self.doc)
            if "layer_paths.py --layer base" in s.get("run", "")
            and "--collect-only" not in s.get("run", "")
        ]
        self.assertEqual(len(runs), 1)
        script = runs[0]["run"]
        self.assertIn("mapfile", script)
        self.assertIn("chunk", script)
        self.assertIn("--junitxml", script)
        self.assertIn("-rf", script)
        self.assertIn("status=1", script)
        self.assertIn("exit $status", script)

    def test_upload_ships_chunk_logs_and_junit(self) -> None:
        """Purpose: The failure evidence includes the chunk files
        Inputs: The job's upload step
        Outputs: The failure-log upload path covers the run
            step's per-chunk logs and per-chunk JUnit XML files
            (the -chunk- segment and the .xml extension), not
            only the Phase-1/2 whole-run logs.
        """
        uploads = [
            s
            for s in _steps(self.doc)
            if str(s.get("uses", "")).startswith("actions/upload-artifact@")
            and s.get("name") == "upload logs on failure"
        ]
        self.assertEqual(len(uploads), 1)
        path = uploads[0]["with"]["path"]
        self.assertIn("-chunk-", path)
        self.assertIn(".xml", path)

    def test_step_order_install_check_mypy_collect(self) -> None:
        """Purpose: The evidence steps run in dependency order
        Inputs: The job's run steps, in order
        Outputs: pip.txt install < dev-hf install < editable
            install < pip check < mypy < collect < run, each
            exactly once. A pip check moved before the installs
            (wave-11 mutant) would verify the stock environment
            instead of the installed closure and pass vacuously;
            a run moved before the collect would lose the
            collection cell's separate verdict.
        """
        runs = _run_steps(self.doc)

        def index_of(needle: str) -> int:
            """Index of the first run step containing needle."""
            for i, script in enumerate(runs):
                if needle in script:
                    return i
            self.fail(f"no run step contains {needle!r}")

        order = [
            index_of("pip.txt"),
            index_of("dev-hf.txt"),
            index_of("--no-deps -e ."),
            index_of("pip check"),
            index_of("mypy"),
            index_of("--collect-only"),
            index_of("windows-base-run"),
        ]
        self.assertEqual(len(set(order)), len(order))
        self.assertEqual(order, sorted(order))

    def test_upload_logs_step_survives(self) -> None:
        """Purpose: A failed collect or run stays diagnosable
        Inputs: The job's steps
        Outputs: One dedicated failure-log upload step, gated
            on failure(), ordered after the run step (hence after
            the collect step too), and uploading the collect log
            and the run step's windows-base-run chunk logs. Job
            logs are not API-accessible, so deleting this step
            (wave-11 mutant) loses the only failure evidence.
        """
        steps = _steps(self.doc)
        uploads = [
            s
            for s in steps
            if str(s.get("uses", "")).startswith("actions/upload-artifact@")
            and s.get("name") == "upload logs on failure"
        ]
        self.assertEqual(len(uploads), 1)
        upload = uploads[0]
        self.assertEqual(upload.get("if"), "failure()")
        self.assertIn("windows-base-collect", upload["with"]["path"])
        self.assertIn("windows-base-run", upload["with"]["path"])
        run_index = next(i for i, s in enumerate(steps) if "windows-base-run" in s.get("run", ""))
        self.assertGreater(steps.index(upload), run_index)

    def test_native_control_failure_preserves_base_layer_and_evidence(self) -> None:
        """Purpose: Independent precision control failure cannot hide the base layer.
        Inputs: The Windows job steps.
        Outputs: A fail-closed native step, a complete base-layer step sequence
            after either terminal native outcome, and attempt-scoped diagnostic
            artifacts regardless of the native verdict.
        """
        steps = _steps(self.doc)
        native = next(s for s in steps if s.get("id") == "native_precision")
        collect = next(s for s in steps if s.get("id") == "base_collect")
        run = next(s for s in steps if "windows-base-run" in s.get("run", ""))
        upload = next(s for s in steps if s.get("name") == "upload native precision evidence")
        condition = (
            "${{ !cancelled() && (steps.native_precision.outcome == 'success' || "
            "steps.native_precision.outcome == 'failure') }}"
        )
        self.assertFalse(native.get("continue-on-error", False))
        self.assertIn('tools/native_precision_check.py --commit "$GITHUB_SHA"', native["run"])
        self.assertEqual(collect["if"], condition)
        self.assertEqual(
            run["if"], "${{ !cancelled() && steps.base_collect.outcome == 'success' }}"
        )
        self.assertEqual(upload["if"], condition)
        self.assertIn("native-precision/receipt.json", upload["with"]["path"])
        self.assertIn("native-precision/*.log", upload["with"]["path"])
        self.assertEqual(upload["with"]["if-no-files-found"], "error")
        self.assertIn("github.run_attempt", upload["with"]["name"])
        self.assertEqual(len([s for s in steps if "upload-artifact@" in str(s.get("uses", ""))]), 2)
        order = [steps.index(step) for step in (native, collect, run, upload)]
        self.assertEqual(order, sorted(order))

    def test_not_the_gate_guard(self) -> None:
        """Purpose: This workflow must never grow into the gate
        Inputs: The job's run steps
        Outputs: No step invokes coverage or unittest discovery.
        """
        joined = "\n".join(_run_steps(self.doc))
        self.assertNotIn("coverage", joined)
        self.assertNotIn("unittest", joined)


class TestNativePrecisionReceipt(unittest.TestCase):
    """Check fixed child-process evidence separately from platform inference."""

    def setUp(self) -> None:
        """Inputs: None. Outputs: New temporary evidence directory."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        for stream in ("sys.stdout", "sys.stderr"):
            patcher = patch(stream, new_callable=io.StringIO)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def _capabilities() -> dict:
        """Inputs: None. Outputs: A synthetic complete capability observation."""
        return {
            "architecture": "x86_64",
            "torch": "2.15.0+cpu",
            "torch_dispatch": "AVX2",
            "onednn": True,
            "flags": dict.fromkeys(precision_check.FLAGS, False),
        }

    def test_actual_nonzero_child_retains_log_and_numeric_status(self) -> None:
        """An ordinary child exit must retain exact combined bytes and status."""
        log = self.output / "child.log"
        with patch.dict("os.environ", {"PYTEST_ADDOPTS": "-k unexpected_selection"}):
            result = precision_check.run_child(
                [
                    "-c",
                    "import os, tempfile, sys; assert 'PYTEST_ADDOPTS' not in os.environ; "
                    "tempfile.NamedTemporaryFile(delete=False).close(); "
                    "print('child', flush=True); sys.exit(7)",
                ],
                log,
            )
        self.assertEqual(result["status"], "nonzero_exit")
        self.assertEqual(result["returncode"], 7)
        self.assertEqual(log.read_text().strip(), "child")
        self.assertEqual(result["sha256"], hashlib.sha256(log.read_bytes()).hexdigest())
        self.assertEqual(result["bytes"], log.stat().st_size)
        self.assertEqual(list(self.output.iterdir()), [log])

    def test_actual_timeout_is_not_a_passing_result(self) -> None:
        """A bounded ordinary child reports timeout rather than a success."""
        result = precision_check.run_child(
            ["-c", "import time; time.sleep(5)"], self.output / "timeout.log", timeout=0.1
        )
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["returncode"])
        self.assertTrue((self.output / "timeout.log").is_file())

    def test_capability_evidence_rejects_missing_and_wrong_types(self) -> None:
        """Report actual Boolean flags or null, never inferred capability."""
        log = self.output / "capability.log"
        valid = self._capabilities()
        log.write_text(json.dumps(valid))
        self.assertEqual(precision_check.capability_observation(log), valid)
        for invalid in (
            {**valid, "onednn": 1},
            {**valid, "flags": {}},
            {**valid, "flags": {**valid["flags"], "avx2": "true"}},
            {**valid, "architecture": None},
        ):
            with self.subTest(invalid=invalid):
                log.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    precision_check.capability_observation(log)

    def test_zero_exit_requires_one_executed_case(self) -> None:
        """A skipped, deselected or absent case is not a passing control."""
        log = self.output / "control.log"
        for summary, expected in (
            ("1 passed in 1.00s", True),
            ("1 passed, 1 warning in 1.00s", True),
            ("1 skipped in 1.00s", False),
            ("2 passed in 1.00s", False),
            ("1 passed, 1 deselected in 1.00s", False),
            ("1 passed, 1 skipped in 1.00s", False),
            ("1 passed, 1 failed in 1.00s", False),
            ("", False),
            ("no result", False),
        ):
            with self.subTest(summary=summary):
                log.write_text(summary + "\n")
                self.assertIs(precision_check.control_passed(log), expected)

    def test_receipt_requires_unchanged_source_and_new_external_directory(self) -> None:
        """The receipt binds only a new evidence directory to unchanged source."""
        commit, tree = "a" * 40, "b" * 40
        dest = self.output / "receipt"
        argv = ["--commit", commit, "--output", str(dest)]
        with (
            patch.object(precision_check, "source_identity", return_value=tree),
            patch.object(precision_check, "qualify", return_value={"verdict": "pass"}),
        ):
            self.assertEqual(precision_check.main(argv), 0)
        self.assertEqual(
            json.loads((dest / "receipt.json").read_text()),
            {"schema": 1, "commit": commit, "tree": tree, "verdict": "pass"},
        )
        with (
            patch.object(precision_check, "source_identity", return_value=tree),
            patch.object(precision_check, "qualify") as qualify,
        ):
            self.assertEqual(precision_check.main(argv), 1)
            qualify.assert_not_called()
        changed = self.output / "changed"
        with (
            patch.object(precision_check, "source_identity", side_effect=[tree, "c" * 40]),
            patch.object(precision_check, "qualify", return_value={"verdict": "pass"}),
        ):
            self.assertEqual(
                precision_check.main(["--commit", commit, "--output", str(changed)]), 1
            )
        self.assertFalse((changed / "receipt.json").exists())

    def test_nonzero_first_control_does_not_erase_second_control(self) -> None:
        """A simulated native exit cannot erase the independent control."""
        for failed in ("fp32", "bf16", "capabilities", "invalid_capabilities", None):
            with self.subTest(failed=failed):
                directory = self.output / str(failed)
                directory.mkdir()

                def child(args, log, failed=failed):
                    """Inputs: Fixed args and log. Outputs: Synthetic child observation."""
                    if log.stem == "capabilities":
                        log.write_text(
                            "missing observation"
                            if failed == "invalid_capabilities"
                            else json.dumps(self._capabilities())
                        )
                    else:
                        self.assertIn(precision_check.TEST_CLASS, args[-1])
                        log.write_text("1 passed in 1.00s\n")
                    code = 3221225501 if log.stem == failed else 0
                    return {
                        "returncode": code,
                        "status": "nonzero_exit" if code else "completed",
                        "log": log.name,
                        "bytes": log.stat().st_size,
                        "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                    }

                with patch.object(precision_check, "run_child", side_effect=child) as run:
                    receipt = precision_check.qualify(directory)
                self.assertEqual(run.call_count, 3)
                probe_status = {
                    "capabilities": "nonzero_exit",
                    "invalid_capabilities": "invalid_evidence",
                }.get(failed, "pass")
                self.assertEqual(receipt["probe"]["status"], probe_status)
                self.assertIs(receipt["capabilities"] is None, probe_status != "pass")
                self.assertEqual(receipt["verdict"], "fail" if failed else "pass")
                for label in ("fp32", "bf16"):
                    status = "nonzero_exit" if label == failed else "pass"
                    self.assertEqual(receipt["controls"][label]["status"], status)
                if failed in ("fp32", "bf16"):
                    self.assertEqual(receipt["controls"][failed]["returncode"], 3221225501)
                elif failed == "capabilities":
                    self.assertEqual(receipt["probe"]["returncode"], 3221225501)


if __name__ == "__main__":
    unittest.main()
