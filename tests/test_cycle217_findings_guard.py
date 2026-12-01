"""Cycle 217: contract tests for tools/findings_guard.py.

The guard fails the workflow when open CodeQL code findings exceed
two, or when any DeepSource finding exists for the audited commit.
These tests prove both legs against mocked inputs, including the
boundaries (2 passes, 3 fails; Scorecard alerts never counted;
missing DeepSource credential fails closed, never as zero).
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
import urllib.response
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch

from tools import findings_guard as guard

REPO = "strmt7/model-protocol-lab"
COMMIT = "a" * 40
PREVIOUS = "b" * 40
MAIN_REF = "refs/heads/main"
ANALYSIS_KEY = ".github/workflows/codeql.yml:analyze"
SARIF_ID = "6c81a1c9-e437-4ac7-a61f-1785a16d1234"


def _alert(number: int, tool: str = "CodeQL", rule: str = "py/test-rule") -> dict:
    """Build one code-scanning alert dict in the API's shape."""
    return {"number": number, "tool": {"name": tool}, "rule": {"id": rule}}


def _analysis(commit=COMMIT, **fields):
    return {
        "id": 71,
        "commit_sha": commit,
        "ref": MAIN_REF,
        "analysis_key": ANALYSIS_KEY,
        "sarif_id": SARIF_ID,
        "error": "",
        "tool": {"name": "CodeQL"},
        **fields,
    }


def _open_alert(number, commit=COMMIT, tool="CodeQL"):
    return {
        **_alert(number, tool),
        "state": "open",
        "most_recent_instance": {"ref": MAIN_REF, "commit_sha": commit},
    }


def _github(analyses, alerts, *, heads=(COMMIT, COMMIT), sarif_status="complete"):
    """Record resource and query order while simulating the read-only API."""
    counts = iter(analyses)
    refs = iter(heads)

    def get(_repo, path, _token, **query):
        if path == "git/ref/heads/main":
            return {"object": {"sha": next(refs)}}
        if path == "code-scanning/analyses":
            return next(counts)
        if path == f"code-scanning/sarifs/{SARIF_ID}":
            return {"processing_status": sarif_status}
        if path == "code-scanning/alerts":
            return alerts[query["page"] - 1]
        raise AssertionError(path)

    return Mock(side_effect=get)


class CodeQLInventoryTests(unittest.TestCase):
    def test_exact_analysis_then_main_scoped_alerts(self):
        api = _github(
            [[_analysis()], [_analysis()]],
            [[_open_alert(1), _open_alert(2, PREVIOUS)]],
        )
        with patch.object(guard, "_github_get", api):
            analysis, alerts = guard.read_codeql_inventory(REPO, "fixture", COMMIT)
        self.assertEqual(analysis["id"], 71)
        self.assertEqual(analysis["commit_sha"], COMMIT)
        self.assertEqual(analysis["sarif_id"], SARIF_ID)
        self.assertEqual(analysis["processing_status"], "complete")
        self.assertEqual([alert["number"] for alert in alerts], [1, 2])
        paths = [call.args[1] for call in api.call_args_list]
        self.assertEqual(
            paths,
            [
                "git/ref/heads/main",
                "code-scanning/analyses",
                f"code-scanning/sarifs/{SARIF_ID}",
                "code-scanning/alerts",
                "code-scanning/analyses",
                "git/ref/heads/main",
            ],
        )
        self.assertEqual(api.call_args_list[3].kwargs["ref"], MAIN_REF)
        self.assertEqual(api.call_args_list[3].kwargs["state"], "open")
        self.assertEqual(api.call_args_list[3].kwargs["tool_name"], "CodeQL")

    def test_empty_alert_list_needs_ingested_exact_analysis(self):
        cases = (
            ([], "complete"),
            ([_analysis(PREVIOUS), _analysis()], "complete"),
            ([_analysis()], "pending"),
            ([_analysis()], "failed"),
            ([_analysis(error="extractor failed")], "complete"),
        )
        for analyses, status in cases:
            with self.subTest(analyses=analyses, status=status):
                api = _github([analyses], [[]], sarif_status=status)
                with patch.object(guard, "_github_get", api), self.assertRaises(ValueError):
                    guard.read_codeql_inventory(REPO, "fixture", COMMIT)
                self.assertNotIn("code-scanning/alerts", [c.args[1] for c in api.call_args_list])

    def test_waits_until_new_analysis_is_processed(self):
        api = _github(
            [[_analysis(PREVIOUS)], [_analysis()], [_analysis()]],
            [[]],
            heads=(COMMIT, COMMIT, COMMIT),
        )
        with patch.object(guard, "_github_get", api), patch.object(guard.time, "sleep") as sleep:
            analysis, alerts = guard.read_codeql_inventory(REPO, "fixture", COMMIT, wait_seconds=15)
        sleep.assert_called_once()
        self.assertEqual(analysis["id"], 71)
        self.assertEqual(alerts, [])

    def test_deadline_prevents_a_new_poll(self):
        api = _github([[_analysis(PREVIOUS)]], [[]], heads=(COMMIT,))
        with (
            patch.object(guard, "_github_get", api),
            patch.object(guard.time, "monotonic", side_effect=[10, 11, 25]),
            patch.object(guard.time, "sleep") as sleep,
            self.assertRaisesRegex(guard.CodeQLEvidenceError, "no processed CodeQL analysis"),
        ):
            guard.read_codeql_inventory(REPO, "fixture", COMMIT, wait_seconds=15)
        sleep.assert_called_once_with(14)
        self.assertEqual(api.call_count, 2)

    def test_main_or_analysis_change_discards_alert_observation(self):
        cases = (
            ([_analysis()], (COMMIT, PREVIOUS)),
            ([_analysis(id=72)], (COMMIT, COMMIT)),
        )
        for final_analysis, heads in cases:
            with self.subTest(final_analysis=final_analysis, heads=heads):
                api = _github([[_analysis()], final_analysis], [[]], heads=heads)
                with patch.object(guard, "_github_get", api), self.assertRaises(ValueError):
                    guard.read_codeql_inventory(REPO, "fixture", COMMIT)

    def test_wrong_alert_instance_and_duplicate_pages_fail_closed(self):
        foreign = _open_alert(1)
        foreign["most_recent_instance"]["ref"] = "refs/heads/another"
        cases = (
            [[foreign]],
            [[_open_alert(1, tool="Scorecard")]],
            [[_open_alert(i) for i in range(1, 101)], [_open_alert(100)]],
        )
        for alerts in cases:
            with self.subTest(pages=len(alerts)):
                api = _github([[_analysis()], [_analysis()]], alerts)
                with patch.object(guard, "_github_get", api), self.assertRaises(ValueError):
                    guard.read_codeql_inventory(REPO, "fixture", COMMIT)

    def test_github_redirect_stops_at_the_original_endpoint(self):
        requests = []

        def fake_open(_handler, request):
            requests.append(request.full_url)
            headers = Message()
            headers["Location"] = "https://redirect.invalid/"
            response = urllib.response.addinfourl(io.BytesIO(), headers, request.full_url, 302)
            response.msg = "Found"
            return response

        with (
            patch.object(urllib.request.HTTPSHandler, "https_open", fake_open),
            self.assertRaisesRegex(guard.CodeQLEvidenceError, "ref API HTTP 302"),
        ):
            guard.read_codeql_inventory(REPO, "fixture", COMMIT)
        self.assertEqual(requests, [f"https://api.github.com/repos/{REPO}/git/ref/heads/main"])

    def test_cli_refuses_empty_alerts_until_analysis_is_processed(self):
        api = _github([[]], [[]])
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict("os.environ", {"GITHUB_TOKEN": "fixture", "GITHUB_SHA": COMMIT}, clear=True),
            patch.object(guard, "_github_get", api),
            patch.object(guard, "deepsource_status", return_value=("ok", 0)) as inventory,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(guard.main([]), 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("no processed CodeQL analysis", stderr.getvalue())
        inventory.assert_not_called()

    def test_cli_keeps_codeql_identity_when_deepsource_is_unavailable(self):
        api = _github([[_analysis()], [_analysis()]], [[]])
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.dict("os.environ", {"GITHUB_TOKEN": "fixture", "GITHUB_SHA": COMMIT}, clear=True),
            patch.object(guard, "_github_get", api),
            patch.object(guard, "deepsource_status", return_value=("not-configured", None)),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(guard.main([]), 1)
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["codeql_open"], 0)
        self.assertEqual(report["codeql_analysis"]["commit_sha"], COMMIT)
        self.assertEqual(report["codeql_analysis"]["processing_status"], "complete")
        self.assertTrue(report["codeql_observed_at"])
        self.assertEqual(report["deepsource_state"], "not-configured")
        self.assertFalse(report["pass"])

    def test_receipt_is_available_during_the_independent_deepsource_check(self):
        api = _github([[_analysis()], [_analysis()]], [[_open_alert(i) for i in range(1, 4)]])
        env = {
            "GITHUB_TOKEN": "fixture",
            "GITHUB_SHA": COMMIT,
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_REF": MAIN_REF,
            "GITHUB_RUN_ID": "1473",
            "GITHUB_RUN_ATTEMPT": "2",
        }
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "codeql-receipt.json"

            def unavailable(*_args):
                self.assertTrue(receipt.is_file())
                return "not-configured", None

            with (
                patch.dict("os.environ", env, clear=True),
                patch.object(guard, "_github_get", api),
                patch.object(guard, "deepsource_status", side_effect=unavailable),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(guard.main(["--codeql-receipt", str(receipt)]), 1)
            data = json.loads(receipt.read_bytes())
        self.assertEqual(data["schema"], guard.CODEQL_RECEIPT_SCHEMA)
        self.assertEqual((data["run_id"], data["run_attempt"], data["open_alerts"]), (1473, 2, 3))
        self.assertEqual(data["analysis"]["commit_sha"], COMMIT)
        self.assertEqual(data["analysis"]["processing_status"], "complete")
        self.assertNotIn("codeql_rules", data)
        self.assertNotIn("deepsource_state", data)

    def test_receipt_requires_the_exact_actions_context(self):
        api = _github([[_analysis()], [_analysis()]], [[]])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"GITHUB_TOKEN": "fixture", "GITHUB_SHA": COMMIT}, clear=True),
            patch.object(guard, "_github_get", api),
            patch.object(guard, "deepsource_status") as inventory,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            receipt = Path(tmp) / "codeql-receipt.json"
            self.assertEqual(guard.main(["--codeql-receipt", str(receipt)]), 2)
            self.assertFalse(receipt.exists())
            self.assertIn("requires the exact GitHub Actions run context", stderr.getvalue())
            inventory.assert_not_called()

    def test_receipt_write_failure_keeps_the_findings_verdict(self):
        api = _github([[_analysis()], [_analysis()]], [[]])
        with (
            patch.dict("os.environ", {"GITHUB_TOKEN": "fixture", "GITHUB_SHA": COMMIT}, clear=True),
            patch.object(guard, "_github_get", api),
            patch.object(guard, "_write_codeql_receipt", side_effect=PermissionError),
            patch.object(guard, "deepsource_status", return_value=("ok", 0)),
            redirect_stdout(io.StringIO()) as stdout,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            self.assertEqual(guard.main(["--codeql-receipt", "receipt.json"]), 0)
        self.assertTrue(json.loads(stdout.getvalue())["pass"])
        self.assertIn("could not save the CodeQL receipt", stderr.getvalue())


def _fetch(pages):
    """Build a paginated fetch stub returning the given pages and recording its calls."""
    state = {"calls": []}

    def fetch(page: int):
        """Return the requested page (empty past the end) and record the call."""
        state["calls"].append(page)
        return pages[page - 1] if page <= len(pages) else []

    return fetch


def _runner(total: int | None, complete: bool = True):
    """Build a runner stub writing a manifest with the given total and completeness."""

    def run(cmd, **kwargs):
        """Stub run: create the output directory and write the manifest the guard reads."""
        out = Path(cmd[cmd.index("--output") + 1])
        out.mkdir(parents=True, exist_ok=True)
        manifest = {"complete": complete}
        if total is not None:
            manifest["total_count"] = total
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        class Proc:
            """Stub process result with the fields the guard reads (returncode, stdout, stderr)."""

            returncode = 0
            stdout = ""
            stderr = ""

        return Proc()

    return run


class GuardTests(unittest.TestCase):
    """Findings-guard evaluation tests over stubbed fetches and runners."""

    def setUp(self):
        """Create the isolated root directory the guard evaluation runs against."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _evaluate(self, pages, runner, env_extra=None):
        """Evaluate the guard with the stubbed fetch, runner and environment."""
        env = {"HOME": str(self.root)}
        if env_extra:
            env.update(env_extra)
        with patch.dict("os.environ", env, clear=True):
            return guard.evaluate(REPO, COMMIT, _fetch(pages), self.root, runner)

    def test_zero_codeql_and_zero_deepsource_pass(self):
        """Zero CodeQL findings and zero DeepSource findings pass the guard."""
        report = self._evaluate([[]], _runner(0), {"DEEPSOURCE_TOKEN": "x"})
        self.assertTrue(report["pass"])
        self.assertEqual(report["codeql_open"], 0)
        self.assertEqual(report["deepsource_state"], "ok")

    def test_two_codeql_findings_pass_three_fail(self):
        """Two CodeQL findings pass the guard; three fail it."""
        passing = self._evaluate([[_alert(1), _alert(2)]], _runner(0), {"DEEPSOURCE_TOKEN": "x"})
        self.assertTrue(passing["pass"])
        failing = self._evaluate(
            [[_alert(1), _alert(2), _alert(3)]], _runner(0), {"DEEPSOURCE_TOKEN": "x"}
        )
        self.assertFalse(failing["pass"])
        self.assertIn("exceed limit 2", failing["failures"][0])

    def test_scorecard_alerts_never_counted(self):
        """Scorecard alerts are never counted as CodeQL findings."""
        report = self._evaluate(
            [[_alert(1, "Scorecard", "PinnedDependenciesID")] * 15],
            _runner(0),
            {"DEEPSOURCE_TOKEN": "x"},
        )
        self.assertEqual(report["codeql_open"], 0)
        self.assertTrue(report["pass"])

    def test_codeql_pagination_counts_every_page(self):
        """CodeQL pagination counts the alerts across every page."""
        first = [_alert(n) for n in range(100)]
        second = [_alert(100), _alert(101)]
        report = self._evaluate([first, second], _runner(0), {"DEEPSOURCE_TOKEN": "x"})
        self.assertEqual(report["codeql_open"], 102)
        self.assertFalse(report["pass"])

    def test_single_deepsource_finding_fails(self):
        """A single DeepSource finding fails the guard."""
        report = self._evaluate([[]], _runner(1), {"DEEPSOURCE_TOKEN": "x"})
        self.assertFalse(report["pass"])
        self.assertEqual(report["deepsource_state"], "findings")
        self.assertIn("DeepSource findings 1 exist", report["failures"][0])

    def test_missing_credential_fails_closed_not_zero(self):
        """A missing DeepSource credential fails closed as not-configured, never as zero."""
        report = self._evaluate([[]], _runner(0))
        self.assertFalse(report["pass"])
        self.assertEqual(report["deepsource_state"], "not-configured")
        self.assertIsNone(report["deepsource_total"])
        self.assertIn("NOT-CONFIGURED", report["failures"][0])

    def test_undeterminable_home_fails_closed_not_configured(self):
        """An undeterminable home is not-configured, never a crash.

        Path.home() raises RuntimeError when no home can be
        determined (reachable on Windows with a scrubbed
        environment — RR-18 follow-up); the guard must treat
        that as "no config there" and fail closed.
        """
        with patch.object(Path, "home", side_effect=RuntimeError("no home")):
            report = self._evaluate([[]], _runner(0))
        self.assertFalse(report["pass"])
        self.assertEqual(report["deepsource_state"], "not-configured")
        self.assertIsNone(report["deepsource_total"])

    def test_incomplete_manifest_fails_closed(self):
        """An incomplete inventory manifest fails the guard closed as an error."""
        report = self._evaluate([[]], _runner(None, complete=False), {"DEEPSOURCE_TOKEN": "x"})
        self.assertFalse(report["pass"])
        self.assertEqual(report["deepsource_state"], "error")


if __name__ == "__main__":
    unittest.main()
