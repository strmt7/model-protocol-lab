"""Cycle 217: contract tests for tools/findings_guard.py.

The guard fails the workflow when open CodeQL code findings exceed
two, or when any DeepSource finding exists for the audited commit.
These tests prove both legs against mocked inputs, including the
boundaries (2 passes, 3 fails; Scorecard alerts never counted;
missing DeepSource credential fails closed, never as zero).
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
import urllib.response
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch

from tools import deepsource_github as ds
from tools import deepsource_inventory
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
            patch.object(
                guard.deepsource_github, "_get", return_value={"total_count": 0, "check_suites": []}
            ),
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
            patch.object(
                guard.deepsource_github, "_get", return_value={"total_count": 0, "check_suites": []}
            ),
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
            patch.object(
                guard.deepsource_github, "_get", return_value={"total_count": 0, "check_suites": []}
            ),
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
                patch.object(
                    guard.deepsource_github,
                    "_get",
                    return_value={"total_count": 0, "check_suites": []},
                ),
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
            patch.object(
                guard.deepsource_github, "_get", return_value={"total_count": 0, "check_suites": []}
            ),
            patch.object(guard, "deepsource_status") as inventory,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            receipt = Path(tmp) / "codeql-receipt.json"
            self.assertEqual(guard.main(["--codeql-receipt", str(receipt)]), 2)
            self.assertFalse(receipt.exists())
            self.assertIn("requires the exact GitHub Actions run context", stderr.getvalue())
            inventory.assert_not_called()

    def test_receipt_write_failure_fails_the_guard(self):
        api = _github([[_analysis()], [_analysis()]], [[]])
        with (
            patch.dict("os.environ", {"GITHUB_TOKEN": "fixture", "GITHUB_SHA": COMMIT}, clear=True),
            patch.object(guard, "_github_get", api),
            patch.object(
                guard.deepsource_github, "_get", return_value={"total_count": 0, "check_suites": []}
            ),
            patch.object(guard, "_write_codeql_receipt", side_effect=PermissionError),
            patch.object(guard, "deepsource_status", return_value=("ok", 0)),
            redirect_stdout(io.StringIO()) as stdout,
            redirect_stderr(io.StringIO()) as stderr,
        ):
            self.assertEqual(guard.main(["--codeql-receipt", "receipt.json"]), 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("could not save the CodeQL receipt", stderr.getvalue())


def _fetch(pages):
    """Build a paginated fetch stub returning the given pages and recording its calls."""
    state = {"calls": []}

    def fetch(page: int):
        """Return the requested page (empty past the end) and record the call."""
        state["calls"].append(page)
        return pages[page - 1] if page <= len(pages) else []

    return fetch


def _runner(total: int | None, complete: bool = True, *, status="SUCCESS", commit=COMMIT):
    """Build a runner stub writing a replayable DeepSource capture."""
    # One instant for every page/manifest stamp: replay requires the
    # final observation to match the pages byte-for-byte, and the
    # BH20-31 freshness bound requires current stamps.
    instant = datetime.now(UTC) - timedelta(minutes=1)

    def page(repository: str, *, first: int) -> bytes:
        occurrence = {
            "id": "occurrence-1",
            "path": "model_protocol_lab/example.py",
            "beginLine": 1,
            "beginColumn": 1,
            "endLine": 1,
            "endColumn": 2,
            "title": "Example finding",
            "issue": {
                "shortcode": "PY-EXAMPLE",
                "category": "bug-risk",
                "severity": "minor",
                "shortDescription": "Example",
                "analyzer": {"name": "python", "shortcode": "python"},
            },
        }
        edges = [{"node": occurrence}] if total and first else []
        return json.dumps(
            {
                "data": {
                    "run": {
                        "id": "run-1",
                        "commitOid": commit,
                        "status": status,
                        "finishedAt": instant.isoformat().replace("+00:00", "Z"),
                    },
                    "repository": {
                        "id": "repo-1",
                        "name": repository.split("/")[1],
                        "vcsUrl": f"https://github.com/{repository}",
                        "vcsProvider": "GITHUB",
                        "defaultBranch": "main",
                        "latestCommitOid": commit,
                        "configJson": {},
                        "issueOccurrences": {
                            "totalCount": total or 0,
                            "pageInfo": {"hasNextPage": False, "endCursor": None},
                            "edges": edges,
                        },
                    },
                }
            }
        ).encode()

    def run(cmd, **kwargs):
        """Stub run: write the retained pages, findings and manifest."""
        out = Path(cmd[cmd.index("--output") + 1])
        repository = cmd[cmd.index("--repository") + 1]
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": 1,
            "complete": complete,
            "endpoint": deepsource_inventory.ENDPOINT,
            "user_agent": deepsource_inventory.USER_AGENT,
            "requested_repository": repository,
            "requested_commit": commit,
            "started_at": instant.isoformat(),
            "query_sha256": hashlib.sha256(deepsource_inventory.QUERY.encode()).hexdigest(),
            "tool_sha256": hashlib.sha256(
                Path(deepsource_inventory.__file__).read_bytes()
            ).hexdigest(),
        }
        if complete and total is not None and total >= 0:

            def fetch(variables, destination):
                raw = page(repository, first=variables["first"])
                destination.write_bytes(raw)
                return raw

            try:
                manifest.update(
                    deepsource_inventory.collect_pages(fetch, repository, commit, out, 1000)
                )
            except deepsource_inventory.InventoryError:
                # The real tool exits nonzero on a refused analysis
                # (BH20-31); the guard must read that as error.
                class Failed:
                    returncode = 1
                    stdout = ""
                    stderr = "refused"

                return Failed()
        elif total is not None:
            manifest["total_count"] = total
        manifest["finished_at"] = (instant + timedelta(seconds=1)).isoformat()
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        class Proc:
            """Stub process result with the fields the guard reads."""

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

    def test_failed_analysis_with_zero_occurrences_does_not_pass(self):
        report = self._evaluate([[]], _runner(0, status="FAILURE"), {"DEEPSOURCE_TOKEN": "x"})
        self.assertEqual(report["deepsource_state"], "error")
        self.assertFalse(report["pass"])
        self.assertIsNone(report["deepsource_total"])

    def test_invalid_or_wrong_source_count_never_passes(self):
        for runner in (_runner(-1), _runner(0, commit=PREVIOUS)):
            with self.subTest(runner=runner):
                report = self._evaluate([[]], runner, {"DEEPSOURCE_TOKEN": "x"})
                self.assertEqual(report["deepsource_state"], "error")
                self.assertFalse(report["pass"])

    def test_quota_skip_does_not_request_inventory_or_claim_zero(self):
        observation = ds.observe(REPO, COMMIT, fetch=_checks([_suite()], [_run()]))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(guard, "deepsource_status") as inventory,
        ):
            report = guard._evaluate_inventory(
                REPO, COMMIT, [], Path(tmp), github_observation=observation
            )
        inventory.assert_not_called()
        self.assertEqual(report["deepsource_state"], "quota-exhausted")
        self.assertIsNone(report["deepsource_total"])
        self.assertFalse(report["pass"])
        self.assertEqual(report["deepsource_github"], observation)

    def test_successful_app_check_is_not_a_complete_inventory(self):
        observation = ds.observe(
            REPO,
            COMMIT,
            fetch=_checks([_suite(conclusion="success")], [_run(conclusion="success")]),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(guard, "deepsource_status", return_value=("not-configured", None)),
        ):
            report = guard._evaluate_inventory(
                REPO, COMMIT, [], Path(tmp), github_observation=observation
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                guard._evaluate_inventory(
                    REPO, PREVIOUS, [], Path(tmp), github_observation=observation
                )
        self.assertEqual(report["deepsource_state"], "not-configured")
        self.assertFalse(report["pass"])


def _suite(identifier=1, *, status="completed", conclusion="skipped", count=1, **fields):
    return {
        "id": identifier,
        "head_sha": COMMIT,
        "status": status,
        "conclusion": conclusion,
        "latest_check_runs_count": count,
        "app": {"id": ds.APP_ID, "slug": ds.APP_SLUG},
        **fields,
    }


def _run(identifier=2, *, suite=1, status="completed", conclusion="skipped", **fields):
    return {
        "id": identifier,
        "head_sha": COMMIT,
        "status": status,
        "conclusion": conclusion,
        "name": ds.ANALYSIS_NAME,
        "check_suite": {"id": suite},
        "app": {"id": ds.APP_ID, "slug": ds.APP_SLUG},
        "output": {"title": ds.QUOTA_TITLE, "summary": ds.QUOTA_SUMMARY, "annotations_count": 0},
        **fields,
    }


def _checks(suites, runs):
    def fetch(path, query):
        if path == f"commits/{COMMIT}/check-suites":
            return {"total_count": len(suites), "check_suites": suites}
        assert path.startswith("check-suites/") and query["filter"] == "latest"
        suite = int(path.split("/")[1])
        selected = [run for run in runs if run["check_suite"]["id"] == suite]
        return {"total_count": len(selected), "check_runs": selected}

    return fetch


class DeepSourceGitHubTests(unittest.TestCase):
    def test_provider_quota_distinct_from_pending_missing_and_completed(self):
        cases = [
            ([], [], False, "unobserved", False),
            ([_suite(status="queued", conclusion=None, count=0)], [], True, "pending", False),
            ([_suite(count=0)], [], True, "unobserved", False),
            ([_suite()], [_run()], True, "quota-exhausted", True),
            (
                [_suite()],
                [_run(output={"title": ds.QUOTA_TITLE, "summary": "other reason"})],
                True,
                "completed",
                False,
            ),
            (
                [_suite(conclusion="success")],
                [_run(conclusion="success")],
                True,
                "completed",
                False,
            ),
            (
                [_suite(), _suite(3, status="queued", conclusion=None, count=0)],
                [_run()],
                True,
                "mixed",
                True,
            ),
            (
                [_suite(status="in_progress", conclusion=None)],
                [_run(status="in_progress", conclusion=None)],
                True,
                "pending",
                False,
            ),
            ([_suite()], [_run(name="another analyzer")], True, "unobserved", False),
        ]
        for suites, runs, present, state, quota in cases:
            with self.subTest(state=state, present=present, quota=quota):
                report = ds.observe(REPO, COMMIT, fetch=_checks(suites, runs))
                self.assertEqual(report["access"], "observed")
                self.assertEqual(report["app_observed"], present)
                self.assertEqual(report["analysis"], state)
                self.assertEqual(report["quota_reported"], quota)
                self.assertNotIn("total_count", report)

    def test_other_app_not_confused_with_quota_message(self):
        unrelated = _suite(app={"id": 8, "slug": "another-app"})
        report = ds.observe(REPO, COMMIT, fetch=_checks([unrelated], [_run()]))
        self.assertFalse(report["app_observed"])
        self.assertFalse(report["quota_reported"])

    def test_inconsistent_identity_and_partial_reads_do_not_claim_quota(self):
        cases = [
            ([_suite(head_sha=PREVIOUS)], [_run()]),
            ([_suite(app={"id": 8, "slug": ds.APP_SLUG})], [_run()]),
            ([_suite(count=2)], [_run()]),
            ([_suite()], [_run(head_sha=PREVIOUS)]),
            ([_suite()], [_run(app={"id": 8, "slug": ds.APP_SLUG})]),
            ([_suite()], [_run(status="queued")]),
            ([_suite()], [_run(id=False)]),
            ([_suite(), _suite()], [_run()]),
        ]
        for suites, runs in cases:
            with self.subTest(suites=suites, runs=runs):
                report = ds.observe(REPO, COMMIT, fetch=_checks(suites, runs))
                self.assertEqual(report["access"], "unavailable")
                self.assertNotEqual(report["app_observed"], False)
                self.assertFalse(report["quota_reported"])

    def test_known_app_remains_observed_when_reading_runs_is_denied(self):
        fetch = Mock(
            side_effect=[{"total_count": 1, "check_suites": [_suite()]}, ds.ChecksError("denied")]
        )
        report = ds.observe(REPO, COMMIT, fetch=fetch)
        self.assertEqual(report["access"], "denied")
        self.assertTrue(report["app_observed"])
        self.assertEqual(report["analysis"], "unobserved")
        self.assertFalse(report["quota_reported"])

    def test_page_census_rejects_drift_and_duplicates(self):
        rows = [_suite(identifier=i + 1, app=None) for i in range(100)]
        for second in (
            {"total_count": 101, "check_suites": [_suite(101, app=None)]},
            {"total_count": 102, "check_suites": [_suite(101, app=None)]},
            {"total_count": 101, "check_suites": [_suite(100, app=None)]},
        ):
            fetch = Mock(side_effect=[{"total_count": 101, "check_suites": rows}, second])
            report = ds.observe(REPO, COMMIT, fetch=fetch)
            expected = (
                "observed"
                if second["total_count"] == 101 and second["check_suites"][0]["id"] == 101
                else "unavailable"
            )
            self.assertEqual(report["access"], expected)
            self.assertEqual(fetch.call_count, 2)

    def test_http_access_distinct_from_provider_quota(self):
        cases = (
            (401, {}, "denied"),
            (403, {}, "denied"),
            (404, {}, "not-found"),
            (429, {}, "rate-limited"),
            (403, {"X-RateLimit-Remaining": "0"}, "rate-limited"),
            (403, {"Retry-After": "60"}, "rate-limited"),
            (500, {}, "unavailable"),
        )
        for code, values, expected in cases:
            with self.subTest(code=code, values=values):
                headers = Message()
                for key, value in values.items():
                    headers[key] = value
                error = urllib.error.HTTPError(
                    "https://api.github.com/", code, "fixture", headers, io.BytesIO()
                )
                with patch.object(ds.OPENER, "open", side_effect=error):
                    report = ds.observe(REPO, COMMIT)
                self.assertEqual(report["access"], expected)
                self.assertFalse(report["quota_reported"])
                self.assertIsNone(report["app_observed"])

    def test_public_http_read_does_not_need_authorization(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.status = 200
        response.read.return_value = b'{"total_count":0,"check_suites":[]}'
        with patch.object(ds.OPENER, "open", return_value=response) as read:
            report = ds.observe(REPO, COMMIT)
        request = read.call_args.args[0]
        self.assertFalse(request.has_header("Authorization"))
        self.assertTrue(
            request.full_url.startswith(f"https://api.github.com/repos/{REPO}/commits/{COMMIT}/")
        )
        self.assertEqual(report["access"], "observed")

    def test_invalid_request_identity_never_fetches(self):
        for repository, commit in ((REPO, "main"), ("../model", COMMIT), ("owner/..", COMMIT)):
            fetch = Mock()
            with self.assertRaises(ValueError):
                ds.observe(repository, commit, fetch=fetch)
            fetch.assert_not_called()

    def test_cli_operational_state_not_release_approval(self):
        for access, expected in (("observed", 0), ("denied", 2)):
            output = io.StringIO()
            with (
                patch.object(ds, "_get", side_effect=ds.ChecksError(access))
                if access != "observed"
                else patch.object(ds, "_get", return_value={"total_count": 0, "check_suites": []}),
                patch.dict("os.environ", {}, clear=True),
                redirect_stdout(output),
            ):
                self.assertEqual(ds.main(["--repository", REPO, "--commit", COMMIT]), expected)
            self.assertEqual(json.loads(output.getvalue())["access"], access)


if __name__ == "__main__":
    unittest.main()
