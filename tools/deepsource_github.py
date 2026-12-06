"""Observe DeepSource analysis availability through GitHub's Checks API.

This read-only diagnostic identifies a provider-reported quota skip, not a
complete findings inventory. Public repositories need no token; GitHub Actions
can use its existing token with checks:read. No DeepSource credential is read.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, TypedDict

if TYPE_CHECKING or __package__:
    from tools.github_http import OPENER
else:
    from github_http import OPENER

APP_ID = 16372
APP_SLUG = "deepsource-io"
ANALYSIS_NAME = "DeepSource: Analysis"
QUOTA_TITLE = "Analysis quota is exhausted."
QUOTA_SUMMARY = "Your current Analysis quota has been exhausted."
_PAGE_SIZE = 100
_MAX_PAGES = 20
_MAX_BYTES = 8 * 1024 * 1024
_REPOSITORY = re.compile(r"[A-Za-z0-9_-]+/[A-Za-z0-9._-]+")
_SHA = re.compile(r"[0-9a-f]{40}")
Access = Literal["observed", "denied", "not-found", "rate-limited", "unavailable"]
Analysis = Literal["unobserved", "pending", "quota-exhausted", "completed", "mixed"]


class Run(TypedDict):
    id: int
    status: str
    conclusion: str | None
    quota_reported: bool


class Suite(TypedDict):
    id: int
    status: str
    conclusion: str | None
    runs: list[Run]


class Observation(TypedDict):
    repository: str
    commit: str
    observed_at: str
    access: Access
    app_observed: bool | None
    analysis: Analysis
    quota_reported: bool
    suites: list[Suite]


class ChecksError(ValueError):
    """The requested GitHub observation could not be completed."""

    def __init__(self, access: Access = "unavailable") -> None:
        super().__init__(access)
        self.access = access


Fetch = Callable[[str, dict[str, str | int]], object]


def _get(repository: str, path: str, query: dict[str, str | int], token: str | None) -> object:
    """Read one bounded GitHub API response with no redirects or secret diagnostics."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "model-protocol-lab-DeepSource-status/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{repository}/{path}?{urllib.parse.urlencode(query)}"
    try:
        with OPENER.open(urllib.request.Request(url, headers=headers), timeout=30) as response:
            data = response.read(_MAX_BYTES + 1)
            if response.status != 200 or len(data) > _MAX_BYTES:
                raise ChecksError()
            return json.loads(data)
    except urllib.error.HTTPError as error:
        try:
            limited = error.code == 429 or (
                error.code == 403
                and (
                    error.headers.get("X-RateLimit-Remaining") == "0"
                    or error.headers.get("Retry-After") is not None
                )
            )
            if limited:
                raise ChecksError("rate-limited") from None
            if error.code in (401, 403):
                raise ChecksError("denied") from None
            if error.code == 404:
                raise ChecksError("not-found") from None
            raise ChecksError() from None
        finally:
            error.close()
    except ChecksError:
        raise
    except (OSError, ValueError, RecursionError):
        raise ChecksError() from None


def _identifier(row: dict[str, Any]) -> int:
    value = row.get("id")
    if type(value) is not int or value <= 0:
        raise ChecksError()
    return value


def _rows(fetch: Fetch, path: str, key: str, **filters: str) -> list[dict[str, Any]]:
    """Read a complete bounded collection; reject changing totals and duplicate pages."""
    result: list[dict[str, Any]] = []
    seen: set[int] = set()
    total = None
    for page in range(1, _MAX_PAGES + 1):
        data = fetch(path, {**filters, "per_page": _PAGE_SIZE, "page": page})
        if not isinstance(data, dict):
            raise ChecksError()
        count, batch = data.get("total_count"), data.get(key)
        if (
            type(count) is not int
            or count < 0
            or count > _PAGE_SIZE * _MAX_PAGES
            or (total is not None and total != count)
            or not isinstance(batch, list)
            or len(batch) != min(_PAGE_SIZE, count - len(result))
        ):
            raise ChecksError()
        total = count
        for row in batch:
            if not isinstance(row, dict):
                raise ChecksError()
            identifier = _identifier(row)
            if identifier in seen:
                raise ChecksError()
            seen.add(identifier)
            result.append(row)
        if len(result) == total:
            return result
    raise ChecksError()


def _is_app(row: dict[str, Any]) -> bool:
    app = row.get("app")
    if not isinstance(app, dict):
        return False
    if app.get("id") == APP_ID or app.get("slug") == APP_SLUG:
        if app.get("id") != APP_ID or app.get("slug") != APP_SLUG:
            raise ChecksError()
        return True
    return False


def _state(row: dict[str, Any]) -> tuple[str, str | None]:
    status, conclusion = row.get("status"), row.get("conclusion")
    if not isinstance(status, str):
        raise ChecksError()
    if status == "completed":
        if not isinstance(conclusion, str) or not conclusion:
            raise ChecksError()
    elif (
        status not in ("queued", "in_progress", "requested", "waiting", "pending")
        or conclusion is not None
    ):
        raise ChecksError()
    return status, conclusion


def _suite(fetch: Fetch, row: dict[str, Any], commit: str) -> Suite:
    identifier = _identifier(row)
    status, conclusion = _state(row)
    if row.get("head_sha") != commit:
        raise ChecksError()
    rows = _rows(fetch, f"check-suites/{identifier}/check-runs", "check_runs", filter="latest")
    expected = row.get("latest_check_runs_count")
    if type(expected) is not int or expected != len(rows):
        raise ChecksError()
    runs: list[Run] = []
    for run in rows:
        parent = run.get("check_suite")
        if (
            not _is_app(run)
            or run.get("head_sha") != commit
            or not isinstance(parent, dict)
            or parent.get("id") != identifier
        ):
            raise ChecksError()
        if run.get("name") != ANALYSIS_NAME:
            continue
        run_status, run_conclusion = _state(run)
        output = run.get("output")
        quota = (
            run_status == "completed"
            and run_conclusion == "skipped"
            and isinstance(output, dict)
            and output.get("title") == QUOTA_TITLE
            and isinstance(summary := output.get("summary"), str)
            and summary.startswith(QUOTA_SUMMARY)
        )
        runs.append(
            {
                "id": _identifier(run),
                "status": run_status,
                "conclusion": run_conclusion,
                "quota_reported": quota,
            }
        )
    return {"id": identifier, "status": status, "conclusion": conclusion, "runs": runs}


def _analysis(suites: list[Suite]) -> Analysis:
    states: set[Analysis] = set()
    for suite in suites:
        if suite["status"] != "completed":
            states.add("pending")
        if not suite["runs"] and suite["status"] == "completed":
            states.add("unobserved")
        for run in suite["runs"]:
            if (
                run["quota_reported"]
                and suite["status"] == "completed"
                and suite["conclusion"] == "skipped"
            ):
                states.add("quota-exhausted")
            elif run["quota_reported"]:
                states.add("mixed")
            elif run["status"] != "completed":
                states.add("pending")
            else:
                states.add("completed")
    if len(states) > 1:
        return "mixed"
    return next(iter(states), "unobserved")


def observe(
    repository: str, commit: str, token: str | None = None, *, fetch: Fetch | None = None
) -> Observation:
    """Return exact-commit app visibility and analysis state, never a findings count.

    Parameters
    ----------
    repository
        GitHub owner/name.
    commit
        Full lowercase commit SHA; never a mutable branch name.
    token
        Optional GitHub token authorized to read checks (not a DeepSource PAT).
    fetch
        Optional page reader for offline contract tests.

    Returns
    -------
    Observation
        Access, app and analysis states. No suite means not observed, not
        proof of a missing installation. If run retrieval fails, verified app
        presence can still be retained. Incomplete reads never imply quota.
    """
    if (
        not _REPOSITORY.fullmatch(repository)
        or repository.split("/")[1] in (".", "..")
        or not _SHA.fullmatch(commit)
    ):
        raise ValueError("expected GitHub owner/name and a full lowercase commit SHA")

    def read(path: str, query: dict[str, str | int]) -> object:
        return _get(repository, path, query, token)

    page_reader = fetch if fetch is not None else read

    suites: list[Suite] = []
    access: Access = "observed"
    app_observed: bool | None = None
    try:
        rows = _rows(page_reader, f"commits/{commit}/check-suites", "check_suites")
        app_rows = [row for row in rows if _is_app(row)]
        if any(row.get("head_sha") != commit for row in app_rows):
            raise ChecksError()
        app_observed = bool(app_rows)
        suites = [_suite(page_reader, row, commit) for row in app_rows]
    except ChecksError as error:
        access = error.access
    return {
        "repository": repository,
        "commit": commit,
        "observed_at": datetime.now(UTC).isoformat(),
        "access": access,
        "app_observed": app_observed,
        "analysis": _analysis(suites) if access == "observed" else "unobserved",
        "quota_reported": any(run["quota_reported"] for suite in suites for run in suite["runs"]),
        "suites": suites,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the diagnostic; exit 0 for a complete observation, not release approval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repository", default=os.environ.get("GITHUB_REPOSITORY", "strmt7/model-protocol-lab")
    )
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    args = parser.parse_args(argv)
    try:
        report = observe(
            args.repository,
            args.commit,
            os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["access"] == "observed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
