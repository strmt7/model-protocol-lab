"""Enforce the findings thresholds for one audited commit (cycle 217).

Stratos's spec, implemented literally:

- FAIL when more than two CodeQL alerts are open on main. Read the
  inventory only after GitHub has processed the candidate's Python
  analysis. Scorecard posture checks are excluded.
- FAIL when even one DeepSource finding exists for the audited
  commit, read through the ported ``tools/deepsource_inventory.py``
  (its ``total_count`` for a complete, source-matched manifest).
- Observe DeepSource availability via GitHub Checks, independently of
  inventory credentials. An explicit quota skip or unavailable inventory
  fails closed; neither is a zero-findings result.

The script is standard-library only so the guard workflow needs no
pip install. GitHub authentication comes from ``GITHUB_TOKEN``;
DeepSource authentication follows the inventory tool
(``DEEPSOURCE_TOKEN`` first, else the official CLI login).
No token value is ever printed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess  # nosec B404 -- CompletedProcess/TimeoutExpired types + runner default
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

if TYPE_CHECKING or __package__:
    from tools import deepsource_github, deepsource_inventory
    from tools.github_http import OPENER
else:
    import deepsource_github
    import deepsource_inventory
    from github_http import OPENER

CODEQL_LIMIT = 2
REPOSITORY = "strmt7/model-protocol-lab"
MAIN_REF = "refs/heads/main"
CODEQL_ANALYSIS_KEY = ".github/workflows/codeql.yml:analyze"
CODEQL_RECEIPT_SCHEMA = "codeql-observation-1"
_PAGE_SIZE = 100
_MAX_PAGES = 1000
_MAX_WAIT_SECONDS = 900
_POLL_SECONDS = 20
_SHA = re.compile(r"[0-9a-f]{40}")
_SARIF_ID = re.compile(r"[0-9a-fA-F-]{1,128}")
_REPOSITORY = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")


class CodeQLEvidenceError(ValueError):
    """GitHub did not supply a consistent exact-commit alert observation."""


FindingsReport = TypedDict(
    "FindingsReport",
    {
        "repository": str,
        "commit": str,
        "codeql_open": int,
        "codeql_rules": list[str],
        "codeql_pass": bool,
        "codeql_analysis": NotRequired[dict[str, Any]],
        "codeql_observed_at": NotRequired[str],
        "deepsource_state": str,
        "deepsource_github": NotRequired[deepsource_github.Observation],
        "deepsource_total": int | None,
        "deepsource_pass": bool,
        "pass": bool,
        "failures": list[str],
    },
)


def count_codeql_findings(
    fetch: Callable[[int], list[dict[str, object]]],
) -> tuple[int, list[dict[str, object]]]:
    """Paginate the open code-scanning alerts; count CodeQL only."""
    findings: list[dict[str, object]] = []
    page = 1
    while True:
        batch = fetch(page)
        if not isinstance(batch, list):
            raise CodeQLEvidenceError("code-scanning API returned a non-list page")
        for alert in batch:
            if not isinstance(alert, dict):
                raise CodeQLEvidenceError("code-scanning API returned a non-object alert")
            tool = alert.get("tool")
            if isinstance(tool, dict) and tool.get("name") == "CodeQL":
                findings.append(alert)
        if len(batch) < _PAGE_SIZE:
            break
        page += 1
        if page > _MAX_PAGES:
            raise CodeQLEvidenceError("code-scanning alert pagination exceeded its budget")
    return len(findings), findings


def _github_get(repo: str, path: str, token: str, **query: str | int) -> Any:
    """Read an identified GitHub REST resource without reporting credential data."""
    suffix = "?" + urllib.parse.urlencode(query) if query else ""
    url = f"https://api.github.com/repos/{repo}/{path}{suffix}"
    if not url.startswith("https://api.github.com/"):
        raise CodeQLEvidenceError("GitHub API URL left the fixed host")
    request = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "model-protocol-lab-Findings-Guard/1.0",
        },
    )
    resource = path.split("/")[1]
    try:
        with OPENER.open(request, timeout=30) as response:
            if response.status != 200:
                raise CodeQLEvidenceError(f"GitHub {resource} API HTTP {response.status}")
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise CodeQLEvidenceError(f"GitHub {resource} API HTTP {error.code}") from None
    except CodeQLEvidenceError:
        raise
    except (OSError, ValueError, RecursionError):
        raise CodeQLEvidenceError("GitHub returned an unreadable CodeQL response") from None


def _main_sha(repo: str, token: str) -> str:
    response = _github_get(repo, "git/ref/heads/main", token)
    target = response.get("object") if isinstance(response, dict) else None
    sha = target.get("sha") if isinstance(target, dict) else None
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        raise CodeQLEvidenceError("GitHub did not identify the main tip")
    return sha


def _page(response: object, resource: str) -> list[dict[str, Any]]:
    if (
        not isinstance(response, list)
        or len(response) > _PAGE_SIZE
        or not all(isinstance(row, dict) for row in response)
    ):
        raise CodeQLEvidenceError(f"GitHub returned a malformed {resource} page")
    return response


def _latest_analysis(repo: str, token: str) -> dict[str, Any] | None:
    # GitHub orders analyses newest first. Select the workflow lane before
    # testing the commit or error, so a newer row cannot be bypassed.
    for page in range(1, _MAX_PAGES + 1):
        rows = _page(
            _github_get(
                repo,
                "code-scanning/analyses",
                token,
                ref=MAIN_REF,
                tool_name="CodeQL",
                direction="desc",
                per_page=_PAGE_SIZE,
                page=page,
            ),
            "CodeQL analysis",
        )
        for row in rows:
            if row.get("analysis_key") != CODEQL_ANALYSIS_KEY:
                continue
            sha, sarif_id, analysis_id = row.get("commit_sha"), row.get("sarif_id"), row.get("id")
            category, tool = row.get("category"), row.get("tool")
            if (
                row.get("ref") != MAIN_REF
                or not isinstance(sha, str)
                or not _SHA.fullmatch(sha)
                or type(analysis_id) is not int
                or analysis_id < 1
                or not isinstance(sarif_id, str)
                or not _SARIF_ID.fullmatch(sarif_id)
                or not isinstance(tool, dict)
                or tool.get("name") != "CodeQL"
                or (category is not None and not isinstance(category, str))
                or not isinstance(row.get("error"), str)
            ):
                raise CodeQLEvidenceError("GitHub returned an invalid CodeQL analysis identity")
            return {
                key: row.get(key)
                for key in (
                    "id",
                    "commit_sha",
                    "ref",
                    "analysis_key",
                    "category",
                    "sarif_id",
                    "error",
                )
            }
        if len(rows) < _PAGE_SIZE:
            return None
    raise CodeQLEvidenceError("CodeQL analysis pagination exceeded its budget")


def _processed(repo: str, token: str, analysis: dict[str, Any]) -> bool:
    if analysis["error"]:
        raise CodeQLEvidenceError("the candidate's CodeQL analysis reported an error")
    response = _github_get(repo, f"code-scanning/sarifs/{analysis['sarif_id']}", token)
    status = response.get("processing_status") if isinstance(response, dict) else None
    if status == "pending":
        return False
    if status != "complete":
        raise CodeQLEvidenceError("GitHub did not confirm successful CodeQL SARIF processing")
    return True


def _open_alerts(repo: str, token: str) -> list[dict[str, object]]:
    seen: set[int] = set()

    def fetch(page: int) -> list[dict[str, object]]:
        rows = _page(
            _github_get(
                repo,
                "code-scanning/alerts",
                token,
                ref=MAIN_REF,
                state="open",
                tool_name="CodeQL",
                per_page=_PAGE_SIZE,
                page=page,
            ),
            "code-scanning alert",
        )
        for row in rows:
            number, tool = row.get("number"), row.get("tool")
            if (
                type(number) is not int
                or number < 1
                or number in seen
                or not isinstance(tool, dict)
                or tool.get("name") != "CodeQL"
                or row.get("state") != "open"
            ):
                raise CodeQLEvidenceError("GitHub returned an inconsistent open alert inventory")
            instance = row.get("most_recent_instance")
            sha = instance.get("commit_sha") if isinstance(instance, dict) else None
            if (
                not isinstance(instance, dict)
                or instance.get("ref") != MAIN_REF
                or not isinstance(sha, str)
                or not _SHA.fullmatch(sha)
            ):
                raise CodeQLEvidenceError("an open CodeQL alert is missing its main ref instance")
            seen.add(number)
        return rows

    return count_codeql_findings(fetch)[1]


def read_codeql_inventory(
    repo: str, token: str, commit: str, *, wait_seconds: int = 0
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    """Observe main's open CodeQL alerts with a processed candidate analysis."""
    if not _REPOSITORY.fullmatch(repo) or any(part in {".", ".."} for part in repo.split("/")):
        raise CodeQLEvidenceError("use a GitHub owner/repository name")
    if not _SHA.fullmatch(commit):
        raise CodeQLEvidenceError("use a complete lowercase Git commit SHA")
    if not 0 <= wait_seconds <= _MAX_WAIT_SECONDS:
        raise CodeQLEvidenceError(
            f"the CodeQL wait must be between 0 and {_MAX_WAIT_SECONDS} seconds"
        )
    deadline = time.monotonic() + wait_seconds
    timeout = CodeQLEvidenceError("GitHub has no processed CodeQL analysis for the candidate")
    while True:
        if _main_sha(repo, token) != commit:
            raise CodeQLEvidenceError("the candidate is not the current main tip")
        analysis = _latest_analysis(repo, token)
        if (
            analysis is not None
            and analysis["commit_sha"] == commit
            and _processed(repo, token, analysis)
        ):
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise timeout
        time.sleep(min(remaining, _POLL_SECONDS))
        if time.monotonic() >= deadline:
            raise timeout
    alerts = _open_alerts(repo, token)
    if _latest_analysis(repo, token) != analysis:
        raise CodeQLEvidenceError("the CodeQL analysis changed during the inventory read")
    if _main_sha(repo, token) != commit:
        raise CodeQLEvidenceError("main moved during the CodeQL inventory read")
    return {**analysis, "processing_status": "complete"}, alerts


def _deepsource_config_exists() -> bool:
    """Whether the DeepSource CLI config exists under the home dir.

    An undeterminable home (``Path.home()`` raises RuntimeError
    when neither the environment nor the platform account
    database names one — reachable on Windows with a scrubbed
    environment) means no config can be found there: the guard
    must fail closed as not-configured, never crash (RR-18
    follow-up).
    """
    try:
        return (Path.home() / ".deepsource" / "config.toml").exists()
    except RuntimeError:
        return False


def deepsource_status(
    repository: str,
    commit: str,
    output_root: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[str, int | None]:
    """Run the ported inventory; return (state, total_count).

    States: "ok" (complete manifest), "findings" (complete manifest
    with total_count >= 1), "not-configured" (no credential),
    "error" (any other inventory failure, with its diagnostic).
    The caller decides the exit code; this function never invents
    a zero.
    """
    if not os.environ.get("DEEPSOURCE_TOKEN") and not _deepsource_config_exists():
        return "not-configured", None
    output = output_root / f"deepsource-{commit[:12]}"
    tool = Path(__file__).resolve().parent / "deepsource_inventory.py"
    # BH26-26: the inventory child gets an allowlisted env, never
    # full ambient inheritance (GITHUB_TOKEN/PYTHONPATH/proxies).
    # DEEPSOURCE_TOKEN passes only when it is the credential; HOME
    # passes only in the CLI-login arm, where the child must read
    # ~/.deepsource/config.toml -- that arm's residual is stated.
    # BH27 D-2: the token arm gets an isolated HOME instead of
    # none, so Path.home() cannot fall back to the passwd entry.
    child_env = {
        key: os.environ[key]
        for key in ("PATH", "SystemRoot", "windir", "LANG", "LC_ALL", "TZ")
        if key in os.environ
    }
    # BH29-18: the eight proven egress opt-outs are forced here
    # too -- this allowlist builder was the one child env without
    # them, so an ambient disabling value could re-enable hub /
    # litellm fetches in the inventory child.
    child_env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag
            "DO_NOT_TRACK": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_OFFLINE_MODE": "true",
            "LITELLM_TELEMETRY": "False",
        }
    )
    child_env["PYTHONNOUSERSITE"] = "1"
    child_env["PYTHONSAFEPATH"] = "1"
    child_env["USER"] = "mpl-isolated"
    child_env["LOGNAME"] = "mpl-isolated"
    # BH28-18/24: isolated HOME/TMPDIR under the caller's output
    # root (never ambient TMPDIR/TEMP/TMP), removed after the
    # child runs; the CLI-login arm keeps the operator HOME by
    # stated design but still gets an isolated TMPDIR.
    try:
        isolated = Path(tempfile.mkdtemp(prefix="mpl-findings-home-", dir=output_root))
    except OSError:
        # BH30-18: the fallback never lands under ambient
        # TMPDIR/TEMP/TMP (BH29-15 never reached this builder):
        # name the system temp root explicitly, scrubbing the
        # ambient spellings around the call for the case where
        # even that root is unusable, and fail closed ("error")
        # rather than inherit the ambient placement.
        system_temp = None
        if os.name == "nt":
            system_root = os.environ.get("SYSTEMROOT", "")
            candidate = os.path.join(system_root, "Temp") if system_root else ""
            system_temp = candidate if candidate and os.path.isdir(candidate) else None
        elif os.path.isdir("/tmp"):  # noqa: S108 # nosec B108 -- explicit system temp, ambient TMPDIR refused
            system_temp = "/tmp"  # noqa: S108 # nosec B108 -- see above
        try:
            if system_temp is not None:
                isolated = Path(tempfile.mkdtemp(prefix="mpl-findings-home-", dir=system_temp))
            else:
                saved = {
                    name: os.environ.pop(name)
                    for name in ("TMPDIR", "TEMP", "TMP")
                    if name in os.environ
                }
                tempfile.tempdir = None
                try:
                    isolated = Path(tempfile.mkdtemp(prefix="mpl-findings-home-"))
                finally:
                    os.environ.update(saved)
                    tempfile.tempdir = None
        except OSError:
            return "error", None
    # BH30-18: tmp is 0700 like every scrub-copy tmp, not the
    # umask-wide 0755 a bare mkdir left.
    (isolated / "tmp").mkdir(mode=0o700, exist_ok=True)
    if (isolated / "tmp").is_symlink() or not (isolated / "tmp").is_dir():
        shutil.rmtree(isolated, ignore_errors=True)
        return "error", None
    os.chmod(isolated / "tmp", 0o700)
    child_env["TMPDIR"] = str(isolated / "tmp")
    child_env["TEMP"] = child_env["TMPDIR"]
    child_env["TMP"] = child_env["TMPDIR"]
    if os.environ.get("DEEPSOURCE_TOKEN"):
        child_env["DEEPSOURCE_TOKEN"] = os.environ["DEEPSOURCE_TOKEN"]
        child_env["HOME"] = str(isolated)
        child_env["USERPROFILE"] = child_env["HOME"]
    elif os.environ.get("HOME"):
        child_env["HOME"] = os.environ["HOME"]
        if os.environ.get("USERPROFILE"):
            child_env["USERPROFILE"] = os.environ["USERPROFILE"]
    try:
        proc = runner(
            [
                sys.executable,
                str(tool),
                "--repository",
                repository,
                "--commit",
                commit,
                "--output",
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
            env=child_env,
        )
    finally:
        shutil.rmtree(isolated, ignore_errors=True)
    if proc.returncode != 0:
        # Fail closed on an inventory failure even if a previous run
        # left a complete-looking manifest in this output directory.
        return "error", None
    try:
        manifest = deepsource_inventory.validate_capture(output, repository, commit)
    except (OSError, ValueError, RecursionError):
        return "error", None
    identity = manifest.get("repository")
    analysis = identity.get("analysis") if isinstance(identity, dict) else None
    total = manifest.get("total_count")
    if (
        not isinstance(analysis, dict)
        or analysis.get("commitOid") != commit
        or analysis.get("status") not in ("SUCCESS", "FAILURE")
        or type(total) is not int
        or total < 0
    ):
        return "error", None
    if total:
        return "findings", total
    # Traversal of a failed analysis is complete only for the findings it
    # produced; zero occurrences do not establish successful analysis.
    return ("ok", 0) if analysis["status"] == "SUCCESS" else ("error", None)


def evaluate(
    repository: str,
    commit: str,
    fetch: Callable[[int], list[dict[str, object]]],
    output_root: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> FindingsReport:
    """Evaluate the thresholds from supplied alert pages and a DeepSource runner."""
    return _evaluate_inventory(
        repository, commit, count_codeql_findings(fetch)[1], output_root, runner
    )


def _evaluate_inventory(
    repository: str,
    commit: str,
    codeql_alerts: list[dict[str, object]],
    output_root: Path,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    *,
    github_observation: deepsource_github.Observation | None = None,
) -> FindingsReport:
    codeql_count = len(codeql_alerts)
    codeql_pass = codeql_count <= CODEQL_LIMIT
    if github_observation is not None and (
        github_observation["repository"] != repository or github_observation["commit"] != commit
    ):
        raise ValueError("DeepSource GitHub observation does not match the audited source")
    if github_observation is not None and github_observation["analysis"] == "quota-exhausted":
        ds_state, ds_total = "quota-exhausted", None
    else:
        ds_state, ds_total = deepsource_status(repository, commit, output_root, runner)
    ds_pass = ds_state == "ok"
    failures = []
    if not codeql_pass:
        failures.append(f"CodeQL code findings {codeql_count} exceed limit {CODEQL_LIMIT}")
    if ds_state == "findings":
        failures.append(f"DeepSource findings {ds_total} exist (limit 0)")
    elif ds_state == "quota-exhausted":
        failures.append("DeepSource QUOTA-EXHAUSTED: GitHub App skipped analysis; wait for refill")
    elif ds_state == "not-configured":
        failures.append("DeepSource inventory NOT-CONFIGURED: no DEEPSOURCE_TOKEN or CLI login")
    elif ds_state == "error":
        failures.append("DeepSource inventory failed; see its retained manifest")
    report: FindingsReport = {
        "repository": repository,
        "commit": commit,
        "codeql_open": codeql_count,
        "codeql_rules": sorted(
            {
                rule_id
                for alert in codeql_alerts
                if isinstance(rule := alert.get("rule"), dict)
                and isinstance(rule_id := rule.get("id"), str)
            }
        ),
        "codeql_pass": codeql_pass,
        "deepsource_state": ds_state,
        "deepsource_total": ds_total,
        "deepsource_pass": ds_pass,
        "pass": codeql_pass and ds_pass,
        "failures": failures,
    }
    if github_observation is not None:
        report["deepsource_github"] = github_observation
    return report


def _write_codeql_receipt(
    path: Path,
    repo: str,
    commit: str,
    analysis: dict[str, Any],
    open_alerts: int,
    observed_at: str,
) -> None:
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "")
    if (
        os.environ.get("GITHUB_REPOSITORY") != repo
        or os.environ.get("GITHUB_REF") != MAIN_REF
        or os.environ.get("GITHUB_SHA") != commit
        or not re.fullmatch(r"[1-9][0-9]{0,19}", run_id)
        or not re.fullmatch(r"[1-9][0-9]{0,19}", attempt)
    ):
        raise CodeQLEvidenceError(
            "the CodeQL receipt requires the exact GitHub Actions run context"
        )
    receipt = {
        "schema": CODEQL_RECEIPT_SCHEMA,
        "repository": repo,
        "commit": commit,
        "run_id": int(run_id),
        "run_attempt": int(attempt),
        "observed_at": observed_at,
        "analysis": analysis,
        "open_alerts": open_alerts,
    }
    path.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Evaluate the audited commit; print the report; exit 0 iff pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default=REPOSITORY)
    parser.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--output-root", type=Path, default=Path("out/findings-guard"))
    parser.add_argument(
        "--codeql-receipt",
        type=Path,
        help="save the CodeQL observation for this GitHub Actions run",
    )
    parser.add_argument(
        "--wait-for-analysis",
        type=int,
        default=0,
        metavar="SECONDS",
        help="wait for GitHub to process CodeQL results for the current main tip",
    )
    args = parser.parse_args(argv)
    token = os.environ.get("GITHUB_TOKEN", "")
    if not args.commit or not token:
        print(
            "findings-guard: --commit (or GITHUB_SHA) and GITHUB_TOKEN are required",
            file=sys.stderr,
        )
        return 2
    try:
        analysis, alerts = read_codeql_inventory(
            args.repository,
            token,
            args.commit,
            wait_seconds=args.wait_for_analysis,
        )
        observed_at = datetime.now(UTC).isoformat()
        if args.codeql_receipt is not None:
            try:
                _write_codeql_receipt(
                    args.codeql_receipt,
                    args.repository,
                    args.commit,
                    analysis,
                    len(alerts),
                    observed_at,
                )
            except OSError as error:
                raise CodeQLEvidenceError(
                    f"could not save the CodeQL receipt ({type(error).__name__})"
                ) from error
        report = _evaluate_inventory(
            args.repository,
            args.commit,
            alerts,
            args.output_root,
            github_observation=deepsource_github.observe(args.repository, args.commit, token),
        )
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        print(f"findings-guard: {error}", file=sys.stderr)
        return 2
    report["codeql_analysis"] = analysis
    report["codeql_observed_at"] = observed_at
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["pass"]:
        for failure in report["failures"]:
            print(f"findings-guard: FAIL: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
