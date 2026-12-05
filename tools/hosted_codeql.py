"""Verify a point-in-time CodeQL observation against GitHub Actions metadata."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools import findings_guard, hosted_archive, json_input, release_policy
else:
    import findings_guard
    import hosted_archive
    import json_input
    import release_policy

_WORKFLOW = release_policy.REQUIRED_WORKFLOWS["findings_guard"]
_RECEIPT_MEMBER = "codeql-receipt.json"
_RECEIPT_STEP = "Upload the CodeQL observation"
_ARCHIVE_MAX = 64 * 1024
_JSON_MAX = 16 * 1024
_TERMINAL = frozenset({"success", "failure"})
_REQUIRED_RECEIPT_FIELDS = frozenset(
    {
        "schema",
        "repository",
        "commit",
        "run_id",
        "run_attempt",
        "observed_at",
        "analysis",
        "open_alerts",
    }
)
_ANALYSIS_FIELDS = frozenset(
    {
        "id",
        "commit_sha",
        "ref",
        "analysis_key",
        "category",
        "sarif_id",
        "error",
        "processing_status",
    }
)


ArchiveEvidenceError = hosted_archive.ArchiveEvidenceError
_time = hosted_archive.time_utc


def _read_attempt(
    base: str, run: dict[str, Any], token: str | None
) -> tuple[int, datetime, datetime]:
    job = hosted_archive.attempt_job(
        base, run, token, name=release_policy.FINDINGS_GUARD_JOB, label="guard"
    )
    step = hosted_archive.completed_step(
        job, release_policy.FINDINGS_GUARD_STEP, ("success", "failure"), label="guard"
    )
    hosted_archive.completed_step(job, _RECEIPT_STEP, ("success",), label="guard")
    return job["id"], _time(step.get("started_at")), _time(step.get("completed_at"))


def _archive_metadata(
    base: str, run: dict[str, Any], token: str | None
) -> tuple[int, int, str, datetime]:
    return hosted_archive.artifact_metadata(
        base,
        run,
        token,
        name=f"codeql-receipt-{run['run_attempt']}",
        repository=findings_guard.REPOSITORY,
        maximum=_ARCHIVE_MAX,
        label="CodeQL",
        run_label="guard",
    )


def _read_payload(path: Path, size: int, digest: str) -> dict[str, Any]:
    raw = hosted_archive.read_members(
        path,
        size,
        digest,
        maximum=_ARCHIVE_MAX,
        members={_RECEIPT_MEMBER: (1, _JSON_MAX)},
        file_error="the CodeQL archive must be a regular file",
        count_error="the ZIP must contain a single CodeQL receipt",
        member_error="the ZIP member is not a bounded regular CodeQL receipt",
        unreadable_error="the CodeQL archive or JSON receipt is unreadable",
    )
    try:
        payload = json_input.decode_json(raw[_RECEIPT_MEMBER])
    except (ValueError, RecursionError) as error:
        raise ArchiveEvidenceError("the CodeQL archive or JSON receipt is unreadable") from error
    if not isinstance(payload, dict) or payload.keys() != _REQUIRED_RECEIPT_FIELDS:
        raise ArchiveEvidenceError("the CodeQL archive contains an invalid receipt shape")
    return payload


def _check_observation(payload: dict[str, Any], run: dict[str, Any]) -> None:
    count = payload["open_alerts"]
    if (
        payload["schema"] != findings_guard.CODEQL_RECEIPT_SCHEMA
        or payload["repository"] != findings_guard.REPOSITORY
        or payload["commit"] != run["head_sha"]
        or type(payload["run_id"]) is not int
        or payload["run_id"] != run["id"]
        or type(payload["run_attempt"]) is not int
        or payload["run_attempt"] != run["run_attempt"]
        or type(count) is not int
        or count < 0
    ):
        raise ArchiveEvidenceError("the CodeQL receipt disagrees with the exact guard attempt")
    analysis = payload["analysis"]
    if (
        not isinstance(analysis, dict)
        or analysis.keys() != _ANALYSIS_FIELDS
        or not release_policy._is_run_id(analysis["id"])
        or analysis["commit_sha"] != run["head_sha"]
        or analysis["ref"] != findings_guard.MAIN_REF
        or analysis["analysis_key"] != findings_guard.CODEQL_ANALYSIS_KEY
        or (analysis["category"] is not None and not isinstance(analysis["category"], str))
        or not isinstance(analysis["sarif_id"], str)
        or not findings_guard._SARIF_ID.fullmatch(analysis["sarif_id"])
        or analysis["error"] != ""
        or analysis["processing_status"] != "complete"
    ):
        raise ArchiveEvidenceError(
            "the CodeQL receipt does not identify a processed candidate analysis"
        )


def read_archive(path: Path, sha: str, token: str | None) -> dict[str, Any]:
    """Read an original Actions ZIP and verify its scope and immutable digest."""
    if not release_policy._SHA_PATTERN.fullmatch(sha):
        raise ArchiveEvidenceError("use a complete lowercase Git commit SHA")
    repo = findings_guard.REPOSITORY
    run = release_policy.read_candidate_run(repo, sha, _WORKFLOW, token)
    if run is None or run["status"] != "completed" or run["conclusion"] not in _TERMINAL:
        raise ArchiveEvidenceError("the latest exact-commit Findings guard attempt is unavailable")
    base = f"{release_policy.API_ROOT}/repos/{repo}/actions/runs/{run['id']}"
    job_id, start, end = _read_attempt(base, run, token)
    artifact_id, size, digest, created = _archive_metadata(base, run, token)
    payload = _read_payload(path, size, digest)
    _check_observation(payload, run)
    observed = _time(payload["observed_at"])
    # GitHub records step and artifact timestamps with second precision.
    if not start <= observed.replace(microsecond=0) <= min(end, created):
        raise ArchiveEvidenceError("the CodeQL observation time is outside the guard step")
    current = release_policy.read_candidate_run(repo, sha, _WORKFLOW, token)
    identity = ("id", "run_attempt", "head_sha", "status", "conclusion")
    if current is None or any(current.get(key) != run.get(key) for key in identity):
        raise ArchiveEvidenceError(
            "the latest exact-commit guard attempt changed during verification"
        )
    return {
        **payload,
        "guard_job_id": job_id,
        "artifact_id": artifact_id,
        "archive_sha256": digest,
        "limit": findings_guard.CODEQL_LIMIT,
        "within_limit": payload["open_alerts"] <= findings_guard.CODEQL_LIMIT,
    }
