"""Verify a point-in-time CodeQL observation against GitHub Actions metadata."""

from __future__ import annotations

import hashlib
import io
import re
import stat
import zipfile
import zlib
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools import findings_guard, json_input, release_policy
else:
    import findings_guard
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


class ArchiveEvidenceError(ValueError):
    """The archive could not be authenticated as an exact-attempt observation."""


def _time(value: object) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
        value,
    ):
        raise ArchiveEvidenceError("the archive evidence is missing a UTC timestamp")
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise ArchiveEvidenceError("the archive evidence contains an invalid timestamp") from error


def _completed_step(job: dict[str, Any], name: str, conclusions: tuple[str, ...]) -> dict[str, Any]:
    steps = [step for step in release_policy._api_rows(job, "steps") if step.get("name") == name]
    if (
        len(steps) != 1
        or steps[0].get("status") != "completed"
        or steps[0].get("conclusion") not in conclusions
    ):
        raise ArchiveEvidenceError(f"the guard attempt did not complete the step {name!r}")
    return steps[0]


def _read_attempt(
    base: str, run: dict[str, Any], token: str | None
) -> tuple[int, datetime, datetime]:
    attempt = run["run_attempt"]
    response = release_policy._api_get(f"{base}/attempts/{attempt}/jobs?per_page=100", token)
    jobs = release_policy._api_rows(response, "jobs")
    guards = [job for job in jobs if job.get("name") == release_policy.FINDINGS_GUARD_JOB]
    total = response.get("total_count")
    if type(total) is not int or total != len(jobs) or len(guards) != 1:
        raise ArchiveEvidenceError("the exact attempt has no unique guard job in a complete list")
    job = guards[0]
    if (
        not release_policy.job_matches_run(job, run, run["head_sha"])
        or job["run_attempt"] != attempt
        or job.get("status") != "completed"
        or job.get("conclusion") != run["conclusion"]
    ):
        raise ArchiveEvidenceError("the guard job does not match the selected completed attempt")
    step = _completed_step(job, release_policy.FINDINGS_GUARD_STEP, ("success", "failure"))
    _completed_step(job, _RECEIPT_STEP, ("success",))
    return job["id"], _time(step.get("started_at")), _time(step.get("completed_at"))


def _archive_metadata(
    base: str, run: dict[str, Any], token: str | None
) -> tuple[int, int, str, datetime]:
    name = f"codeql-receipt-{run['run_attempt']}"
    response = release_policy._api_get(f"{base}/artifacts?name={name}&per_page=100", token)
    artifacts = release_policy._api_rows(response, "artifacts")
    total = response.get("total_count")
    if type(total) is not int or total != 1 or len(artifacts) != 1:
        raise ArchiveEvidenceError("the exact attempt has no unique CodeQL archive")
    record = artifacts[0]
    artifact_id, size, digest = record.get("id"), record.get("size_in_bytes"), record.get("digest")
    if (
        record.get("name") != name
        or record.get("expired") is not False
        or type(artifact_id) is not int
        or artifact_id < 1
        or type(size) is not int
        or not 1 <= size <= _ARCHIVE_MAX
        or not isinstance(digest, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ):
        raise ArchiveEvidenceError("GitHub supplied invalid or expired CodeQL archive metadata")
    repo_ids = []
    for field in ("repository", "head_repository"):
        repo = run.get(field)
        if (
            not isinstance(repo, dict)
            or repo.get("full_name") != findings_guard.REPOSITORY
            or not release_policy._is_run_id(repo.get("id"))
        ):
            raise ArchiveEvidenceError("the guard run has no valid repository identity")
        repo_ids.append(repo["id"])
    binding = record.get("workflow_run")
    expected = {
        "id": run["id"],
        "head_sha": run["head_sha"],
        "head_branch": "main",
        "repository_id": repo_ids[0],
        "head_repository_id": repo_ids[1],
    }
    if (
        repo_ids[0] != repo_ids[1]
        or not isinstance(binding, dict)
        or any(
            type(binding.get(key)) is not type(value) or binding.get(key) != value
            for key, value in expected.items()
        )
    ):
        raise ArchiveEvidenceError("the CodeQL archive belongs to a different workflow run")
    return artifact_id, size, digest, _time(record.get("created_at"))


def _read_payload(path: Path, size: int, digest: str) -> dict[str, Any]:
    try:
        if not path.is_file():
            raise ArchiveEvidenceError("the CodeQL archive must be a regular file")
        with path.open("rb") as stream:
            raw = stream.read(_ARCHIVE_MAX + 1)
        if len(raw) != size or f"sha256:{hashlib.sha256(raw).hexdigest()}" != digest:
            raise ArchiveEvidenceError("the ZIP does not match the GitHub archive size and digest")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) != 1:
                raise ArchiveEvidenceError("the ZIP must contain a single CodeQL receipt")
            member = members[0]
            if (
                member.orig_filename != _RECEIPT_MEMBER
                or not 1 <= member.file_size <= _JSON_MAX
                or stat.S_IFMT(member.external_attr >> 16) not in {0, stat.S_IFREG}
                or member.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                or member.flag_bits & 1
            ):
                raise ArchiveEvidenceError("the ZIP member is not a bounded regular CodeQL receipt")
            with archive.open(member) as stream:
                payload = json_input.decode_json(stream.read(_JSON_MAX + 1))
    except ArchiveEvidenceError:
        raise
    except (
        OSError,
        ValueError,
        RecursionError,
        RuntimeError,
        zipfile.BadZipFile,
        zlib.error,
    ) as error:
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
