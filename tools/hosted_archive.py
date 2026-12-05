"""Shared exact-attempt and bounded-archive primitives for hosted evidence."""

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
    from tools import release_policy
else:
    import release_policy


class ArchiveEvidenceError(ValueError):
    """The archive could not be authenticated as an exact-attempt observation."""


def time_utc(value: object) -> datetime:
    """Parse an exact UTC timestamp from service metadata.

    Parameters
    ----------
    value
        Timestamp candidate returned by the service.

    Returns
    -------
    datetime
        Timezone-aware UTC instant.

    Raises
    ------
    ArchiveEvidenceError
        Missing, non-UTC or invalid timestamp.
    """
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)",
        value,
    ):
        raise ArchiveEvidenceError("the archive evidence is missing a UTC timestamp")
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise ArchiveEvidenceError("the archive evidence contains an invalid timestamp") from error


def completed_step(
    job: dict[str, Any], name: str, conclusions: tuple[str, ...], *, label: str
) -> dict[str, Any]:
    """Select a unique completed step with one of its admitted conclusions.

    Parameters
    ----------
    job
        Exact-attempt job observation containing its steps.
    name, conclusions
        Required unique step name and admitted completed outcomes.
    label
        Evidence-scope label for a refusal.

    Returns
    -------
    dict
        The uniquely identified completed step.
    """
    steps = [step for step in release_policy._api_rows(job, "steps") if step.get("name") == name]
    if (
        len(steps) != 1
        or steps[0].get("status") != "completed"
        or steps[0].get("conclusion") not in conclusions
    ):
        raise ArchiveEvidenceError(f"the {label} attempt did not complete the step {name!r}")
    return steps[0]


def attempt_job(
    base: str, run: dict[str, Any], token: str | None, *, name: str, label: str
) -> dict[str, Any]:
    """Read the complete exact-attempt job inventory and bind one named job.

    Parameters
    ----------
    base, run
        Fixed service run path and validated run metadata.
    token
        Optional read credential.
    name, label
        Exact expected job name and diagnostic label.

    Returns
    -------
    dict
        Completed job bound to the selected run and attempt.
    """
    attempt = run["run_attempt"]
    response = release_policy._api_get(f"{base}/attempts/{attempt}/jobs?per_page=100", token)
    jobs = release_policy._api_rows(response, "jobs")
    selected = [job for job in jobs if job.get("name") == name]
    total = response.get("total_count")
    if type(total) is not int or total != len(jobs) or len(selected) != 1:
        raise ArchiveEvidenceError(
            f"the exact attempt has no unique {label} job in a complete list"
        )
    job = selected[0]
    if (
        not release_policy.job_matches_run(job, run, run["head_sha"])
        or job["run_attempt"] != attempt
        or job.get("status") != "completed"
        or job.get("conclusion") != run["conclusion"]
    ):
        raise ArchiveEvidenceError(f"the {label} job does not match the selected completed attempt")
    return job


def artifact_metadata(
    base: str,
    run: dict[str, Any],
    token: str | None,
    *,
    name: str,
    repository: str,
    maximum: int,
    label: str,
    run_label: str,
) -> tuple[int, int, str, datetime]:
    """Bind a uniquely named bounded artifact to the exact main run.

    Parameters
    ----------
    base
        Fixed GitHub API path of the selected run.
    run
        Already validated completed run metadata.
    token
        Optional read credential.
    name
        Expected artifact name, including the run attempt.
    repository
        Exact expected owner/repository.
    maximum
        Bound on compressed archive bytes.
    label, run_label
        Stable human-readable evidence and run labels.

    Returns
    -------
    tuple
        Artifact ID, compressed byte length, SHA-256 label and creation time.
    """
    response = release_policy._api_get(f"{base}/artifacts?name={name}&per_page=100", token)
    artifacts = release_policy._api_rows(response, "artifacts")
    total = response.get("total_count")
    if type(total) is not int or total != 1 or len(artifacts) != 1:
        raise ArchiveEvidenceError(f"the exact attempt has no unique {label} archive")
    record = artifacts[0]
    artifact_id, size, digest = record.get("id"), record.get("size_in_bytes"), record.get("digest")
    if (
        record.get("name") != name
        or record.get("expired") is not False
        or type(artifact_id) is not int
        or artifact_id < 1
        or type(size) is not int
        or not 1 <= size <= maximum
        or not isinstance(digest, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ):
        raise ArchiveEvidenceError(f"GitHub supplied invalid or expired {label} archive metadata")
    repo_ids = []
    for field in ("repository", "head_repository"):
        repo = run.get(field)
        if (
            not isinstance(repo, dict)
            or repo.get("full_name") != repository
            or not release_policy._is_run_id(repo.get("id"))
        ):
            raise ArchiveEvidenceError(f"the {run_label} run has no valid repository identity")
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
        raise ArchiveEvidenceError(f"the {label} archive belongs to a different workflow run")
    return artifact_id, size, digest, time_utc(record.get("created_at"))


def read_members(
    path: Path,
    size: int,
    digest: str,
    *,
    maximum: int,
    members: dict[str, tuple[int, int]],
    file_error: str,
    count_error: str,
    member_error: str,
    unreadable_error: str,
) -> dict[str, bytes]:
    """Authenticate bounded regular ZIP members without extracting files.

    Parameters
    ----------
    path, size, digest
        Original ZIP and trusted service metadata.
    maximum
        Maximum compressed archive bytes.
    members
        Exact expected member names and inclusive uncompressed size bounds.
    file_error, count_error, member_error, unreadable_error
        Scope-specific diagnostics for invalid member census, member identity,
        and unreadable bytes.

    Returns
    -------
    dict
        Complete bounded bytes keyed by exact member name.
    """
    try:
        if not path.is_file():
            raise ArchiveEvidenceError(file_error)
        with path.open("rb") as stream:
            raw = stream.read(maximum + 1)
        if len(raw) != size or f"sha256:{hashlib.sha256(raw).hexdigest()}" != digest:
            raise ArchiveEvidenceError("the ZIP does not match the GitHub archive size and digest")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            if len(infos) != len(members):
                raise ArchiveEvidenceError(count_error)
            result = {}
            for info in infos:
                name = info.orig_filename
                bounds = members.get(name)
                if (
                    bounds is None
                    or name in result
                    or not bounds[0] <= info.file_size <= bounds[1]
                    or stat.S_IFMT(info.external_attr >> 16) not in {0, stat.S_IFREG}
                    or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                    or info.flag_bits & 1
                ):
                    raise ArchiveEvidenceError(member_error)
                with archive.open(info) as stream:
                    content = stream.read(bounds[1] + 1)
                if len(content) != info.file_size:
                    raise ArchiveEvidenceError(member_error)
                result[name] = content
            return result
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
        raise ArchiveEvidenceError(unreadable_error) from error
