"""Verify the original hosted Windows precision ZIP without extracting files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools import (
        findings_guard,
        hosted_archive,
        json_input,
        native_precision_evidence,
        release_policy,
    )
else:
    import findings_guard
    import hosted_archive
    import json_input
    import native_precision_evidence
    import release_policy

ArchiveEvidenceError = hosted_archive.ArchiveEvidenceError
REPOSITORY = findings_guard.REPOSITORY
WORKFLOW = release_policy.REQUIRED_WORKFLOWS["windows"]
JOB = "windows base layer (Python 3.12)"
NATIVE_STEP = "isolate native CPU precision controls"
COLLECT_STEP = "collect base layer (output captured)"
BASE_STEP = "run base layer (chunked, output captured)"
UPLOAD_STEP = "upload native precision evidence"
MAX_ARCHIVE = 4 * 1024 * 1024
MAX_LOG = 1024 * 1024
MEMBERS = {
    "receipt.json": (1, 32 * 1024),
    "capabilities.log": (0, MAX_LOG),
    "fp32.log": (0, MAX_LOG),
    "bf16.log": (0, MAX_LOG),
}
TERMINAL = ("success", "failure")
RECEIPT_FIELDS = {"schema", "commit", "tree", "capabilities", "probe", "controls", "verdict"}
ROW_FIELDS = {"status", "returncode", "log", "bytes", "sha256"}


def _tree(sha: str, token: str | None) -> str:
    record = release_policy._api_get(
        f"{release_policy.API_ROOT}/repos/{REPOSITORY}/git/commits/{sha}", token
    )
    tree = record.get("tree")
    tree_sha = tree.get("sha") if isinstance(tree, dict) else None
    if (
        record.get("sha") != sha
        or not isinstance(tree_sha, str)
        or not release_policy._SHA_PATTERN.fullmatch(tree_sha)
    ):
        raise ArchiveEvidenceError("GitHub did not return the exact commit tree")
    return tree_sha


def _window(step: dict[str, Any]) -> tuple[datetime, datetime]:
    start = hosted_archive.time_utc(step.get("started_at"))
    end = hosted_archive.time_utc(step.get("completed_at"))
    if end < start:
        raise ArchiveEvidenceError("the Windows attempt contains an invalid step window")
    return start, end


def _steps(job: dict[str, Any]) -> tuple[str, str, datetime, datetime]:
    """Prove the independent native and unchanged base-layer execution scopes."""
    native = hosted_archive.completed_step(job, NATIVE_STEP, TERMINAL, label="Windows")
    collect = hosted_archive.completed_step(job, COLLECT_STEP, TERMINAL, label="Windows")
    upload = hosted_archive.completed_step(job, UPLOAD_STEP, ("success",), label="Windows")
    _, native_end = _window(native)
    collect_start, collect_end = _window(collect)
    upload_start, upload_end = _window(upload)
    if collect_start < native_end:
        raise ArchiveEvidenceError("Windows base collection preceded the native observation")
    if collect["conclusion"] == "success":
        base = hosted_archive.completed_step(job, BASE_STEP, TERMINAL, label="Windows")
        base_start, base_end = _window(base)
        if base_start < collect_end or upload_start < base_end:
            raise ArchiveEvidenceError("Windows base execution or upload is out of order")
        base_status = "pass" if base["conclusion"] == "success" else "execution_failed"
    else:
        hosted_archive.completed_step(job, BASE_STEP, ("skipped",), label="Windows")
        if upload_start < collect_end:
            raise ArchiveEvidenceError("Windows evidence upload preceded failed collection")
        base_status = "collection_failed"
    native_status = "pass" if native["conclusion"] == "success" else "fail"
    if job["conclusion"] == "success" and (native_status != "pass" or base_status != "pass"):
        raise ArchiveEvidenceError("a successful Windows job has a failed native or base step")
    return native_status, base_status, upload_start, upload_end


def _control(row: object, raw: bytes, name: str) -> str:
    if not isinstance(row, dict) or row.keys() != ROW_FIELDS:
        raise ArchiveEvidenceError("native precision child evidence has an invalid shape")
    if (
        row["log"] != name
        or type(row["bytes"]) is not int
        or row["bytes"] != len(raw)
        or row["sha256"] != hashlib.sha256(raw).hexdigest()
    ):
        raise ArchiveEvidenceError("native precision child log does not match its receipt")
    status, code = row["status"], row["returncode"]
    if not isinstance(status, str):
        raise ArchiveEvidenceError("unknown native precision child outcome")
    if status in ("pass", "invalid_evidence"):
        if type(code) is not int or code != 0:
            raise ArchiveEvidenceError("native precision child disagrees with its exit status")
    elif status == "nonzero_exit":
        if type(code) is not int or code == 0:
            raise ArchiveEvidenceError("native precision child disagrees with its exit status")
    elif status in ("timeout", "launch_failed"):
        if code is not None:
            raise ArchiveEvidenceError("native precision child disagrees with its exit status")
    else:
        raise ArchiveEvidenceError("unknown native precision child outcome")
    return status


def _receipt(members: dict[str, bytes], sha: str, tree: str) -> dict[str, Any]:
    try:
        value = json_input.decode_json(members["receipt.json"])
    except (ValueError, RecursionError) as error:
        raise ArchiveEvidenceError("native precision receipt is unreadable") from error
    if (
        not isinstance(value, dict)
        or value.keys() != RECEIPT_FIELDS
        or type(value["schema"]) is not int
        or value["schema"] != 1
        or value["commit"] != sha
        or value["tree"] != tree
        or not isinstance(value["controls"], dict)
        or value["controls"].keys() != {"fp32", "bf16"}
    ):
        raise ArchiveEvidenceError(
            "native precision receipt does not bind the exact commit and tree"
        )
    probe = _control(value["probe"], members["capabilities.log"], "capabilities.log")
    if probe in ("pass", "invalid_evidence"):
        try:
            observed = native_precision_evidence.parse_capabilities(members["capabilities.log"])
        except ValueError:
            observed = None
        if (observed is not None) != (probe == "pass"):
            raise ArchiveEvidenceError("capability log disagrees with its admitted outcome")
        if observed is not None:
            try:
                asserted = native_precision_evidence.parse_capabilities(
                    json.dumps(value["capabilities"], allow_nan=False).encode("utf-8")
                )
            except (ValueError, TypeError) as error:
                raise ArchiveEvidenceError("receipt capability observation is invalid") from error
            if asserted != observed:
                raise ArchiveEvidenceError("receipt capability observation disagrees with its log")
    if probe != "pass" and value["capabilities"] is not None:
        raise ArchiveEvidenceError("unobserved capabilities must not be asserted")
    statuses = [probe]
    for label in ("fp32", "bf16"):
        name = f"{label}.log"
        status = _control(value["controls"][label], members[name], name)
        if status in ("pass", "invalid_evidence") and (
            native_precision_evidence.passing_summary(members[name]) != (status == "pass")
        ):
            raise ArchiveEvidenceError(
                "native precision control summary disagrees with its outcome"
            )
        statuses.append(status)
    if value["verdict"] != ("pass" if all(s == "pass" for s in statuses) else "fail"):
        raise ArchiveEvidenceError("native precision verdict disagrees with its child observations")
    return value


def read_archive(path: Path, sha: str, token: str | None) -> dict[str, Any]:
    """Authenticate the latest exact-commit Windows native precision observation.

    Parameters
    ----------
    path
        Original ZIP downloaded from the selected Actions run attempt.
    sha
        Complete candidate commit SHA whose Git tree will be checked.
    token
        Optional GitHub read credential.

    Returns
    -------
    dict
        Verified artifact identity, native controls, capability class, and
        separately observed base-layer and job outcomes. Integrity alone
        does not convert a measured failure into a pass.
    """
    if not release_policy._SHA_PATTERN.fullmatch(sha):
        raise ArchiveEvidenceError("use a complete lowercase Git commit SHA")
    run = release_policy.read_candidate_run(REPOSITORY, sha, WORKFLOW, token)
    if run is None or run["status"] != "completed" or run["conclusion"] not in TERMINAL:
        raise ArchiveEvidenceError("the latest exact-commit Windows attempt is unavailable")
    tree = _tree(sha, token)
    base = f"{release_policy.API_ROOT}/repos/{REPOSITORY}/actions/runs/{run['id']}"
    job = hosted_archive.attempt_job(base, run, token, name=JOB, label="Windows")
    native, base_status, upload_start, upload_end = _steps(job)
    artifact_id, size, digest, created = hosted_archive.artifact_metadata(
        base,
        run,
        token,
        name=f"windows-native-precision-py3.12-attempt{run['run_attempt']}",
        repository=REPOSITORY,
        maximum=MAX_ARCHIVE,
        label="native precision",
        run_label="Windows",
    )
    if not upload_start <= created <= upload_end:
        raise ArchiveEvidenceError("native precision artifact creation is outside its upload step")
    members = hosted_archive.read_members(
        path,
        size,
        digest,
        maximum=MAX_ARCHIVE,
        members=MEMBERS,
        file_error="the native precision ZIP must be a regular file",
        count_error="the ZIP must contain the four exact native precision members",
        member_error="the ZIP contains an unexpected or unbounded native precision member",
        unreadable_error="the native precision ZIP is unreadable",
    )
    receipt = _receipt(members, sha, tree)
    if receipt["verdict"] != native:
        raise ArchiveEvidenceError("native precision verdict disagrees with the exact Windows step")
    current = release_policy.read_candidate_run(REPOSITORY, sha, WORKFLOW, token)
    identity = ("id", "run_attempt", "head_sha", "status", "conclusion")
    if current is None or any(current.get(key) != run.get(key) for key in identity):
        raise ArchiveEvidenceError(
            "the latest exact-commit Windows attempt changed during verification"
        )
    return {
        "commit": sha,
        "tree": tree,
        "run_id": run["id"],
        "run_attempt": run["run_attempt"],
        "job_id": job["id"],
        "job_conclusion": job["conclusion"],
        "artifact_id": artifact_id,
        "archive_sha256": digest,
        "base_status": base_status,
        "receipt": receipt,
    }


def main(argv: list[str] | None = None) -> int:
    """Verify evidence without publishing or claiming unobserved hardware.

    Parameters
    ----------
    argv
        CLI arguments, or None to use process arguments.

    Returns
    -------
    int
        Zero for an authenticated passing native and base observation, one
        for an authenticated failure, two for unavailable or invalid evidence.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="full lowercase candidate commit SHA")
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="original ZIP from the latest exact Windows attempt",
    )
    args = parser.parse_args(argv)
    try:
        evidence = read_archive(
            args.archive, args.sha, os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        )
    except (ArchiveEvidenceError, release_policy.PolicyError) as error:
        print(f"hosted native precision: {error}", file=sys.stderr)
        return 2
    print(json.dumps(evidence, indent=2, allow_nan=False))
    return (
        0
        if (
            evidence["receipt"]["verdict"] == "pass"
            and evidence["base_status"] == "pass"
            and evidence["job_conclusion"] == "success"
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
