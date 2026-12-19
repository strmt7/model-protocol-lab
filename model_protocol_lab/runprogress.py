"""Crash-safe progress journal for experiment runs (W4-3, RR-14b).

A ``run`` can take hours; before W4, a process that died mid-run
(host replacement, kill -9, OOM) lost every completed cell, because
the report pair is written only at the end. This module journals
observations to ``progress.jsonl`` inside the claimed output
directory as they complete, so ``run --resume`` can re-execute only
the missing cells.

Journal format (one canonical-JSON object per line):

* header — ``{"header": {...}}`` binding the run's identity:
  the progress schema, the package version, and the configuration
  digest (audit adjudication D-3). The budget cap is deliberately
  NOT part of the identity: the resuming invocation's cap governs,
  enforced by the same full-run preflight bound as a fresh run.
* records — ``{"stage", "candidate", "observation",
  "cell_sha256"}``; the hash chains over the previous line's hash
  and the record body, with the header line's hash as genesis, so
  a tampered or reordered middle line breaks verification.
* footer — ``{"footer": {"complete": true, ...}}``, written once
  the report pair is saved.

Verification on load is total and refuses by fixed code:
``resume_configuration_mismatch`` (schema, package version or
digest differs), ``resume_progress_corrupt`` (chain break, bad
record shape, records after a terminal observation, a record
after the footer), ``resume_stage_order_violation`` (held-out
records ahead of a complete search stage — an order no real run
can produce). A final record without its LF terminator is dropped,
counted in ``torn_lines``, and re-executed. Each open writer holds
the journal lock until it closes.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any, BinaryIO, Literal, cast

from .core import (
    AdmissionError,
    Format,
    InternalInvariantError,
    Observation,
    ResumeIdentityError,
    RunStatus,
    Split,
)

PROGRESS_SCHEMA = "mpl-progress-1"
PROGRESS_FILENAME = "progress.jsonl"

# Per-line read cap (movement review 2026-12-16): genuine journal
# lines are plan-bounded observation records; the serving sibling
# caps its whole artifact read at the same order of magnitude. A
# line past the cap is corrupt, and the reader never materialises
# more than the cap plus one byte of it.
_MAX_PROGRESS_LINE_BYTES = 16 * 1024 * 1024

_RECORD_FIELDS = frozenset(
    {
        "candidate",
        "fixture",
        "input_ids",
        "output_ids",
        "answer",
        "exact_match",
        "boundary_found",
        "boundary_text_match",
        "raw_reason",
        "error",
        "status",
        "input_text",
    }
)
_STATUSES = frozenset({"completed", "cancelled", "failed"})


def _canonical(payload: Any) -> str:
    """The journal's canonical JSON form (sorted keys, compact, ASCII)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _chain_hash(previous: str, body: dict[str, Any]) -> str:
    """Hash one record body onto the chain head."""
    return hashlib.sha256((previous + _canonical(body)).encode("utf-8")).hexdigest()


@contextlib.contextmanager
def _claim_windows_output(directory: Path) -> Iterator[None]:
    if sys.platform != "win32":
        raise OSError("Windows mutex is unavailable")
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    resolved = directory.resolve(strict=True)
    identity = resolved.stat()
    if identity.st_ino:
        # A long-path spelling or junction can alias the same directory.
        key = f"{identity.st_dev}:{identity.st_ino}"
    else:
        key = os.path.normcase(os.fspath(resolved))
        if key.startswith("\\\\?\\unc\\"):
            key = "\\\\" + key.removeprefix("\\\\?\\unc\\")
        else:
            key = key.removeprefix("\\\\?\\")
    name = "Global\\model-protocol-lab-" + hashlib.sha256(os.fsencode(key)).hexdigest()
    # Creating the named object is atomic. Its handle lifetime also excludes
    # a second claim in the same thread, where mutex ownership is recursive.
    ctypes.set_last_error(0)
    mutex = kernel.CreateMutexW(None, False, name)
    error = ctypes.get_last_error()
    if not mutex:
        raise ctypes.WinError(error)
    try:
        if error == 183:  # ERROR_ALREADY_EXISTS
            raise ResumeIdentityError("resume_in_progress")
        if not os.path.samestat(directory.stat(), identity):
            raise ResumeIdentityError("resume_progress_corrupt")
        yield
    finally:
        kernel.CloseHandle(mutex)


@contextlib.contextmanager
def _claim_output(directory: Path) -> Iterator[None]:
    """Claim the output before opening its journal, including cleanup."""
    if sys.platform == "win32":
        with _claim_windows_output(directory):
            yield
        return

    import fcntl

    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
                raise ResumeIdentityError("resume_in_progress") from None
            raise
        if not os.path.samestat(directory.stat(), os.fstat(descriptor)):
            raise ResumeIdentityError("resume_progress_corrupt")
        yield
    finally:
        os.close(descriptor)


class LoadedProgress:
    """A verified journal: reusable observations plus resume state."""

    def __init__(
        self,
        *,
        observations: dict[tuple[str, str, str], Observation],
        footer: dict[str, Any] | None,
        torn_lines: int,
        valid_bytes: int,
        last_hash: str,
        used_legacy_digest: bool = False,
    ) -> None:
        """Init."""
        self.observations = observations
        self.footer = footer
        self.torn_lines = torn_lines
        self.valid_bytes = valid_bytes
        self.last_hash = last_hash
        self.used_legacy_digest = used_legacy_digest


class ProgressSink:
    """Append-only journal writer (flush + fsync per line).

    Mirrors the serving stack's RecordSink discipline: a record is
    durable before the run moves on, so a kill between cells loses
    at most the cell in flight.
    """

    def __init__(self, path: Path, *, mode: Literal["xb", "r+b"]) -> None:
        """Open one byte stream and claim it for writing."""
        self._path = path
        self._created = mode == "xb"
        self._last_hash: str | None = None
        self._records = 0
        if path.parent.is_symlink():
            raise AdmissionError("resume_progress_corrupt")
        with contextlib.ExitStack() as resources:
            resources.enter_context(_claim_output(path.parent))
            if mode == "r+b":
                if (path.parent / "results.json").exists():
                    raise ResumeIdentityError("resume_already_complete")
                if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                    raise AdmissionError("resume_progress_corrupt")
            self._handle = resources.enter_context(path.open(mode))
            self._resources = resources.pop_all()

    @classmethod
    def create(cls, path: Path, *, header: dict[str, Any]) -> ProgressSink:
        """Claim and create a fresh journal with a synced identity header.

        Parameters
        ----------
        path
            New journal file within an available output directory.
        header
            JSON-compatible identity record for the run configuration.

        Returns
        -------
        ProgressSink
            Open writer that owns the output directory claim.

        Raises
        ------
        ValueError
            The destination directory is inadmissible or already claimed.
        OSError
            The new file cannot be created or its header cannot be synced.
        """
        sink = cls(path, mode="xb")
        try:
            line = _canonical({"header": dict(header)})
            sink._write_raw(line)
        except BaseException:
            with contextlib.suppress(OSError):
                sink.close(discard_empty=True)
            raise
        sink._last_hash = hashlib.sha256(line.encode("utf-8")).hexdigest()
        return sink

    @classmethod
    def claim_resume(cls, path: Path) -> ProgressSink:
        """Claim an exclusive writer for an interrupted progress journal.

        Parameters
        ----------
        path
            Existing journal path to resume.

        Returns
        -------
        ProgressSink
            Exclusive writer opened for recovery. Call recover after constructing
            the expected backend and configuration identity; completed outputs and
            invalid journal paths are refused.
        """
        return cls(path, mode="r+b")

    def recover(
        self,
        *,
        expected_digest: str,
        expected_package_version: str,
        formats: tuple[Format, ...],
        split: Split,
        legacy_digest: str | None = None,
    ) -> LoadedProgress:
        """Recover the verified journal prefix while holding the output claim.

        Parameters
        ----------
        expected_digest
            Digest of the current run's measurement configuration.
        expected_package_version
            Package version required by the journal header.
        formats
            Candidates in the current run's search order.
        split
            Current run's search and held-out fixtures.
        legacy_digest
            Optional compatible digest for an older configuration encoding.

        Returns
        -------
        LoadedProgress
            Validated observations and position after the last complete record.
            This call truncates a torn tail and initializes the append position.

        Raises
        ------
        ValueError
            The journal is already initialized, complete, corrupt, or mismatched.
        """
        if self._last_hash is not None:
            raise InternalInvariantError("progress_journal_initialized")
        self._handle.seek(0)
        loaded = _read_progress(
            self._handle,
            expected_digest=expected_digest,
            expected_package_version=expected_package_version,
            formats=formats,
            split=split,
            legacy_digest=legacy_digest,
        )
        if loaded.footer is not None:
            raise ResumeIdentityError("resume_already_complete")
        self._handle.seek(loaded.valid_bytes)
        if loaded.torn_lines:
            self._handle.truncate()
        self._last_hash = loaded.last_hash
        self._records = len(loaded.observations)
        return loaded

    @property
    def records_written(self) -> int:
        """Expose the retained journal observation count.

        Returns
        -------
        int
            Number of journal observations, including any recovered prefix.
        """
        return self._records

    def _write_raw(self, line: str) -> None:
        """Append one UTF-8 line and sync it to disk before returning."""
        self._handle.write((line + "\n").encode("utf-8"))
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def append(self, stage: str, candidate: str, observation: Observation) -> None:
        """Hash-chain and sync one freshly produced observation.

        Parameters
        ----------
        stage
            Stage identifier, ``search`` or ``held_out``.
        candidate
            Name of the format used for this observation.
        observation
            Retained measurement and status for the attempted fixture.

        Raises
        ------
        ValueError
            The writer is closed or its chain is uninitialized.
        """
        if self._handle.closed:
            raise InternalInvariantError("progress_journal_closed")
        if self._last_hash is None:
            raise InternalInvariantError("progress_journal_uninitialized")
        body = {
            "stage": stage,
            "candidate": candidate,
            "observation": asdict(observation),
        }
        digest = _chain_hash(self._last_hash, body)
        self._write_raw(_canonical({**body, "cell_sha256": digest}))
        self._last_hash = digest
        self._records += 1

    def finalize(self, summary: dict[str, Any]) -> None:
        """Sync ``summary`` in the completion footer and close the open writer."""
        if not self._handle.closed:
            if self._last_hash is None:
                raise InternalInvariantError("progress_journal_uninitialized")
            self._write_raw(_canonical({"footer": {"complete": True, **summary}}))
            self.close()

    def close(self, *, discard_empty: bool = False) -> None:
        """Release the claim and discard a new cell-free journal if ``discard_empty`` is set."""
        if not self._handle.closed:
            try:
                if discard_empty and self._created and self._records == 0:
                    self._handle.close()
                    # A separate reader can delay deletion on Windows. The
                    # original header then remains available for a later resume.
                    with contextlib.suppress(OSError):
                        self._path.unlink(missing_ok=True)
            finally:
                self._resources.close()


def _reconstruct_observation(payload: Any) -> Observation:
    """Rebuild one Observation from its journal dict, strictly."""
    if type(payload) is not dict or frozenset(payload) != _RECORD_FIELDS:
        raise AdmissionError("resume_progress_corrupt")
    for field in ("input_ids", "output_ids"):
        ids = payload[field]
        if type(ids) is not list or any(type(t) is not int or t < 0 for t in ids):
            raise AdmissionError("resume_progress_corrupt")
    if (
        type(payload["candidate"]) is not str
        or type(payload["fixture"]) is not str
        or type(payload["answer"]) is not str
        or type(payload["exact_match"]) is not bool
        or type(payload["boundary_found"]) is not bool
        or not (
            payload["boundary_text_match"] is None or type(payload["boundary_text_match"]) is bool
        )
        or not (payload["raw_reason"] is None or type(payload["raw_reason"]) is str)
        or not (payload["error"] is None or type(payload["error"]) is str)
        or type(payload["status"]) is not str
        or payload["status"] not in _STATUSES
        or type(payload["input_text"]) is not str
    ):
        raise AdmissionError("resume_progress_corrupt")
    return Observation(
        candidate=payload["candidate"],
        fixture=payload["fixture"],
        input_ids=tuple(payload["input_ids"]),
        output_ids=tuple(payload["output_ids"]),
        answer=payload["answer"],
        exact_match=payload["exact_match"],
        boundary_found=payload["boundary_found"],
        boundary_text_match=payload["boundary_text_match"],
        raw_reason=payload["raw_reason"],
        error=payload["error"],
        # The guard chain above has verified the status is a str
        # in _STATUSES; the cast records that validation for the
        # type checker.
        status=cast(RunStatus, payload["status"]),
        input_text=payload["input_text"],
    )


def _read_progress(
    handle: BinaryIO,
    *,
    expected_digest: str,
    expected_package_version: str,
    formats: tuple[Format, ...],
    split: Split,
    legacy_digest: str | None = None,
) -> LoadedProgress:
    """Read and fully verify a journal before any cell is reused.

    The expected plan is derived from ``formats``/``split`` (whose
    content the configuration digest binds), never from the file:
    search records must form an exact prefix of the plan order,
    and held-out records may appear only after a complete,
    all-completed search stage. A caller may also supply the digest
    it computes for a legacy diagnostic configuration of the same plan.
    """
    header_line = handle.readline(_MAX_PROGRESS_LINE_BYTES + 1)
    if len(header_line) > _MAX_PROGRESS_LINE_BYTES or not header_line.endswith(b"\n"):
        raise AdmissionError("resume_progress_corrupt")
    try:
        first = json.loads(header_line)
    except (ValueError, UnicodeDecodeError):
        raise AdmissionError("resume_progress_corrupt") from None
    if type(first) is not dict or frozenset(first) != {"header"}:
        raise AdmissionError("resume_progress_corrupt")
    header = first["header"]
    if type(header) is not dict or header.get("schema") != PROGRESS_SCHEMA:
        raise AdmissionError("resume_configuration_mismatch")
    if header.get("package_version") != expected_package_version:
        raise ResumeIdentityError("resume_configuration_mismatch")
    actual_digest = header.get("configuration_digest")
    used_legacy_digest = (
        actual_digest != expected_digest
        and legacy_digest is not None
        and actual_digest == legacy_digest
    )
    if actual_digest != expected_digest and not used_legacy_digest:
        raise ResumeIdentityError("resume_configuration_mismatch")

    search_plan = [(fmt.name, case.id) for fmt in formats for case in split.search]
    held_out_ids = [case.id for case in split.held_out]
    candidate_names = {fmt.name for fmt in formats}
    observations: dict[tuple[str, str, str], Observation] = {}
    last_hash = hashlib.sha256(header_line[:-1]).hexdigest()
    valid_bytes = len(header_line)
    torn_lines = 0
    footer: dict[str, Any] | None = None
    search_index = 0
    held_candidate: str | None = None
    held_index = 0
    search_terminal = False

    while True:
        raw_line = handle.readline(_MAX_PROGRESS_LINE_BYTES + 1)
        if not raw_line:
            break
        if len(raw_line) > _MAX_PROGRESS_LINE_BYTES:
            raise AdmissionError("resume_progress_corrupt")
        if footer is not None:
            raise AdmissionError("resume_progress_corrupt")
        if not raw_line.endswith(b"\n"):
            torn_lines = 1
            break
        try:
            entry = json.loads(raw_line)
        except (ValueError, UnicodeDecodeError):
            raise AdmissionError("resume_progress_corrupt") from None
        if type(entry) is dict and frozenset(entry) == {"footer"}:
            if type(entry["footer"]) is not dict:
                raise AdmissionError("resume_progress_corrupt")
            if entry["footer"].get("complete") is not True:
                raise AdmissionError("resume_progress_corrupt")
            footer = entry["footer"]
            valid_bytes += len(raw_line)
            continue
        if (
            type(entry) is not dict
            or frozenset(entry) != {"stage", "candidate", "observation", "cell_sha256"}
            or entry["cell_sha256"]
            != _chain_hash(
                last_hash,
                {
                    "stage": entry["stage"],
                    "candidate": entry["candidate"],
                    "observation": entry["observation"],
                },
            )
        ):
            raise AdmissionError("resume_progress_corrupt")
        stage = entry["stage"]
        candidate = entry["candidate"]
        observation = _reconstruct_observation(entry["observation"])
        if observation.candidate != candidate:
            raise AdmissionError("resume_progress_corrupt")
        if search_terminal:
            raise AdmissionError("resume_progress_corrupt")
        if stage == "search":
            if search_index >= len(search_plan) or search_plan[search_index] != (
                candidate,
                observation.fixture,
            ):
                raise AdmissionError("resume_progress_corrupt")
            search_index += 1
            if observation.status != "completed":
                search_terminal = True
        elif stage == "held_out":
            if search_index != len(search_plan):
                raise AdmissionError("resume_stage_order_violation")
            if candidate not in candidate_names:
                raise AdmissionError("resume_progress_corrupt")
            if held_candidate is None:
                held_candidate = candidate
            if candidate != held_candidate:
                raise AdmissionError("resume_progress_corrupt")
            if held_index >= len(held_out_ids) or held_out_ids[held_index] != (observation.fixture):
                raise AdmissionError("resume_progress_corrupt")
            held_index += 1
            if observation.status != "completed":
                search_terminal = True
        else:
            raise AdmissionError("resume_progress_corrupt")
        key = (stage, candidate, observation.fixture)
        if key in observations:
            raise AdmissionError("resume_progress_corrupt")
        observations[key] = observation
        last_hash = entry["cell_sha256"]
        valid_bytes += len(raw_line)

    return LoadedProgress(
        observations=observations,
        footer=footer,
        torn_lines=torn_lines,
        valid_bytes=valid_bytes,
        last_hash=last_hash,
        used_legacy_digest=used_legacy_digest,
    )


def load_progress(
    path: Path,
    *,
    expected_digest: str,
    expected_package_version: str,
    formats: tuple[Format, ...],
    split: Split,
    legacy_digest: str | None = None,
) -> LoadedProgress:
    """Inspect and validate an on-disk progress journal using a read-only handle.

    Parameters
    ----------
    path
        Existing journal file.
    expected_digest
        Digest of the run's measurement configuration.
    expected_package_version
        Package version required by the header.
    formats
        Candidate definitions in search order.
    split
        Search and held-out fixtures bound to the run.
    legacy_digest
        Optional compatible digest for an older configuration encoding.

    Returns
    -------
    LoadedProgress
        Observations from the valid prefix, its extent, and any completion footer.

    Raises
    ------
    ValueError
        The journal is corrupt or fails identity or fixture validation.
    OSError
        The file cannot be opened or read.
    """
    with Path(path).open("rb") as handle:
        return _read_progress(
            handle,
            expected_digest=expected_digest,
            expected_package_version=expected_package_version,
            formats=formats,
            split=split,
            legacy_digest=legacy_digest,
        )
