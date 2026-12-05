#!/usr/bin/env python3
"""Capture ordinary CPU precision controls without losing a native-crash verdict.

The Windows portable job runs this before its unchanged full base layer.
A contributor diagnosing a runner can also execute the same fixed controls
from a clean checkout, with the hash-pinned dev-hf environment installed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import local_ci_checks as checks
    from .local_ci import SourceError, _environment, source_identity
else:
    import local_ci_checks as checks
    from local_ci import SourceError, _environment, source_identity

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_SECONDS = 120
SUMMARY_BYTES = 64 * 1024
FLAGS = ("avx2", "avx512_f", "avx512_bf16", "amx_bf16", "bf16", "sve_bf16")
PROBE = """
import json
import sys
import torch
capabilities = torch.cpu.get_capabilities()
print(json.dumps({
    "architecture": capabilities.get("architecture"),
    "torch": str(torch.__version__),
    "torch_dispatch": torch.backends.cpu.get_cpu_capability(),
    "onednn": torch.backends.mkldnn.is_available(),
    "flags": {flag: capabilities.get(flag) for flag in sys.argv[1:]},
}, sort_keys=True))
"""
CONTROLS = (
    ("fp32", "test_default_is_float32_and_fingerprint_stable"),
    ("bf16", "test_bf16_fingerprint_differs_and_params_are_bf16"),
)
TEST_CLASS = "tests/test_cycle198_precision.py::TestBackendDtype::"


def run_child(args: list[str], log: Path, timeout: float = TIMEOUT_SECONDS) -> dict[str, Any]:
    """Run a fixed Python child and preserve its output even on abnormal exit.

    Parameters
    ----------
    args
        Arguments for the current Python interpreter, not shell commands.
    log
        New log path in the external evidence directory.
    timeout
        Maximum child runtime in seconds.

    Returns
    -------
    dict
        Process outcome, exact return code when available, byte count and
        SHA-256 of the persisted combined output.
    """
    code = None
    with tempfile.TemporaryDirectory(dir=log.parent) as work, log.open("xb") as stream:
        directory = Path(work)
        (directory / "tmp").mkdir()
        (directory / "cache").mkdir()
        try:
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", *args],
                cwd=ROOT,
                env=_environment(ROOT, directory),
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            code = result.returncode
            status = "completed" if code == 0 else "nonzero_exit"
        except subprocess.TimeoutExpired:
            status = "timeout"
        except OSError:
            status = "launch_failed"
    return {
        "status": status,
        "returncode": code,
        "log": log.name,
        "bytes": log.stat().st_size,
        "sha256": checks.sha256(log),
    }


def read_tail(log: Path) -> bytes:
    """Read at most SUMMARY_BYTES from the end of an already retained log."""
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - SUMMARY_BYTES))
        return stream.read(SUMMARY_BYTES)


def capability_observation(log: Path) -> dict[str, Any]:
    """Validate the complete, bounded CPU capability observation.

    Parameters
    ----------
    log
        Output of the fixed capability child.

    Returns
    -------
    dict
        Reported architecture, Torch version and CPU capability flags.

    Raises
    ------
    ValueError
        The output is oversized, malformed or lacks the declared fields.
    """
    if log.stat().st_size > SUMMARY_BYTES:
        raise ValueError("capability output exceeds the evidence bound")
    value = checks.json_object(log.read_bytes())
    if set(value) != {"architecture", "torch", "torch_dispatch", "onednn", "flags"}:
        raise ValueError("invalid capability fields")
    if any(
        not isinstance(value[key], str) or not value[key]
        for key in ("architecture", "torch", "torch_dispatch")
    ):
        raise ValueError("invalid capability labels")
    if type(value["onednn"]) is not bool:
        raise ValueError("invalid oneDNN observation")
    flags = value["flags"]
    if not isinstance(flags, dict) or set(flags) != set(FLAGS):
        raise ValueError("invalid capability flags")
    if any(flag is not None and type(flag) is not bool for flag in flags.values()):
        raise ValueError("invalid capability flag value")
    return value


def control_passed(log: Path) -> bool:
    """Return true only for a reported single executed, passing pytest case."""
    summary = read_tail(log).rstrip().split(b"\n")[-1]
    return (
        re.fullmatch(
            rb"(?:=+ )?1 passed(?:, [1-9][0-9]* warnings?)? in [0-9]+(?:\.[0-9]+)?s"
            rb"(?: \([0-9]+:[0-9]{2}:[0-9]{2}\))?(?: =+)?",
            summary,
        )
        is not None
    )


def qualify(output: Path) -> dict[str, Any]:
    """Collect the capability probe and both independent precision controls.

    Parameters
    ----------
    output
        Newly created external directory for the three combined logs.

    Returns
    -------
    dict
        Capability observation and separate process outcomes. The overall
        verdict requires a valid observation and both executed controls.
    """
    probe_log = output / "capabilities.log"
    probe = run_child(["-c", PROBE, *FLAGS], probe_log)
    capabilities = None
    if probe["status"] == "completed":
        try:
            capabilities = capability_observation(probe_log)
        except ValueError:
            probe["status"] = "invalid_evidence"
        else:
            probe["status"] = "pass"

    controls = {}
    for label, method in CONTROLS:
        log = output / f"{label}.log"
        result = run_child(
            [
                "-m",
                "pytest",
                "-q",
                "-rf",
                "--color=no",
                "-p",
                "no:cacheprovider",
                TEST_CLASS + method,
            ],
            log,
        )
        if result["status"] == "completed":
            result["status"] = "pass" if control_passed(log) else "invalid_evidence"
        controls[label] = result

    return {
        "capabilities": capabilities,
        "probe": probe,
        "controls": controls,
        "verdict": "pass"
        if probe["status"] == "pass" and all(row["status"] == "pass" for row in controls.values())
        else "fail",
    }


def main(argv: list[str] | None = None) -> int:
    """Bind the native controls to a clean commit and write their evidence.

    Parameters
    ----------
    argv
        CLI arguments, or None to use the process arguments.

    Returns
    -------
    int
        Zero only when the probe and both controls pass on the requested
        unchanged source commit; one on an evidence or execution failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="exact clean checkout commit")
    parser.add_argument(
        "--output", required=True, type=Path, help="new directory outside the checkout"
    )
    args = parser.parse_args(argv)
    try:
        tree = source_identity(ROOT, args.commit)
        output = args.output.resolve()
        if output.is_relative_to(ROOT):
            raise ValueError("output must be outside the checkout")
        output.mkdir()
        receipt = qualify(output)
        if source_identity(ROOT, args.commit) != tree:
            raise ValueError("source tree changed during qualification")
        receipt.update({"schema": 1, "commit": args.commit, "tree": tree})
        temporary = output / "receipt.tmp"
        temporary.write_text(
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(output / "receipt.json")
        print(json.dumps(receipt, sort_keys=True, allow_nan=False))
        return 0 if receipt["verdict"] == "pass" else 1
    except (OSError, SourceError, ValueError) as error:
        print(f"native precision check: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
