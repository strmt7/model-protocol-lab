"""Pure validation of the fixed ordinary native-precision control logs."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools import local_ci_checks as checks
else:
    import local_ci_checks as checks

SUMMARY_BYTES = 64 * 1024
FLAGS = ("avx2", "avx512_f", "avx512_bf16", "amx_bf16", "bf16", "sve_bf16")


def parse_capabilities(raw: bytes) -> dict[str, Any]:
    """Validate bounded capability-probe bytes and return the exact observation.

    Parameters
    ----------
    raw
        Complete combined output of the fixed capability child.

    Returns
    -------
    dict
        Reported architecture, Torch version, dispatch, oneDNN and flags.

    Raises
    ------
    ValueError
        Oversized, malformed or incorrectly typed capability evidence.
    """
    if len(raw) > SUMMARY_BYTES:
        raise ValueError("capability output exceeds the evidence bound")
    value = checks.json_object(raw)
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


def passing_summary(raw: bytes) -> bool:
    """Check the bounded final summary of one ordinary control.

    Parameters
    ----------
    raw
        Combined child log bytes.

    Returns
    -------
    bool
        True only for a reported single executed passing pytest case.
    """
    summary = raw[-SUMMARY_BYTES:].rstrip().split(b"\n")[-1]
    return (
        re.fullmatch(
            rb"(?:=+ )?1 passed(?:, [1-9][0-9]* warnings?)? in [0-9]+(?:\.[0-9]+)?s"
            rb"(?: \([0-9]+:[0-9]{2}:[0-9]{2}\))?(?: =+)?",
            summary,
        )
        is not None
    )
