"""Shared structural checks for stored experiment reports."""

from collections.abc import Mapping
from typing import Any, Literal

FORWARD_WORK_SCHEMA = "model-protocol-lab.forward-work.v1"
CACHED_FORWARD_WORK_SCHEMA = "model-protocol-lab.forward-work.v2"
FORWARD_WORK_SCOPE = "primary_cpu_backend"
FORWARD_PHASES = frozenset({"search", "held_out", "diagnostics"})
_COMMON_FORWARD_KINDS = frozenset({"prefill", "batch_prefill", "healing", "scoring"})
_SCHEMA_FORWARD_KINDS = {
    FORWARD_WORK_SCHEMA: _COMMON_FORWARD_KINDS | {"context_rebuild", "batch_context_rebuild"},
    CACHED_FORWARD_WORK_SCHEMA: _COMMON_FORWARD_KINDS | {"decode", "batch_decode"},
}
_FORWARD_COUNTS = frozenset(
    {"submitted_calls", "submitted_positions", "returned_calls", "returned_positions"}
)


def _float_convertible(value: int) -> bool:
    """Check whether an integer can enter floating-point report arithmetic.

    Parameters
    ----------
    value
        Integer admitted by the caller's type check.

    Returns
    -------
    bool
        True when converting the integer to a float stays within range.
    """
    try:
        float(value)
    except OverflowError:
        return False
    return True


def valid_forward_work(work: Any) -> bool:
    """Validate a primary CPU forward-work receipt.

    Parameters
    ----------
    work
        JSON object with a schema identifying the generation policy and a
        mapping of operation counts for each execution phase.

    Returns
    -------
    bool
        True when all phases use the schema's permitted operations and
        consistently account for submitted and returned forwards.
    """
    if (
        type(work) is not dict
        or work.keys() != FORWARD_PHASES | {"schema", "scope"}
        or type(work["schema"]) is not str
        or work["schema"] not in _SCHEMA_FORWARD_KINDS
        or type(work["scope"]) is not str
        or work["scope"] != FORWARD_WORK_SCOPE
    ):
        return False
    allowed_kinds = _SCHEMA_FORWARD_KINDS[work["schema"]]
    for phase in FORWARD_PHASES:
        section = work[phase]
        if type(section) is not dict or not section.keys() <= allowed_kinds:
            return False
        for kind, counts in section.items():
            if (
                type(counts) is not dict
                or counts.keys() != _FORWARD_COUNTS
                or any(type(value) is not int or value < 0 for value in counts.values())
            ):
                return False
            sent, returned = counts["submitted_calls"], counts["returned_calls"]
            sent_positions, returned_positions = (
                counts["submitted_positions"],
                counts["returned_positions"],
            )
            if (
                sent == 0
                or returned > sent
                or returned_positions < returned
                or sent_positions - returned_positions < sent - returned
                or (returned == 0 and returned_positions != 0)
                or (returned == sent and returned_positions != sent_positions)
                or (kind == "decode" and (sent_positions, returned_positions) != (sent, returned))
            ):
                return False
    return True


def uses_request_cache(budget: Any) -> bool:
    """Return whether a report's budget declares the request-local cache policy.

    Parameters
    ----------
    budget
        Report budget, typically checked by the report reader.

    Returns
    -------
    bool
        True when the forward-work schema identifies cached decoding.
        Legacy reports and absent budgets default to full-prefix decoding.
    """
    work = budget.get("forward_work") if type(budget) is dict else None
    return type(work) is dict and work.get("schema") == CACHED_FORWARD_WORK_SCHEMA


def valid_forward_position_caps(caps: Any, work: Any) -> bool:
    """Return whether the recorded caps agree with submitted forward work.

    Parameters
    ----------
    caps
        Report object containing per-phase limits, submitted positions, and
        request-refusal counts.
    work
        Report object containing the primary CPU backend's phase counters.

    Returns
    -------
    bool
        True when all capped phases match ``work`` and fit their limits.
        Malformed, empty, or inconsistent cap receipts return False.
    """
    if type(caps) is not dict or not caps or not caps.keys() <= FORWARD_PHASES:
        return False
    if not valid_forward_work(work):
        return False
    for phase, receipt in caps.items():
        if (
            type(receipt) is not dict
            or receipt.keys() != {"limit", "submitted_positions", "refused_requests"}
            or any(type(value) is not int or value < 0 for value in receipt.values())
        ):
            return False
        submitted = sum(row["submitted_positions"] for row in work[phase].values())
        if receipt["submitted_positions"] != submitted or submitted > receipt["limit"]:
            return False
    return True


def invalid_forward_budget_field(
    budget: Any,
) -> Literal["forward_work", "forward_position_caps"] | None:
    """Locate the first invalid optional CPU budget receipt.

    Parameters
    ----------
    budget
        Stored budget, which may omit either or both CPU receipt fields.

    Returns
    -------
    Literal["forward_work", "forward_position_caps"] | None
        The invalid field, checking work before caps. None covers valid
        receipts, absent fields, and a value outside the budget object shape.
    """
    if type(budget) is not dict:
        return None
    if "forward_work" in budget and not valid_forward_work(budget["forward_work"]):
        return "forward_work"
    if "forward_position_caps" in budget and not valid_forward_position_caps(
        budget["forward_position_caps"], budget.get("forward_work")
    ):
        return "forward_position_caps"
    return None


def supports_report_schema(report: Mapping[str, Any]) -> bool:
    """Check whether a report declares a supported schema version.

    Parameters
    ----------
    report
        Report mapping to inspect.

    Returns
    -------
    bool
        Whether the report is unstamped or declares exact integer schema version
        1.
    """
    version = report.get("schema_version", 1)
    return type(version) is int and version == 1


def valid_attempted_count(summary: Mapping[str, Any], planned: int, passes: int) -> bool:
    """Check the summary's optional attempted count against planned and passed cells.

    Parameters
    ----------
    summary
        Result summary with optional ``attempted`` and ``aggregate_eligible`` fields.
    planned
        Number of fixtures in the evaluation plan.
    passes
        Number of fixtures meeting the relevant success criterion.

    Returns
    -------
    bool
        True for legacy summaries or counts between ``passes`` and ``planned``.
        An aggregate-eligible summary must show every planned fixture attempted.
    """
    if "attempted" not in summary:
        return True
    attempted = summary["attempted"]
    return (
        type(attempted) is int
        and passes <= attempted <= planned
        and (summary.get("aggregate_eligible") is not True or attempted == planned)
    )
