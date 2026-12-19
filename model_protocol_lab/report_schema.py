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

#: Byte cap for stored ``results.json`` inputs read by report consumers.
MAX_RESULTS_BYTES = 32 * 1024 * 1024

#: Nesting-depth budget for stored report payloads. Producer payloads
#: nest about ten levels; the budget sits far above that and far
#: below every recursive consumer's stack limit (BH17-17: the JSON
#: parser admits ~5000 levels, while the recompute validators behind
#: it blew up near depth 499).
MAX_REPORT_DEPTH = 100


def exceeds_depth(value: Any, limit: int) -> bool:
    """Whether ``value`` nests containers deeper than ``limit``.

    Iterative (explicit stack), so the check itself is safe on
    arbitrarily deep input. Depth counts container nesting: a
    scalar has depth 0, a flat list/dict depth 1.
    """
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if type(node) is dict:
            if depth + 1 > limit:
                return True
            stack.extend((item, depth + 1) for item in node.values())
        elif type(node) in (list, tuple):
            if depth + 1 > limit:
                return True
            stack.extend((item, depth + 1) for item in node)
    return False


#: Observation bound for the differential stop-semantics entry. The bound is
#: far below DoS territory: each observation costs one full
#: ``diff_backends`` emulation (~2-3 s worst case per stop text at
#: ``MAX_OUTPUT_IDS``), so a hostile report with millions of observations
#: would otherwise burn open-ended hours. Over-count input degrades by
#: omission, never by exception: the first 512 observations are processed
#: in input order and the output records ``observations_truncated: true``
#: plus the offered count.
MAX_DIVERGENCE_OBSERVATIONS = 512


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


def _recomputed_equal(stored: Any, expected: Any) -> bool:
    """Type-strict equality for validator recompute comparisons.

    Bare ``==`` lets a JSON ``true`` validate as the integer 1 (bool
    is an int subclass), so an equality-compared count or version in
    a hostile payload could slip past a recompute check in the wrong
    type. Every scalar must match in type AND value, on either side:
    the pre-fix fallthrough admitted a stored ``False`` against an
    expected float ``0.0`` (and a stored int against an expected
    float) because only the bool and int branches gated the type
    (RR-04). The float branch now gates too, and the fallthrough is
    type-exact. Dicts and lists recurse. (Number unification across
    the int/float spelling applies to JSON Schema enum membership
    — SA-05 — not to these recompute validators, whose contract is
    exactness against this package's own producers; cycle 227 pins
    a stored ``0.0`` against a recomputed int ``0`` as a rejection.)
    """
    # Iterative (BH17-17): the recursive form spent ~2 stack frames
    # per nesting level and raised RecursionError near depth 499 on
    # payloads the JSON parser admits; an explicit stack of
    # (stored, expected) pairs keeps the comparison total over
    # depth while preserving the type-strict scalar semantics.
    stack: list[tuple[Any, Any]] = [(stored, expected)]
    while stack:
        got, want = stack.pop()
        if type(want) is bool:
            if not (type(got) is bool and got == want):
                return False
        elif type(want) is int:
            if not (type(got) is int and got == want):
                return False
        elif type(want) is float:
            if not (type(got) is float and got == want):
                return False
        elif type(want) is dict:
            if type(got) is not dict or got.keys() != want.keys():
                return False
            stack.extend((got[key], value) for key, value in want.items())
        elif type(want) is list:
            if type(got) is not list or len(got) != len(want):
                return False
            stack.extend(zip(got, want, strict=True))
        elif not (type(got) is type(want) and bool(got == want)):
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
