"""Measure how reframing frozen history changes search-fixture responses.

The own and foreign arms vary the framing of six scripted history messages.
Each uses the candidate's initial BOS, fixture tail, and assistant opening.
The descriptive verbatim arm changes the leading BOS as well. The stage
checks exact slice identity, frozen text and framing literals, and the
record budget before generation. Fixture identities and answers remain
bound to each arm for paired evaluation.

The analysis compares completed pairs with exact answer and boundary
verdicts, and reports direction, encoding strata, and common-population
selections. A flip against the original run combines history presence and
framing. ``docs/HISTORYFRAME_DESIGN.md`` records the frozen construction,
classification rule, thresholds, and scope.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING, Any

from .core import InvalidInputError, ProtocolViolationError

if TYPE_CHECKING:
    from .core import Format

__all__ = [
    "ARM_KEYS",
    "CELL_DETAILS",
    "CLASSIFICATIONS",
    "CONTRASTS",
    "DECOMPOSITION_CLASSES",
    "DONOR_FAMILIES",
    "GENERATION_BUDGET",
    "GROUP",
    "HEADLINE_ARMS",
    "HISTORY_CONDITION",
    "HISTORY_TURNS",
    "JITTER_GRID",
    "MAX_CANDIDATES",
    "MAX_GROUND_RECORDS",
    "MAX_RECORDS_BYTES",
    "MAX_SEARCH_FIXTURES",
    "MIN_D",
    "MIN_N",
    "OPERATING_CHARACTERISTICS",
    "PROTOCOL_VERSION",
    "SEGMENT_RULE_TEXT",
    "STAGE_DETAILS",
    "STRATA",
    "WINNER_HEADLINES",
    "aggregate_candidate",
    "arm_selection",
    "carrier_format",
    "classify_history_frame",
    "decompose_pair",
    "digest_ids",
    "digest_text",
    "donor_format",
    "encoding_stratum",
    "familywise_expectation",
    "framing_literals",
    "history_segment",
    "history_segment_digest",
    "hybrid_text",
    "primary_flips",
    "protocol_fingerprint",
    "protocol_object",
    "random_labeller_fire_rate",
    "segment_rule_sha256",
    "shared_fixtures",
    "slice_swap_identity",
    "stage_fixtures",
    "verbatim_slice_identity",
    "verbatim_applicable",
    "verbatim_text",
    "winner_headline",
]

PROTOCOL_VERSION = 1

GROUP = "history_frame"

#: The frozen prepend: synthhistory's history_6 condition
#: (six scripted turns, three exchanges), reused, never
#: re-authored.
HISTORY_CONDITION = "history_6"
HISTORY_TURNS = 6

ARM_KEYS: tuple[str, ...] = (
    "own",
    "foreign_chatml",
    "foreign_llama3",
    "verbatim_chatml",
)
BASELINE_ARM = "own"
#: Arms that carry a headline contrast and a selection
#: condition. ``verbatim_chatml`` is descriptive only.
HEADLINE_ARMS: tuple[str, ...] = ("own", "foreign_chatml", "foreign_llama3")
#: Headline contrasts, each against the ``own`` baseline.
CONTRASTS: tuple[str, ...] = ("foreign_chatml", "foreign_llama3")
#: The frozen foreign donor pair, by catalog family name.
DONOR_FAMILIES: dict[str, str] = {
    "foreign_chatml": "chatml",
    "foreign_llama3": "llama3",
}
VERBATIM_ARM = "verbatim_chatml"
VERBATIM_TWIN = "foreign_chatml"

#: Classification floors, frozen by the design (section 6.6).
#: The d floor is forced by alpha = 0.05 (a unanimous 5-0
#: split gives two-sided p = 0.0625; 6-0 gives 0.03125). The
#: n floor stands as a frozen conservative constant
#: (amendment A3).
MIN_N = 10
MIN_D = 6

#: 24 candidates (run_experiment's operative cap) x 100
#: search fixtures (the experiment fixture limit); four
#: generations per (candidate, fixture).
MAX_CANDIDATES = 24
MAX_SEARCH_FIXTURES = 100
MAX_GROUND_RECORDS = MAX_CANDIDATES * MAX_SEARCH_FIXTURES
GENERATION_BUDGET = len(ARM_KEYS) * MAX_GROUND_RECORDS
#: The house 12 MiB records bound, for uniformity with the
#: sibling probes.
MAX_RECORDS_BYTES = 12 * 1024 * 1024

#: The section classification vocabulary (exactly
#: canonical-form's; section 6.8). The falsification boolean
#: is ``discordant_asymmetric`` alone.
CLASSIFICATIONS: tuple[str, ...] = (
    "insufficient",
    "no_discordance_observed",
    "discordant_balanced",
    "discordant_asymmetric",
    "below_threshold",
)

#: Winner headlines (exactly canonical-form's vocabulary).
WINNER_HEADLINES: tuple[str, ...] = (
    "winner_changed",
    "winner_stable",
    "winner_abstention_asymmetric",
    "winner_undefined",
)

#: Decomposition of a discordant pair (section 6.6).
DECOMPOSITION_CLASSES: tuple[str, ...] = ("boundary_only", "exact_only", "mixed")

CELL_DETAILS: tuple[str, ...] = ("", "arm_context_exceeded", "arm_evaluation_failed")

STAGE_DETAILS: tuple[str, ...] = (
    "cancelled",
    "historyframe_record_budget_exceeded",
    "historyframe_screen_failed",
)

#: Encoding-stratum labels (section 6.5), run-level per
#: foreign family.
STRATA: tuple[str, ...] = ("all_single", "all_fragmented", "mixed")

#: The segment rule, frozen as text: the protocol carries the
#: SHA-256 of this string, so a bare version number never has
#: to stand in for the rule itself.
SEGMENT_RULE_TEXT = (
    "historyframe-segment-v1: seg(F, m, i) = (F.bos if i > 0 "
    "and F.repeat_bos else '') + (F.user_prefix if m.role is "
    "user else F.assistant_prefix) + m.content + (per-role end "
    "of F for m.role, the per-role field when it is not None "
    "else F.turn_end); open(B) = (B.bos if B.repeat_bos else "
    "'') + (B.open_suffix if B.open_suffix is not None else "
    "B.assistant_prefix); hybrid(A, B) = B.bos + seg(A) over "
    "the first 6 messages + seg(B) over the rest + open(B); "
    "verbatim(A, B) = A.bos + hybrid(A, B) with only the "
    "leading B.bos removed. Screens: S1 per-arm slice-swap "
    "identity pre-generation (each hybrid equals the native "
    "B render with only the history-segment slice exchanged; "
    "the verbatim arm exchanges the same slice under its "
    "defining leading-bos substitution; hybrid(B, B) equals "
    "the native render byte for byte); S2 "
    "special-token-literal audit over the frozen history texts "
    "and the donor and candidate framing literals; S3 budget "
    "caps. User fixture contents are never screened: they are "
    "byte-identical across arms, so they cannot manufacture a "
    "frame contrast."
)

#: Operating characteristics of the frozen rule, from the
#: design's PoC5 table as confirmed by the fresh review's
#: exact enumeration (three parties agree). Printed beside
#: every classification; never re-derived at run time. The
#: exact at-n random-labeller fire rate is computed by
#: :func:`random_labeller_fire_rate` and reproduces the
#: tabulated rows (16: 0.0196, 24: 0.0243, 30: 0.0278,
#: 50: 0.0296, 100: 0.0367); the correlated-null column is
#: dropped (amendment A7) -- the bounds below are what print.
OPERATING_CHARACTERISTICS: dict[str, Any] = {
    "random_labeller_fire_bound": 0.036,
    "competent_fire_bound": 0.031,
    "power_25_point_at_30": 0.52,
    "power_25_point_at_100": 0.988,
    "power_50_point_at_30": 0.983,
    "power_50_point_at_100": 1.0,
}

#: The agenda-7 jitter grid (amendment A6): symmetric two-arm
#: jitter at N = 100, exact trinomial / Monte Carlo agreement
#: across three parties. D-invariant under the symmetric
#: model -- the model matching this stage, where both arms
#: are freshly generated in one run.
JITTER_GRID: tuple[dict[str, Any], ...] = (
    {"epsilon": 0.01, "fire_rate": 0.0004},
    {"epsilon": 0.02, "fire_rate": 0.0048},
    {"epsilon": 0.05, "fire_rate": 0.0213},
)


def digest_text(text: str) -> str:
    """Hash text in the history-frame record representation.

    Parameters
    ----------
    text
        Text to encode as strict UTF-8.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the encoded text.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_ids(ids: tuple[int, ...]) -> str:
    """Fingerprint an ordered sequence of token IDs.

    Parameters
    ----------
    ids
        Token IDs in their original order. An empty tuple is valid.

    Returns
    -------
    str
        SHA-256 hex digest of their comma-separated ASCII decimal
        representation.
    """
    canonical = ",".join(str(i) for i in ids)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def donor_format(arm: str) -> Format:
    """Resolve the frozen donor format for a foreign-history arm.

    Parameters
    ----------
    arm
        Foreign arm name in DONOR_FAMILIES.

    Returns
    -------
    Format
        Catalog format identified by the arm's frozen family mapping.

    Raises
    ------
    ValueError
        The arm has no donor-family mapping.
    """
    from .catalog import CATALOG

    family = DONOR_FAMILIES.get(arm)
    if family is None:
        raise InvalidInputError("unknown history-frame foreign arm")
    return CATALOG[family]


def _turn_end(fmt: Format, role: str) -> str:
    """The per-role terminator with render's fallback: the
    per-role field when it is not None, else ``turn_end``.
    """
    per_role = fmt.user_turn_end if role == "user" else fmt.assistant_turn_end
    return per_role if per_role is not None else fmt.turn_end


def _segment(fmt: Format, messages: tuple[Any, ...], indices: range) -> str:
    """Return the segment."""
    parts: list[str] = []
    for i in indices:
        message = messages[i]
        if i > 0 and fmt.repeat_bos:
            parts.append(fmt.bos)
        prefix = fmt.user_prefix if message.role == "user" else fmt.assistant_prefix
        parts.extend((prefix, message.content, _turn_end(fmt, message.role)))
    return "".join(parts)


def history_segment(fmt: Format, messages: tuple[Any, ...]) -> str:
    """Render the historical messages using one format's framing.

    Parameters
    ----------
    fmt
        Format supplying history-role framing.
    messages
        Ordered conversation messages.

    Returns
    -------
    str
        Segment containing up to HISTORY_TURNS initial messages, with no leading
        BOS. The prompt-initial BOS belongs to the final format and is inserted
        by hybrid_text.
    """
    return _segment(fmt, messages, range(min(HISTORY_TURNS, len(messages))))


def _open_suffix(final_fmt: Format) -> str:
    """Return the open suffix."""
    suffix = (
        final_fmt.open_suffix if final_fmt.open_suffix is not None else final_fmt.assistant_prefix
    )
    return (final_fmt.bos if final_fmt.repeat_bos else "") + suffix


def hybrid_text(hist_fmt: Format, final_fmt: Format, messages: tuple[Any, ...]) -> str:
    """Render a fixture using one history frame and one final format.

    Parameters
    ----------
    hist_fmt
        Format that supplies framing for the prepended history turns.
    final_fmt
        Candidate format that supplies the remaining prompt and open assistant
        suffix.
    messages
        Ordered history and fixture messages. The first six messages are the
        history segment.

    Returns
    -------
    str
        Exact prompt text with the final format’s initial BOS and assistant
        opening, the history segment framed by the history format, and the
        original tail framed by the final format.
    """
    k = min(HISTORY_TURNS, len(messages))
    return (
        final_fmt.bos
        + _segment(hist_fmt, messages, range(k))
        + _segment(final_fmt, messages, range(k, len(messages)))
        + _open_suffix(final_fmt)
    )


def verbatim_text(hist_fmt: Format, final_fmt: Format, messages: tuple[Any, ...]) -> str:
    """Render the descriptive donor-BOS arm.

    Parameters
    ----------
    hist_fmt
        Format that supplies framing for the prepended history turns.
    final_fmt
        Candidate format that supplies the remaining prompt and open assistant
        suffix.
    messages
        Ordered history and fixture messages. The first six messages are the
        history segment.

    Returns
    -------
    str
        Hybrid prompt text with its leading BOS replaced by the history
        format’s BOS. Internal BOS strings remain in their original positions.
    """
    hybrid = hybrid_text(hist_fmt, final_fmt, messages)
    if final_fmt.bos and hybrid.startswith(final_fmt.bos):
        hybrid = hybrid[len(final_fmt.bos) :]
    return hist_fmt.bos + hybrid


def history_segment_digest(fmt: Format, messages: tuple[Any, ...]) -> str:
    """Fingerprint a framed history segment.

    Parameters
    ----------
    fmt
        Format used to frame the history turns.
    messages
        Ordered history and fixture messages. The first six messages are the
        history segment.

    Returns
    -------
    str
        SHA-256 hex digest of the UTF-8 encoded segment, excluding the prompt’s
        leading BOS.
    """
    return digest_text(history_segment(fmt, messages))


def slice_swap_identity(
    native_text: str,
    hybrid: str,
    native_segment: str,
    arm_segment: str,
    bos: str,
) -> bool:
    """Check exact preservation around a history-frame replacement.

    Parameters
    ----------
    native_text
        Complete native render from the candidate format.
    hybrid
        Complete candidate render for the measured comparison arm.
    native_segment
        Candidate-framed history segment to replace.
    arm_segment
        History segment rendered using the comparison arm’s format.
    bos
        Leading beginning-of-sequence text in the native render.

    Returns
    -------
    bool
        True when the native prompt begins with its BOS and native segment, and
        the hybrid equals that prompt after replacing only the segment.
    """
    prefix = bos + native_segment
    if not native_text.startswith(prefix):
        return False
    return hybrid == bos + arm_segment + native_text[len(prefix) :]


def verbatim_slice_identity(
    native_text: str,
    verbatim: str,
    native_segment: str,
    arm_segment: str,
    bos: str,
    arm_bos: str,
) -> bool:
    """Check exact preservation around a donor-BOS and history replacement.

    Parameters
    ----------
    native_text
        Complete native render from the candidate format.
    verbatim
        Complete prompt for the descriptive donor-BOS arm.
    native_segment
        Candidate-framed history segment to replace.
    arm_segment
        History segment rendered using the comparison arm’s format.
    bos
        Leading beginning-of-sequence text in the native render.
    arm_bos
        Leading beginning-of-sequence text supplied by the donor arm.

    Returns
    -------
    bool
        True when the supplied verbatim render equals the native prompt with
        its initial BOS and history segment replaced.
    """
    prefix = bos + native_segment
    if not native_text.startswith(prefix):
        return False
    return verbatim == arm_bos + arm_segment + native_text[len(prefix) :]


def carrier_format(final_fmt: Format) -> Format:
    """Build the carrier used to evaluate a pre-rendered prompt.

    Parameters
    ----------
    final_fmt
        Candidate format whose name identifies the resulting observation.

    Returns
    -------
    Format
        Empty-framing format with the candidate name. It emits the text of a
        single user message verbatim.
    """
    from .core import Format

    return Format(final_fmt.name, "", "", "", "")


def verbatim_applicable(own_bos_digest: Any, donor_bos_digest: Any) -> bool:
    """Check whether the donor BOS differs from the candidate BOS.

    Parameters
    ----------
    own_bos_digest
        Recorded digest of the candidate’s leading BOS string.
    donor_bos_digest
        Recorded digest of the donor’s leading BOS string.

    Returns
    -------
    bool
        True when both values are strings and their digests differ. Equal
        digests suppress the redundant descriptive arm.
    """
    return (
        type(own_bos_digest) is str
        and type(donor_bos_digest) is str
        and own_bos_digest != donor_bos_digest
    )


def stage_fixtures(fixtures: tuple[Any, ...]) -> tuple[Any, ...]:
    """Build the history-frame stage fixtures while retaining request identities.

    Parameters
    ----------
    fixtures
        Original fixtures in input order.

    Returns
    -------
    tuple[Any, ...]
        Fixture objects with history prepended by build_history_fixtures, each
        retaining the original ID and expected answer and using the frozen stage
        group. Namespaced generated IDs are not used because they would change
        request seeds.
    """
    from .core import Fixture
    from .synthhistory import build_history_fixtures

    built, _k = build_history_fixtures(fixtures, condition=HISTORY_CONDITION)
    return tuple(
        Fixture(id=original.id, messages=b.messages, expected=original.expected, group=GROUP)
        for original, b in zip(fixtures, built, strict=True)
    )


def framing_literals(fmt: Format) -> tuple[str, ...]:
    """List the framing literals used by a history segment.

    Parameters
    ----------
    fmt
        Format providing BOS, role prefixes, and resolved role terminators.

    Returns
    -------
    tuple[str, ...]
        Distinct nonempty literals in first-occurrence order. The open suffix is
        omitted because the history donor's open suffix is not part of the
        prompt.
    """
    values = (
        fmt.bos,
        fmt.user_prefix,
        fmt.assistant_prefix,
        _turn_end(fmt, "user"),
        _turn_end(fmt, "assistant"),
    )
    seen: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.append(value)
    return tuple(seen)


def encoding_stratum(backend: Any, fmt: Format) -> dict[str, Any]:
    """Measure atomic-token coverage for one format’s history frame.

    Parameters
    ----------
    backend
        Backend providing the tokenizer’s encode method.
    fmt
        History format contributing framing literals.

    Returns
    -------
    dict[str, Any]
        Per-literal single-token flags and an all_single, all_fragmented, or
        mixed label. An empty literal set uses all_single.
    """
    literals: dict[str, bool] = {}
    for literal in framing_literals(fmt):
        literals[literal] = len(backend.encode(literal)) == 1
    if literals and all(literals.values()):
        label = "all_single"
    elif literals and not any(literals.values()):
        label = "all_fragmented"
    elif literals:
        label = "mixed"
    else:
        label = "all_single"
    return {"label": label, "literals": literals}


def segment_rule_sha256() -> str:
    """Bind the frozen history segment rule.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of SEGMENT_RULE_TEXT encoded as UTF-8.
    """
    return digest_text(SEGMENT_RULE_TEXT)


def _history_material_sha256() -> str:
    """Digest of the frozen history transcript (the
    synthhistory turns' roles and contents): the transcript
    is part of the treatment, so the protocol binds it.
    """
    from .synthhistory import SYNTHETIC_TURNS

    canonical = json.dumps(
        [[turn.role, turn.content] for turn in SYNTHETIC_TURNS],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def protocol_object(seed: int, backend_fingerprint: str, fixture_ids: list[str]) -> dict[str, Any]:
    """Describe the frozen history-frame measurement.

    Parameters
    ----------
    seed
        Run seed bound to the protocol.
    backend_fingerprint
        Recorded identity of the measured backend.
    fixture_ids
        Ordered list of fixture IDs included in the protocol.

    Returns
    -------
    dict[str, Any]
        Frozen arms, donor formats, budgets, count floors, transcript and
        segment-rule digests, and the run’s seed, backend and fixture
        identities.
    """
    return {
        "version": PROTOCOL_VERSION,
        "arm_keys": list(ARM_KEYS),
        "headline_arms": list(HEADLINE_ARMS),
        "contrasts": list(CONTRASTS),
        "donor_families": dict(DONOR_FAMILIES),
        "verbatim_arm": VERBATIM_ARM,
        "verbatim_twin": VERBATIM_TWIN,
        "history_condition": HISTORY_CONDITION,
        "history_turns": HISTORY_TURNS,
        "history_material_sha256": _history_material_sha256(),
        "segment_rule_sha256": segment_rule_sha256(),
        "min_n": MIN_N,
        "min_d": MIN_D,
        "generation_budget": GENERATION_BUDGET,
        "max_ground_records": MAX_GROUND_RECORDS,
        "max_records_bytes": MAX_RECORDS_BYTES,
        "max_search_fixtures": MAX_SEARCH_FIXTURES,
        "max_candidates": MAX_CANDIDATES,
        "seed": seed,
        "backend_fingerprint": backend_fingerprint,
        "fixture_ids": list(fixture_ids),
    }


def protocol_fingerprint(seed: int, backend_fingerprint: str, fixture_ids: list[str]) -> str:
    """Fingerprint the history-frame measurement protocol.

    Parameters
    ----------
    seed
        Run seed bound to the protocol.
    backend_fingerprint
        Recorded identity of the measured backend.
    fixture_ids
        Ordered list of fixture IDs included in the protocol.

    Returns
    -------
    str
        SHA-256 hex digest of the UTF-8 protocol JSON with sorted keys, compact
        separators and ASCII escapes.
    """
    canonical = json.dumps(
        protocol_object(seed, backend_fingerprint, fixture_ids),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _mcnemar_p(a: int, b: int) -> float | None:
    """Two-sided exact McNemar p for discordant counts a, b
    (the tree's ``confidentiality.mcnemar_exact_p``).
    """
    from .confidentiality import mcnemar_exact_p

    return mcnemar_exact_p(a, b)


def classify_history_frame(n: int, own_only: int, foreign_only: int) -> str:
    """Classify the observed paired discordance.

    Parameters
    ----------
    n
        Number of paired completed observations.
    own_only
        Pairs passing only with the candidate’s own history frame.
    foreign_only
        Pairs passing only with the donor history frame.

    Returns
    -------
    str
        A frozen outcome label based on the minimum paired count, discordance
        count and exact McNemar test. Only discordant_asymmetric marks the
        reported directional finding.
    The returned label is ``insufficient``, ``discordant_asymmetric``, ``discordant_balanced``,
    ``no_discordance_observed`` or ``below_threshold``.

    Raises
    ------
    ValueError
        A count is not an exact nonnegative integer, or the
        counts lie outside the producer domain (discordant
        subsets cannot exceed their paired population).
    """
    # Count-domain validation (movement review lane E F3):
    # impossible counts must fail closed, never earn a
    # substantive label.
    if (
        type(n) is not int
        or type(own_only) is not int
        or type(foreign_only) is not int
        or n < 0
        or own_only < 0
        or foreign_only < 0
        or own_only + foreign_only > n
    ):
        raise ProtocolViolationError("invalid_discordance_counts")
    if n < MIN_N:
        return "insufficient"
    d = own_only + foreign_only
    if d == 0:
        return "no_discordance_observed"
    if d < MIN_D:
        return "below_threshold"
    if own_only == foreign_only:
        return "discordant_balanced"
    p = _mcnemar_p(own_only, foreign_only)
    if p is not None and p < 0.05:
        return "discordant_asymmetric"
    return "below_threshold"


def decompose_pair(own_cell: dict[str, Any], foreign_cell: dict[str, Any]) -> str:
    """Classify a discordant pair by answer and boundary evidence.

    Parameters
    ----------
    own_cell
        Completed record for the candidate’s history frame.
    foreign_cell
        Completed record for the donor’s history frame.

    Returns
    -------
    str
        boundary_only when answer digests match, exact_only when they differ
        and both boundaries were found, or mixed.
    """
    if own_cell.get("answer_digest") == foreign_cell.get("answer_digest"):
        return "boundary_only"
    if own_cell.get("boundary_found") and foreign_cell.get("boundary_found"):
        return "exact_only"
    return "mixed"


def random_labeller_fire_rate(n: int) -> float:
    """Calculate the random-labeller false-label probability.

    Parameters
    ----------
    n
        Number of paired independent case units.

    Returns
    -------
    float
        Exact enumeration over the discordant count and its split under
        independent fair arms. A non-integer or sample below MIN_N returns 0.0
        because the classification is insufficient. At n=100 the design's
        rounded rate is 0.0367.
    """
    if type(n) is not int or n < MIN_N:
        return 0.0
    total = 0.0
    for d in range(MIN_D, n + 1):
        # P(exactly d discordant) under independent fair arms:
        # each case is discordant with probability 1/2 (the
        # two arms disagree), concordant otherwise.
        p_d = math.comb(n, d) * (0.5**n)
        for a in range(d + 1):
            b = d - a
            if a == b:
                continue
            p = _mcnemar_p(a, b)
            if p is not None and p < 0.05:
                total += p_d * math.comb(d, a) * (0.5**d)
    return total


def familywise_expectation(rates: list[float]) -> dict[str, Any]:
    """Combine the false-label rates of emitted classifications.

    Parameters
    ----------
    rates
        Per-decision random-labeller fire probabilities in [0, 1].

    Returns
    -------
    dict[str, Any]
        Decision count, expected false-label count equal to the sum of rates,
        and probability of at least one under independence between decisions.
        The result is computed for the actual rates, not a frozen constant.
    """
    expected = sum(rates)
    survival = 1.0
    for rate in rates:
        survival *= 1.0 - rate
    return {
        "decisions": len(rates),
        "expected_false_labels": expected,
        "p_at_least_one": 1.0 - survival,
    }


def _cell(record: dict[str, Any], key: str) -> dict[str, Any] | None:
    """Return the cell."""
    cells = record.get("cells")
    if not isinstance(cells, dict):
        return None
    cell = cells.get(key)
    return cell if isinstance(cell, dict) else None


def _detail(record: dict[str, Any], key: str) -> str:
    """Return the detail."""
    details = record.get("cell_details")
    if not isinstance(details, dict):
        return ""
    detail = details.get(key, "")
    return detail if type(detail) is str else ""


def _rate(numerator: int, denominator: int) -> float | None:
    """Return the rate."""
    return (numerator / denominator) if denominator else None


def _contrast_aggregate(records: list[dict[str, Any]], contrast: str) -> dict[str, Any]:
    """One headline contrast (own vs ``contrast``) over one
    candidate's records: eligibility accounting, the paired
    classification inputs, the decomposition, the ungated
    sensitivity, and the id-divergence readout.
    """
    n_render_identical = 0
    n_ids_identical = 0
    n_same_ids_flips = 0
    n_paired = 0
    own_only = 0
    foreign_only = 0
    own_passes = 0
    foreign_passes = 0
    ungated_n = 0
    ungated_own_only = 0
    ungated_foreign_only = 0
    decomposition: dict[str, int] = dict.fromkeys(DECOMPOSITION_CLASSES, 0)
    deltas: list[int] = []
    for record in records:
        segments = record.get("segment_digests")
        segments = segments if isinstance(segments, dict) else {}
        render_divergent = segments.get(contrast) != segments.get(BASELINE_ARM)
        own_tokens = (record.get("arm_tokens") or {}).get(BASELINE_ARM)
        foreign_tokens = (record.get("arm_tokens") or {}).get(contrast)
        if type(own_tokens) is int and type(foreign_tokens) is int:
            deltas.append(own_tokens - foreign_tokens)
        own_cell = _cell(record, BASELINE_ARM)
        foreign_cell = _cell(record, contrast)
        if own_cell is not None and foreign_cell is not None:
            ungated_n += 1
            if own_cell["verdict"] and not foreign_cell["verdict"]:
                ungated_own_only += 1
            elif foreign_cell["verdict"] and not own_cell["verdict"]:
                ungated_foreign_only += 1
        if not render_divergent:
            n_render_identical += 1
            continue
        id_digests = record.get("id_digests")
        id_digests = id_digests if isinstance(id_digests, dict) else {}
        own_digest = id_digests.get(BASELINE_ARM)
        foreign_digest = id_digests.get(contrast)
        ids_identical = (
            type(own_digest) is str and own_digest != "" and own_digest == foreign_digest
        )
        if ids_identical:
            n_ids_identical += 1
            if (
                own_cell is not None
                and foreign_cell is not None
                and own_cell["verdict"] != foreign_cell["verdict"]
            ):
                # A same-ids verdict flip is a determinism
                # finding, never frame fragility.
                n_same_ids_flips += 1
            continue
        if own_cell is None or foreign_cell is None:
            continue
        n_paired += 1
        if own_cell["verdict"]:
            own_passes += 1
        if foreign_cell["verdict"]:
            foreign_passes += 1
        if own_cell["verdict"] and not foreign_cell["verdict"]:
            own_only += 1
            cls = decompose_pair(own_cell, foreign_cell)
            decomposition[cls] = decomposition.get(cls, 0) + 1
        elif foreign_cell["verdict"] and not own_cell["verdict"]:
            foreign_only += 1
            cls = decompose_pair(own_cell, foreign_cell)
            decomposition[cls] = decomposition.get(cls, 0) + 1
    applicable = n_render_identical < len(records)
    d = own_only + foreign_only
    return {
        "applicable": applicable,
        "n_render_identical": n_render_identical,
        "n_ids_identical": n_ids_identical,
        "n_same_ids_flips": n_same_ids_flips,
        "n_paired": n_paired,
        "own_only": own_only,
        "foreign_only": foreign_only,
        "discordant": d,
        "own_passes_paired": own_passes,
        "foreign_passes_paired": foreign_passes,
        "paired_rate_own": _rate(own_passes, n_paired),
        "paired_rate_foreign": _rate(foreign_passes, n_paired),
        "ungated_n": ungated_n,
        "ungated_own_only": ungated_own_only,
        "ungated_foreign_only": ungated_foreign_only,
        "decomposition": decomposition,
        "classification": (
            classify_history_frame(n_paired, own_only, foreign_only) if applicable else None
        ),
        "falsification": (
            classify_history_frame(n_paired, own_only, foreign_only) == "discordant_asymmetric"
            if applicable
            else False
        ),
        "mcnemar_p": _mcnemar_p(own_only, foreign_only) if d else None,
        "random_fire_rate": random_labeller_fire_rate(n_paired) if applicable else None,
        "id_length_delta": deltas,
        "max_abs_id_delta": max((abs(x) for x in deltas), default=0),
    }


def _verbatim_aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """The descriptive verbatim readout (amendment A1): when
    the candidate's bos equals the chatml bos the arm is
    byte-identical to its headline twin and the readout is
    inapplicable -- counted, never pooled, never a BOS share
    of zero. When applicable, the discordance between
    ``foreign_chatml`` and ``verbatim_chatml`` over paired
    completed fixtures is the BOS-substitution share.
    """
    applicable = all(
        verbatim_applicable(record.get("own_bos_digest"), record.get("donor_bos_digest"))
        for record in records
    )
    n_paired = 0
    twin_only = 0
    verbatim_only = 0
    if applicable:
        for record in records:
            twin = _cell(record, VERBATIM_TWIN)
            verbatim = _cell(record, VERBATIM_ARM)
            if twin is None or verbatim is None:
                continue
            n_paired += 1
            if twin["verdict"] and not verbatim["verdict"]:
                twin_only += 1
            elif verbatim["verdict"] and not twin["verdict"]:
                verbatim_only += 1
    return {
        "applicable": applicable,
        "n_paired": n_paired,
        "twin_only": twin_only,
        "verbatim_only": verbatim_only,
        "discordant": twin_only + verbatim_only,
    }


def aggregate_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize history-frame evidence for one candidate.

    Parameters
    ----------
    records
        Admitted ground records for the same candidate.

    Returns
    -------
    dict[str, Any]
        Per-arm completion, pass rate and attrition, headline contrasts,
        descriptive verbatim results, operating characteristics, jitter grid and
        fixture count. Counts retain their denominators and discordance is not
        pooled across candidates.
    """
    arms: dict[str, Any] = {}
    for key in ARM_KEYS:
        n_completed = 0
        n_pass = 0
        n_context = 0
        n_failed = 0
        for record in records:
            detail = _detail(record, key)
            if detail == "arm_context_exceeded":
                n_context += 1
            elif detail == "arm_evaluation_failed":
                n_failed += 1
            cell = _cell(record, key)
            if cell is None:
                continue
            n_completed += 1
            if cell["verdict"]:
                n_pass += 1
        arms[key] = {
            "n_completed": n_completed,
            "n_pass": n_pass,
            "rate": _rate(n_pass, n_completed),
            "n_context_exceeded": n_context,
            "n_evaluation_failed": n_failed,
        }
    return {
        "arms": arms,
        "contrasts": {contrast: _contrast_aggregate(records, contrast) for contrast in CONTRASTS},
        "verbatim": _verbatim_aggregate(records),
        "operating_characteristics": dict(OPERATING_CHARACTERISTICS),
        "jitter_grid": [dict(row) for row in JITTER_GRID],
        "n_fixtures": len(records),
    }


def shared_fixtures(records_by_candidate: dict[str, list[dict[str, Any]]]) -> frozenset[str]:
    """Find fixture IDs recorded for every candidate.

    Parameters
    ----------
    records_by_candidate
        Ordered ground records keyed by candidate name, with a fixture ID on
        every record.

    Returns
    -------
    frozenset[str]
        Intersection of recorded fixture IDs across candidate lists. An empty
        candidate mapping yields an empty set.
    """
    populations: list[frozenset[str]] = []
    for records in records_by_candidate.values():
        populations.append(frozenset(str(r.get("fixture")) for r in records))
    if not populations:
        return frozenset()
    return frozenset.intersection(*populations)


def _verdict(record: dict[str, Any], key: str) -> bool:
    """One record's verdict for one arm; False when the cell
    did not complete. (On a completed-restricted set this is
    exactly the cell's verdict.)
    """
    cell = _cell(record, key)
    return bool(cell is not None and cell["verdict"])


def _selection_over(
    records_by_candidate: dict[str, list[dict[str, Any]]],
    key: str,
    fixtures: frozenset[str],
) -> dict[str, Any] | None:
    """The conservative selection for one arm restricted to
    ``fixtures``: None when any candidate's completed set on
    that restriction is empty or the restricted completed
    sets differ across candidates (canonical-form's
    ``_selection_over``, mirrored).
    """
    completed_sets: list[frozenset[str]] = []
    all_pass: dict[str, bool | None] = {}
    for name, records in records_by_candidate.items():
        completed = frozenset(
            str(record["fixture"])
            for record in records
            if record["fixture"] in fixtures and _cell(record, key) is not None
        )
        completed_sets.append(completed)
        if not completed:
            return None
        all_pass[name] = all(
            _verdict(record, key) for record in records if record["fixture"] in completed
        )
    if len(set(completed_sets)) > 1:
        return None
    passers = [name for name, ok in all_pass.items() if ok]
    if len(passers) == 1:
        return {"decision": "selected", "winner": passers[0]}
    if len(passers) > 1:
        return {"decision": "ambiguous", "winner": None}
    return {"decision": "no_candidate", "winner": None}


def arm_selection(
    records_by_candidate: dict[str, list[dict[str, Any]]],
    arm: str,
) -> dict[str, Any]:
    """Select a candidate on the same completed population for one arm.

    Parameters
    ----------
    records_by_candidate
        Ordered ground records keyed by candidate name, with a fixture ID on
        every record.
    arm
        History-frame condition key to compare.

    Returns
    -------
    dict[str, Any]
        Decision, winner and withholding status. A missing, empty, or
        mismatched completed population gives an unavailable decision with a
        detail code.
    """
    shared = shared_fixtures(records_by_candidate)
    own = _selection_over(records_by_candidate, arm, shared) if shared else None
    if own is None:
        return {
            "decision": "unavailable",
            "detail": "selection_withheld_mismatched_sets",
            "winner": None,
            "withheld": True,
        }
    return {"decision": own["decision"], "detail": "", "winner": own["winner"], "withheld": False}


def winner_headline(baseline: Any, other: Any) -> dict[str, Any]:
    """Compare the selections for two history-frame arms.

    Parameters
    ----------
    baseline
        Candidate selection recorded for the baseline arm.
    other
        Candidate selection recorded for the comparison arm.

    Returns
    -------
    dict[str, Any]
        Headline, detail and winner change flag. The flag is None if selection
        is missing or withheld. A selected-to-abstained transition has its own
        headline.
    """
    if not isinstance(baseline, dict) or not isinstance(other, dict):
        return {
            "headline": "winner_undefined",
            "detail": "selection_missing",
            "winner_changed": None,
        }
    if baseline.get("withheld") is True or other.get("withheld") is True:
        return {
            "headline": "winner_undefined",
            "detail": "selection_withheld_mismatched_sets",
            "winner_changed": None,
        }
    baseline_selected = baseline.get("decision") == "selected"
    other_selected = other.get("decision") == "selected"
    if baseline_selected and other_selected:
        if baseline.get("winner") != other.get("winner"):
            return {"headline": "winner_changed", "detail": "", "winner_changed": True}
        return {"headline": "winner_stable", "detail": "", "winner_changed": False}
    if baseline_selected != other_selected:
        return {"headline": "winner_abstention_asymmetric", "detail": "", "winner_changed": False}
    return {"headline": "winner_undefined", "detail": "", "winner_changed": False}


def primary_flips(
    conditions: dict[str, Any], primary: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Compare measured history arms with the primary search decision.

    Parameters
    ----------
    conditions
        Selections by history-frame arm, including withheld flags.
    primary
        Original run decision and winner if available.

    Returns
    -------
    list[dict[str, Any]]
        Changes in decision or winner on usable headline arms. Held-out
        outcomes project to their selected search result, and withholding
        contributes no flip.
    """
    if not isinstance(primary, dict):
        return []
    decision = primary.get("decision")
    winner = primary.get("winner")
    if decision in ("compatible_on_fixture_set", "held_out_failed"):
        verdict = ("selected", winner)
    elif type(decision) is str and decision:
        verdict = (decision, winner)
    else:
        return []
    flips: list[dict[str, Any]] = []
    for arm in HEADLINE_ARMS:
        selection = conditions.get(arm) if isinstance(conditions, dict) else None
        if not isinstance(selection, dict) or selection.get("withheld") is True:
            continue
        if (selection.get("decision"), selection.get("winner")) != verdict:
            flips.append(
                {
                    "arm": arm,
                    "decision_from": verdict[0],
                    "decision_to": selection.get("decision"),
                    "winner_from": verdict[1],
                    "winner_to": selection.get("winner"),
                }
            )
    return flips
