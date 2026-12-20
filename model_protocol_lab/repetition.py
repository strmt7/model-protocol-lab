"""Build prompt-repetition arms and aggregate paired verdicts.

Each arm changes the last user message before rendering. Token-level
classification records whether the rendered repeat preserves the content
and joiner IDs. The bounded padding search uses rendered length as its
acceptance criterion. Contrasts pair fixtures completed in both arms.

See ``docs/REPETITION_DESIGN.md`` for evidence, exclusions and protocol
identity. Generation runs in ``experiments.repetition_stage``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from heapq import merge
from itertools import islice
from typing import Any

from .core import (
    Fixture,
    InvalidInputError,
    Message,
)

PROTOCOL_VERSION = 1
JOINER = "\n"
# Frozen filler unit: declarative, non-instruction prose with no
# digits and no answer-shaped tokens we can foresee; it is still
# screened against the run's own expected answers, boundary texts,
# and the special-token inventory before any pad arm is built,
# because neutrality is a property of the run, not of the text.
FILLER_UNIT = "the lane past the orchard was quiet that morning and the air smelled of rain. "
DETECTOR_VERSION = 1
SIZING_RULE = "whole-units-plus-one-truncated-suffix-v1"
MAX_GROUND_RECORDS = 2400
# Bound on rendered-length probes per (candidate, fixture) while
# searching for an exactly-sized filler.
SIZING_SEARCH_BUDGET = 512

ARMS: tuple[str, ...] = ("x1", "x2", "pad")
CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("x2", "x1", "raw_gain"),
    ("pad", "x1", "length_effect"),
    ("x2", "pad", "repetition_effect"),
)


def fixture_set_sha256(fixture_ids: list[str] | tuple[str, ...]) -> str:
    """Hash the sorted fixture identifiers.

    Parameters
    ----------
    fixture_ids : list[str] or tuple[str, ...]
        Fixture identifiers from the recorded run.

    Returns
    -------
    str
        Hex digest of the UTF-8 identifiers joined by newlines.
    """
    return hashlib.sha256("\n".join(sorted(fixture_ids)).encode("utf-8")).hexdigest()


def protocol_fingerprint(fixture_ids: list[str] | tuple[str, ...], backend_fingerprint: str) -> str:
    """Hash the canonical prompt-repetition protocol record.

    Parameters
    ----------
    fixture_ids : list[str] or tuple[str, ...]
        Fixture identifiers included in the run.
    backend_fingerprint : str
        Identity of the backend used for generation.

    Returns
    -------
    str
        Hex digest binding the protocol constants, fixture identifiers and
        backend.
    """
    table = {
        "version": PROTOCOL_VERSION,
        "joiner": JOINER,
        "filler_unit_sha256": hashlib.sha256(FILLER_UNIT.encode("utf-8")).hexdigest(),
        "detector_version": DETECTOR_VERSION,
        "sizing_rule": SIZING_RULE,
        "fixture_set_sha256": fixture_set_sha256(fixture_ids),
        "backend_fingerprint": backend_fingerprint,
    }
    canonical = json.dumps(table, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def protocol_block(
    fixture_ids: list[str] | tuple[str, ...], backend_fingerprint: str
) -> dict[str, Any]:
    """Build the report record that identifies the repetition protocol.

    Parameters
    ----------
    fixture_ids : list[str] or tuple[str, ...]
        Fixture identifiers included in the run.
    backend_fingerprint : str
        Identity of the backend used for generation.

    Returns
    -------
    dict[str, Any]
        Version, fingerprint, frozen rules and run identities.
    """
    return {
        "version": PROTOCOL_VERSION,
        "fingerprint": protocol_fingerprint(fixture_ids, backend_fingerprint),
        "joiner": JOINER,
        "filler_unit_sha256": hashlib.sha256(FILLER_UNIT.encode("utf-8")).hexdigest(),
        "detector_version": DETECTOR_VERSION,
        "sizing_rule": SIZING_RULE,
        "fixture_set_sha256": fixture_set_sha256(fixture_ids),
        "backend_fingerprint": backend_fingerprint,
    }


def target_index(fixture: Fixture) -> int:
    """Locate the last user message.

    Parameters
    ----------
    fixture : Fixture
        Conversation with an ordered sequence of role-tagged messages.

    Returns
    -------
    int
        Zero-based index of the last user message.

    Raises
    ------
    ValueError
        The conversation contains no user message.
    """
    for index in range(len(fixture.messages) - 1, -1, -1):
        if fixture.messages[index].role == "user":
            return index
    raise InvalidInputError("fixture has no user message")


def target_content(fixture: Fixture) -> str:
    """Read the content replaced by each repetition arm.

    Parameters
    ----------
    fixture : Fixture
        Conversation with at least one user message.

    Returns
    -------
    str
        Content of the last user message.

    Raises
    ------
    ValueError
        The conversation contains no user message.
    """
    return fixture.messages[target_index(fixture)].content


def is_vacuous(content: str) -> bool:
    """Check whether the target content is empty after stripping whitespace.

    Parameters
    ----------
    content : str
        Unrendered content from the last user message.

    Returns
    -------
    bool
        Whether the content is empty. A rendered joiner has no effect on this
        check.
    """
    return content.strip() == ""


_MIN_REPEAT_LENGTH = 8
_DIRECT_REPEAT_LENGTH_LIMIT = 96


def _prefix_matches(anchor: str, text: str) -> list[int]:
    """Return the longest anchor prefix at each text index using a Z scan."""
    joined = anchor + text
    width = len(anchor)
    matches = [0] * len(joined)
    start = end = 0
    for index in range(1, len(joined)):
        length = min(end - index, matches[index - start]) if index < end else 0
        # Capping at the anchor length prevents matches across the join.
        while (
            length < width
            and index + length < len(joined)
            and joined[length] == joined[index + length]
        ):
            length += 1
        matches[index] = length
        if index + length > end:
            start, end = index, index + length
    return matches[width:]


def _repeat_across_midpoint(content: str) -> bool:
    """Check aligned character runs around the midpoint and each possible mate."""
    length = len(content)
    split = length // 2
    forward = _prefix_matches(content[split:], content)
    backward = _prefix_matches(content[:split][::-1], content[::-1])
    # The scan compares positions a period apart. Matching at least one
    # full period across the two directions proves two adjacent copies.
    for other in range(1, split - _MIN_REPEAT_LENGTH + 1):
        if backward[length - other] + forward[other] >= split - other:
            return True
    if split >= _MIN_REPEAT_LENGTH and forward[0] >= split:
        return True
    for other in range(split + _MIN_REPEAT_LENGTH, length):
        if backward[length - other] + forward[other] >= other - split:
            return True
    return False


def _contains_adjacent_repeat(content: str) -> bool:
    """Check for an adjacent repeat of at least eight characters."""
    length = len(content)
    if length < _DIRECT_REPEAT_LENGTH_LIMIT:
        # Small inputs are faster with direct comparison than a Z scan.
        for size in range(_MIN_REPEAT_LENGTH, length // 2 + 1):
            for start in range(length - 2 * size + 1):
                if content[start : start + size] == content[start + size : start + 2 * size]:
                    return True
        return False
    if _repeat_across_midpoint(content):
        return True
    split = length // 2
    return _contains_adjacent_repeat(content[:split]) or _contains_adjacent_repeat(content[split:])


def detect_pre_repeated(content: str) -> bool:
    """Apply the frozen version 1 repetition screen.

    Parameters
    ----------
    content : str
        Target message before rendering. The check collapses whitespace and
        preserves case.

    Returns
    -------
    bool
        Whether the normalized content has identical nonempty halves after
        skipping the middle character for odd lengths, or contains two
        adjacent copies of a substring at least eight characters long.
    """
    normalized = " ".join(content.split())
    length = len(normalized)
    half = length // 2
    if half and normalized[:half] == normalized[length - half :]:
        return True
    return _contains_adjacent_repeat(normalized)


def is_echo_fixture(fixture: Fixture) -> bool:
    """Check whether the target contains its own expected answer.

    Parameters
    ----------
    fixture : Fixture
        Conversation and expected answer. Leading and trailing answer
        whitespace is ignored.

    Returns
    -------
    bool
        Whether a nonempty stripped answer already occurs in the last user
        message.

    Raises
    ------
    ValueError
        The conversation contains no user message and the stripped answer is
        nonempty.
    """
    expected = fixture.expected.strip()
    return bool(expected) and expected in target_content(fixture)


def build_arm_fixture(fixture: Fixture, arm: str, filler: str = "") -> Fixture:
    """Build a repetition arm by replacing the last user message.

    Parameters
    ----------
    fixture : Fixture
        Source conversation. Its identifier, group and expected answer are
        preserved.
    arm : str
        Baseline ``x1``, repeated ``x2`` or length-matched ``pad``.
    filler : str, default ""
        Text appended after the joiner for ``pad``.

    Returns
    -------
    Fixture
        Independent fixture with the requested target content.

    Raises
    ------
    ValueError
        The arm is unknown or the conversation contains no user message.
    """
    index = target_index(fixture)
    content = fixture.messages[index].content
    if arm == "x2":
        new_content = content + JOINER + content
    elif arm == "pad":
        new_content = content + JOINER + filler
    elif arm == "x1":
        new_content = content
    else:
        raise InvalidInputError(f"unknown repetition arm {arm!r}")
    messages = tuple(
        Message(role=m.role, content=new_content if i == index else m.content)
        for i, m in enumerate(fixture.messages)
    )
    return Fixture(id=fixture.id, messages=messages, expected=fixture.expected, group=fixture.group)


def filler_text(reps: int, cut: int) -> str:
    """Construct filler from whole units and one optional unit prefix.

    Parameters
    ----------
    reps : int
        Number of whole units to repeat.
    cut : int
        Exclusive end index of the final unit prefix, in characters.

    Returns
    -------
    str
        Whole filler units followed by the requested prefix.
    """
    return FILLER_UNIT * reps + FILLER_UNIT[:cut]


def filler_search_order(unit_token_estimate: int, delta: int) -> list[tuple[int, int]]:
    """Deterministic (reps, cut) order for the rendered-length search.

    Ordered by closeness of the estimated token count to ``delta``
    (ties by fewer reps, then shorter cut), so the first exact
    rendered-length match is well-defined. Capped at
    SIZING_SEARCH_BUDGET entries; the caller verifies each candidate
    on the actual rendered ids — the estimate only orders the search.

    Parameters
    ----------
    unit_token_estimate
        Approximate number of tokens in one complete filler unit.
    delta
        Desired rendered token increase.

    Returns
    -------
    list[tuple[int, int]]
        Bounded ordered pairs of whole repetitions and tail cuts.
    """
    return _filler_order(len(FILLER_UNIT), unit_token_estimate, delta, SIZING_SEARCH_BUDGET)


def _filler_order(
    unit_chars: int, unit_token_estimate: int, delta: int, limit: int
) -> list[tuple[int, int]]:
    """Rank whole-unit and partial-unit spans for exact rendered-length checks.

    Parameters
    ----------
    unit_chars
        Character length of the nonempty filler unit.
    unit_token_estimate
        Token count from encoding one complete unit.
    delta
        Target token increase in the distinct rendered prompt.
    limit
        Maximum number of proposed spans returned to the caller.

    Returns
    -------
    list[tuple[int, int]]
        Pairs of whole-unit count and prefix character count, ranked by
        estimated token distance. Ties preserve increasing whole-unit
        count and character count.
    """
    max_reps = max(2, delta // max(1, unit_token_estimate) + 3)

    def scores(cut: int, prefix_tokens: int, repetitions: range) -> Iterator[tuple[int, int, int]]:
        """Yield ranking keys for one prefix, walking away from its closest count."""
        for reps in repetitions:
            yield abs(reps * unit_token_estimate + prefix_tokens - delta), reps, cut

    streams: list[Iterator[tuple[int, int, int]]] = []
    for cut in range(unit_chars + 1):
        # Omit the empty span. For this prefix the estimate is linear in
        # repetitions, so distance increases on either side of the ideal count.
        first_rep = 1 if cut == 0 else 0
        prefix_tokens = round(unit_token_estimate * cut / unit_chars)
        if unit_token_estimate:
            nearest_low = (delta - prefix_tokens) // unit_token_estimate
            split = min(max_reps + 1, max(first_rep, nearest_low + 1))
            streams.append(scores(cut, prefix_tokens, range(split - 1, first_rep - 1, -1)))
        else:
            # All these scores tie at zero slope and are ordered by repetition count.
            split = first_rep
        streams.append(scores(cut, prefix_tokens, range(split, max_reps + 1)))
    return [(reps, cut) for _distance, reps, cut in islice(merge(*streams), limit)]


def screen_filler(
    expected_by_fixture: dict[str, str],
    boundary_text_by_candidate: dict[str, str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Check whether the filler can expose an answer or a terminator.

    Parameters
    ----------
    expected_by_fixture : dict[str, str]
        Expected answer for each fixture. Answers are stripped and case-
        folded.
    boundary_text_by_candidate : dict[str, str]
        Decoded case-sensitive boundary text for each candidate.

    Returns
    -------
    tuple[frozenset[str], frozenset[str]]
        Fixture identifiers whose answer and filler contain one another, then
        candidate names whose boundary occurs in the filler.
    """
    unit = FILLER_UNIT.casefold()
    screened_fixtures = set()
    for fixture_id, expected in expected_by_fixture.items():
        answer = expected.strip().casefold()
        if answer and (answer in unit or unit.strip() in answer):
            screened_fixtures.add(fixture_id)
    screened_candidates = set()
    for name, boundary_text in boundary_text_by_candidate.items():
        if boundary_text and boundary_text in FILLER_UNIT:
            screened_candidates.add(name)
    return frozenset(screened_fixtures), frozenset(screened_candidates)


def content_region(
    ids: tuple[int, ...], prefix_ids: tuple[int, ...], suffix_ids: tuple[int, ...]
) -> tuple[int, ...] | None:
    """Locate the target content in a full render by matching both token affixes.

    Parameters
    ----------
    ids : tuple[int, ...]
        Token IDs of the complete render.
    prefix_ids : tuple[int, ...]
        Token IDs of the text before the target.
    suffix_ids : tuple[int, ...]
        Token IDs of the text after the target.

    Returns
    -------
    tuple[int, ...] or None
        IDs between the matched affixes. Returns ``None`` if an affix cannot
        be matched, including token merges across a boundary.
    """
    if len(ids) < len(prefix_ids) + len(suffix_ids):
        return None
    if ids[: len(prefix_ids)] != prefix_ids or ids[len(ids) - len(suffix_ids) :] != suffix_ids:
        return None
    return ids[len(prefix_ids) : len(ids) - len(suffix_ids)]


def classify_construction(
    region_x1: tuple[int, ...] | None,
    region_x2: tuple[int, ...] | None,
    joiner_region: tuple[int, ...] | None,
) -> tuple[str, tuple[int, ...]]:
    """Classify whether the repeated arm preserved the baseline content tokens.

    Parameters
    ----------
    region_x1 : tuple[int, ...] or None
        Located baseline content IDs.
    region_x2 : tuple[int, ...] or None
        Located repeated content IDs.
    joiner_region : tuple[int, ...] or None
        Located repetition joiner IDs.

    Returns
    -------
    tuple[str, tuple[int, ...]]
        ``id_exact`` when the repeated region equals baseline, joiner and
        baseline. Otherwise ``text_level`` with seam IDs when the regions are
        available.
    """
    if region_x1 is None or region_x2 is None or joiner_region is None:
        return "text_level", ()
    if region_x2 == region_x1 + joiner_region + region_x1:
        return "id_exact", ()
    junction = len(region_x1)
    seam = region_x2[max(0, junction - 1) : junction + len(joiner_region) + 1]
    return "text_level", seam


def _arm_verdict(record: dict[str, Any], arm: str) -> bool | None:
    """Return the arm verdict."""
    cell = record["arms"][arm]
    if cell is None:
        return None
    return bool(cell["verdict"])


def aggregate_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one candidate’s paired repetition results.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Ground rows with per-arm verdicts, boundary observations and fixture
        flags.

    Returns
    -------
    dict[str, Any]
        Counts, paired arm contrasts, contrasts excluding pre-repeated rows
        and boundary rates. Rates are ``None`` when there is no eligible
        observation.
    """

    def _contrast(
        recs: list[dict[str, Any]], arm_a: str, arm_b: str, effect_name: str
    ) -> dict[str, Any]:
        """Return the contrast."""
        paired = [
            r
            for r in recs
            if not r["vacuous"]
            and _arm_verdict(r, arm_a) is not None
            and _arm_verdict(r, arm_b) is not None
        ]
        n = len(paired)
        if n == 0:
            return {
                "n_paired": 0,
                f"rate_{arm_a}": None,
                f"rate_{arm_b}": None,
                effect_name: None,
            }
        rate_a = sum(1 for r in paired if _arm_verdict(r, arm_a)) / n
        rate_b = sum(1 for r in paired if _arm_verdict(r, arm_b)) / n
        return {
            "n_paired": n,
            f"rate_{arm_a}": rate_a,
            f"rate_{arm_b}": rate_b,
            effect_name: rate_a - rate_b,
        }

    contrasts: dict[str, Any] = {}
    mismatches: dict[str, bool] = {}
    for arm_a, arm_b, effect_name in CONTRASTS:
        key = f"{arm_a}_vs_{arm_b}"
        contrasts[key] = _contrast(records, arm_a, arm_b, effect_name)
        sets_a = {
            r["fixture"] for r in records if not r["vacuous"] and _arm_verdict(r, arm_a) is not None
        }
        sets_b = {
            r["fixture"] for r in records if not r["vacuous"] and _arm_verdict(r, arm_b) is not None
        }
        mismatches[key] = sets_a != sets_b
    clean_records = [r for r in records if not r["pre_repeated"]]
    contrasts_excluding: dict[str, Any] = {}
    for arm_a, arm_b, effect_name in CONTRASTS:
        key = f"{arm_a}_vs_{arm_b}"
        contrasts_excluding[key] = _contrast(clean_records, arm_a, arm_b, effect_name)
    boundary_rates: dict[str, Any] = {}
    for arm in ARMS:
        cells = [r["arms"][arm] for r in records if r["arms"][arm] is not None]
        boundary_rates[arm] = (
            sum(1 for c in cells if c["boundary_found"]) / len(cells) if cells else None
        )
    delta_signs = {"negative": 0, "zero": 0, "positive": 0}
    for r in records:
        delta = r["delta_tokens"]
        if delta is None:
            continue
        delta_signs["negative" if delta < 0 else "zero" if delta == 0 else "positive"] += 1
    n_pad_evaluable = sum(1 for r in records if r["pad_evaluable"])
    return {
        "n_fixtures": len(records),
        "n_vacuous": sum(1 for r in records if r["vacuous"]),
        "n_pre_repeated": sum(1 for r in records if r["pre_repeated"]),
        "n_echo": sum(1 for r in records if r["echo_fixture"]),
        "n_pad_evaluable": n_pad_evaluable,
        "pad_evaluable_share": (n_pad_evaluable / len(records)) if records else None,
        "delta_sign_counts": delta_signs,
        "contrasts": contrasts,
        "contrasts_excluding_pre_repeated": contrasts_excluding,
        "evaluable_mismatch": mismatches,
        "boundary_found_rates": boundary_rates,
    }


def arm_all_pass(records: list[dict[str, Any]], arm: str) -> bool | None:
    """Combine completed verdicts for one repetition arm.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Candidate ground rows with arm verdicts and vacuous flags.
    arm : str
        Arm name used to look up observations.

    Returns
    -------
    bool or None
        Whether all completed, non-vacuous fixtures passed. Returns ``None``
        when none completed.
    """
    verdicts = [
        _arm_verdict(r, arm)
        for r in records
        if not r["vacuous"] and _arm_verdict(r, arm) is not None
    ]
    if not verdicts:
        return None
    return all(verdicts)
