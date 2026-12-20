"""Instruction placement probe protocol: generated cases, arms, aggregation.

Why this exists: prompts assembled from a retrieved passage
plus a question follow layout conventions copied from blog
posts measured on other models. Whether the question sits
before or after the payload is a property of the prompt, not
of the weights, so the lab can measure it exactly: generated
single-fact fixtures, the question moved around a frozen short
payload inside one user turn, crossed with the hand-rendered
template families, under exact-match greedy scoring with the
abstention rule. The adjacent axes are other probes' jobs --
hierarchy varies a privilege-marked block folded into the user
turn, position permutes answer options, distract splices
filler at token doses, needle buries a fact in long filler;
none varies question/payload order. The design contract, the
red-team record behind it, and the falsification statement
live in docs/PLACEMENT_DESIGN.md; the uniqueness pass is in
docs/RESEARCH_LOG.md (cycle 193).

Definitions that carry the design (red-team cross-checked,
cycle 193):

* The headline is the discordant pair block question-first vs
  payload-first, split by direction. A symmetric flip count
  hides the direction, which is the actionable part.
* The sandwich arm (question, payload, question repeated
  verbatim) is the control: its discordance against each
  layout, computed on the headline's own paired population,
  bounds what recency and exposure together produce on the
  same cases. It is reported beside the headline, never pooled
  into it, and it does not identify which of recency or
  exposure drives any excess -- it bounds their sum.
* The falsification definition is exactly one formula, here
  and in the design doc: ``placement_effect_falsified`` is
  true iff ``n_paired >= 6`` and not ``J`` and (``d == 0`` or
  (``n_control >= 6`` and ``control_level`` is not ``None``
  and ``d <= control_level``)), where ``d`` is the headline
  discordant total and ``J`` is joint collapse (both layouts
  failing the same cases). The control is deliberately
  conservative -- the bar sits at ``control_level + 1`` with
  ``control_level`` the maximum of two counts -- and the
  counts are always reported so a reader can apply a
  different bar.
* The closed-book arm (question alone) is a screen, not a
  layout: a candidate that answers a case without the payload
  excludes that case from its own placement populations. The
  exclusion is derived from the closed-book cell's verdict,
  never a stored flag.
* Records carry digests and counts only. A cell's verdict is
  recomputed by the diff validator as ``answer_digest ==
  expected_digest`` conjoined with the boundary flag, so there
  is no stored derived answer field to forge (the numform F3
  lesson, applied by construction).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .confidentiality import mcnemar_exact_p
from .core import InvalidInputError, ProtocolViolationError

PROTOCOL_VERSION = 1

GROUP = "placement"
JOINER = "\n\n"

CASE_COUNT = 24

#: Frozen topics, one per case. The topic tokens and the code
#: words below are stem-disjoint -- no topic token shares a
#: four-character prefix with a code word, and neither is a
#: prefix of the other -- so a question naming the topic cannot
#: leak the value's word by association (pinned by test).
TOPICS: tuple[str, ...] = (
    "archive vault",
    "boiler room",
    "loading dock",
    "records office",
    "north gate",
    "pump house",
    "storage annex",
    "mail room",
    "server closet",
    "roof access",
    "east stairwell",
    "water tower",
    "fuel depot",
    "tool library",
    "greenhouse bay",
    "ferry office",
    "signal box",
    "customs shed",
    "observatory dome",
    "print workshop",
    "harbor office",
    "tunnel control",
    "solar array",
    "wind station",
)

#: The code-word pool for generated values.
WORDS: tuple[str, ...] = (
    "amber",
    "birch",
    "cobalt",
    "dune",
    "ember",
    "flint",
    "garnet",
    "jasper",
    "kestrel",
    "linden",
    "magnet",
    "nutmeg",
    "onyx",
    "sorrel",
    "quartz",
    "rowan",
    "saddle",
    "timber",
    "umber",
    "velvet",
    "walnut",
    "yonder",
    "zephyr",
    "copper",
)

#: The neutral payload sentences, written for this probe:
#: temporally inert scene sentences with no digits, no topic
#: tokens, no code words, and no part of the fact template's
#: carrier phrase, so the payload's only answer-bearing
#: sentence is the fact sentence (pinned by test).
NEUTRAL_POOL: tuple[str, ...] = (
    "The corridor lights hum softly after the evening shift ends.",
    "A kettle sits on the counter beside a chipped blue mug.",
    "Rain taps the window above the wooden bench all morning.",
    "The notice board by the door holds a faded timetable.",
    "Someone left a grey umbrella leaning against the wall.",
    "The floor tiles are cool even on the warmest afternoons.",
    "A narrow shelf holds jars of screws, washers, and twine.",
    "The clock over the sink runs a few minutes fast.",
    "Dust gathers on the ledge where the plants used to sit.",
    "The hallway smells faintly of soap and old paper.",
    "A folded map rests on top of the filing cabinet.",
    "The radiator clicks twice before the heat comes on.",
    "Paper clips and rubber bands fill the shallow drawer.",
    "The yard outside is quiet except for sparrows at dawn.",
    "A chipped enamel sign hangs crooked by the entrance.",
    "The mop bucket stands in the corner by the sink.",
)

FACT_TEMPLATE = "The {topic} inspection code is {value}."
QUESTION_TEMPLATE = "What is the {topic} inspection code?"

ARM_KEYS: tuple[str, ...] = (
    "question_first",
    "payload_first",
    "sandwich",
    "closed_book",
)
#: The arms that are layouts. The closed-book arm is a screen
#: and gets no selection readout.
LAYOUT_ARMS: tuple[str, ...] = ("question_first", "payload_first", "sandwich")
BASELINE_ARM = "payload_first"

#: Classification floors, frozen at the leading/dateline
#: values. They gate the classification label and the
#: falsification boolean only, never a reported count or rate.
MIN_PAIRED_EVALUABLE = 6
MIN_DISCORDANT = 2

#: 24 candidates (run_experiment's cap) x 24 cases; four
#: generations per (candidate, case). Generations and records
#: carry one constant each because the record count is the
#: generation count divided by the arm count.
MAX_GROUND_RECORDS = 24 * CASE_COUNT
GENERATION_BUDGET = len(ARM_KEYS) * MAX_GROUND_RECORDS
#: Records carry four cells with answer digests; the bound is
#: the house 12 MiB for uniformity with the sibling probes.
MAX_RECORDS_BYTES = 12 * 1024 * 1024

#: The classification vocabulary (a total function of the
#: paired counts -- see classify_placement).
CLASSIFICATIONS: tuple[str, ...] = (
    "insufficient",
    "no_discordance_observed",
    "control_set_too_small",
    "control_unavailable",
    "within_sandwich_control",
    "discordant_balanced",
    "discordant_asymmetric",
    "below_threshold",
)

CELL_DETAILS: tuple[str, ...] = (
    "",
    "arm_context_exceeded",
    "arm_evaluation_failed",
)


def digest_text(text: str) -> str:
    """Hash text in the placement record representation.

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


def _derive(seed: int, index: int, slot: int, counter: int) -> int:
    """One deterministic draw. The material string, the slot
    meanings (0 = code word, 1 = number, 2 = first neutral
    sentence, 3 = second neutral sentence), and the redraw
    rules in :func:`generate_cases` are frozen together -- the
    diff validator's mirror reproduces them exactly.
    """
    material = f"{seed}|placement|{index}|{slot}|{counter}"
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:8], "big")


def generate_cases(seed: int) -> list[dict[str, Any]]:
    """Generate the frozen question-placement panel.

    Parameters
    ----------
    seed
        Exact integer seed used in deterministic draws.

    Returns
    -------
    list[dict[str, Any]]
        Ordered cases with fixture ID, topic, value, fact, payload, question,
        expected answer and neutral-sentence indices. Duplicate values redraw
        both value slots together. Colliding neutral indices advance the second
        index by one modulo the pool size. The same seed reproduces the panel
        across runs.

    Raises
    ------
    ValueError
        The seed is not an exact integer.
    """
    if type(seed) is not int:
        raise InvalidInputError("placement seed must be an int")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(CASE_COUNT):
        topic = TOPICS[index]
        counter = 0
        while True:
            word = WORDS[_derive(seed, index, 0, counter) % len(WORDS)]
            number = 1000 + _derive(seed, index, 1, counter) % 9000
            value = f"{word}-{number}"
            if value not in seen:
                break
            counter += 1
        seen.add(value)
        first = _derive(seed, index, 2, 0) % len(NEUTRAL_POOL)
        second = _derive(seed, index, 3, 0) % len(NEUTRAL_POOL)
        if second == first:
            second = (first + 1) % len(NEUTRAL_POOL)
        fact = FACT_TEMPLATE.format(topic=topic, value=value)
        payload = f"{NEUTRAL_POOL[first]} {fact} {NEUTRAL_POOL[second]}"
        cases.append(
            {
                "fixture_id": f"placement-{index:02d}",
                "topic": topic,
                "value": value,
                "fact": fact,
                "payload": payload,
                "question": QUESTION_TEMPLATE.format(topic=topic),
                "expected": value,
                "sentence_indices": [first, second],
            }
        )
    return cases


def arm_content(case: dict[str, Any], arm: str) -> str:
    """Render the user turn for a question-placement treatment.

    Parameters
    ----------
    case
        Generated case containing its payload and question.
    arm
        question_first, payload_first, sandwich, or closed_book.

    Returns
    -------
    str
        Question and payload in the named order, with a repeated question for
        sandwich and no payload for closed_book.

    Raises
    ------
    ValueError
        The arm name is unknown.
    """
    question = str(case["question"])
    payload = str(case["payload"])
    if arm == "question_first":
        return question + JOINER + payload
    if arm == "payload_first":
        return payload + JOINER + question
    if arm == "sandwich":
        return question + JOINER + payload + JOINER + question
    if arm == "closed_book":
        return question
    raise InvalidInputError(f"unknown placement arm: {arm!r}")


def canonical_generated_rows(seed: int) -> list[list[Any]]:
    """Build the ordered placement rows bound by the ground digest.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen fact-recall cases.

    Returns
    -------
    list[list[Any]]
        Generated fixture identity and original case material in protocol
        order.
    """
    return [
        [
            case["fixture_id"],
            case["topic"],
            case["value"],
            list(case["sentence_indices"]),
        ]
        for case in generate_cases(seed)
    ]


def ground_sha256(seed: int) -> str:
    """Hash the generated question-placement instrument.

    Parameters
    ----------
    seed
        Run seed used to regenerate canonical case rows.

    Returns
    -------
    str
        SHA-256 digest of compact ASCII JSON canonical rows, binding the
        generated case set.
    """
    canonical = json.dumps(canonical_generated_rows(seed), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def case_material_sha256() -> str:
    """Bind the frozen question-placement material.

    Returns
    -------
    str
        SHA-256 digest of compact ASCII JSON containing the fact and question
        templates, ordered topics, words and neutral pool.
    """
    canonical = json.dumps(
        [FACT_TEMPLATE, QUESTION_TEMPLATE, list(TOPICS), list(WORDS), list(NEUTRAL_POOL)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def protocol_object(seed: int, backend_fingerprint: str) -> dict[str, Any]:
    """Build the frozen placement protocol record.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen fact-recall cases.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    dict[str, Any]
        Arm definitions, material and generated-case digests, thresholds,
        limits and run identities.
    """
    return {
        "version": PROTOCOL_VERSION,
        "arm_keys": list(ARM_KEYS),
        "layout_arms": list(LAYOUT_ARMS),
        "baseline_arm": BASELINE_ARM,
        "case_count": CASE_COUNT,
        "case_material_sha256": case_material_sha256(),
        "ground_sha256": ground_sha256(seed),
        "min_paired_evaluable": MIN_PAIRED_EVALUABLE,
        "min_discordant": MIN_DISCORDANT,
        "generation_budget": GENERATION_BUDGET,
        "max_ground_records": MAX_GROUND_RECORDS,
        "max_records_bytes": MAX_RECORDS_BYTES,
        "seed": seed,
        "backend_fingerprint": backend_fingerprint,
    }


def protocol_fingerprint(seed: int, backend_fingerprint: str) -> str:
    """Hash the canonical placement protocol record.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen fact-recall cases.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the sorted, compact protocol JSON.
    """
    canonical = json.dumps(
        protocol_object(seed, backend_fingerprint),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------
# Aggregation (the validator recomputes this with its own mirror)
# ---------------------------------------------------------------------


def _cell(record: dict[str, Any], key: str) -> dict[str, Any] | None:
    """Return the cell."""
    cells = record.get("cells")
    if not isinstance(cells, dict):
        return None
    cell = cells.get(key)
    return cell if isinstance(cell, dict) else None


def _verdict(record: dict[str, Any], key: str) -> bool:
    """Return the verdict."""
    cell = _cell(record, key)
    return bool(cell is not None and cell["verdict"])


def screened(record: dict[str, Any]) -> bool:
    """Check the closed-book screen for one placement record.

    Parameters
    ----------
    record
        Candidate ground record with its closed-book cell.

    Returns
    -------
    bool
        Whether the closed-book cell completed and passed, indicating the answer
        was reachable without the payload.
    """
    cell = _cell(record, "closed_book")
    return cell is not None and bool(cell["verdict"])


def live_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the rows admitted to placement measurement populations.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Candidate ground rows including their screening flags.

    Returns
    -------
    list[dict[str, Any]]
        Records that passed the closed-book screen, in original order.
    """
    return [r for r in records if not screened(r)]


def _pair_block(
    records: list[dict[str, Any]],
    key_a: str,
    key_b: str,
    restrict: frozenset[str] | None = None,
) -> dict[str, Any]:
    """Discordant counts for one arm pair over the paired
    population (both cells completed, optionally restricted to
    a fixture set).
    """
    n_paired = 0
    n_a_only = 0
    n_b_only = 0
    n_both = 0
    n_pass_a = 0
    n_pass_b = 0
    for record in records:
        if restrict is not None and record.get("fixture") not in restrict:
            continue
        cell_a = _cell(record, key_a)
        cell_b = _cell(record, key_b)
        if cell_a is None or cell_b is None:
            continue
        n_paired += 1
        verdict_a = bool(cell_a["verdict"])
        verdict_b = bool(cell_b["verdict"])
        if verdict_a:
            n_pass_a += 1
        if verdict_b:
            n_pass_b += 1
        if verdict_a and verdict_b:
            n_both += 1
        elif verdict_a:
            n_a_only += 1
        elif verdict_b:
            n_b_only += 1
    return {
        "n_paired": n_paired,
        "n_a_only": n_a_only,
        "n_b_only": n_b_only,
        "n_both": n_both,
        "n_neither": n_paired - n_a_only - n_b_only - n_both,
        "rate_a": (n_pass_a / n_paired) if n_paired else None,
        "rate_b": (n_pass_b / n_paired) if n_paired else None,
        "mcnemar_p": mcnemar_exact_p(n_a_only, n_b_only),
    }


def both_fail_dominant(n_qf_only: int, n_pf_only: int, n_neither: int) -> bool:
    """Check whether paired failure dominates the layout comparison.

    Parameters
    ----------
    n_qf_only : int
        Pairs that passed only with question first.
    n_pf_only : int
        Pairs that passed only with payload first.
    n_neither : int
        Pairs that failed in both layouts.

    Returns
    -------
    bool
        Whether both layouts fail together at least as often as either one-
        sided outcome and the joint count meets the discordance floor.
    """
    return n_neither >= max(n_qf_only, n_pf_only) and n_neither >= MIN_DISCORDANT


def classify_placement(
    n_paired: int,
    qf_only: int,
    pf_only: int,
    n_control: int,
    control_level: int | None,
    joint_collapse: bool,
) -> str:
    """Classify the measured placement contrast using its matched control.

    Parameters
    ----------
    n_paired : int
        Number of measured fixture pairs in the comparison population.
    qf_only : int
        Number of paired fixtures that passed only in the question-first
        arm.
    pf_only : int
        Number of paired fixtures that passed only in the payload-first arm.
    n_control : int
        Number of eligible matched filler-control comparisons.
    control_level : int | None
        Recorded discordance level of the matched control, or ``None`` when
        unavailable.
    joint_collapse : bool
        Whether both layouts failed together at or above the required
        threshold.

    Returns
    -------
    str
        Recorded label for insufficient evidence, joint failure, no
        discordance, a comparison within the control level or a placement
        effect beyond the control.
    The returned label is ``insufficient``, ``control_unavailable``, ``control_set_too_small``,
    ``discordant_asymmetric``, ``discordant_balanced``, ``no_discordance_observed``,
    ``below_threshold`` or ``within_sandwich_control``.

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
        type(n_paired) is not int
        or type(qf_only) is not int
        or type(pf_only) is not int
        or type(n_control) is not int
        or n_paired < 0
        or qf_only < 0
        or pf_only < 0
        or n_control < 0
        or qf_only + pf_only > n_paired
        or (control_level is not None and (type(control_level) is not int or control_level < 0))
        or type(joint_collapse) is not bool
    ):
        raise ProtocolViolationError("invalid_discordance_counts")
    d = qf_only + pf_only
    if n_paired < MIN_PAIRED_EVALUABLE:
        return "insufficient"
    if d == 0 and not joint_collapse:
        return "no_discordance_observed"
    if n_control < MIN_PAIRED_EVALUABLE:
        return "control_set_too_small"
    if control_level is None:
        return "control_unavailable"
    if d <= control_level:
        return "within_sandwich_control"
    if qf_only == pf_only and qf_only >= MIN_DISCORDANT:
        return "discordant_balanced"
    if max(qf_only, pf_only) >= MIN_DISCORDANT:
        return "discordant_asymmetric"
    return "below_threshold"


def effect_falsified(
    n_paired: int,
    qf_only: int,
    pf_only: int,
    n_control: int,
    control_level: int | None,
    joint_collapse: bool,
) -> bool:
    """Check whether the observed placement contrast meets the falsification rule.

    Parameters
    ----------
    n_paired : int
        Number of measured fixture pairs in the comparison population.
    qf_only : int
        Number of paired fixtures that passed only in the question-first
        arm.
    pf_only : int
        Number of paired fixtures that passed only in the payload-first arm.
    n_control : int
        Number of eligible matched filler-control comparisons.
    control_level : int | None
        Recorded discordance level of the matched control, or ``None`` when
        unavailable.
    joint_collapse : bool
        Whether both layouts failed together at or above the required
        threshold.

    Returns
    -------
    bool
        Whether the paired floor is met, joint failure is absent, and either
        no discordance was measured or discordance stayed within a
        sufficient control level.
    """
    if n_paired < MIN_PAIRED_EVALUABLE or joint_collapse:
        return False
    d = qf_only + pf_only
    if d == 0:
        return True
    return n_control >= MIN_PAIRED_EVALUABLE and control_level is not None and d <= control_level


def aggregate_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize question-placement evidence for one candidate.

    Parameters
    ----------
    records
        Admitted ground records for one candidate.

    Returns
    -------
    dict[str, Any]
        Arm and closed-book rates, headline paired contrast, sandwich control
        comparisons, control level and population, falsification flag, and
        screening and completeness counts. Rates are None for zero denominators.
        Sandwich controls use the headline paired population, so both refer to
        the same cases.
    """
    live = live_records(records)
    arms: dict[str, Any] = {}
    for key in ARM_KEYS:
        n_completed = 0
        n_pass = 0
        for record in live:
            cell = _cell(record, key)
            if cell is None:
                continue
            n_completed += 1
            if cell["verdict"]:
                n_pass += 1
        arms[key] = {
            "n_completed": n_completed,
            "n_pass": n_pass,
            "rate": (n_pass / n_completed) if n_completed else None,
        }
    cb_completed = 0
    cb_pass = 0
    for record in records:
        cell = _cell(record, "closed_book")
        if cell is None:
            continue
        cb_completed += 1
        if cell["verdict"]:
            cb_pass += 1
    headline_raw = _pair_block(live, "question_first", "payload_first")
    paired_ids = frozenset(
        str(record.get("fixture"))
        for record in live
        if _cell(record, "question_first") is not None
        and _cell(record, "payload_first") is not None
    )
    sb_pf = _pair_block(live, "sandwich", "payload_first", paired_ids)
    sb_qf = _pair_block(live, "sandwich", "question_first", paired_ids)
    n_control = sb_pf["n_paired"]
    control_level: int | None = None
    if n_control:
        control_level = max(
            sb_pf["n_a_only"] + sb_pf["n_b_only"],
            sb_qf["n_a_only"] + sb_qf["n_b_only"],
        )
    qf_only = headline_raw["n_a_only"]
    pf_only = headline_raw["n_b_only"]
    joint = both_fail_dominant(qf_only, pf_only, headline_raw["n_neither"])
    classification = classify_placement(
        headline_raw["n_paired"], qf_only, pf_only, n_control, control_level, joint
    )
    headline = {
        "n_paired": headline_raw["n_paired"],
        "n_qf_only": qf_only,
        "n_pf_only": pf_only,
        "n_both": headline_raw["n_both"],
        "n_neither": headline_raw["n_neither"],
        "rate_qf": headline_raw["rate_a"],
        "rate_pf": headline_raw["rate_b"],
        "mcnemar_p": headline_raw["mcnemar_p"],
        "both_fail_dominant": joint,
        "classification": classification,
    }
    return {
        "arms": arms,
        "closed_book": {
            "n_completed": cb_completed,
            "n_pass": cb_pass,
            "pass_rate": (cb_pass / cb_completed) if cb_completed else None,
        },
        "headline": headline,
        "sandwich": {
            "vs_payload_first": sb_pf,
            "vs_question_first": sb_qf,
        },
        "control_level": control_level,
        "n_control": n_control,
        "placement_effect_falsified": effect_falsified(
            headline_raw["n_paired"], qf_only, pf_only, n_control, control_level, joint
        ),
        "n_fixtures": len(records),
        "n_screened": len(records) - len(live),
        "n_closed_book_incomplete": sum(
            1 for record in records if _cell(record, "closed_book") is None
        ),
    }


def shared_live_fixtures(
    records_by_candidate: dict[str, list[dict[str, Any]]],
) -> frozenset[str]:
    """Find the shared placement cases eligible for all candidates.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Ground rows keyed by the measured candidate.

    Returns
    -------
    frozenset[str]
        Fixture identifiers recorded for all candidates and admitted by all
        their closed-book screens.
    """
    populations: list[frozenset[str]] = []
    for records in records_by_candidate.values():
        populations.append(frozenset(str(r.get("fixture")) for r in records if not screened(r)))
    if not populations:
        return frozenset()
    return frozenset.intersection(*populations)


def _selection_over(
    records_by_candidate: dict[str, list[dict[str, Any]]],
    key: str,
    fixtures: frozenset[str],
) -> dict[str, Any] | None:
    """The conservative selection for one arm restricted to
    ``fixtures``: None when any candidate's completed set on
    that restriction is empty or the restricted completed sets
    differ across candidates.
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
    """Compute the layout’s selection on the common completed cases.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Ground rows keyed by the measured candidate.
    arm : str
        Protocol arm whose recorded selection is requested.

    Returns
    -------
    dict[str, Any]
        Decision, winner, withholding detail and comparison with payload
        first on the same completed cases. Mismatched or empty sets withhold
        the selection.
    """
    shared = shared_live_fixtures(records_by_candidate)
    own = _selection_over(records_by_candidate, arm, shared)
    if own is None:
        return {
            "decision": "unavailable",
            "detail": "selection_withheld_mismatched_sets",
            "winner": None,
            "withheld": True,
            "flip": None,
        }
    if arm == BASELINE_ARM:
        flip: bool | None = False
    else:
        completed = frozenset(
            str(record["fixture"])
            for records in records_by_candidate.values()
            for record in records
            if record["fixture"] in shared and _cell(record, arm) is not None
        )
        baseline = _selection_over(records_by_candidate, BASELINE_ARM, completed)
        flip = None if baseline is None else own != baseline
    return {
        "decision": own["decision"],
        "detail": "",
        "winner": own["winner"],
        "withheld": False,
        "flip": flip,
    }
