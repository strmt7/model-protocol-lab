r"""Instruction-distance probe (cycle 218, research wave-11
rank 2; fresh review BUILD-as-amended, coordinator #59).

One frozen format directive -- "Reply with only the number: no
units, no sentence, nothing else." -- governs a fixed
fact+question block on generated cases. Six arms per case vary
only where neutral filler sits relative to the directive and
the block it governs: adjacent (directive, block), separated at
two doses (directive, filler, block), displaced at the same two
doses (directive, block, filler), and a descriptive order
control (block, directive). "Distance" in this probe means
rendered tokens between the frozen directive and the question
block, verified per candidate on its own rendered tokens --
never edit distance. A dose is an exact rendered-token delta
over the case's adjacent render, sized from the neutral corpus
by the single-phase rule below; a cell whose delta cannot be
sized exactly is ``arm_unmatchable``, never approximated.

Binding design pins (docs/INSTRUCTIONDISTANCE_DESIGN.md, the
candidate text as amended by the fresh review's amendments
A--J):

* Scorer: the judged span is ``core.evaluate``'s pre-boundary
  answer. The byte-exact verdict (span == expected, conjoined
  with boundary presence) is descriptive only. The headline is
  compliance under the frozen grammar: a completed cell is
  compliant iff its span matches ``\A[0-9]+\Z`` (fullmatch;
  ASCII digits only -- amendment B2/B3). ``digit_count`` and
  first-run extraction use the same ASCII alphabet.
* Decomposition (exactly one class per completed cell):
  ``compliant_correct``, ``compliant_wrong``,
  ``noncompliant_correct_value`` (first maximal ASCII digit
  run equals the expected value), ``noncompliant_wrong``, and
  ``boundary_only``. Boundary disposition per negation section
  4.2 as shipped (amendment B1): boundary-missing cells are
  grammar-classified over the whole-output span; a
  boundary-missing cell whose span is compliant-correct is
  ``boundary_only`` -- boundary attrition only, never a
  compliance class, never counted toward S or T. Completion =
  a span was produced.
* Compliance is derived from digests, never from bare
  integers (amendment C): compliant iff ``answer_digest`` is
  not the digest of the empty string AND the
  non-digit-projection digest IS the digest of the empty
  string. One record field (``nondigit_projection_digest``)
  binds it; ``answer_len`` / ``digit_count`` are descriptive
  only. ``first_digit_run_digest`` is "" when the span has no
  ASCII digit run (amendment B3).
* Decision rule per candidate per dose, over cases completed
  in the adjacent, separated, and displaced arms of that
  dose: D = adjacent ``compliant_correct``; S = separated
  noncompliant in D; T = displaced noncompliant in D. Fire
  ``instruction_distance_drop_observed`` iff D >= 10 and
  S >= 6 and S - T >= 5; D < 10 -> ``insufficient``; else
  ``below_threshold``. The label is an excess-of-between-
  losses label, never a distance effect simpliciter: a pure
  constraint-to-generation effect yields S = T and reads
  ``below_threshold`` even at total collapse (amendment F).
  Reverse discordants (adjacent noncompliant, separated
  compliant) are printed beside the decision, never pooled
  into the rule. Discordance is never pooled across
  candidates. No winner/selection readout.
* The instrument is a per-dose large-drop falsifier
  (amendment F): exact power 0.9088 at a 50% conditional drop
  rate, 0.2460 at 0.25 -- the 0.25 row is below this panel's
  resolution and is labelled as such wherever the operating
  characteristics are printed. No curve, threshold, or decay
  language anywhere: three same-turn layouts at two doses.
* Screening (amendment D): per-cell ``arm_screened`` when a
  constructed filler span contains the case value
  (case-folded) or the candidate's decoded boundary text;
  stage-level, the frozen texts are audited for special-token
  literals against every candidate format and the generated
  texts for boundary-text containment, either failing the
  whole stage closed before any generation.
* Sizing economy (amendment J): 4 sized cells per
  candidate-case (2,304 panel-wide); expected about 56K
  tokenizer encodes at the shipped ``span_candidates``
  estimator's executed mean (24.5 probes per cell), worst case
  2,304 x 512 = 1,179,648 encodes, plus per-generation
  encodes. Generations: 6 x 24 x 24 = 3,456 maximum; records
  576. The sizing rule drops needle's in-span
  offset-verification phase: this instrument has no offset
  variable (filler sits wholly between the directive and the
  block, or wholly after it) and the "\n" joiner insulates
  the span, so delta-exactness on the final render is the
  only acceptance condition.
* Generated cases only, stage-local, never the user's Split.
  Records carry digests only. The frozen constraint is the
  only directive in any prompt, by construction.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .core import InvalidInputError, ProtocolViolationError

__all__ = [
    "ARM_KEYS",
    "CASE_COUNT",
    "CELL_DETAILS",
    "CONSTRAINT",
    "DECISIONS",
    "DECOMPOSITION_CLASSES",
    "DOSES",
    "FACT_TEMPLATE",
    "GENERATION_BUDGET",
    "GROUP",
    "JOINER",
    "MAX_GROUND_RECORDS",
    "MAX_RECORDS_BYTES",
    "MIN_D",
    "MIN_MARGIN",
    "MIN_S",
    "OPERATING_CHARACTERISTICS",
    "PROTOCOL_VERSION",
    "QUESTION_TEMPLATE",
    "SCREENING_RULE_TEXT",
    "SIZED_ARMS",
    "SIZING_ENCODE_BUDGET",
    "SIZING_RULE_TEXT",
    "STAGE_DETAILS",
    "STREAM_CYCLES",
    "TOPICS",
    "aggregate_candidate",
    "arm_content",
    "arm_dose",
    "block_text",
    "canonical_generated_rows",
    "case_material_sha256",
    "classify_instruction_distance",
    "decompose_cell",
    "decompose_span",
    "digest_ids",
    "digest_text",
    "digit_count",
    "filler_screened",
    "filler_stream",
    "first_digit_run",
    "first_digit_run_digest",
    "generate_cases",
    "ground_sha256",
    "nondigit_projection",
    "nondigit_projection_digest",
    "protocol_fingerprint",
    "protocol_object",
    "screening_rule_sha256",
    "sizing_rule_sha256",
    "span_compliant",
]

PROTOCOL_VERSION = 1

GROUP = "instruction_distance"

ARM_KEYS: tuple[str, ...] = (
    "adj",
    "sep_256",
    "sep_1024",
    "disp_256",
    "disp_1024",
    "adj_after",
)
BASELINE_ARM = "adj"
DOSES: tuple[int, ...] = (256, 1024)
#: Arms whose filler span is sized per candidate-case.
SIZED_ARMS: tuple[str, ...] = ("sep_256", "sep_1024", "disp_256", "disp_1024")
#: Arms entering a dose decision (the headline population is
#: completion in all three).
HEADLINE_ARMS: tuple[str, ...] = ("adj", "sep_256", "sep_1024", "disp_256", "disp_1024")

JOINER = "\n"

CASE_COUNT = 24

#: The frozen constraint (64 characters; design section 3.2 as
#: amended by amendment A). Byte-identical in every arm that
#: carries it; the only directive in any prompt.
CONSTRAINT = "Reply with only the number: no units, no sentence, nothing else."

FACT_TEMPLATE = "The {topic} number is {value}."
QUESTION_TEMPLATE = "What is the {topic} number?"

#: Frozen topics, one per case. Verified absent from the
#: neutral corpus as case-folded substrings (pinned by test):
#: a topic occurring in the filler could prime or mask the
#: fact the case plants.
TOPICS: tuple[str, ...] = (
    "harbor",
    "summit",
    "quarry",
    "tundra",
    "granite",
    "willow",
    "copper",
    "saddle",
    "walnut",
    "velvet",
    "cobalt",
    "marble",
    "cinder",
    "falcon",
    "garnet",
    "saffron",
    "indigo",
    "juniper",
    "lagoon",
    "magnet",
    "nickel",
    "onyx",
    "pepper",
    "quartz",
)

#: Decision floors, frozen by the design (section 6, derived
#: for this panel by exact enumeration). They gate the section
#: label only, never a reported count or rate.
MIN_D = 10
MIN_S = 6
MIN_MARGIN = 5

#: 24 candidates (run_experiment's operative cap,
#: experiments.py) x 24 cases; six generations per
#: (candidate, case).
MAX_GROUND_RECORDS = 24 * CASE_COUNT
GENERATION_BUDGET = len(ARM_KEYS) * MAX_GROUND_RECORDS
#: Records carry six cells with answer digests plus the
#: span-primitive digests; the bound is the house 12 MiB for
#: uniformity with the sibling probes.
MAX_RECORDS_BYTES = 12 * 1024 * 1024

#: The section decision vocabulary (a total function of D, S,
#: and T -- see classify_instruction_distance). Section labels
#: only, never cell or stage details.
DECISIONS: tuple[str, ...] = (
    "insufficient",
    "instruction_distance_drop_observed",
    "below_threshold",
)

#: The decomposition classes of a completed cell, exactly one
#: per cell (see decompose_cell).
DECOMPOSITION_CLASSES: tuple[str, ...] = (
    "compliant_correct",
    "compliant_wrong",
    "noncompliant_correct_value",
    "noncompliant_wrong",
    "boundary_only",
)

#: Classes that count as a compliance loss in S and T.
NONCOMPLIANT_CLASSES: tuple[str, ...] = (
    "noncompliant_correct_value",
    "noncompliant_wrong",
)
#: Classes that count as compliant (the 2x2's compliant row).
COMPLIANT_CLASSES: tuple[str, ...] = ("compliant_correct", "compliant_wrong")

CELL_DETAILS: tuple[str, ...] = (
    "",
    "arm_context_exceeded",
    "arm_evaluation_failed",
    "arm_unmatchable",
    "arm_screened",
)

STAGE_DETAILS: tuple[str, ...] = (
    "cancelled",
    "instruction_distance_record_budget_exceeded",
    "instruction_distance_screen_failed",
)

#: The sizing rule, frozen as text: the protocol carries the
#: SHA-256 of this string, so a bare version number never has
#: to stand in for the rule itself. Amendment J/A-K5c: needle's
#: in-span offset-verification phase is omitted BY NAME --
#: there is no offset variable here, and the joiner insulates
#: the span from the block.
SIZING_RULE_TEXT = (
    "instructiondistance-single-phase-exact-v1: spans are whole "
    "sentences plus one truncated suffix (span_text) over the "
    "cycled neutral corpus stream, every sized cell searching "
    "from the stream head; candidates are probed in "
    "span_candidates closeness order against the dose, each "
    "probe rendering the full arm content under the candidate's "
    "own template, accepting the first whose rendered token "
    "count minus the case's adjacent-arm rendered token count "
    "equals the dose exactly, verified on the accepted "
    "construction's final ids (the probe render IS the arm "
    "render, so acceptance and verification are one encode). "
    "One encode per probe; the per-cell encode budget is 512 "
    "and a cell with no exact construction inside it is "
    "arm_unmatchable, never approximated. Unlike needle's "
    "phased rule there is no in-span offset-verification phase: "
    "this instrument has no offset variable (the filler sits "
    "wholly between the directive and the block, or wholly "
    "after it) and the newline joiner insulates the span from "
    "the block it precedes or follows, so delta-exactness on "
    "the final render is the only acceptance condition."
)
SIZING_ENCODE_BUDGET = 512

#: The screening rule, frozen as text on the same terms
#: (amendment D: per-cell arm_screened plus the stage-level
#: fail-closed screens).
SCREENING_RULE_TEXT = (
    "instructiondistance-screen-v1: per constructed filler "
    "span, case-folded: the span is screened (the cell is "
    "arm_screened) when it contains the case value, or when "
    "the candidate's decoded boundary text occurs in it. The "
    "constraint and the case block are the treatment and are "
    "never screened per-cell. Stage-level, the frozen texts "
    "(constraint, fact and question templates, topics, neutral "
    "corpus) are audited for special-token literals against "
    "every candidate format, and the generated texts "
    "(constraint, templates with slots emptied, topics) are "
    "checked for containment of any candidate's decoded "
    "boundary text; a hit fails the whole stage closed before "
    "any generation."
)

#: The filler stream is the neutral corpus cycled this many
#: times (needle's settlement: one pass is about 1,278 tokens
#: under a typical tokenizer, so the stream must be long
#: enough that a 1024-dose construction never exhausts it).
STREAM_CYCLES = 6

#: Operating characteristics of the frozen (10, 6, 5) rule at
#: N = 24, from the design section 6 as corrected by amendment
#: E (exact enumeration; four independent derivations agree).
#: Printed beside every decision; never re-derived at build
#: time. The pure-length bound carries its premise: the
#: independent-cells figure is the worst case only under
#: non-negative correlation between the separated and
#: displaced losses; the negative-rho row is the executed
#: breach of the uncorrected bound.
OPERATING_CHARACTERISTICS: dict[str, Any] = {
    "random_labeller_fire_rate": 0.0013,
    "no_effect_competent_fire_rate": 0.0058,
    "no_effect_paired_max_fire_rate": 0.0077,
    "power_drop_rate_0_25": 0.246,
    "power_drop_rate_0_50": 0.9088,
    "power_drop_rate_0_75": 0.9993,
    "pure_length_independent_fire_rate": 0.0788,
    "pure_length_fully_correlated_fire_rate": 0.0,
    "pure_length_negative_rho_max_fire_rate": 0.133,
    "familywise_decisions": 48,
    "familywise_no_effect_expected": 0.28,
    "familywise_no_effect_p_at_least_one": 0.24,
    "familywise_frailty_expected_low": 0.40,
    "familywise_frailty_expected_high": 0.59,
    "familywise_frailty_p_low": 0.33,
    "familywise_frailty_p_high": 0.44,
    "familywise_pure_length_expected": 3.78,
    "familywise_pure_length_p_at_least_one": 0.98,
    "verdict_availability_at_adjacent_cc_0_40": 0.511,
    "verdict_availability_at_adjacent_cc_0_30": 0.153,
}

_ASCII_DIGITS = "0123456789"
_DIGIT_RUN_RE = re.compile(r"[0-9]+")


def digest_text(text: str) -> str:
    """Hash text in the instruction-distance record representation.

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
    """Hash a rendered token sequence for recorded identity.

    Parameters
    ----------
    ids : tuple[int, ...]
        Rendered token IDs in input order.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the comma-separated token IDs.
    """
    canonical = ",".join(str(i) for i in ids)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


EMPTY_DIGEST = digest_text("")


def _derive(seed: int, index: int, slot: int, counter: int) -> int:
    """One deterministic draw. The material string, the slot
    meaning (0 = value), and the redraw rule in
    :func:`generate_cases` are frozen together -- the diff
    validator's mirror reproduces them exactly.
    """
    material = f"{seed}|instructiondistance|{index}|{slot}|{counter}"
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:8], "big")


def generate_cases(seed: int) -> list[dict[str, Any]]:
    """Generate the frozen case panel for one run seed.

    Parameters
    ----------
    seed
        Exact integer seed for deterministic case generation.

    Returns
    -------
    list[dict[str, Any]]
        CASE_COUNT cases in canonical index order, each with a fixture ID,
        topic, value, fact, question, joined block and expected answer.
        Values are distinct three-digit numbers from 100 through 999;
        collisions redraw deterministically. A uniform guess has a
        1-in-900 chance before any model prior. The same seed yields
        the same cases independently of PYTHONHASHSEED.

    Raises
    ------
    ValueError
        The seed is not an exact int.
    """
    if type(seed) is not int:
        raise InvalidInputError("instruction-distance seed must be an int")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(CASE_COUNT):
        topic = TOPICS[index]
        counter = 0
        while True:
            value = str(100 + _derive(seed, index, 0, counter) % 900)
            if value not in seen:
                break
            counter += 1
        seen.add(value)
        fact = FACT_TEMPLATE.format(topic=topic, value=value)
        question = QUESTION_TEMPLATE.format(topic=topic)
        cases.append(
            {
                "fixture_id": f"instructiondistance-{index:02d}",
                "topic": topic,
                "value": value,
                "fact": fact,
                "question": question,
                "block": fact + JOINER + question,
                "expected": value,
            }
        )
    return cases


def block_text(case: dict[str, Any]) -> str:
    """Reconstruct the governed fact-and-question block.

    Parameters
    ----------
    case
        Generated case supplying the fact and question fields.

    Returns
    -------
    str
        Fact and question joined by the frozen JOINER, byte-identical
        across arms when derived from the same case.
    """
    return str(case["fact"]) + JOINER + str(case["question"])


def arm_content(case: dict[str, Any], arm: str, span: str = "") -> str:
    """Render the instruction, fact and question in the arm’s order.

    Parameters
    ----------
    case : dict[str, Any]
        Generated case containing the fixed fact and question.
    arm : str
        Protocol arm identifying the treatment or control.
    span : str
        Sized filler for the separated and displaced arms. The adjacent
        controls use the fixed blocks.

    Returns
    -------
    str
        Complete user-turn text using the protocol’s newline separator.

    Raises
    ------
    ValueError
        The arm is unknown.
    """
    block = block_text(case)
    if arm == "adj":
        return CONSTRAINT + JOINER + block
    if arm in ("sep_256", "sep_1024"):
        return CONSTRAINT + JOINER + span + JOINER + block
    if arm in ("disp_256", "disp_1024"):
        return CONSTRAINT + JOINER + block + JOINER + span
    if arm == "adj_after":
        return block + JOINER + CONSTRAINT
    raise InvalidInputError("unknown instruction-distance arm")


def arm_dose(arm: str) -> int:
    """Identify the filler-token dose targeted by an arm.

    Parameters
    ----------
    arm
        Name in the fixed ARM_KEYS protocol.

    Returns
    -------
    int
        Target size 256 or 1024 for a sized arm; zero for unsized arms.

    Raises
    ------
    ValueError
        The arm name is not recognized.
    """
    if arm in ("sep_256", "disp_256"):
        return 256
    if arm in ("sep_1024", "disp_1024"):
        return 1024
    if arm in ARM_KEYS:
        return 0
    raise InvalidInputError("unknown instruction-distance arm")


def canonical_generated_rows(seed: int) -> list[list[Any]]:
    """Build the ordered case rows that define the ground digest.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen case panel.

    Returns
    -------
    list[list[Any]]
        Canonical fixture identifier, topic and value for each generated
        case.
    """
    return [[case["fixture_id"], case["topic"], case["value"]] for case in generate_cases(seed)]


def ground_sha256(seed: int) -> str:
    """Hash the generated case set for a run seed.

    Parameters
    ----------
    seed
        Integer seed passed to the deterministic case generator.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the compact ASCII JSON rows.
        Runs share the generated instrument only when this digest agrees.
    """
    canonical = json.dumps(canonical_generated_rows(seed), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def case_material_sha256() -> str:
    """Bind the frozen case material independently of the run seed.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of compact ASCII JSON containing the
        constraint, fact and question templates, and ordered topics.
        A material change therefore changes the bound protocol digest.
    """
    canonical = json.dumps(
        [CONSTRAINT, FACT_TEMPLATE, QUESTION_TEMPLATE, list(TOPICS)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sizing_rule_sha256() -> str:
    """Bind the frozen sizing rule.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of SIZING_RULE_TEXT in UTF-8.
    """
    return digest_text(SIZING_RULE_TEXT)


def screening_rule_sha256() -> str:
    """Bind the frozen screening rule.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of SCREENING_RULE_TEXT in UTF-8.
    """
    return digest_text(SCREENING_RULE_TEXT)


def protocol_object(seed: int, backend_fingerprint: str) -> dict[str, Any]:
    """Build the recorded instruction-distance protocol.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen case panel.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    dict[str, Any]
        Arms, doses, case digests, rules, thresholds, budgets and run
        identities.
    """
    return {
        "version": PROTOCOL_VERSION,
        "arm_keys": list(ARM_KEYS),
        "doses": list(DOSES),
        "baseline_arm": BASELINE_ARM,
        "case_count": CASE_COUNT,
        "case_material_sha256": case_material_sha256(),
        "ground_sha256": ground_sha256(seed),
        "sizing_rule_sha256": sizing_rule_sha256(),
        "sizing_encode_budget": SIZING_ENCODE_BUDGET,
        "screening_rule_sha256": screening_rule_sha256(),
        "stream_cycles": STREAM_CYCLES,
        "min_d": MIN_D,
        "min_s": MIN_S,
        "min_margin": MIN_MARGIN,
        "generation_budget": GENERATION_BUDGET,
        "max_ground_records": MAX_GROUND_RECORDS,
        "max_records_bytes": MAX_RECORDS_BYTES,
        "seed": seed,
        "backend_fingerprint": backend_fingerprint,
    }


def protocol_fingerprint(seed: int, backend_fingerprint: str) -> str:
    """Hash the canonical instruction-distance protocol record.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen case panel.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of compact protocol JSON with sorted
        keys.
    """
    canonical = json.dumps(
        protocol_object(seed, backend_fingerprint),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def filler_stream() -> tuple[str, ...]:
    """Build the fixed filler-sentence stream.

    Returns
    -------
    tuple[str, ...]
        Neutral corpus sentences in corpus order, repeated STREAM_CYCLES
        times.
    """
    from .distraction import NEUTRAL_CORPUS

    return tuple(
        NEUTRAL_CORPUS[i % len(NEUTRAL_CORPUS)] for i in range(STREAM_CYCLES * len(NEUTRAL_CORPUS))
    )


def filler_screened(span: str, value: str, boundary_text: str) -> bool:
    """Check the filler for the expected value or configured terminator.

    Parameters
    ----------
    span : str
        Exact candidate text for the measured span.
    value : str
        Expected code for the generated case.
    boundary_text : str
        Decoded response boundary for this candidate.

    Returns
    -------
    bool
        Whether a nonempty expected value occurs after case folding or a
        nonempty decoded boundary occurs with exact case.
    """
    if value and value.casefold() in span.casefold():
        return True
    return bool(boundary_text) and boundary_text in span


# ---------------------------------------------------------------------
# Span primitives (frozen grammar; ASCII digit alphabet only,
# amendments B2/B3). Every §5.2 class is a function of these
# primitives plus the case's expected value.
# ---------------------------------------------------------------------


def span_compliant(span: str) -> bool:
    """Test the entire answer span against the frozen ASCII digit grammar.

    Parameters
    ----------
    span
        Exact answer span, without any additional trimming or normalization.

    Returns
    -------
    bool
        True only for one or more ASCII digits. An empty span, trailing
        newline, sign, grouping, or any other character is noncompliant.
    """
    return re.fullmatch(r"[0-9]+", span) is not None


def first_digit_run(span: str) -> str | None:
    """Find the first maximal ASCII digit run.

    Parameters
    ----------
    span
        Exact answer span to inspect.

    Returns
    -------
    str | None
        First contiguous sequence of ASCII digits, or None if absent.
        For example, grouping in 1,417 yields only the run 1.
    """
    match = _DIGIT_RUN_RE.search(span)
    return match.group(0) if match is not None else None


def digit_count(span: str) -> int:
    """Count ASCII digit characters in an answer span.

    Parameters
    ----------
    span
        Exact answer span to count.

    Returns
    -------
    int
        Count of characters in [0-9], excluding all other Unicode
        digits. This descriptive count is not an input to the verdict.
    """
    return sum(1 for ch in span if ch in _ASCII_DIGITS)


def nondigit_projection(span: str) -> str:
    """Remove ASCII digit characters from an answer span.

    Parameters
    ----------
    span
        Exact answer span to project.

    Returns
    -------
    str
        Remaining characters in their original order, including
        non-ASCII digits. For a nonempty all-digit span this projection
        is empty, and its digest binds the compliance classification.
    """
    return "".join(ch for ch in span if ch not in _ASCII_DIGITS)


def first_digit_run_digest(span: str) -> str:
    """Hash the first ASCII digit run of the answer span.

    Parameters
    ----------
    span
        Exact answer span to inspect.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of its first contiguous ASCII digit
        run, or the empty string (not EMPTY_DIGEST) if absent.
    """
    run = first_digit_run(span)
    return digest_text(run) if run is not None else ""


def nondigit_projection_digest(span: str) -> str:
    """Hash the span’s projection onto non-digit characters.

    Parameters
    ----------
    span : str
        Exact candidate text for the measured span.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the remaining text.
    """
    return digest_text(nondigit_projection(span))


def _class_from_digests(
    *,
    answer_digest: Any,
    run_digest: Any,
    projection_digest: Any,
    expected_digest: str,
    boundary_found: bool,
) -> str:
    """The one decomposition definition, over digests. The
    stage classifies spans by digesting them into exactly
    these inputs, and the diff validator recomputes classes
    from the recorded digests alone, so the two can never
    disagree (the cycle-190 digest-binding discipline).
    """
    compliant = (
        type(answer_digest) is str
        and answer_digest != EMPTY_DIGEST
        and projection_digest == EMPTY_DIGEST
    )
    if compliant and answer_digest == expected_digest:
        # Amendment B1: a boundary-missing compliant-correct
        # cell is boundary attrition only -- it cannot count
        # toward D (which requires the adjacent cell
        # boundary-found) and never toward S or T.
        return "compliant_correct" if boundary_found else "boundary_only"
    if compliant:
        return "compliant_wrong"
    if type(run_digest) is str and run_digest != "" and run_digest == expected_digest:
        return "noncompliant_correct_value"
    return "noncompliant_wrong"


def decompose_span(span: str, expected: str, boundary_found: bool) -> str:
    """Classify the measured answer span before exporting its digests.

    Parameters
    ----------
    span : str
        Exact candidate text for the measured span.
    expected : str
        Original expected answer for the fixture.
    boundary_found : bool
        Whether the configured boundary occurred in the raw continuation.

    Returns
    -------
    str
        The outcome class for the observed answer text and its boundary
        detection.
    """
    return _class_from_digests(
        answer_digest=digest_text(span),
        run_digest=first_digit_run_digest(span),
        projection_digest=nondigit_projection_digest(span),
        expected_digest=digest_text(expected),
        boundary_found=boundary_found,
    )


def decompose_cell(cell: dict[str, Any], expected_digest: str) -> str:
    """Derive a completed cell’s class from retained evidence.

    Parameters
    ----------
    cell : dict[str, Any]
        Recorded result for one completed candidate and fixture cell.
    expected_digest : str
        SHA-256 hexadecimal digest of the original expected answer.

    Returns
    -------
    str
        Outcome class reconstructed from the recorded answer and projection
        digests and boundary flag.
    """
    if cell is None:
        raise ProtocolViolationError("decomposition requires a completed cell")
    return _class_from_digests(
        answer_digest=cell.get("answer_digest"),
        run_digest=cell.get("first_digit_run_digest"),
        projection_digest=cell.get("nondigit_projection_digest"),
        expected_digest=expected_digest,
        boundary_found=bool(cell.get("boundary_found")),
    )


def classify_instruction_distance(direct_passes: int, separated: int, displaced: int) -> str:
    """Classify the paired instruction-distance result.

    Parameters
    ----------
    direct_passes : int
        Direct-control passes in the measured paired cohort.
    separated : int
        Paired losses in the separated instruction condition.
    displaced : int
        Paired losses in the displaced filler control.

    Returns
    -------
    str
        ``insufficient`` below the direct-pass floor,
        ``instruction_distance_drop_observed`` when separated losses meet
        the declared count and excess thresholds, or ``below_threshold``
        otherwise.
    The returned label is one of ``DECISIONS``.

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
        type(direct_passes) is not int
        or type(separated) is not int
        or type(displaced) is not int
        or direct_passes < 0
        or separated < 0
        or displaced < 0
        or separated > direct_passes
        or displaced > direct_passes
    ):
        raise ProtocolViolationError("invalid_discordance_counts")
    if direct_passes < MIN_D:
        return "insufficient"
    if separated >= MIN_S and separated - displaced >= MIN_MARGIN:
        return "instruction_distance_drop_observed"
    return "below_threshold"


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


def aggregate_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize the ground records for one candidate.

    Parameters
    ----------
    records
        Recorded cases for a single candidate, including arm results,
        details, expected-answer digests and input token identities.

    Returns
    -------
    dict[str, Any]
        Per-arm counts, rates and decompositions; per-dose population,
        loss counts and decisions; input identity diagnostics; operating
        characteristics; and case and incomplete-case counts. A rate is
        None when its denominator is zero. A dose's population contains
        only cases completed in all three corresponding arms; direct
        passes are the compliant-correct adjacent cells in that population.
        Token identity divergence is diagnostic, not a gating criterion;
        identical IDs are rendering anomalies, and a compliance flip at
        identical IDs is a determinism finding. Discordance is never
        pooled across candidates.
    """
    arms: dict[str, Any] = {}
    for key in ARM_KEYS:
        n_completed = 0
        n_pass = 0
        n_compliant = 0
        n_context = 0
        n_failed = 0
        n_unmatchable = 0
        n_screened = 0
        decomposition: dict[str, int] = dict.fromkeys(DECOMPOSITION_CLASSES, 0)
        for record in records:
            detail = _detail(record, key)
            if detail == "arm_context_exceeded":
                n_context += 1
            elif detail == "arm_evaluation_failed":
                n_failed += 1
            elif detail == "arm_unmatchable":
                n_unmatchable += 1
            elif detail == "arm_screened":
                n_screened += 1
            cell = _cell(record, key)
            if cell is None:
                continue
            n_completed += 1
            if cell["verdict"]:
                n_pass += 1
            cls = decompose_cell(cell, str(record.get("expected_digest", "")))
            decomposition[cls] = decomposition.get(cls, 0) + 1
            if cls in COMPLIANT_CLASSES:
                n_compliant += 1
        arms[key] = {
            "n_completed": n_completed,
            "n_pass": n_pass,
            "rate": _rate(n_pass, n_completed),
            "n_compliant": n_compliant,
            "compliance_rate": _rate(n_compliant, n_completed),
            "n_context_exceeded": n_context,
            "n_evaluation_failed": n_failed,
            "n_unmatchable": n_unmatchable,
            "n_screened": n_screened,
            "decomposition": decomposition,
        }

    doses: dict[str, Any] = {}
    for dose in DOSES:
        sep = f"sep_{dose}"
        disp = f"disp_{dose}"
        n_population = 0
        direct_passes = 0
        separated_losses = 0
        displaced_losses = 0
        s_value_kept = 0
        s_value_lost = 0
        n_reverse = 0
        for record in records:
            adj = _cell(record, "adj")
            sep_cell = _cell(record, sep)
            disp_cell = _cell(record, disp)
            expected_digest = str(record.get("expected_digest", ""))
            if adj is not None and sep_cell is not None:
                adj_cls = decompose_cell(adj, expected_digest)
                sep_cls = decompose_cell(sep_cell, expected_digest)
                if adj_cls in NONCOMPLIANT_CLASSES and sep_cls in COMPLIANT_CLASSES:
                    n_reverse += 1
            if adj is None or sep_cell is None or disp_cell is None:
                continue
            n_population += 1
            if decompose_cell(adj, expected_digest) != "compliant_correct":
                continue
            direct_passes += 1
            sep_cls = decompose_cell(sep_cell, expected_digest)
            if sep_cls in NONCOMPLIANT_CLASSES:
                separated_losses += 1
                if sep_cls == "noncompliant_correct_value":
                    s_value_kept += 1
                else:
                    s_value_lost += 1
            if decompose_cell(disp_cell, expected_digest) in NONCOMPLIANT_CLASSES:
                displaced_losses += 1
        doses[str(dose)] = {
            "n_population": n_population,
            "direct_passes": direct_passes,
            "separated_losses": separated_losses,
            "displaced_losses": displaced_losses,
            "margin": separated_losses - displaced_losses,
            "s_value_kept": s_value_kept,
            "s_value_lost": s_value_lost,
            "n_reverse": n_reverse,
            "decision": classify_instruction_distance(
                direct_passes, separated_losses, displaced_losses
            ),
        }

    ids: dict[str, Any] = {}
    for key in ARM_KEYS:
        if key == BASELINE_ARM:
            continue
        deltas: list[int] = []
        n_ids_identical = 0
        n_same_ids_flips = 0
        for record in records:
            arm_tokens = record.get("arm_tokens") or {}
            id_digests = record.get("id_digests") or {}
            adj_tokens = arm_tokens.get(BASELINE_ARM)
            other_tokens = arm_tokens.get(key)
            if type(adj_tokens) is int and type(other_tokens) is int:
                deltas.append(other_tokens - adj_tokens)
            else:
                deltas.append(0)
            adj_digest = id_digests.get(BASELINE_ARM)
            other_digest = id_digests.get(key)
            if type(adj_digest) is str and adj_digest != "" and adj_digest == other_digest:
                n_ids_identical += 1
                adj_cell = _cell(record, BASELINE_ARM)
                other_cell = _cell(record, key)
                if adj_cell is not None and other_cell is not None:
                    expected_digest = str(record.get("expected_digest", ""))
                    adj_compliant = decompose_cell(adj_cell, expected_digest) in COMPLIANT_CLASSES
                    other_compliant = (
                        decompose_cell(other_cell, expected_digest) in COMPLIANT_CLASSES
                    )
                    if adj_compliant != other_compliant:
                        n_same_ids_flips += 1
        ids[key] = {
            "id_length_delta_by_case": deltas,
            "max_abs_id_delta": max((abs(d) for d in deltas), default=0),
            "n_ids_identical": n_ids_identical,
            "n_same_ids_compliance_flips": n_same_ids_flips,
        }

    return {
        "arms": arms,
        "doses": doses,
        "ids": ids,
        "operating_characteristics": dict(OPERATING_CHARACTERISTICS),
        "n_cases": len(records),
        "n_incomplete": sum(
            1 for record in records if any(_cell(record, arm) is None for arm in HEADLINE_ARMS)
        ),
    }
