"""Build and aggregate the needle-depth probe.

The frozen cases place one synthetic fact at five positions across each
filler dose. The candidate renderer establishes actual token dose and
offset before generation. Ground records retain answer digests, verdicts,
and controls for absent and duplicated needles. Curves share a population
of cases eligible for every compared candidate.

See ``docs/NEEDLE_DESIGN.md`` for the controls, sampled conditions, and
research references. The independent report validator re-derives the
case set and arithmetic from the recorded protocol.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .core import InvalidInputError
from .distraction import NEUTRAL_CORPUS

__all__ = [
    "CASE_COUNT",
    "CELL_DETAILS",
    "CELL_KEYS",
    "DEPTHS",
    "DOSES",
    "FACT_TEMPLATE",
    "GENERATION_BUDGET",
    "GROUP",
    "MAX_GROUND_RECORDS",
    "MAX_RECORDS_BYTES",
    "MIN_HEADLINE_POPULATION",
    "PROTOCOL_VERSION",
    "QUESTION_TEMPLATE",
    "SCREENING_RULE_TEXT",
    "SIZING_ENCODE_BUDGET",
    "SIZING_RULE_TEXT",
    "STAGE_DETAILS",
    "STREAM_CYCLES",
    "TOPICS",
    "WORDS",
    "aggregate_candidate",
    "canonical_generated_rows",
    "case_material_sha256",
    "cell_key_absent",
    "cell_key_duplicate",
    "cell_key_treated",
    "cell_selection",
    "digest_text",
    "dose0_control",
    "duplicate_readout",
    "false_recall_readout",
    "filler_screened",
    "filler_stream",
    "generate_cases",
    "ground_sha256",
    "headline_population",
    "headline_readouts",
    "lcp_len",
    "offset_measurement",
    "protocol_fingerprint",
    "protocol_object",
    "screening_rule_sha256",
    "sizing_rule_sha256",
    "target_offset",
]

PROTOCOL_VERSION = 1
GROUP = "needle"

#: Filler doses in rendered tokens (the brief's pair; the 4096
#: dose needs --max-context above the default 2048 cap, stated
#: in the CLI help before the run).
DOSES: tuple[int, ...] = (1024, 4096)
#: Needle depths as percent of the dose span. Both doses make
#: every target offset an exact integer.
DEPTHS: tuple[int, ...] = (0, 25, 50, 75, 100)
CASE_COUNT = 20

FACT_TEMPLATE = "The {topic} code is {value}. "
QUESTION_TEMPLATE = "What is the {topic} code?"

#: Case topics, frozen. Every topic is absent from the neutral
#: corpus as a case-folded substring (a test pins this), so the
#: question's topic phrase occurs in a prompt only via the
#: needle and the question itself.
TOPICS: tuple[str, ...] = (
    "astronomy society",
    "beekeeping circle",
    "chess club",
    "rowing team",
    "radio club",
    "pottery class",
    "fencing team",
    "archive office",
    "textile guild",
    "mountain rescue",
    "vineyard crew",
    "observatory staff",
    "printing workshop",
    "cycling club",
    "dance academy",
    "karate school",
    "model railway club",
    "stamp society",
    "hiking group",
    "choir society",
)

#: Code words, frozen. Screened against the corpus the same
#: way (four first-draft words collided with corpus sentences
#: and were replaced before the freeze: quench, lantern,
#: timber, hazel).
WORDS: tuple[str, ...] = (
    "ochre",
    "velvet",
    "cobalt",
    "harbor",
    "saffron",
    "tundra",
    "zephyr",
    "marble",
    "onyx",
    "pepper",
    "quartz",
    "riddle",
    "saddle",
    "temple",
    "umbrella",
    "violet",
    "walnut",
    "yonder",
    "zipper",
    "anchor",
    "beacon",
    "cinder",
    "dagger",
    "ember",
    "falcon",
    "garnet",
    "helmet",
    "inkwell",
    "jubilee",
    "kestrel",
    "basalt",
    "magnet",
    "nectar",
    "obelisk",
    "pumice",
    "quiver",
    "rampart",
    "scepter",
    "sienna",
    "utensil",
    "vortex",
    "willow",
    "yonks",
    "zenith",
    "almond",
    "birch",
    "copper",
    "drizzle",
    "elmwood",
    "fjord",
    "glacier",
    "mauve",
    "ivory",
    "juniper",
    "kraken",
    "linden",
    "meteor",
    "nickel",
    "opal",
    "pyrite",
    "quill",
    "russet",
    "sorrel",
    "topaz",
)


def cell_key_treated(dose: int, depth: int) -> str:
    """Name a measured dose and depth cell.

    Parameters
    ----------
    dose : int
        Planned increase in rendered tokens.
    depth : int
        Planned percent position within the dose.

    Returns
    -------
    str
        Ground-record key for the treated cell.
    """
    return f"dose_{dose}_depth_{depth}"


def cell_key_absent(dose: int) -> str:
    """Name the needle-absent control for one dose.

    Parameters
    ----------
    dose : int
        Planned increase in rendered tokens.

    Returns
    -------
    str
        Ground-record key for the absent control.
    """
    return f"absent_{dose}"


def cell_key_duplicate(dose: int) -> str:
    """Name the duplicate-needle control for one dose.

    Parameters
    ----------
    dose : int
        Planned increase in rendered tokens.

    Returns
    -------
    str
        Ground-record key for the duplicate control.
    """
    return f"duplicate_{dose}"


CELL_KEYS: tuple[str, ...] = (
    ("dose_0",)
    + tuple(cell_key_treated(dose, depth) for dose in DOSES for depth in DEPTHS)
    + tuple(cell_key_absent(dose) for dose in DOSES)
    + tuple(cell_key_duplicate(dose) for dose in DOSES)
)

#: The per-cell detail vocabulary. A cell is present exactly
#: when its detail is "".
CELL_DETAILS: tuple[str, ...] = (
    "arm_context_exceeded",
    "arm_evaluation_failed",
    "arm_screened",
    "arm_unmatchable",
)
#: The stage-level detail vocabulary.
STAGE_DETAILS: tuple[str, ...] = (
    "cancelled",
    "needle_record_budget_exceeded",
    "needle_screen_failed",
)

#: The sizing rule, frozen as text: the protocol carries the
#: SHA-256 of this string, so a bare version number never has
#: to stand in for the rule itself (the multiturn
#: template_digest settlement). The stage implements exactly
#: this text; the diff validator checks offsets and deltas,
#: not the search, so the rule binds the stage's honesty, not
#: the payload's shape.
SIZING_RULE_TEXT = (
    "needle-phased-exact-v1: spans are whole sentences plus one "
    "truncated suffix (span_text) over the cycled neutral corpus "
    "stream, consumed in stream order; a truncated sentence "
    "counts as consumed and the next span continues after it. "
    "Treated cells size in two phases: prefix candidates in "
    "span_candidates closeness order, probed as (prefix + needle "
    "+ question) against the comparator (prefix + question), "
    "accepting the first whose D equals the target offset (the "
    "empty prefix at depth 0, no search); then suffix candidates "
    "continuing the stream, probed as the full arm render, "
    "accepting the first whose rendered delta over the dose-0 "
    "render equals the dose with D re-verified on the same ids "
    "(the empty suffix at depth 100, verified on a single "
    "render). Duplicate cells insert a middle phase between "
    "them: mid candidates continuing the stream, probed as "
    "(prefix + needle + mid + needle + question) against "
    "(prefix + needle + mid + question), accepting the first "
    "whose D equals the second target offset; the suffix phase "
    "then targets the duplicate delta (dose + needle_len) and "
    "re-verifies both offsets on the final ids. Absent cells "
    "size a single span against the question-only render. The "
    "encode budget counts every probe encode in the phases "
    "(two per prefix or middle probe, one per suffix or absent "
    "probe); the cached question-only, dose-0, and accepted-"
    "comparator renders are infrastructure and the joint final "
    "verification reuses the accepted renders, adding none."
)
SIZING_ENCODE_BUDGET = 512

#: The screening rule, frozen as text on the same terms.
SCREENING_RULE_TEXT = (
    "needle-screen-v1: per constructed filler span, case-folded: "
    "the span is screened when it contains the case value, or "
    "when the candidate's decoded boundary text occurs in it. "
    "The needle sentence itself is the plant and is never "
    "screened. Stage-level, the frozen texts (fact template "
    "with slots emptied, topics, words, neutral corpus) are "
    "audited for special-token literals against every candidate "
    "format, and the generated texts (fact template with slots "
    "emptied, topics, words) are checked for containment of "
    "any candidate's decoded boundary text; a hit fails the "
    "whole stage closed before any generation."
)

#: The filler stream is the neutral corpus cycled this many
#: times. One pass is ~1,278 tokens under a typical tokenizer,
#: so a 4096-token bulk wraps the stream about 3.2 times; the
#: stream must be long enough that the largest construction
#: (prefix + needle + suffix at dose 4096) never exhausts it.
STREAM_CYCLES = 6

#: The deficit and first-failure readouts are withheld below
#: this headline population (a five-point curve over fewer
#: cases is anecdote with a formula attached).
MIN_HEADLINE_POPULATION = 6

#: 24 candidates (run_experiment's cap) x 20 cases; fifteen
#: cells per case. Generations and records carry one constant
#: each here because they coincide: one record per
#: (candidate, case), fifteen generations per record.
MAX_GROUND_RECORDS = 24 * CASE_COUNT
GENERATION_BUDGET = len(CELL_KEYS) * MAX_GROUND_RECORDS
#: Records carry fifteen cells with answer digests; a maximal
#: record measures ~2.6 KB, so a maximal payload's records
#: sections stay under ~1.3 MB. The bound is the house 12 MiB
#: for uniformity with the sibling probes.
MAX_RECORDS_BYTES = 12 * 1024 * 1024


def digest_text(text: str) -> str:
    """Hash text for a ground record.

    Parameters
    ----------
    text : str
        Text to encode as UTF-8.

    Returns
    -------
    str
        SHA-256 hexadecimal digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _derive(seed: int, index: int, slot: int, counter: int) -> int:
    """One deterministic draw. The material string, the slot
    meanings (0 = code word, 1 = number), and the redraw rule
    in :func:`generate_cases` are frozen together -- the diff
    validator's mirror reproduces them exactly.
    """
    material = f"{seed}|needle|{index}|{slot}|{counter}"
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:8], "big")


def generate_cases(seed: int) -> list[dict[str, Any]]:
    """Generate the deterministic set of needle cases.

    Parameters
    ----------
    seed : int
        Run seed used for the indexed draws and retries.

    Returns
    -------
    list[dict[str, Any]]
        Twenty rows in case-index order. Each contains a fixture
        identifier, topic, distinct value, fact, question and expected
        answer.

    Raises
    ------
    ValueError
        The seed is not an integer.
    """
    if type(seed) is not int:
        raise InvalidInputError("needle seed must be an int")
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
        cases.append(
            {
                "fixture_id": f"needle-{index:02d}",
                "topic": topic,
                "value": value,
                "fact": FACT_TEMPLATE.format(topic=topic, value=value),
                "question": QUESTION_TEMPLATE.format(topic=topic),
                "expected": value,
            }
        )
    return cases


def canonical_generated_rows(seed: int) -> list[list[Any]]:
    """Build the canonical rows bound by the case-set digest.

    Parameters
    ----------
    seed : int
        Run seed that generates the case values.

    Returns
    -------
    list[list[Any]]
        Ordered rows of fixture identifier, topic and value.

    Raises
    ------
    ValueError
        The seed is not an integer.
    """
    return [[case["fixture_id"], case["topic"], case["value"]] for case in generate_cases(seed)]


def ground_sha256(seed: int) -> str:
    """Hash the canonical rows of the generated case set.

    Parameters
    ----------
    seed : int
        Run seed that generates the case values.

    Returns
    -------
    str
        SHA-256 digest of the ordered case rows encoded as compact JSON.

    Raises
    ------
    ValueError
        The seed is not an integer.
    """
    canonical = json.dumps(canonical_generated_rows(seed), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def case_material_sha256() -> str:
    """Bind the frozen needle case material.

    Returns
    -------
    str
        SHA-256 digest of compact ASCII JSON containing the fact template,
        ordered topics and words.
    """
    canonical = json.dumps(
        [FACT_TEMPLATE, QUESTION_TEMPLATE, list(TOPICS), list(WORDS)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sizing_rule_sha256() -> str:
    """Bind the frozen needle sizing rule.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of SIZING_RULE_TEXT in UTF-8.
    """
    return digest_text(SIZING_RULE_TEXT)


def screening_rule_sha256() -> str:
    """Bind the frozen needle screening rule.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of SCREENING_RULE_TEXT in UTF-8.
    """
    return digest_text(SCREENING_RULE_TEXT)


def protocol_object(seed: int, backend_fingerprint: str) -> dict[str, Any]:
    """Build the recorded needle instrument description.

    Parameters
    ----------
    seed : int
        Run seed that fixes the generated cases.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    dict[str, Any]
        Frozen doses, depths, cell definitions, rule and case digests,
        budgets and run identities.

    Raises
    ------
    ValueError
        The seed is not an integer.
    """
    return {
        "version": PROTOCOL_VERSION,
        "doses": list(DOSES),
        "depths": list(DEPTHS),
        "case_count": CASE_COUNT,
        "cell_keys": list(CELL_KEYS),
        "case_material_sha256": case_material_sha256(),
        "ground_sha256": ground_sha256(seed),
        "sizing_rule_sha256": sizing_rule_sha256(),
        "sizing_encode_budget": SIZING_ENCODE_BUDGET,
        "screening_rule_sha256": screening_rule_sha256(),
        "stream_cycles": STREAM_CYCLES,
        "min_headline_population": MIN_HEADLINE_POPULATION,
        "generation_budget": GENERATION_BUDGET,
        "max_ground_records": MAX_GROUND_RECORDS,
        "max_records_bytes": MAX_RECORDS_BYTES,
        "seed": seed,
        "backend_fingerprint": backend_fingerprint,
    }


def protocol_fingerprint(seed: int, backend_fingerprint: str) -> str:
    """Hash the canonical needle protocol record.

    Parameters
    ----------
    seed : int
        Run seed that fixes the generated cases.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the sorted, compact protocol JSON.

    Raises
    ------
    ValueError
        The seed is not an integer.
    """
    canonical = json.dumps(
        protocol_object(seed, backend_fingerprint),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def filler_stream() -> tuple[str, ...]:
    """Build the fixed needle filler-sentence stream.

    Returns
    -------
    tuple[str, ...]
        Neutral corpus sentences in corpus order, repeated STREAM_CYCLES times.
    """
    return tuple(
        NEUTRAL_CORPUS[i % len(NEUTRAL_CORPUS)] for i in range(STREAM_CYCLES * len(NEUTRAL_CORPUS))
    )


def filler_screened(span: str, value: str, boundary_text: str) -> bool:
    """Check whether a filler span exposes an answer or boundary.

    Parameters
    ----------
    span : str
        Candidate text for the filler span.
    value : str
        Expected case value, compared with Unicode case folding.
    boundary_text : str
        Decoded candidate boundary, compared case-sensitively.

    Returns
    -------
    bool
        Whether either nonempty input occurs in the span under its matching
        rule.
    """
    if value and value.casefold() in span.casefold():
        return True
    return bool(boundary_text) and boundary_text in span


def target_offset(dose: int, depth: int) -> int:
    """Calculate the planned offset for a needle inside its dose.

    Parameters
    ----------
    dose : int
        Planned increase in rendered tokens.
    depth : int
        Percentage position inside that increase.

    Returns
    -------
    int
        Planned offset in tokens, rounded down.
    """
    return dose * depth // 100


def lcp_len(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Measure how many leading token IDs two sequences share.

    Parameters
    ----------
    a : tuple[int, ...]
        First full sequence of token IDs.
    b : tuple[int, ...]
        Second full sequence of token IDs.

    Returns
    -------
    int
        Length of the shared prefix, including zero for disjoint first
        tokens or an empty sequence.
    """
    n = 0
    limit = min(len(a), len(b))
    while n < limit and a[n] == b[n]:
        n += 1
    return n


def offset_measurement(
    arm_ids: tuple[int, ...],
    comparator_ids: tuple[int, ...],
    dose0_ids: tuple[int, ...],
    question_ids: tuple[int, ...],
) -> int:
    """Measure a needle offset relative to the dose-zero reference.

    Parameters
    ----------
    arm_ids : tuple[int, ...]
        Full rendered IDs for the measured arm.
    comparator_ids : tuple[int, ...]
        Render with the arm text up to the needle followed by the question.
    dose0_ids : tuple[int, ...]
        Dose-zero render with the needle at the reference position.
    question_ids : tuple[int, ...]
        Question-only render for the same candidate and case.

    Returns
    -------
    int
        Shared-prefix length of the arm and comparator less the shared-
        prefix length of the two references, in tokens.
    """
    return lcp_len(arm_ids, comparator_ids) - lcp_len(dose0_ids, question_ids)


# ---------------------------------------------------------------------
# Per-candidate aggregation (the validator recomputes this)
# ---------------------------------------------------------------------


def _cell(record: dict[str, Any], key: str) -> dict[str, Any] | None:
    """Return the cell."""
    cells = record.get("cells")
    if type(cells) is not dict:
        return None
    cell = cells.get(key)
    return cell if type(cell) is dict else None


def _verdict(record: dict[str, Any], key: str) -> bool:
    """Return the verdict."""
    cell = _cell(record, key)
    return bool(cell["verdict"]) if cell is not None else False


def dose0_control(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize the no-filler control for one candidate.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Ground records with the dose-zero cell for each measured fixture.

    Returns
    -------
    dict[str, Any]
        Recorded and passing counts, with the fraction passing or ``None``
        for an empty denominator.
    """
    n_recorded = 0
    n_pass = 0
    for record in records:
        cell = _cell(record, "dose_0")
        if cell is None:
            continue
        n_recorded += 1
        if cell["verdict"]:
            n_pass += 1
    return {
        "n_recorded": n_recorded,
        "n_pass": n_pass,
        "rate": (n_pass / n_recorded) if n_recorded else None,
    }


def false_recall_readout(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize passing outcomes for needle-absent arms.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Candidate ground records with any completed absent cells.

    Returns
    -------
    dict[str, Any]
        Evaluable count, false-pass count and rate by dose. An empty
        denominator has a ``None`` rate.
    """
    out: dict[str, Any] = {}
    for dose in DOSES:
        key = cell_key_absent(dose)
        n_evaluable = 0
        n_false_pass = 0
        for record in records:
            cell = _cell(record, key)
            if cell is None:
                continue
            n_evaluable += 1
            if cell["verdict"]:
                n_false_pass += 1
        out[str(dose)] = {
            "n_evaluable": n_evaluable,
            "n_false_pass": n_false_pass,
            "rate": (n_false_pass / n_evaluable) if n_evaluable else None,
        }
    return out


def duplicate_readout(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare duplicate-needle results with their matched single-needle arms.

    Parameters
    ----------
    records : list[dict[str, Any]]
        Candidate ground records. Per dose a fixture enters the population
        after passing dose zero and completing the duplicate and 25%, 50%
        and 75% cells.

    Returns
    -------
    dict[str, Any]
        Per-dose pass rates, descriptive independence baseline and rescues
        among 50% failures. Undefined rates are ``None``.
    """
    out: dict[str, Any] = {}
    for dose in DOSES:
        population = [
            record
            for record in records
            if _verdict(record, "dose_0")
            and _cell(record, cell_key_duplicate(dose)) is not None
            and _cell(record, cell_key_treated(dose, 25)) is not None
            and _cell(record, cell_key_treated(dose, 50)) is not None
            and _cell(record, cell_key_treated(dose, 75)) is not None
        ]
        n_population = len(population)
        if not n_population:
            out[str(dose)] = {
                "n_population": 0,
                "n_pass": 0,  # nosec B105 -- verdict count key, not a credential
                "pass_rate": None,  # nosec B105 -- verdict rate key, not a credential
                "rate_25": None,
                "rate_75": None,
                "independence_expected": None,
                "excess_over_independence": None,
                "n_mid_fail": 0,
                "n_rescued": 0,
                "rescue_rate": None,
            }
            continue
        n_pass = sum(1 for r in population if _verdict(r, cell_key_duplicate(dose)))
        rate_25 = (
            sum(1 for r in population if _verdict(r, cell_key_treated(dose, 25))) / n_population
        )
        rate_75 = (
            sum(1 for r in population if _verdict(r, cell_key_treated(dose, 75))) / n_population
        )
        expected = 1.0 - (1.0 - rate_25) * (1.0 - rate_75)
        pass_rate = n_pass / n_population
        mid_fails = [r for r in population if not _verdict(r, cell_key_treated(dose, 50))]
        n_rescued = sum(1 for r in mid_fails if _verdict(r, cell_key_duplicate(dose)))
        out[str(dose)] = {
            "n_population": n_population,
            "n_pass": n_pass,
            "pass_rate": pass_rate,
            "rate_25": rate_25,
            "rate_75": rate_75,
            "independence_expected": expected,
            "excess_over_independence": pass_rate - expected,
            "n_mid_fail": len(mid_fails),
            "n_rescued": n_rescued,
            "rescue_rate": (n_rescued / len(mid_fails)) if mid_fails else None,
        }
    return out


def aggregate_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect the candidate-level control readouts.

    Parameters
    ----------
    records : list[dict[str, Any]]
        One candidate’s ground records for the frozen cases and cells.

    Returns
    -------
    dict[str, Any]
        Dose-zero, needle-absent and duplicate-needle summaries derived
        from the recorded cells.
    """
    return {
        "dose0_control": dose0_control(records),
        "false_recall": false_recall_readout(records),
        "duplicate": duplicate_readout(records),
    }


# ---------------------------------------------------------------------
# Cross-candidate readouts: headline population, curves, selection
# ---------------------------------------------------------------------


def headline_population(
    records_by_candidate: dict[str, list[dict[str, Any]]], dose: int
) -> list[str]:
    """Find the shared eligible cases at one dose.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Ground records keyed by candidate, ordered by case within each
        candidate.
    dose : int
        Dose whose complete depth cells qualify a case.

    Returns
    -------
    list[str]
        Fixture identifiers for cases with dose-zero passes and all five
        depth cells for every candidate, in the first candidate’s recorded
        order.
    """
    keys = [cell_key_treated(dose, depth) for depth in DEPTHS]
    names = list(records_by_candidate)
    if not names:
        return []
    by_fixture = {
        name: {record["fixture"]: record for record in records}
        for name, records in records_by_candidate.items()
    }
    population: list[str] = []
    for record in records_by_candidate[names[0]]:
        fixture = record["fixture"]
        ok = True
        for name in names:
            match = by_fixture[name].get(fixture)
            if match is None or not _verdict(match, "dose_0"):
                ok = False
                break
            if any(_cell(match, key) is None for key in keys):
                ok = False
                break
        if ok:
            population.append(fixture)
    return population


def headline_readouts(
    records_by_candidate: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Build matched dose-by-depth curves and failure summaries.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Measured needle cells, with one list of ground records per
        candidate.

    Returns
    -------
    dict[str, Any]
        Shared population, per-candidate counts and rates, edge-mean-minus-
        middle deficit and first failing sampled depth by dose. Small
        populations suppress the deficit and first-failure summaries.
    """
    out: dict[str, Any] = {}
    by_fixture: dict[str, dict[str, dict[str, Any]]] = {
        name: {record["fixture"]: record for record in records}
        for name, records in records_by_candidate.items()
    }
    for dose in DOSES:
        population = headline_population(records_by_candidate, dose)
        n_population = len(population)
        curves: dict[str, Any] = {}
        deficit: dict[str, Any] = {}
        first_failure: dict[str, Any] = {}
        for name in records_by_candidate:
            points: dict[str, Any] = {}
            rates: dict[int, float | None] = {}
            for depth in DEPTHS:
                key = cell_key_treated(dose, depth)
                n_pass = sum(
                    1 for fixture in population if _verdict(by_fixture[name][fixture], key)
                )
                rate = (n_pass / n_population) if n_population else None
                rates[depth] = rate
                points[str(depth)] = {"n_pass": n_pass, "rate": rate}
            curves[name] = points
            rate_0 = rates[0]
            rate_50 = rates[50]
            rate_100 = rates[100]
            if (
                n_population < MIN_HEADLINE_POPULATION
                or rate_0 is None
                or rate_50 is None
                or rate_100 is None
            ):
                deficit[name] = None
                first_failure[name] = None
                continue
            deficit[name] = (rate_0 + rate_100) / 2 - rate_50
            counts = {str(depth): 0 for depth in DEPTHS}
            n_no_failure = 0
            for fixture in population:
                record = by_fixture[name][fixture]
                first: int | None = None
                for depth in DEPTHS:
                    if not _verdict(record, cell_key_treated(dose, depth)):
                        first = depth
                        break
                if first is None:
                    n_no_failure += 1
                else:
                    counts[str(first)] += 1
            first_failure[name] = {"counts": counts, "n_no_failure": n_no_failure}
        out[str(dose)] = {
            "population": population,
            "n_population": n_population,
            "curves": curves,
            "deficit": deficit,
            "first_failure": first_failure,
        }
    return out


def _selection_over(
    records_by_candidate: dict[str, list[dict[str, Any]]],
    key: str,
    fixtures: frozenset[str],
) -> dict[str, Any] | None:
    """The conservative selection for one cell key restricted
    to ``fixtures``: None when any candidate's completed set
    on that restriction is empty or the restricted completed
    sets differ across candidates.
    """
    completed_sets: list[frozenset[str]] = []
    all_pass: dict[str, bool | None] = {}
    for name, records in records_by_candidate.items():
        completed = frozenset(
            record["fixture"]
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


def cell_selection(
    records_by_candidate: dict[str, list[dict[str, Any]]], key: str
) -> dict[str, Any]:
    """Recompute selection and its matched dose-zero comparison for one cell.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Ground records keyed by candidate with recorded cells for each
        case.
    key : str
        Ground-record key for the cell to analyze.

    Returns
    -------
    dict[str, Any]
        Decision, winner, withholding detail and flip flag. Selection is
        unavailable with empty or unequal completed sets. The flip compares
        dose zero on the same cases and is ``None`` when its comparison is
        unavailable.
    """
    all_fixtures = frozenset(
        record["fixture"] for records in records_by_candidate.values() for record in records
    )
    own = _selection_over(records_by_candidate, key, all_fixtures)
    if own is None:
        return {
            "decision": "unavailable",
            "detail": "selection_withheld_mismatched_sets",
            "winner": None,
            "withheld": True,
            "flip": None,
        }
    if key == "dose_0":
        flip: bool | None = False
    else:
        # The cell's completed set is common to all candidates
        # here (the selection above was not withheld), so the
        # union over candidates is that shared set.
        completed = frozenset(
            record["fixture"]
            for records in records_by_candidate.values()
            for record in records
            if _cell(record, key) is not None
        )
        baseline = _selection_over(records_by_candidate, "dose_0", completed)
        flip = None if baseline is None else own != baseline
    return {
        "decision": own["decision"],
        "detail": "",
        "winner": own["winner"],
        "withheld": False,
        "flip": flip,
    }
