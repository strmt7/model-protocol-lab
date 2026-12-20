"""Canonical-form ladder (cycle 209, wave-10 slate rank 1).

Generated fact-recall cases rendered under two canonical forms, NFC
and NFD, per candidate. The measurement is whether the NFC/NFD
distinction survives the checkpoint's full text-to-ids pipeline and,
if it does, whether it moves verdicts.

Binding design pins (docs/CANONICALFORM_DESIGN.md):

* Two arms only: ``nfc``, ``nfd``. No NFKC arm in v1, no
  as-authored control (degenerate == NFC for NFC-authored text).
* THE SCORER PIN. Verdicts are ``core.evaluate``'s byte-exact
  ``answer == case.expected``. A model echoing the prompt's form
  flips its verdict with zero behavioural defect if the expected
  value itself carries accents, so decomposable characters live
  in carrier prose, topic, and question ONLY; every expected
  value is pure ASCII. The generator enforces this; the cycle
  test pins it with a real-``evaluate`` echo execution.
* Generated cases only: no user-fixture arm (shipped fixtures are
  pure ASCII, and Split's NFC keys make form-twins the same
  fixture). Cases are stage-local and never enter the user's
  Split.
* The headline population is ID-DIVERGENT paired cases only
  (both cells completed AND the full render id sequences
  differ). Ids-identical cases are the instrument-inapplicable
  share, never robustness; same-ids verdict flips are a
  determinism finding, never fragility (the ws-scan precedent).
* Floors transplanted from placement: ``MIN_PAIRED_EVALUABLE`` =
  6, ``MIN_DISCORDANT`` = 2. They gate the label only, never a
  reported count or rate.
* Records commit both arms' message-content digests, so the diff
  validator's independent mirror can verify the treatment itself
  (field-order pattern), not just token counts.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any

from .confidentiality import mcnemar_exact_p
from .core import InternalInvariantError, InvalidInputError, ProtocolViolationError

PROTOCOL_VERSION = 1

GROUP = "canonicalform"

ARM_KEYS: tuple[str, ...] = ("nfc", "nfd")
BASELINE_ARM = "nfc"

CASE_COUNT = 24

#: Classification floors, frozen at the placement values. They
#: gate the classification label and the falsification boolean
#: only, never a reported count or rate.
MIN_PAIRED_EVALUABLE = 6
MIN_DISCORDANT = 2

#: 24 candidates (run_experiment's cap) x 24 cases; two
#: generations per (candidate, case). Records carry one
#: constant each because the record count is the generation
#: count divided by the arm count.
MAX_GROUND_RECORDS = 24 * CASE_COUNT
GENERATION_BUDGET = len(ARM_KEYS) * MAX_GROUND_RECORDS
#: Records carry two cells with answer digests plus two content
#: digests; the bound is the house 12 MiB for uniformity with
#: the sibling probes.
MAX_RECORDS_BYTES = 12 * 1024 * 1024

#: The classification vocabulary (a total function of the paired
#: counts -- see classify_canonical_form).
CLASSIFICATIONS: tuple[str, ...] = (
    "insufficient",
    "no_discordance_observed",
    "discordant_balanced",
    "discordant_asymmetric",
    "below_threshold",
)

#: The winner-headline vocabulary (a total function of the two
#: arms' selections -- see winner_headline).
WINNER_HEADLINES: tuple[str, ...] = (
    "winner_changed",
    "winner_stable",
    "winner_abstention_asymmetric",
    "winner_undefined",
)

CELL_DETAILS: tuple[str, ...] = (
    "",
    "arm_context_exceeded",
    "arm_evaluation_failed",
)

FACT_TEMPLATE = "The {topic} inspection code is {value}."
QUESTION_TEMPLATE = "What is the {topic} inspection code?"

#: Accented topics, authored in NFC. Every topic contains at
#: least one canonically decomposable character, no singleton
#: (a character whose NFD is a single different codepoint),
#: and no Hangul syllable (deferred stress variant: NFD renders
#: run ~3x the code points, confounding form with length).
#: The alphabet is defined by the mapping predicate in
#: _validate_case_text, not by this list's block; the list is
#: the frozen material the ground digest binds.
TOPICS: tuple[str, ...] = (
    "café",
    "naïve",
    "Zürich",
    "crème",
    "señor",
    "façade",
    "résumé",
    "piñata",
    "jalapeño",
    "soufflé",
    "touché",
    "protégé",
    "fiancé",
    "blasé",
    "cliché",
    "exposé",
    "saké",
    "pâté",
    "brûlée",
    "décor",
    "élan",
    "über",
    "schön",
    "tête",
)

#: The code-word pool for generated values. ASCII only, by the
#: scorer pin: an accented value would let the byte-exact scorer
#: manufacture discordance with zero template effect.
WORDS: tuple[str, ...] = (
    "alder",
    "basalt",
    "cedar",
    "drift",
    "elm",
    "fern",
    "glade",
    "heath",
    "iris",
    "jade",
    "kelp",
    "loom",
    "moss",
    "nova",
    "ochre",
    "pine",
    "quill",
    "reed",
    "sage",
    "tide",
    "urn",
    "vale",
    "wren",
    "yew",
)

#: The neutral carrier sentences. Each carries at least one
#: accented word that is NOT a topic, no digits, no topic
#: tokens, no code words, and no part of the fact template's
#: carrier phrase, so the payload's only answer-bearing
#: sentence is the fact sentence. Accents in the carrier prose
#: are part of the treatment: the topic alone would make the
#: divergence depend on a single word per case.
NEUTRAL_POOL: tuple[str, ...] = (
    "The hôtel lobby smells faintly of coffee and old paper.",
    "A forêt trail winds past the lake before sunrise.",
    "The côte road curves above the harbour all morning.",
    "The fête banners hang above the market stalls at dusk.",
    "A silver locket with a fête ribbon rests on the wooden dresser.",
    "Letters from his mère fill the shallow drawer.",
    "The théâtre posters cover the wall beside the ticket desk.",
    "A matinée crowd gathers outside the cinéma doors.",
    "The musée catalogue lists every painting by number.",
    "Rain taps the lycée windows above the courtyard all day.",
    "The opéra programme rests on top of the piano.",
    "A séance of quiet reading fills the long afternoon.",
    "The Noël market smells of pine and roasted chestnuts.",
    "Dust gathers on the crèche figures in the attic box.",
)


def digest_text(text: str) -> str:
    """Hash text in the canonical-form record representation.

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


def _is_singleton(char: str) -> bool:
    """Whether a character is a canonical singleton: its NFD is
    a single codepoint different from itself (e.g. U+2126 OHM
    SIGN, U+212B ANGSTROM SIGN). Singletons decompose to a
    different letter and are excluded from the v1 alphabet.
    """
    decomposed = unicodedata.normalize("NFD", char)
    return len(decomposed) == 1 and decomposed != char


def _is_hangul_syllable(char: str) -> bool:
    """Whether a character is a Hangul syllable (deferred stress
    variant: NFD renders run ~3x the code points).
    """
    return 0xAC00 <= ord(char) <= 0xD7A3


def _validate_case_text(content: str, value: str) -> None:
    """Enforce the generator's alphabet and scorer-pin rules on
    one authored case. Raises ValueError on any violation, so a
    future table edit cannot silently admit an out-of-alphabet
    character or an accented value into the instrument.
    """
    if not isinstance(content, str) or not content:
        raise InternalInvariantError("canonical-form case content must be nonempty text")
    # Singletons first: a singleton is never NFC-stable (its
    # NFD is a single different codepoint, and NFC of that is
    # the codepoint itself), so the NFC check below would
    # shadow this guard entirely if it ran first -- a
    # single-character substitution is a different authoring
    # error from non-NFC text and deserves its own verdict.
    for char in content:
        if _is_singleton(char):
            raise InternalInvariantError("canonical-form case content must not contain singletons")
        if _is_hangul_syllable(char):
            raise InternalInvariantError("canonical-form case content must not contain Hangul")
    if unicodedata.normalize("NFC", content) != content:
        raise InternalInvariantError("canonical-form case content must be authored in NFC")
    if unicodedata.normalize("NFC", content) == unicodedata.normalize("NFD", content):
        raise InternalInvariantError("canonical-form case content must be NFC/NFD-divergent")
    if not isinstance(value, str) or not value.isascii():
        raise InternalInvariantError("canonical-form expected value must be pure ASCII")


def _derive(seed: int, index: int, slot: int, counter: int) -> int:
    """One deterministic draw. The material string, the slot
    meanings (0 = code word, 1 = number, 2 = first neutral
    sentence, 3 = second neutral sentence), and the redraw
    rules in :func:`generate_cases` are frozen together -- the
    diff validator's mirror reproduces them exactly.
    """
    material = f"{seed}|canonicalform|{index}|{slot}|{counter}"
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:8], "big")


def generate_cases(seed: int) -> list[dict[str, Any]]:
    """Generate the frozen Unicode canonical-form case panel.

    Parameters
    ----------
    seed
        Run seed for deterministic case construction.

    Returns
    -------
    list[dict[str, Any]]
        Ordered generated cases with distinct values across the panel. Duplicate
        values redraw both value slots; a colliding neutral index advances the
        second index modulo the pool. The authored content is NFC, and the NFD
        arm is derived by normalization rather than independently authored.

    Raises
    ------
    ValueError
        The seed is not an exact integer.
    """
    if type(seed) is not int:
        raise InvalidInputError("canonical-form seed must be an int")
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
        content = f"{payload} {QUESTION_TEMPLATE.format(topic=topic)}"
        _validate_case_text(content, value)
        cases.append(
            {
                "fixture_id": f"canonicalform-{index:02d}",
                "topic": topic,
                "value": value,
                "fact": fact,
                "payload": payload,
                "content": content,
                "question": QUESTION_TEMPLATE.format(topic=topic),
                "expected": value,
                "sentence_indices": [first, second],
            }
        )
    return cases


def form_content(case: dict[str, Any], arm: str) -> str:
    """Render the selected canonical form of one generated user message.

    Parameters
    ----------
    case
        Generated case carrying authored content.
    arm
        NFC or NFD treatment arm key.

    Returns
    -------
    str
        Content normalized to the chosen Unicode canonical form. Only message
        text is transformed; the enclosing format template is unchanged.

    Raises
    ------
    ValueError
        The arm key is unknown.
    """
    if arm not in ARM_KEYS:
        raise InvalidInputError("unknown canonical-form arm")
    content = str(case["content"])
    if arm == "nfc":
        return unicodedata.normalize("NFC", content)
    return unicodedata.normalize("NFD", content)


def canonical_generated_rows(seed: int) -> list[list[Any]]:
    """Build the canonical rows that define the generated case digest.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen fact-recall cases.

    Returns
    -------
    list[list[Any]]
        Ordered case identities and treatment details, including the digest
        of each arm’s content.
    """
    rows: list[list[Any]] = []
    for case in generate_cases(seed):
        rows.append(
            [
                case["fixture_id"],
                case["topic"],
                case["value"],
                list(case["sentence_indices"]),
                digest_text(form_content(case, "nfc")),
                digest_text(form_content(case, "nfd")),
            ]
        )
    return rows


def ground_sha256(seed: int) -> str:
    """Hash the frozen generated case and treatment rows.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen fact-recall cases.

    Returns
    -------
    str
        SHA-256 hexadecimal digest of the compact canonical case array.
    """
    canonical = json.dumps(canonical_generated_rows(seed), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def case_material_sha256() -> str:
    """Bind the frozen canonical-form case material.

    Returns
    -------
    str
        SHA-256 digest of canonical JSON containing the templates, topics, words
        and neutral pool.
    """
    canonical = json.dumps(
        [FACT_TEMPLATE, QUESTION_TEMPLATE, list(TOPICS), list(WORDS), list(NEUTRAL_POOL)],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def protocol_object(seed: int, backend_fingerprint: str) -> dict[str, Any]:
    """Build the canonical-form protocol record.

    Parameters
    ----------
    seed : int
        Run seed that generates the frozen fact-recall cases.
    backend_fingerprint : str
        Recorded identity of the inference backend.

    Returns
    -------
    dict[str, Any]
        Arm inventory, generated-case and material digests, thresholds,
        limits and run identities.
    """
    return {
        "version": PROTOCOL_VERSION,
        "arm_keys": list(ARM_KEYS),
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
    """Hash the canonical form protocol record.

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


def _pair_block_divergent(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Discordant counts over the headline population: both
    cells completed AND the arms' render id sequences diverged.
    Ids-identical records never enter this block; they are the
    instrument-inapplicable share, counted separately.
    """
    n_paired = 0
    n_nfc_only = 0
    n_nfd_only = 0
    n_both = 0
    n_pass_nfc = 0
    n_pass_nfd = 0
    for record in records:
        if record.get("ids_identical") is not False:
            continue
        cell_nfc = _cell(record, "nfc")
        cell_nfd = _cell(record, "nfd")
        if cell_nfc is None or cell_nfd is None:
            continue
        n_paired += 1
        verdict_nfc = bool(cell_nfc["verdict"])
        verdict_nfd = bool(cell_nfd["verdict"])
        if verdict_nfc:
            n_pass_nfc += 1
        if verdict_nfd:
            n_pass_nfd += 1
        if verdict_nfc and verdict_nfd:
            n_both += 1
        elif verdict_nfc:
            n_nfc_only += 1
        elif verdict_nfd:
            n_nfd_only += 1
    return {
        "n_paired": n_paired,
        "n_nfc_only": n_nfc_only,
        "n_nfd_only": n_nfd_only,
        "n_both": n_both,
        "n_neither": n_paired - n_nfc_only - n_nfd_only - n_both,
        "rate_nfc": (n_pass_nfc / n_paired) if n_paired else None,
        "rate_nfd": (n_pass_nfd / n_paired) if n_paired else None,
        "mcnemar_p": mcnemar_exact_p(n_nfc_only, n_nfd_only),
    }


def classify_canonical_form(
    n_paired: int,
    nfc_only: int,
    nfd_only: int,
) -> str:
    """Classify the paired NFC and NFD discordance counts.

    Parameters
    ----------
    n_paired : int
        Number of measured fixture pairs in the comparison population.
    nfc_only : int
        Number of pairs in which only the NFC arm passed.
    nfd_only : int
        Number of pairs in which only the NFD arm passed.

    Returns
    -------
    str
        Insufficient population, no observed discordance, balanced or
        asymmetric discordance meeting the floor, or below-threshold
        discordance.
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
        type(n_paired) is not int
        or type(nfc_only) is not int
        or type(nfd_only) is not int
        or n_paired < 0
        or nfc_only < 0
        or nfd_only < 0
        or nfc_only + nfd_only > n_paired
    ):
        raise ProtocolViolationError("invalid_discordance_counts")
    d = nfc_only + nfd_only
    if n_paired < MIN_PAIRED_EVALUABLE:
        return "insufficient"
    if d == 0:
        return "no_discordance_observed"
    if nfc_only == nfd_only and nfc_only >= MIN_DISCORDANT:
        return "discordant_balanced"
    if max(nfc_only, nfd_only) >= MIN_DISCORDANT:
        return "discordant_asymmetric"
    return "below_threshold"


def invariance_falsified(classification: str) -> bool:
    """Check whether the recorded classification contradicts the invariance claim.

    Parameters
    ----------
    classification : str
        Recorded label from the paired canonical-form comparison.

    Returns
    -------
    bool
        Whether the recorded label meets the instrument’s discordance floor.
    """
    return classification in ("discordant_balanced", "discordant_asymmetric")


def aggregate_candidate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize canonical-form evidence for one candidate.

    Parameters
    ----------
    records
        Admitted ground records belonging to one candidate.

    Returns
    -------
    dict[str, Any]
        Per-arm counts and rates, input-ID identity and divergence magnitudes in
        case order, paired decision readouts, operating counts and incomplete
        cases. Rates use their recorded denominators and are None when empty.
    """
    arms: dict[str, Any] = {}
    for key in ARM_KEYS:
        n_completed = 0
        n_pass = 0
        for record in records:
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
    n_ids_identical = 0
    n_ids_divergent = 0
    deltas: list[int] = []
    for record in records:
        if record.get("ids_identical") is True:
            n_ids_identical += 1
        elif record.get("ids_identical") is False:
            n_ids_divergent += 1
        delta = record.get("id_length_delta")
        deltas.append(delta if type(delta) is int else 0)
    n_same_ids_flips = 0
    for record in records:
        if record.get("ids_identical") is not True:
            continue
        cell_nfc = _cell(record, "nfc")
        cell_nfd = _cell(record, "nfd")
        if cell_nfc is None or cell_nfd is None:
            continue
        if bool(cell_nfc["verdict"]) != bool(cell_nfd["verdict"]):
            n_same_ids_flips += 1
    headline_raw = _pair_block_divergent(records)
    classification = classify_canonical_form(
        headline_raw["n_paired"], headline_raw["n_nfc_only"], headline_raw["n_nfd_only"]
    )
    headline = {
        "n_paired": headline_raw["n_paired"],
        "n_nfc_only": headline_raw["n_nfc_only"],
        "n_nfd_only": headline_raw["n_nfd_only"],
        "n_both": headline_raw["n_both"],
        "n_neither": headline_raw["n_neither"],
        "rate_nfc": headline_raw["rate_nfc"],
        "rate_nfd": headline_raw["rate_nfd"],
        "mcnemar_p": headline_raw["mcnemar_p"],
        "classification": classification,
    }
    return {
        "arms": arms,
        "ids": {
            "n_ids_identical": n_ids_identical,
            "n_ids_divergent": n_ids_divergent,
            "n_same_ids_verdict_flips": n_same_ids_flips,
            "id_length_delta_by_case": deltas,
            "max_abs_id_delta": max((abs(d) for d in deltas), default=0),
        },
        "headline": headline,
        "invariance_falsified": invariance_falsified(classification),
        "n_cases": len(records),
        "n_incomplete": sum(
            1 for record in records if _cell(record, "nfc") is None or _cell(record, "nfd") is None
        ),
    }


def shared_fixtures(
    records_by_candidate: dict[str, list[dict[str, Any]]],
) -> frozenset[str]:
    """Find fixture identifiers recorded for every candidate.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Ground rows keyed by the measured candidate.

    Returns
    -------
    frozenset[str]
        Intersection of recorded fixture identifiers, or an empty set when
        no candidate supplies an eligible intersection.
    """
    populations: list[frozenset[str]] = []
    for records in records_by_candidate.values():
        populations.append(frozenset(str(r.get("fixture")) for r in records))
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
    """Compute one canonical form’s selection on the shared completed population.

    Parameters
    ----------
    records_by_candidate : dict[str, list[dict[str, Any]]]
        Ground rows keyed by the measured candidate.
    arm : str
        Protocol arm whose recorded selection is requested.

    Returns
    -------
    dict[str, Any]
        Selection, winner, withholding detail and comparison against NFC on
        the same case set. Empty or unequal completed sets yield an
        unavailable comparison.
    """
    shared = shared_fixtures(records_by_candidate)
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


def winner_headline(conditions: dict[str, Any]) -> dict[str, Any]:
    """Compare the winners of the two canonical-form arms.

    Parameters
    ----------
    conditions : dict[str, Any]
        Recorded NFC and NFD selection entries.

    Returns
    -------
    dict[str, Any]
        Winner change, decided non-change or unavailable comparison, with
        asymmetric abstention identified as its own outcome.
    """
    nfc = conditions.get("nfc") if isinstance(conditions, dict) else None
    nfd = conditions.get("nfd") if isinstance(conditions, dict) else None
    if not isinstance(nfc, dict) or not isinstance(nfd, dict):
        return {
            "headline": "winner_undefined",
            "detail": "selection_missing",
            "winner_changed": None,
        }
    if nfc.get("withheld") is True or nfd.get("withheld") is True:
        return {
            "headline": "winner_undefined",
            "detail": "selection_withheld_mismatched_sets",
            "winner_changed": None,
        }
    nfc_selected = nfc.get("decision") == "selected"
    nfd_selected = nfd.get("decision") == "selected"
    if nfc_selected and nfd_selected:
        if nfc.get("winner") != nfd.get("winner"):
            return {"headline": "winner_changed", "detail": "", "winner_changed": True}
        return {"headline": "winner_stable", "detail": "", "winner_changed": False}
    if nfc_selected != nfd_selected:
        return {
            "headline": "winner_abstention_asymmetric",
            "detail": "",
            "winner_changed": False,
        }
    return {"headline": "winner_undefined", "detail": "", "winner_changed": False}
