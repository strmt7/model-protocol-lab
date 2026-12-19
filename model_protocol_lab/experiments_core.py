import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from threading import Event
from typing import Any, TypeVar, cast

from .backends import (
    StopOutcome,
    TokenTruncatedPromptBackend,
    TruncatedPromptBackend,
    emulate_eos_stop,
    emulate_hf_stop_string,
    emulate_vllm_holdback,
)
from .core import (
    Backend,
    BudgetRefusalError,
    EvaluationReport,
    Fixture,
    Format,
    InvalidInputError,
    Message,
    Observation,
    ProtocolViolationError,
    ResumeIdentityError,
    Split,
    _TokenBudget,
    _valid_token_ids,
    evaluate,
    first_boundary,
)
from .refusals import DETECTOR_ID, OPENERS_SHA256, REFUSAL_OPENERS, analyze_candidate
from .scoring import STATUS_OK, TargetScore, score_target_logprobs
from .wscanonical import MUTATIONS, WsScanBackend, validate_mutations

"""Bounded search followed by one frozen held-out evaluation."""


FAILURE_MODES = (
    "no-boundary-in-N",
    "boundary-text-mismatch",
    "eos-without-boundary",
    "held-out-divergence",
    "backend-error",
)


STOP_SEMANTICS = ("native", "hf_stop_string", "vllm_holdback", "eos_appended")


def _eos_id_set(eos_id: int | Iterable[int] | None) -> frozenset[int]:
    """Normalize an EOS declaration to an id set (BH17-28).

    ``None`` yields the empty set; an int is the legacy shape; an
    iterable carries every declared EOS id, and any of them marks
    self-termination. Non-int elements are ignored here -- entry
    points that accept operator input validate strictly.
    """
    if eos_id is None:
        return frozenset()
    if isinstance(eos_id, int):
        return frozenset((eos_id,)) if type(eos_id) is int else frozenset()
    return frozenset(item for item in eos_id if type(item) is int)


def _eos_primary(eos_id: int | Iterable[int] | None) -> int | None:
    """The primary EOS id of a declaration: an int itself, else the
    first declared id in sequence order, else None."""
    if eos_id is None:
        return None
    if isinstance(eos_id, int):
        return eos_id if type(eos_id) is int else None
    for item in eos_id:
        if type(item) is int:
            return item
    return None


def classify_observation(obs: dict[str, Any], eos_id: int | Iterable[int] | None) -> str | None:
    """Classify one non-passing observation; None when it passed.

    Closed taxonomy, deterministic from the stored record. Priority: backend
    failures first, then the tokenization-mismatch diagnostic, then
    self-termination via EOS, then absence of any boundary signal. A wrong
    answer with a found boundary means the expected answer never appeared
    boundary-delimited within the token cap, recorded here as
    ``no-boundary-in-N``; the per-observation records keep the finer
    answer-vs-boundary distinction.

    Input contract: raises ``ValueError`` for a non-dict observation (this
    propagates out of ``failure_taxonomy`` for a non-dict element inside a
    search entry's observation list). A truthy non-iterable ``output_ids``
    raises ``TypeError`` from the EOS-membership check -- but only when that
    branch is actually reached (a pass or a backend failure short-circuits
    first). ``cancelled`` observations group with ``backend-error``: the
    cancellation is operational, not a measurement, and the run decision
    already records "cancelled" separately.

    Parameters
    ----------
    obs
        Stored observation from a search candidate.
    eos_id
        EOS token ID, or ``None`` to omit EOS classification.

    Returns
    -------
    str | None
        A failure-taxonomy code, or ``None`` for a passing observation.
    """
    if type(obs) is not dict:
        raise InvalidInputError("observation must be a dict")
    if obs.get("exact_match") and obs.get("boundary_found"):
        return None
    if obs.get("status") == "failed" or obs.get("raw_reason") == "error":
        return "backend-error"
    if obs.get("status") == "cancelled":
        # Operational, not a measurement: grouped with backend-error; the run
        # decision already records "cancelled" separately.
        return "backend-error"
    if not obs.get("boundary_found"):
        if obs.get("boundary_text_match") is True:
            return "boundary-text-mismatch"
        eos_ids = _eos_id_set(eos_id)
        if eos_ids and any(token in eos_ids for token in tuple(obs.get("output_ids") or ())):
            return "eos-without-boundary"
        return "no-boundary-in-N"
    return "no-boundary-in-N"


def failure_taxonomy(result: dict[str, Any], eos_id: int | Iterable[int] | None) -> dict[str, Any]:
    """Per-candidate failure-mode counts for a ``run_experiment`` result.

    Every search candidate is classified (all-pass candidates, e.g. tied
    winners in an abstention, get zero counts); the held-out stage is
    classified only when the winner diverged there, where every non-passing
    held-out observation counts as ``held-out-divergence`` regardless of its
    specific failure -- the divergence itself is the finding. Deterministic
    from the stored observations.

    Input contract asymmetry (deliberate): a non-dict search *entry* is
    skipped, but a non-dict observation inside a search entry's observation
    list propagates ``ValueError`` from ``classify_observation``; held-out
    observations that are not dicts are silently skipped instead (the
    held-out stage only counts dicts that did not pass).

    Parameters
    ----------
    result
        Run result with search and optional held-out observations.
    eos_id
        EOS token ID, or ``None`` to omit EOS classification.

    Returns
    -------
    dict[str, Any]
        The category vocabulary and per-candidate counts, plus held-out divergence
        counts when available.
    """
    if type(result) is not dict:
        raise InvalidInputError("result must be a dict")
    per_candidate: dict[str, dict[str, int]] = {}
    for entry in result.get("search") or []:
        if type(entry) is not dict:
            continue
        fmt = entry.get("format")
        name = fmt.get("name") if type(fmt) is dict else None
        if type(name) is not str:
            continue
        counts = dict.fromkeys(FAILURE_MODES, 0)
        observations = entry.get("observations")
        if type(observations) is list:
            for obs in observations:
                mode = classify_observation(obs, eos_id)
                if mode is not None:
                    counts[mode] += 1
        per_candidate[name] = counts
    held_out_counts: dict[str, int] | None = None
    if result.get("decision") == "held_out_failed":
        held = result.get("held_out")
        observations = held.get("observations") if type(held) is dict else None
        held_out_counts = dict.fromkeys(FAILURE_MODES, 0)
        if type(observations) is list:
            for obs in observations:
                if type(obs) is dict and not (obs.get("exact_match") and obs.get("boundary_found")):
                    held_out_counts["held-out-divergence"] += 1
    return {
        "modes": list(FAILURE_MODES),
        "per_candidate": per_candidate,
        "held_out": held_out_counts,
        "eos_id_considered": bool(_eos_id_set(eos_id)),
    }


def _stop_cell(
    backend: Backend,
    fixture: Fixture,
    boundary: tuple[int, ...],
    outcome: StopOutcome,
    *,
    stop_text: str | None = None,
) -> dict[str, Any]:
    """Recompute the lab's pass rule on one emulated truncation.

    ``stop_text`` records the kept-vs-stripped disposition of the stop
    text for text-based stop semantics: ``"kept"`` when the competitor
    keeps the stop string in its returned output (HF always does),
    ``"stripped"`` when it removes it (vLLM's default). It is reported only
    when the stop actually fired -- ``None`` when the stop did not fire or
    the semantic is not text-based. Unavailable outcomes omit the
    ``stop_text`` key entirely. Additive: old callers are unaffected.
    """
    if not outcome.available:
        return {"available": False, "detail": outcome.detail}
    truncated = outcome.truncated_ids
    cut = first_boundary(truncated, boundary)
    answer_ids = truncated if cut is None else truncated[:cut]
    try:
        answer = backend.decode(answer_ids)
    except Exception:  # noqa: BLE001 -- one cell degrades, never the matrix
        return {"available": False, "detail": "answer_decode_unavailable"}
    if type(answer) is not str:
        return {"available": False, "detail": "answer_decode_unavailable"}
    return {
        "available": True,
        "pass": bool(cut is not None and answer == fixture.expected),
        "fired": outcome.fired,
        "detail": outcome.detail,
        "stop_text": stop_text if outcome.fired else None,
    }


def stop_matrix(
    backend: Backend,
    candidate_name: str,
    fixtures: tuple[Fixture, ...],
    observations: tuple[dict[str, Any], ...],
    *,
    boundary: tuple[int, ...],
    eos_id: int | Sequence[int] | None = None,
    token_bytes: Callable[[int], bytes | None] | None = None,
    vllm_include_stop_str_in_output: bool = False,
    vllm_min_tokens: int = 0,
) -> list[dict[str, Any]]:
    """Evaluate recorded responses under emulated stop policies.

    Parameters
    ----------
    backend
        Tokenizer backend used to decode the boundary and truncated answers.
    candidate_name
        Name of the candidate whose responses were recorded.
    fixtures
        Fixtures in the order they were evaluated.
    observations
        Recorded observations with fixture IDs aligned to ``fixtures``.
    boundary
        Nonempty stop boundary as token IDs.
    eos_id
        End-of-sequence ID for EOS emulation, or None when unavailable.
    token_bytes
        Optional callback returning a token's bytes for byte-aware HF matching.
    vllm_include_stop_str_in_output
        Keep the stop text in emulated vLLM output when True.
    vllm_min_tokens
        Minimum generation length in tokens before emulated vLLM can stop.

    Returns
    -------
    list[dict[str, Any]]
        One row per fixture, with the recorded native verdict, emulated cells,
        and changed verdicts. Each usable cell includes the stop-text
        disposition when a text-based stop fires. Missing decoding or incomplete
        observations leave the affected cells unavailable. The function reuses
        stored tokens. Truncation emulates stopping on the recorded greedy path.

    Raises
    ------
    ValueError
        An observation is misaligned or a boundary or stop option is invalid.
    """
    if type(candidate_name) is not str or not candidate_name:
        raise InvalidInputError("candidate_name must be a nonblank string")
    if (
        type(fixtures) is not tuple
        or type(observations) is not tuple
        or len(fixtures) != len(observations)
        or any(type(item) is not Fixture for item in fixtures)
        or any(type(item) is not dict for item in observations)
    ):
        raise ProtocolViolationError("fixtures and observations must be aligned tuples")
    if not _valid_token_ids(boundary, nonempty=True):
        raise InvalidInputError("Boundary must be a nonempty tuple of token IDs")
    if eos_id is not None and any(
        type(item) is not int or item < 0
        for item in ((eos_id,) if isinstance(eos_id, int) else tuple(eos_id))
    ):
        raise InvalidInputError("eos_id must be a nonnegative integer or None")
    if token_bytes is not None and not callable(token_bytes):
        raise InvalidInputError("token_bytes must be callable or None")
    if type(vllm_include_stop_str_in_output) is not bool:
        raise InvalidInputError("vllm_include_stop_str_in_output must be a bool")
    if type(vllm_min_tokens) is not int or vllm_min_tokens < 0:
        raise InvalidInputError("vllm_min_tokens must be a nonnegative integer")
    try:
        boundary_text: Any = backend.decode(boundary)
    except Exception:  # noqa: BLE001 -- string cells degrade, never fail
        boundary_text = None
    if type(boundary_text) is not str or not boundary_text:
        boundary_text = None
    rows: list[dict[str, Any]] = []
    for fixture, obs in zip(fixtures, observations, strict=True):
        if obs.get("fixture") != fixture.id:
            raise ProtocolViolationError("Observation/fixture alignment mismatch")
        output_ids = tuple(obs.get("output_ids") or ())
        prompt_ids = tuple(obs.get("input_ids") or ())
        complete = obs.get("status") == "completed" and all(
            type(token) is int for token in output_ids
        )
        native_pass = bool(obs.get("exact_match") and obs.get("boundary_found"))
        cells: dict[str, dict[str, Any]] = {}
        if complete:
            outcomes = {
                "hf_stop_string": emulate_hf_stop_string(
                    backend, prompt_ids, output_ids, boundary_text or "", token_bytes=token_bytes
                ),
                "vllm_holdback": emulate_vllm_holdback(
                    backend,
                    output_ids,
                    boundary_text or "",
                    include_stop_str_in_output=vllm_include_stop_str_in_output,
                    min_tokens=vllm_min_tokens,
                ),
                "eos_appended": emulate_eos_stop(output_ids, eos_id),
            }
            dispositions = {
                "hf_stop_string": "kept",
                "vllm_holdback": "kept" if vllm_include_stop_str_in_output else "stripped",
                "eos_appended": None,
            }
            for semantic, outcome in outcomes.items():
                cells[semantic] = _stop_cell(
                    backend, fixture, boundary, outcome, stop_text=dispositions[semantic]
                )
        else:
            for semantic in STOP_SEMANTICS[1:]:
                cells[semantic] = {"available": False, "detail": "observation_incomplete"}
        flips = [
            semantic
            for semantic in STOP_SEMANTICS[1:]
            if cells[semantic].get("available") and cells[semantic].get("pass") != native_pass
        ]
        rows.append(
            {
                "fixture": fixture.id,
                "native_pass": native_pass,
                "cells": cells,
                "flips": flips,
            }
        )
    return rows


def _search_entry_ineligible(entry: dict[str, Any]) -> bool:
    """Read the explicit aggregate-ineligible flag on a stored search ``entry``."""
    summary = entry.get("summary")
    return type(summary) is dict and summary.get("aggregate_eligible") is False


def native_search_outcomes(
    search_entries: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    candidates: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Extract candidate verdicts from recorded search observations.

    Parameters
    ----------
    search_entries
        Sequence of search entries containing format names and observations.
    candidates
        Candidate names to include in the result.

    Returns
    -------
    dict[str, dict[str, Any]]
        Each candidate's fixture-to-verdict mapping and all-pass result.
        A pass requires both an exact answer and an explicit boundary.
        Missing, unusable, or aggregate-ineligible observations give a
        None all-pass verdict and an empty per-fixture mapping.
    """
    by_name: dict[str, dict[str, Any]] = {}
    entries = list(search_entries) if type(search_entries) in (list, tuple) else []
    for entry in entries:
        if type(entry) is not dict:
            continue
        fmt = entry.get("format")
        name = fmt.get("name") if type(fmt) is dict else None
        if type(name) is str and name:
            by_name[name] = entry
    outcomes: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        cand_entry = by_name.get(cand)
        if cand_entry is None or _search_entry_ineligible(cand_entry):
            outcomes[cand] = {"passed": None, "per_fixture": {}}
            continue
        observations = cand_entry.get("observations")
        if type(observations) is not list or not observations:
            outcomes[cand] = {"passed": None, "per_fixture": {}}
            continue
        per_fixture: dict[str, bool] = {}
        usable = True
        for obs in observations:
            if type(obs) is not dict:
                usable = False
                break
            fid = obs.get("fixture")
            if type(fid) is not str or not fid:
                usable = False
                break
            exact = obs.get("exact_match")
            boundary = obs.get("boundary_found")
            if type(exact) is not bool or type(boundary) is not bool:
                usable = False
                break
            per_fixture[fid] = exact and boundary
        if not usable or not per_fixture:
            outcomes[cand] = {"passed": None, "per_fixture": {}}
        else:
            outcomes[cand] = {
                "passed": all(per_fixture.values()),
                "per_fixture": per_fixture,
            }
    return outcomes


def _changed_rate(spec: dict[str, Any]) -> float | None:
    """Fraction of fixtures actually changed by a variant's operator."""
    changed = spec.get("changed_fixtures")
    total = spec.get("n_fixtures")
    if type(changed) is int and type(total) is int and total > 0:
        return changed / total
    return None


LOGPROB_DERAILED_MEAN_THRESHOLD = -2.0


"""Mean-logprob band edge (nats/token) for the log-likelihood diagnostic.

A natively-failed fixture whose expected answer scores at or above this
mean teacher-forced logprob reads as "greedy derailed": the weights assign
the expected answer high likelihood, yet greedy generation diverged -- a
decoding/search problem rather than missing knowledge. A declared
heuristic, reported in the diagnostic payload's ``thresholds``.
"""


LOGPROB_UNKNOWN_MEAN_THRESHOLD = -5.0


"""Mean-logprob band edge (nats/token) for the log-likelihood diagnostic.

A natively-failed fixture whose expected answer scores below this mean
teacher-forced logprob reads as "weights don't know": even forced, the
checkpoint assigns the expected answer low likelihood under this
candidate's framing. Between the two bands the diagnostic withholds
judgment instead of guessing. A declared heuristic, reported in the
diagnostic payload's ``thresholds``.
"""


_LOGPROB_NOT_SCORED = "not_scored"


_LOGPROB_INCOMPLETE = "observation_incomplete"


_LOGPROB_ENCODE_FAILED = "encode_failed"


def _logprob_unavailable(
    reason: str, prompt_len: int, *, target_byte_length: int = 0
) -> TargetScore:
    """Record an unavailable likelihood at the report boundary.

    Parameters
    ----------
    reason
        Fixed reason code for withholding the likelihood.
    prompt_len
        Token length of the recorded prompt.
    target_byte_length
        UTF-8 byte length when the target was decoded successfully.

    Returns
    -------
    TargetScore
        Unavailable score with the prompt and known target sizes.
    """
    return TargetScore(
        status="unavailable",
        reason=reason,
        per_token_logprobs=(),
        total_logprob=None,
        mean_logprob=None,
        scored_token_count=0,
        target_byte_length=target_byte_length,
        prompt_token_count=prompt_len,
    )


def _score_expected_answer(
    backend: Backend, prompt_ids: tuple[int, ...], expected: str, *, cancel: Event | None = None
) -> TargetScore:
    """Score a fixture's expected answer under the recorded prompt.

    Parameters
    ----------
    backend
        Tokenizer and teacher-forced logits provider.
    prompt_ids
        Exact token IDs from the recorded generation prompt.
    expected
        Expected answer text to encode and score.
    cancel
        Optional run event checked around encoding and scoring.

    Returns
    -------
    TargetScore
        Score or fixed reason for an unavailable or interrupted measurement.
    """
    if cancel is not None and cancel.is_set():
        return _logprob_unavailable("cancelled", len(prompt_ids))
    try:
        target_ids: Any = backend.encode(expected)
    except Exception:  # noqa: BLE001 -- encode problems become a fixed code
        target_ids = None
    if cancel is not None and cancel.is_set():
        return _logprob_unavailable("cancelled", len(prompt_ids))
    if not _valid_token_ids(target_ids):
        return _logprob_unavailable(_LOGPROB_ENCODE_FAILED, len(prompt_ids))
    return score_target_logprobs(backend, prompt_ids, target_ids, cancel=cancel)


def _aggregate_fixture_scores(scores: list[TargetScore]) -> dict[str, Any]:
    """Candidate-level roll-up over per-fixture ``TargetScore`` values (§9.4).

    Reports the summed total log-likelihood, the token-count-weighted mean
    per scored token, the scored token count, and the target byte length, so
    token counts that differ across candidates stay visible. Only ``ok``
    entries contribute; ``unavailable``/``ok_empty`` never leak into the
    sums. NaN/inf degrades the affected field to None instead of poisoning
    ``results.json`` (written with ``allow_nan=False``); the engine already
    rejects non-finite logits, this is defense in depth.
    """
    scored_fixtures = 0
    with_total = 0
    total = 0.0
    tokens = 0
    byte_length = 0
    for score in scores:
        if score.status != STATUS_OK:
            continue
        scored_fixtures += 1
        tokens += score.scored_token_count
        byte_length += score.target_byte_length
        if type(score.total_logprob) is float:
            with_total += 1
            total += score.total_logprob
    total_out: float | None = None
    mean_out: float | None = None
    if scored_fixtures and with_total == scored_fixtures and tokens:
        total_out = total
        mean_out = total / tokens
    # NaN/inf degrades the affected fields to None instead of poisoning
    # results.json (written with allow_nan=False); the engine already
    # rejects non-finite logits, this is defense in depth. A finite total
    # with a non-finite mean is incoherent: withhold both.
    if (
        total_out is None
        or mean_out is None
        or not math.isfinite(total_out)
        or not math.isfinite(mean_out)
    ):
        total_out = None
        mean_out = None
    return {
        "scored_fixtures": scored_fixtures,
        "total_logprob": total_out,
        "mean_logprob": mean_out,
        "scored_token_count": tokens,
        "target_byte_length": byte_length,
    }


def _plural_fixtures(count: int) -> str:
    """Return the plural fixtures."""
    return f"{count} fixture" + ("" if count == 1 else "s")


def _interpret_logprob_candidate(fixture_scores: list[dict[str, Any]]) -> dict[str, str]:
    """Plain-language reading of one candidate's diagnostic (§9.3-§9.5).

    Classify native failures with a usable score by their per-fixture
    mean log-likelihood. Preserve the existing machine-readable label
    for each band pattern and describe the observed scores in the text.
    """
    failures = [s for s in fixture_scores if not s["native_pass"]]
    scored = [s for s in failures if s["status"] == "ok" and type(s["mean_logprob"]) is float]
    if not failures:
        return {
            "kind": "no_failures",
            "text": (
                "Every search fixture passed natively, so there is no failure "
                "for this diagnostic to explain. Likelihoods are reported for "
                "reference only."
            ),
        }
    if not scored:
        return {
            "kind": "unavailable",
            "text": (
                "No failing fixture could be scored -- the alignment check or "
                "the forward pass refused every one -- so the diagnostic "
                "reports nothing rather than guessing."
            ),
        }
    highs = [s for s in scored if s["mean_logprob"] >= LOGPROB_DERAILED_MEAN_THRESHOLD]
    lows = [s for s in scored if s["mean_logprob"] < LOGPROB_UNKNOWN_MEAN_THRESHOLD]
    total = sum(s["total_logprob"] for s in scored if type(s["total_logprob"]) is float)
    tokens = sum(s["scored_token_count"] for s in scored if type(s["scored_token_count"]) is int)
    mean = total / tokens if tokens else None
    mean_text = f"{mean:.2f}" if mean is not None else "n/a"
    if highs and not lows:
        return {
            "kind": "greedy_derailed",
            "text": (
                f"{_plural_fixtures(len(highs))} in the high likelihood band "
                f"among {_plural_fixtures(len(scored))} with scored native failures. "
                f"Combined mean: {mean_text} nats per scored answer token."
            ),
        }
    if lows and not highs:
        return {
            "kind": "weights_dont_know",
            "text": (
                f"{_plural_fixtures(len(lows))} in the low likelihood band "
                f"among {_plural_fixtures(len(scored))} with scored native failures. "
                f"Combined mean: {mean_text} nats per scored answer token."
            ),
        }
    if highs and lows:
        return {
            "kind": "mixed",
            "text": (
                f"Mixed likelihood bands: {_plural_fixtures(len(highs))} "
                f"in the high band and {_plural_fixtures(len(lows))} in the low band "
                f"among {_plural_fixtures(len(scored))} with scored native failures."
            ),
        }
    return {
        "kind": "indeterminate",
        "text": (
            "The scored native failures all fall between the two bands "
            f"(below {LOGPROB_DERAILED_MEAN_THRESHOLD:.1f} and at least "
            f"{LOGPROB_UNKNOWN_MEAN_THRESHOLD:.1f} nats per answer token)."
        ),
    }


def _diagnostic_observation(
    backend: Backend, obs: Any, expected_by_id: dict[str, str], *, cancel: Event | None = None
) -> tuple[dict[str, Any], TargetScore | None]:
    """Score the fixture for a recorded observation.

    Parameters
    ----------
    backend
        Tokenizer and teacher-forced logits provider.
    obs
        Stored search observation with the fixture ID and exact prompt IDs.
    expected_by_id
        Expected answer text keyed by fixture ID.
    cancel
        Optional stop event shared with the diagnostic.

    Returns
    -------
    tuple[dict[str, Any], TargetScore | None]
        JSON-ready fixture result and its score for aggregation. An incomplete
        observation has no score. Float32 saturation yields an unavailable result
        and preserves the observed target byte length.
    """
    fixture_id = obs.get("fixture") if type(obs) is dict else None
    label = fixture_id if type(fixture_id) is str else "?"
    native_pass = type(obs) is dict and bool(obs.get("exact_match") and obs.get("boundary_found"))
    not_scored: dict[str, Any] = {
        "fixture": label,
        "status": _LOGPROB_NOT_SCORED,
        "reason": _LOGPROB_INCOMPLETE,
        "total_logprob": None,
        "mean_logprob": None,
        "scored_token_count": 0,  # nosec B105 -- integer counter field, not a credential
        "target_byte_length": 0,
        "native_pass": native_pass,
    }
    if type(obs) is not dict or obs.get("status") != "completed":
        return not_scored, None
    raw_ids = obs.get("input_ids")
    prompt_ids = tuple(raw_ids) if isinstance(raw_ids, (list, tuple)) else ()
    if (
        not _valid_token_ids(prompt_ids, nonempty=True)
        or type(fixture_id) is not str
        or fixture_id not in expected_by_id
    ):
        return not_scored, None
    score = _score_expected_answer(backend, prompt_ids, expected_by_id[fixture_id], cancel=cancel)
    if score.status == STATUS_OK and not score.has_finite_likelihood:
        score = _logprob_unavailable(
            "non_finite_score",
            score.prompt_token_count,
            target_byte_length=score.target_byte_length,
        )
    scored: dict[str, Any] = {
        "fixture": label,
        "status": score.status,
        "reason": score.reason,
        "total_logprob": score.total_logprob,
        "mean_logprob": score.mean_logprob,
        "scored_token_count": score.scored_token_count,
        "target_byte_length": score.target_byte_length,
        "native_pass": native_pass,
    }
    return scored, score


def logprob_diagnostic(
    backend: Backend,
    result: dict[str, Any],
    fixtures: tuple[Fixture, ...] | list[Fixture],
    *,
    cancel: Event | None = None,
) -> dict[str, Any]:
    """Teacher-forced log-likelihood diagnostic over recorded search observations.

    For every search candidate and every search fixture, the fixture's
    *expected answer* is teacher-forced through ``backend`` after the
    recorded prompt: ``score_target_logprobs(backend, prompt_ids,
    encode(expected))``. The expected-answer score and the greedy output measure different
    behaviors under the same prompt. The score describes the supplied
    answer tokens under teacher forcing, so it does not independently
    establish what the checkpoint knows. See the teacher-forced
    diagnostic in docs/USAGE.md.

    Diagnostic only: the input ``result`` is never mutated and the selection
    rule is untouched; the caller stores the returned dict under
    ``result["logprob_diagnostic"]``. One forward pass per candidate x
    fixture, which is why the CLI flag is opt-in. Alignment refusals surface
    per fixture as status ``unavailable`` with a fixed reason -- never a
    silent guess. Returns ``available: False`` with a fixed ``detail`` when
    the backend exposes no forward-logits primitive or there are no
    candidate rows to summarize.

    A stop during encoding, alignment, or a scoring forward reports
    ``available: False`` with ``detail: cancelled``. Completed candidate
    summaries remain available. A non-finite likelihood is reported as
    unavailable and excluded from aggregates.

    Parameters
    ----------
    backend
        Adapter that supplies teacher-forced forward logits.
    result
        Run result holding the native search observations.
    fixtures
        Fixtures used to look up expected answers by ID.
    cancel
        Optional cooperative cancellation event.

    Returns
    -------
    dict[str, Any]
        A diagnostic payload with per-fixture scores and candidate summaries, or a
        reason measurement is unavailable.
    """
    if type(result) is not dict or type(result.get("search")) is not list:
        raise InvalidInputError("result must be a run_experiment result dict")
    if isinstance(fixtures, list):
        fixtures = tuple(fixtures)
    if type(fixtures) is not tuple or any(type(item) is not Fixture for item in fixtures):
        raise InvalidInputError("fixtures must be a tuple of Fixture")
    if cancel is not None and not isinstance(cancel, Event):
        raise InvalidInputError("cancel must be a threading.Event")
    event = cancel if cancel is not None else Event()
    expected_by_id = {item.id: item.expected for item in fixtures}
    payload: dict[str, Any] = {
        "available": False,
        "detail": None,
        "method": (
            "Teacher-forced log-likelihood of each fixture's expected answer: "
            "one forward pass per candidate x fixture over prompt_ids + "
            "encode(expected); prompt positions are masked and answer tokens "
            "are gathered with the causal shift (logits at t-1 predict token "
            "t). Diagnostic only; never changes the selection rule."
        ),
        "thresholds": {
            "derailed_mean_logprob_at_least": LOGPROB_DERAILED_MEAN_THRESHOLD,
            "unknown_mean_logprob_below": LOGPROB_UNKNOWN_MEAN_THRESHOLD,
        },
        "candidates": [],
    }
    if event.is_set():
        return {**payload, "detail": "cancelled"}
    supports_logits = callable(getattr(backend, "forward_logits", None))
    if event.is_set():
        return {**payload, "detail": "cancelled"}
    if not supports_logits:
        payload["detail"] = "logits_not_supported"
        return payload
    for entry in result["search"]:
        if type(entry) is not dict:
            continue
        fmt = entry.get("format")
        name = fmt.get("name") if type(fmt) is dict else None
        observations = entry.get("observations")
        if type(name) is not str or type(observations) is not list:
            continue
        fixture_scores: list[dict[str, Any]] = []
        engine_scores: list[TargetScore] = []
        for obs in observations:
            if event.is_set():
                return {**payload, "detail": "cancelled"}
            score_dict, engine_score = _diagnostic_observation(
                backend, obs, expected_by_id, cancel=event
            )
            if event.is_set():
                return {**payload, "detail": "cancelled"}
            fixture_scores.append(score_dict)
            if engine_score is not None:
                engine_scores.append(engine_score)
        aggregate = _aggregate_fixture_scores(engine_scores)
        aggregate["native_passes"] = sum(1 for s in fixture_scores if s["native_pass"])
        aggregate["native_failures"] = sum(1 for s in fixture_scores if not s["native_pass"])
        aggregate["unavailable_fixtures"] = sum(
            1 for s in fixture_scores if s["status"] in ("unavailable", _LOGPROB_NOT_SCORED)
        )
        payload["candidates"].append(
            {
                "name": name,
                "fixture_scores": fixture_scores,
                "aggregate": aggregate,
                "interpretation": _interpret_logprob_candidate(fixture_scores),
            }
        )
    if event.is_set():
        return {**payload, "detail": "cancelled"}
    if not payload["candidates"]:
        payload["detail"] = "no_scorable_observations"
        return payload
    payload["available"] = True
    return payload


def prompt_sensitivity_sweep(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    max_drop_bytes: int = 3,
    max_new_tokens: int = 64,
    seed: int = 0,
    cancel: Event | None = None,
    eos_id: int | Sequence[int] | None = None,
    native: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-run search after removing a different number of UTF-8 bytes.

    For ``drop_bytes`` in 1..``max_drop_bytes``, every prompt is truncated
    by that many trailing bytes and re-encoded (see
    ``core.truncate_text_tail``), then the full search re-runs under a
    ``TruncatedPromptBackend``. Reports the depths where the selected winner
    or decision differs from native: boundary sensitivity as a variable, not
    a constant. Depths that cannot be applied (e.g. a cut splitting a UTF-8
    codepoint) record the run's failed decision instead of silently
    skipping. That failed-depth-counts-as-flip behaviour is pinned by
    test_cycle17 and is deliberately NOT changed here; the token-depth
    sweep below carries the corrected status-gated semantics instead.
    Cancellation leaves the comparison unavailable.

    ``native`` optionally supplies the result of a ``run_experiment``
    with the same configuration, including ``eos_id``. The CLI supplies
    its completed main result so both sweeps can reuse the original
    observations. With no supplied result, the sweep measures its own
    baseline. The configuration digest binds any supplied result to the
    sweep inputs.

    Parameters
    ----------
    backend
        Adapter used to render, encode, and generate the paired runs.
    formats
        Candidate formats in evaluation order.
    split
        Search and held-out fixtures shared by every depth.
    boundary
        Default response-boundary token IDs.
    boundary_map
        Optional per-format response-boundary override.
    max_drop_bytes
        Maximum number of trailing UTF-8 bytes removed, from 1 through 8.
    max_new_tokens
        Generation token cap per fixture.
    seed
        Run seed shared by the baseline and every depth.
    cancel
        Optional cooperative cancellation event.
    eos_id
        Optional EOS ID used by the run diagnostics.
    native
        Optional baseline from the same measurement configuration.

    Returns
    -------
    dict[str, Any]
        The baseline decision, decisions at each byte depth, and changed depths that
        were comparable.
    """
    if type(max_drop_bytes) is not int or not 1 <= max_drop_bytes <= 8:
        raise InvalidInputError("max_drop_bytes must be an integer between 1 and 8")
    _require_native_match(
        native,
        backend,
        formats,
        split,
        boundary=boundary,
        boundary_map=boundary_map,
        max_new_tokens=max_new_tokens,
        seed=seed,
        eos_id=eos_id,
    )
    if native is None:
        native = run_experiment(
            backend,
            formats,
            split,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
            eos_id=eos_id,
        )
    native_winner = native["selected_candidate"]
    depths: list[dict[str, Any]] = []
    for drop in range(1, max_drop_bytes + 1):
        wrapped = TruncatedPromptBackend(backend, drop)
        mutated = run_experiment(
            wrapped,
            formats,
            split,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
            eos_id=eos_id,
        )
        winner = mutated["selected_candidate"]
        changed = winner != native_winner or mutated["decision"] != native["decision"]
        depths.append(
            {
                "drop_bytes": drop,
                "decision": mutated["decision"],
                "selected_candidate": winner,
                "winner_changed": changed
                and "cancelled" not in (native["decision"], mutated["decision"]),
            }
        )
    return {
        "backend_fingerprint": _backend_fingerprint(backend),
        "native_decision": native["decision"],
        "native_winner": native_winner,
        "max_drop_bytes": max_drop_bytes,
        "depths": depths,
        "flips_at": [depth["drop_bytes"] for depth in depths if depth["winner_changed"]],
    }


def _token_depth_prompt_lengths(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
) -> list[int]:
    """Token lengths of every prompt the truncated run could encode.

    Renders every search and held_out prompt under every candidate and
    encodes it with the base backend. Prompts that fail to render or
    encode are skipped: they fail natively too, so they carry no
    truncation-specific information. The caller uses the minimum:
    a depth is inapplicable exactly when it meets or exceeds the
    shortest truncatable prompt, which is the condition under which
    the first un-truncatable prompt aborts the whole depth via the
    ``run_experiment`` early-return path.
    """
    lengths: list[int] = []
    for fmt in formats:
        for case in split.search + split.held_out:
            length = _prompt_token_length(backend, fmt, case)
            if length is not None:
                lengths.append(length)
    return lengths


def _prompt_token_length(
    backend: Backend,
    fmt: Format,
    case: Fixture,
) -> int | None:
    """Token length of one rendered prompt, or None when it fails
    natively: a prompt that fails to render or encode fails the
    native run too, so it carries no truncation-specific fact.
    """
    try:
        ids = backend.encode(fmt.render(case.messages))
    except Exception:  # noqa: BLE001 -- natively-failing prompt, not a truncation fact
        return None
    return len(ids) if type(ids) is tuple else None


def _suffix_token_counts(
    backend: Backend,
    formats: tuple[Format, ...],
) -> dict[str, int | None]:
    """Standalone-suffix token count per candidate, under this backend.

    The suffix is the trailing open-reply text (``open_suffix`` when
    set, else ``assistant_prefix``) -- the assistant turn-closing
    header whose whole-token removal the ladder is built to reach.
    The count is the standalone encoding of that text alone: an
    annotation mapping depth to header state, NOT a claim about how
    the suffix tokenizes inside a full prompt (BPE merges across the
    seam can differ). None when the suffix does not encode.
    """
    counts: dict[str, int | None] = {}
    for fmt in formats:
        suffix = fmt.open_suffix if fmt.open_suffix is not None else fmt.assistant_prefix
        try:
            ids = backend.encode(suffix)
        except Exception:  # noqa: BLE001 -- unencodable suffix is reported, not fatal
            counts[fmt.name] = None
        else:
            counts[fmt.name] = len(ids) if type(ids) is tuple else None
    return counts


def prompt_token_depth_sweep(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    max_drop_tokens: int = 4,
    max_new_tokens: int = 64,
    seed: int = 0,
    cancel: Event | None = None,
    eos_id: int | Sequence[int] | None = None,
    native: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-run search with the prompt truncated by whole trailing tokens.

    For ``drop_tokens`` in 1..``max_drop_tokens``, every prompt loses
    that many trailing token ids (backend's own tokenization, via
    ``TokenTruncatedPromptBackend``; no decode round-trip) and the full
    search re-runs. Reports the depths where the selected winner or
    decision differs from native. This is the token-depth extension of
    ``prompt_sensitivity_sweep``: the byte sweep can only mangle the
    tail of a multi-token turn-closing suffix (byte cap 8), while this
    ladder can remove the whole suffix cleanly.

    Fail-closed status semantics (the byte sweep's known flaw, fixed
    here only -- byte mode is untouched): every depth carries a
    per-depth ``status``. ``status`` is ``"inapplicable"`` when the
    depth meets or exceeds the shortest truncatable prompt length,
    decided by a PRE-RUN token-length check over search and held_out
    prompts (a conservative superset: a depth whose truncated winner's
    held_out prompt alone was too short is labelled inapplicable
    rather than claimed as a flip, because the flip claim must never
    rest on a prompt that never ran). An inapplicable depth records
    ``"failed"`` as its admission decision without generating. It
    appears in ``inapplicable_at`` and stays out of ``flips_at``.
    An admitted depth that fails in execution can still count as a
    change. Cancellation leaves the comparison unavailable.

    Eligibility: the measurement is defined on the base prompt
    encoding. The wrapper refuses prefill-wrapped inners at
    construction (dropping appended prefill ids first would measure
    the wrong thing). A backend whose ``generate`` rewrites ids
    (``TokenHealingBackend``) does not consume ids as given, so a
    token sweep over it measures healed ids, not prompt ids; such
    runs are plumbing-only, never evidence -- the fingerprint chain
    keeps the healing step visible. ``native`` optionally supplies
    a ``run_experiment`` result to reuse as the baseline, as in
    ``prompt_sensitivity_sweep``. Its configuration digest must match
    this sweep's inputs, including ``eos_id``.

    Default 4 / cap 8 are provisional working hypotheses (design
    Q1): freezing them awaits A4, per-candidate suffix token counts
    measured on a real checkpoint tokenizer. The payload's
    ``suffix_token_counts`` annotation is the mechanism for that
    measurement; no real-checkpoint count is claimed here.

    Parameters
    ----------
    backend
        Adapter used to render, encode, and generate the paired runs.
    formats
        Candidate formats in evaluation order.
    split
        Search and held-out fixtures shared by every depth.
    boundary
        Default response-boundary token IDs.
    boundary_map
        Optional per-format response-boundary override.
    max_drop_tokens
        Maximum number of trailing token IDs removed, from 1 through 8.
    max_new_tokens
        Generation token cap per fixture.
    seed
        Run seed shared by the baseline and every depth.
    cancel
        Optional cooperative cancellation event.
    eos_id
        Optional EOS ID used by the run diagnostics.
    native
        Optional baseline from the same measurement configuration.

    Returns
    -------
    dict[str, Any]
        The baseline decision, each depth and its admission status, measured flips, and
        observed suffix token counts.
    """
    if type(max_drop_tokens) is not int or not 1 <= max_drop_tokens <= 8:
        raise InvalidInputError("max_drop_tokens must be an integer between 1 and 8")
    _require_native_match(
        native,
        backend,
        formats,
        split,
        boundary=boundary,
        boundary_map=boundary_map,
        max_new_tokens=max_new_tokens,
        seed=seed,
        eos_id=eos_id,
    )
    if native is None:
        native = run_experiment(
            backend,
            formats,
            split,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
            eos_id=eos_id,
        )
    native_winner = native["selected_candidate"]
    lengths = _token_depth_prompt_lengths(backend, formats, split)
    min_prompt_tokens = min(lengths) if lengths else None
    depths: list[dict[str, Any]] = []
    for drop in range(1, max_drop_tokens + 1):
        # Keep the wrapper's backend admission check even for skipped depths.
        wrapped = TokenTruncatedPromptBackend(backend, drop)
        if min_prompt_tokens is not None and drop >= min_prompt_tokens:
            status, decision, winner = "inapplicable", "failed", None
        else:
            mutated = run_experiment(
                wrapped,
                formats,
                split,
                boundary=boundary,
                boundary_map=boundary_map,
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=cancel,
                eos_id=eos_id,
            )
            status, decision, winner = "applied", mutated["decision"], mutated["selected_candidate"]
        # NOTE: deliberately not the byte sweep's one-line ``changed``
        # formula: test_cycle17's mutation gate anchors on that exact
        # line text with an expected count of 1, so a second copy here
        # would break the gate's anchor even though the semantics are
        # the same. Keep the two spellings distinct.
        winner_differs = winner != native_winner
        decision_differs = decision != native["decision"]
        depths.append(
            {
                "drop_tokens": drop,
                "status": status,
                "decision": decision,
                "selected_candidate": winner,
                "winner_changed": status == "applied"
                and "cancelled" not in (native["decision"], decision)
                and (winner_differs or decision_differs),
            }
        )
    return {
        "granularity": "tokens",
        "backend_fingerprint": _backend_fingerprint(backend),
        "native_decision": native["decision"],
        "native_winner": native_winner,
        "max_drop_tokens": max_drop_tokens,
        "min_prompt_tokens": min_prompt_tokens,
        "suffix_token_counts": _suffix_token_counts(backend, formats),
        "depths": depths,
        "flips_at": [depth["drop_tokens"] for depth in depths if depth["winner_changed"]],
        "inapplicable_at": [
            depth["drop_tokens"] for depth in depths if depth["status"] == "inapplicable"
        ],
    }


def candidate_fingerprint(fmt: Format) -> str:
    """Stable identity for a format hypothesis: name, markers and flags.

    Lets a report consumer verify that the candidate evaluated here is
    byte-identical — including its name — to a hypothesis recorded
    elsewhere, without trusting the candidate name alone. The ``name`` is
    part of the payload (unlike ``local_repairs``' dedup key, which drops
    it because ``repeat_bos`` is meaningless when ``bos`` is empty): two
    formats that render identically but carry different names therefore get
    different fingerprints. The behavioral fields are otherwise normalized
    exactly like the dedup key.

    Parameters
    ----------
    fmt
        Candidate format including its name, markers, and flags.

    Returns
    -------
    str
        A stable ``sha256:`` digest of the normalized format data.
    """
    payload = asdict(fmt)
    if not payload["bos"]:
        payload["repeat_bos"] = False
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + sha256(text.encode("utf-8")).hexdigest()


def _failure_code(report: EvaluationReport) -> str | None:
    """Sanitized failure code of a failed evaluation, for the report banner.

    Scans the observations from the end for the first fixed-vocabulary
    error code (``render_failed``, ``encode_failed``, ``invalid_input_ids``,
    ``generate_failed``, ``backend_reported_error``, or a backend code such
    as ``context_limit_exceeded``). None when nothing failed or no code was
    recorded. The codes are a fixed vocabulary -- safe for the default
    evidence-excluded report, unlike raw prompts or generations.
    """
    for observation in reversed(report.observations):
        error = observation.error
        if type(error) is str and error:
            return error
    return None


def _summary(report: EvaluationReport) -> dict[str, Any]:
    """Return the summary."""
    passed = sum(o.exact_match and o.boundary_found for o in report.observations)
    return {
        "status": report.status,
        "planned": report.planned_count,
        "attempted": report.attempted_count,
        "aggregate_eligible": report.aggregate_eligible,
        "exact_and_boundary_passes": passed,
        "rate": passed / report.planned_count if report.aggregate_eligible else None,
        "encoded_input_tokens": sum(len(o.input_ids) for o in report.observations),
        "retained_output_tokens": sum(len(o.output_ids) for o in report.observations),
        "failure_code": _failure_code(report),
    }


def _resolve_boundaries(
    formats: tuple[Format, ...],
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None,
) -> dict[str, tuple[int, ...]]:
    """Per-candidate response boundaries for a run.

    ``boundary`` is the default applied to every candidate; ``boundary_map``
    overrides it for the named candidates. This is scientifically the honest
    choice: each candidate is a format hypothesis, and real formats terminate
    the assistant turn with different markers (ChatML ``<|im_end|>``, Llama 3
    ``<|eot_id|>``, Gemma ``<end_of_turn>``), so judging every hypothesis by
    a single sequence would mis-measure the formats whose own terminator
    differs. The selection rule is unchanged -- exactly one candidate must
    pass every search fixture, each under its own boundary; ties and
    failures still abstain.
    """
    if boundary_map is None:
        return {fmt.name: boundary for fmt in formats}
    if type(boundary_map) is not dict:
        raise InvalidInputError("boundary_map must be a dict or None")
    names = {fmt.name for fmt in formats}
    resolved: dict[str, tuple[int, ...]] = {}
    for name, ids in boundary_map.items():
        if type(name) is not str or name not in names:
            raise InvalidInputError(f"boundary_map names an unknown candidate: {name!r}")
        if not _valid_token_ids(ids, nonempty=True):
            raise InvalidInputError(f"boundary_map boundary for {name!r} must be a nonempty tuple")
        resolved[name] = ids
    for fmt in formats:
        resolved.setdefault(fmt.name, boundary)
    return resolved


def _search_decision(decision: str) -> str:
    """Project a final run ``decision`` to its search decision.

    Either held-out outcome implies a selected search candidate. Other
    outcomes keep their existing decision label.
    """
    if decision in ("compatible_on_fixture_set", "held_out_failed"):
        return "selected"
    return decision


_Candidate = TypeVar("_Candidate", Format, str)


def _select_winner(winners: list[_Candidate], cancelled: bool) -> tuple[str, _Candidate | None]:
    """Apply the shared search selection rule to passing candidates.

    Parameters
    ----------
    winners
        Candidate formats or names that passed every evaluated fixture.
    cancelled
        Whether cancellation interrupted this search.

    Returns
    -------
    tuple[str, _Candidate | None]
        A decision and its sole candidate, or None for cancellation,
        no passes, or a tie. The returned candidate is the input value.
    """
    if cancelled:
        return "cancelled", None
    if len(winners) == 1:
        return "selected", winners[0]
    return ("ambiguous" if winners else "no_candidate"), None


def _backend_fingerprint(backend: Backend) -> str:
    """Return ``backend.fingerprint`` after the protocol type check.

    The probe stages build their protocol blocks from the fingerprint
    without calling :func:`run_experiment`, whose identical check
    (below) therefore never protected them: before cycle 202 they
    wrapped the attribute in ``str()``, which stringifies a protocol
    violation instead of rejecting it — a method-valued fingerprint
    (the cycle-195 fake shape) embedded a heap address in the payload
    and made two runs of the same backend produce different protocol
    fingerprints, silently. Every stage read site goes through here so
    the contract is the one ``run_experiment`` enforces: a non-string
    fingerprint is a ``ValueError``, never a stringified repr.
    """
    fingerprint = getattr(backend, "fingerprint", None)
    if type(fingerprint) is not str:
        raise InvalidInputError("Backend fingerprint must be a string")
    return fingerprint


def _configuration_digest(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None,
    max_new_tokens: int,
    seed: int,
    eos_id: int | Sequence[int] | None,
) -> str:
    """Stable identity of one ``run_experiment`` configuration.

    Binds the backend fingerprint, the candidate fingerprints (in
    order), the full fixture content of both splits (id, messages,
    expected answer, group — ids alone would collide across
    perturbed fixtures sharing an id), the boundary and per-format
    boundary map, ``max_new_tokens``, ``seed``, and ``eos_id``.
    Two runs of the same configuration produce the same digest;
    any configuration change produces a different one. The sweeps
    stamp-check a supplied ``native`` against the digest of their
    own parameters, so a baseline computed for another
    configuration — or a hand-made dict, which has no digest at
    all — is rejected instead of silently compared (cycle 207,
    wave-10 B10-2). Fixture content, not just ids, is hashed
    because the digest's job is to prove the baseline ran on
    these fixtures, not merely on fixtures with these ids.
    """

    def fixture_digest(case: Fixture) -> dict[str, Any]:
        """Return the fixture digest."""
        return {
            "id": case.id,
            "messages": [asdict(message) for message in case.messages],
            "expected": case.expected,
            "group": case.group,
        }

    # Canonicalize the boundary map through resolution (movement
    # review 2026-12-16): None, {}, and an explicit per-format
    # default are the same configuration and must digest alike;
    # hashing the raw spelling falsely rejected sweep baselines
    # computed under a semantically identical map.
    resolved = _resolve_boundaries(formats, boundary, boundary_map)
    eos_ids = _eos_id_set(eos_id)
    payload = {
        "backend_fingerprint": _backend_fingerprint(backend),
        "candidate_fingerprints": [candidate_fingerprint(fmt) for fmt in formats],
        "search": [fixture_digest(case) for case in split.search],
        "held_out": [fixture_digest(case) for case in split.held_out],
        "boundary_token_ids": list(boundary),
        "boundary_map": {name: list(ids) for name, ids in sorted(resolved.items())},
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        # The full declared EOS set binds the configuration
        # (BH17-28): a multi-EOS checkpoint's taxonomy differs
        # from a single-EOS run with the same primary id.
        "eos_id": _eos_primary(eos_id),
        "eos_token_ids": sorted(eos_ids),
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + sha256(text.encode("utf-8")).hexdigest()


def _require_native_match(
    native: dict[str, Any] | None,
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None,
    max_new_tokens: int,
    seed: int,
    eos_id: int | Sequence[int] | None = None,
) -> None:
    """Reject a supplied sweep baseline that is not this run's native.

    A supplied ``native`` must be a ``run_experiment`` result
    carrying the ``configuration_digest`` of exactly the
    configuration the sweep itself would compute (same backend,
    formats, split, boundary, seed, ``max_new_tokens`` and ``eos_id``).
    Shape alone used to suffice — a hand-made dict with the two
    keys, or a genuine result from another configuration, was
    silently accepted and its ``flips_at`` computed against a
    baseline that never ran here. A missing digest (hand-made
    dicts and pre-cycle-207 artifacts) fails closed, as does a
    mismatch. ``None`` passes: the sweep then recomputes its own
    native, which carries the digest by construction.
    """
    if native is None:
        return
    if type(native) is not dict or "selected_candidate" not in native or "decision" not in native:
        raise InvalidInputError("native must be a run_experiment result dict")
    expected = _configuration_digest(
        backend,
        formats,
        split,
        boundary=boundary,
        boundary_map=boundary_map,
        max_new_tokens=max_new_tokens,
        seed=seed,
        eos_id=eos_id,
    )
    if "configuration_digest" not in native:
        raise ResumeIdentityError("native is missing its configuration_digest")
    if native["configuration_digest"] != expected:
        raise ResumeIdentityError(
            "native configuration_digest does not match this sweep configuration"
        )


def _preflight_estimate(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    max_new_tokens: int,
) -> int:
    """Upper bound on a run's token spend, from renders + encodes only.

    Mirrors :func:`model_protocol_lab.core.evaluate`'s per-cell input
    construction exactly (render the candidate's format over the
    fixture's messages, then encode). Search cells are exact: every
    candidate runs every search fixture. The held-out stage runs only
    the winner, unknown at preflight, so each held-out fixture
    contributes its maximum input over candidates. Generation is
    hard-capped per cell at ``max_new_tokens``, so the sum is a true
    upper bound on the run's actual spend. Any cell whose input
    cannot be constructed (render/encode failure, invalid token IDs)
    refuses the capped run with ``run_budget_preflight_failed``: a
    bound that cannot be certified is not a bound.
    """

    def input_len(fmt: Format, case: Fixture) -> int:
        """Measure the encoded prompt width for one planned generation."""
        try:
            encoded = backend.encode(fmt.render(case.messages))
        except Exception:  # noqa: BLE001 -- sanitization boundary, see pyproject
            raise BudgetRefusalError("run_budget_preflight_failed") from None
        if not _valid_token_ids(encoded):
            raise BudgetRefusalError("run_budget_preflight_failed")
        return len(encoded)

    total = 0
    for fmt in formats:
        for case in split.search:
            total += input_len(fmt, case) + max_new_tokens
    for case in split.held_out:
        total += max(input_len(fmt, case) for fmt in formats) + max_new_tokens
    return total


def configuration_digest(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    max_new_tokens: int = 64,
    seed: int = 0,
    eos_id: int | Sequence[int] | None = None,
) -> str:
    """Compute the measurement identity used by the progress journal.

    Parameters
    ----------
    backend
        Adapter supplying the checkpoint and execution fingerprint.
    formats
        Candidate format definitions in evaluation order.
    split
        Validated search and held-out fixtures, including expected answers.
    boundary
        Default response-boundary token IDs.
    boundary_map
        Optional format-specific overrides to ``boundary``.
    max_new_tokens
        Requested continuation length for each cell.
    seed
        Run seed used to derive each request seed.
    eos_id
        Optional EOS ID used by post-hoc diagnostics.

    Returns
    -------
    str
        Stable ``sha256:`` digest of the supplied measurement configuration.
        Resume checks also bind the progress schema and package version.
        Each invocation supplies its own resource caps.
    """
    return _configuration_digest(
        backend,
        formats,
        split,
        boundary=boundary,
        boundary_map=boundary_map,
        max_new_tokens=max_new_tokens,
        seed=seed,
        eos_id=eos_id,
    )


def run_experiment(
    backend: Backend,
    formats: tuple[Format, ...],
    split: Split,
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    max_new_tokens: int = 64,
    seed: int = 0,
    cancel: Event | None = None,
    eos_id: int | Sequence[int] | None = None,
    max_total_tokens: int | None = None,
    on_observation: Callable[[str, str, Observation], None] | None = None,
    resume_observations: Mapping[tuple[str, str, str], Observation] | None = None,
    before_held_out: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Search candidate formats and confirm a unique winner on held-out fixtures.

    Parameters
    ----------
    backend
        Adapter supplying generation, tokenization, and checkpoint identity.
    formats
        Ordered tuple of 1 to 24 uniquely named candidates.
    split
        Validated search and held-out fixture sets, each with at most 100 cases.
    boundary
        Default nonempty response-boundary token IDs.
    boundary_map
        Optional candidate-name overrides for the boundary IDs.
    max_new_tokens
        Requested continuation length for each generation, between 1 and 4,096.
    seed
        Unsigned 64-bit run seed used to derive a stable seed for each fixture.
    cancel
        Optional event shared across search, confirmation, and the adapter.
    eos_id
        Optional EOS token ID used by the failure taxonomy.
    max_total_tokens
        Optional positive cap on accepted input and output IDs. Rendering and
        encoding establish a conservative full-run bound before generation.
        Each dispatch checks the remaining preflight allowance against its planned work.
    on_observation
        Optional callback receiving ``(stage, candidate, observation)`` for each
        fresh observation, in evaluation order.
    resume_observations
        Observations from the same configuration keyed by
        ``(stage, candidate, fixture)``. Reused observations bypass generation
        and the fresh-observation callback.
    before_held_out
        Optional callback after selection and before evaluating held-out fixtures.
        It runs even when all search observations came from the journal.

    Returns
    -------
    dict[str, Any]
        Decision, observations, configuration digest, failure taxonomy, and
        recorded-token ledger. Success requires exactly one all-pass search
        candidate and an all-pass held-out result. A resumed result adds the
        number of reused and fresh cells.

    Raises
    ------
    ValueError
        The plan or replay observations are invalid, or the preflight cannot
        establish a full-run bound within ``max_total_tokens``.
    """
    if type(formats) is not tuple or not 1 <= len(formats) <= 24:
        raise BudgetRefusalError("Supply between 1 and 24 candidates")
    if any(type(fmt) is not Format for fmt in formats):
        raise InvalidInputError("Invalid candidate type")
    if len({fmt.name for fmt in formats}) != len(formats):
        raise InvalidInputError("Candidate names must be unique")
    if type(split) is not Split:
        raise InvalidInputError("A validated split is required")
    if cancel is not None and not isinstance(cancel, Event):
        raise InvalidInputError("cancel must be a threading.Event")
    if eos_id is not None:
        eos_items = (eos_id,) if isinstance(eos_id, int) else tuple(eos_id)
        if any(type(item) is not int or item < 0 for item in eos_items):
            raise InvalidInputError("eos_id must be a nonnegative integer or None")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
        raise BudgetRefusalError("Output cap must be an integer between 1 and 4096")
    if max_total_tokens is not None and (type(max_total_tokens) is not int or max_total_tokens < 1):
        raise InvalidInputError("max_total_tokens must be a positive integer or None")
    if on_observation is not None and not callable(on_observation):
        raise InvalidInputError("on_observation must be callable")
    if before_held_out is not None and not callable(before_held_out):
        raise InvalidInputError("before_held_out must be callable")
    if resume_observations is not None:
        if not isinstance(resume_observations, Mapping):
            raise InvalidInputError("resume_observations must be a mapping")
        search_ids = {case.id for case in split.search}
        held_out_ids = {case.id for case in split.held_out}
        candidate_names = {fmt.name for fmt in formats}
        for key, obs in resume_observations.items():
            if (
                type(key) is not tuple
                or len(key) != 3
                or key[0] not in ("search", "held_out")
                or key[1] not in candidate_names
                or type(obs) is not Observation
                or obs.candidate != key[1]
                or obs.fixture != key[2]
                or key[2] not in (search_ids if key[0] == "search" else held_out_ids)
            ):
                raise ResumeIdentityError("resume observations do not match this run's plan")
    if type(getattr(backend, "fingerprint", None)) is not str:
        # Fail fast on protocol-violating backends before any compute: a
        # non-string fingerprint would otherwise explode in json.dumps inside
        # save_report, after hours of generation, as an uncaught TypeError.
        # getattr (not attribute access) so a backend missing the attribute
        # entirely raises ValueError here instead of a raw AttributeError.
        raise InvalidInputError("Backend fingerprint must be a string")
    if not _valid_token_ids(boundary, nonempty=True):
        raise InvalidInputError("Boundary must be a nonempty tuple of token IDs")
    if len(split.search) > 100 or len(split.held_out) > 100:
        raise BudgetRefusalError("Experiment fixture limit exceeded")
    boundaries = _resolve_boundaries(formats, boundary, boundary_map)
    event = cancel if cancel is not None else Event()
    digest = _configuration_digest(
        backend,
        formats,
        split,
        boundary=boundary,
        boundary_map=boundary_map,
        max_new_tokens=max_new_tokens,
        seed=seed,
        eos_id=eos_id,
    )
    cells_planned = len(formats) * len(split.search) + len(split.held_out)
    estimated_total_tokens: int | None = None
    if max_total_tokens is not None:
        # Refuse the planned spend before the first generation.
        estimated_total_tokens = _preflight_estimate(
            backend, formats, split, max_new_tokens=max_new_tokens
        )
        if estimated_total_tokens > max_total_tokens:
            raise BudgetRefusalError("run_budget_exceeded_preflight")
    token_budget = (
        _TokenBudget(estimated_total_tokens) if estimated_total_tokens is not None else None
    )
    if token_budget is not None and resume_observations is not None:
        for observation in resume_observations.values():
            token_budget.charge(observation)
    fresh_cells = 0

    def _emit(stage: str, candidate_name: str, observation: Observation) -> None:
        """Count and forward one freshly produced observation."""
        nonlocal fresh_cells
        fresh_cells += 1
        if on_observation is not None:
            on_observation(stage, candidate_name, observation)

    def _priors_for(stage: str, candidate_name: str) -> dict[str, Observation] | None:
        """This stage+candidate's resume priors, keyed by fixture ID."""
        if resume_observations is None:
            return None
        return {
            fixture: obs
            for (prior_stage, prior_candidate, fixture), obs in resume_observations.items()
            if prior_stage == stage and prior_candidate == candidate_name
        }

    _tracking = on_observation is not None or resume_observations is not None

    output: dict[str, Any] = {
        "schema_version": 1,
        "selection_rule": "unique_all_search_pass",
        "measurement": "exact_answer_and_boundary",
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "boundary_token_ids": list(boundary),
        "eos_token_id": _eos_primary(eos_id),
        "eos_token_ids": sorted(_eos_id_set(eos_id)),
        "backend_fingerprint": backend.fingerprint,
        "configuration_digest": digest,
        "statistical_confidence": "not_estimated",
        "compute_comparison": "not_equal_compute_certified",
        "decision": "not_started",
        "search": [],
        "held_out": None,
        "selected_candidate": None,
    }

    def finish() -> dict[str, Any]:
        # Every return path carries the failure taxonomy so the decision
        # banner can cite it; it is deterministic from the stored records.
        """Attach the taxonomy and recorded-token ledger to the terminal result."""
        output["failure_taxonomy"] = failure_taxonomy(output, eos_id)
        # The budget ledger rides the same every-return-path discipline:
        # actuals are summed from the stored observations, so a
        # cancelled or failed run still reports what it spent.
        actual_total_tokens = 0
        cells_executed = 0
        observation_lists: list[Any] = [entry["observations"] for entry in output["search"]]
        held = output["held_out"]
        if type(held) is dict:
            observation_lists.append(held["observations"])
        for observations in observation_lists:
            for obs in observations:
                actual_total_tokens += len(obs["input_ids"]) + len(obs["output_ids"])
                cells_executed += 1
        output["budget"] = {
            "max_total_tokens": max_total_tokens,
            "estimated_total_tokens": estimated_total_tokens,
            "actual_total_tokens": actual_total_tokens,
            "cells_planned": cells_planned,
            "cells_executed": cells_executed,
            "estimate_includes_held_out": True,
        }
        if resume_observations is not None:
            # Every stored observation was either reused from the
            # journal or freshly generated (and counted by _emit).
            output["resumed"] = {
                "cells_reused": cells_executed - fresh_cells,
                "cells_generated": fresh_cells,
            }
        return output

    winners = []
    for fmt in formats:
        candidate_boundary = boundaries[fmt.name]

        def _search_emit(observation: Observation, _name: str = fmt.name) -> None:
            """Forward one search observation to the journal hook."""
            _emit("search", _name, observation)

        report = evaluate(
            backend,
            fmt,
            split.search,
            boundary=candidate_boundary,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=event,
            on_observation=_search_emit if _tracking else None,
            prior_observations=_priors_for("search", fmt.name),
            _token_budget=token_budget,
        )
        summary = _summary(report)
        output["search"].append(
            {
                "format": asdict(fmt),
                "candidate_fingerprint": candidate_fingerprint(fmt),
                "boundary_token_ids": list(candidate_boundary),
                "summary": summary,
                "observations": [asdict(o) for o in report.observations],
            }
        )
        if not report.aggregate_eligible:
            output["decision"] = report.status
            return finish()
        if summary["exact_and_boundary_passes"] == report.planned_count:
            winners.append(fmt)
    decision, selected = _select_winner(winners, event.is_set())
    if resume_observations is not None:
        # Held-out cells exist only for the candidate the search
        # stage actually selected; a journal naming any other
        # candidate (or a held-out stage with no winner) cannot
        # have come from this configuration's run.
        held_out_priors = _priors_for("held_out", selected.name) if selected else None
        any_held_out = any(key[0] == "held_out" for key in resume_observations)
        if any_held_out and not held_out_priors:
            raise ResumeIdentityError("resume_stage_order_violation")
    if selected is None:
        output["decision"] = decision
        return finish()
    output["selected_candidate"] = selected.name
    selected_boundary = boundaries[selected.name]
    output["selected_boundary_token_ids"] = list(selected_boundary)

    def _held_out_emit(observation: Observation) -> None:
        """Forward one held-out observation to the journal hook."""
        _emit("held_out", selected.name, observation)

    if before_held_out is not None:
        before_held_out()
    held = evaluate(
        backend,
        selected,
        split.held_out,
        boundary=selected_boundary,
        max_new_tokens=max_new_tokens,
        seed=seed,
        cancel=event,
        on_observation=_held_out_emit if _tracking else None,
        prior_observations=_priors_for("held_out", selected.name),
        _token_budget=token_budget,
    )
    output["held_out"] = {
        "summary": _summary(held),
        "observations": [asdict(o) for o in held.observations],
    }
    if not held.aggregate_eligible:
        output["decision"] = held.status
    else:
        passed = all(o.exact_match and o.boundary_found for o in held.observations)
        output["decision"] = "compatible_on_fixture_set" if passed else "held_out_failed"
    return finish()


def batch_stage(
    backend: Backend,
    prompts: dict[str, tuple[int, ...]],
    *,
    max_new_tokens: int = 64,
    seed: int = 0,
    cancel: Event | None = None,
) -> dict[str, Any]:
    """Compare greedy continuation IDs from solo and batch generation.

    Parameters
    ----------
    backend
        Generation backend with an optional true batch method.
    prompts
        Nonempty mapping from prompt ID to nonempty prompt token IDs.
    max_new_tokens
        Per-prompt generation limit from 1 through 4096 tokens.
    seed
        Unsigned 64-bit seed passed to solo and batch generation.
    cancel
        Optional event shared by all requests. A set event prevents further
        submissions and discards results from interrupted requests.

    Returns
    -------
    dict[str, Any]
        Batch verdict and per-prompt divergence results. Only usable solo
        outputs enter the batch or the divergence denominator. An unavailable
        method, rejected batch, or invalid response carries a detail code.

    Raises
    ------
    ValueError
        The backend is missing or the prompts, generation limit, or seed are invalid.
    """
    from .batchinv import (
        BATCH_CONTRACT_FAILED,
        BATCH_FAILED,
        BATCH_SIZE_EXCEEDED,
        BATCH_UNSUPPORTED,
        audit_verdict,
        compare_solo_vs_batched,
        validate_prompt_ids,
    )

    if backend is None:
        raise InvalidInputError("backend must not be None")
    clean_prompts = validate_prompt_ids(prompts)
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
        raise BudgetRefusalError("max_new_tokens must be an integer between 1 and 4096")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise InvalidInputError("seed must be an unsigned 64-bit integer")

    event = cancel if cancel is not None else Event()
    cancelled: dict[str, Any] = {"available": False, "detail": "cancelled"}
    if event.is_set():
        return cancelled
    try:
        generate_batch = getattr(backend, "generate_batch", None)
    except Exception:  # noqa: BLE001 -- a broken probe is a failed batch path
        return cancelled if event.is_set() else {"available": False, "detail": BATCH_FAILED}
    if event.is_set():
        return cancelled
    if not callable(generate_batch):
        return {"available": False, "detail": BATCH_UNSUPPORTED}

    ordered_ids = sorted(clean_prompts)
    solo: dict[str, tuple[int, ...]] = {}
    per_prompt: dict[str, dict[str, Any]] = {}
    for pid in ordered_ids:
        if event.is_set():
            return cancelled
        try:
            generation = backend.generate(
                clean_prompts[pid],
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=event,
            )
        except Exception:  # noqa: BLE001 -- one prompt degrades, not the stage
            generation = None
        if event.is_set():
            return cancelled
        if (
            generation is None
            or generation.reason != "limit"
            or not _valid_token_ids(generation.token_ids, nonempty=True)
        ):
            per_prompt[pid] = {
                "diverged": None,
                "first_divergence": None,
                "solo_len": None,
                "batched_len": None,
                "error": "solo_failed",
            }
            continue
        solo[pid] = generation.token_ids

    evaluable = {pid: solo[pid] for pid in ordered_ids if pid in solo}
    n_diverged = 0
    if evaluable:
        # Signal-window defence: only pure dict work separates this
        # check from the loop's post-generate check, so no callback
        # can set the event between them deterministically; an
        # asynchronous SIGINT handler still can. Kept deliberately;
        # coverage counts the return unexecuted (waived, 2026-12-16).
        if event.is_set():
            return cancelled
        try:
            batched_raw = generate_batch(
                tuple(clean_prompts[pid] for pid in evaluable),
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=event,
            )
        except Exception as exc:  # noqa: BLE001 -- the batch path failed; fail closed
            if event.is_set():
                return cancelled
            if isinstance(exc, ValueError) and str(exc) == BATCH_SIZE_EXCEEDED:
                return {"available": False, "detail": BATCH_SIZE_EXCEEDED}
            return {"available": False, "detail": BATCH_FAILED}
        if event.is_set():
            return cancelled
        if (
            type(batched_raw) is not tuple
            or len(batched_raw) != len(evaluable)
            or any(not _valid_token_ids(out, nonempty=True) for out in batched_raw)
        ):
            # A malformed batch response poisons the whole comparison: it
            # cannot be attributed per prompt, so the stage fails closed.
            return {"available": False, "detail": BATCH_CONTRACT_FAILED}
        batched = dict(zip(evaluable, batched_raw, strict=True))

        comparison = compare_solo_vs_batched(evaluable, batched)
        per_prompt_cmp = cast("dict[str, dict[str, int | bool | None]]", comparison["per_prompt"])
        for pid, entry in per_prompt_cmp.items():
            per_prompt[pid] = {**entry, "error": None}
        n_diverged = cast(int, comparison["n_diverged"])
    # Signal-window defence, as at the pre-batch check above: the
    # comparison between the post-batch check and this one is pure,
    # so only an asynchronous signal can land here. Kept
    # deliberately; coverage counts the return unexecuted
    # (waived, 2026-12-16).
    if event.is_set():
        return cancelled
    n_evaluable = len(evaluable)
    return {
        "available": True,
        "n_prompts": len(ordered_ids),
        "n_evaluable": n_evaluable,
        "n_failed": len(ordered_ids) - n_evaluable,
        "n_diverged": n_diverged,
        "divergence_rate": (n_diverged / n_evaluable) if n_evaluable else None,
        "verdict": audit_verdict(n_evaluable, n_diverged),
        "per_prompt": per_prompt,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
    }


def stop_stage(
    result: dict[str, Any],
    cases: tuple[Any, ...],
    *,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    eos_id: int | Sequence[int] | None = None,
    backend: Any = None,
    token_bytes: Any = None,
) -> dict[str, Any]:
    """Classify recorded search continuations under an emulated stop policy.

    Parameters
    ----------
    result
        Recorded run containing candidate search observations.
    cases
        Nonempty tuple of search fixtures in recorded order.
    boundary
        Default nonempty response boundary as token IDs.
    boundary_map
        Optional candidate-specific boundary IDs.
    eos_id
        Nonnegative EOS token ID, or None when EOS cannot be evaluated.
    backend
        Tokenizer used to decode the boundary and evaluate stop strings over tokens.
    token_bytes
        Optional token-to-bytes callback for byte-aware stop-string emulation.

    Returns
    -------
    dict[str, Any]
        Per-candidate termination records and aggregate rates, including tokens
        after the first EOS ID. Reports the earliest observable stop and gives a
        string match precedence on a tie. Unusable results carry a detail code.
        This check uses stored generations and performs tokenizer work only.

    Raises
    ------
    ValueError
        The backend is missing or the fixture, boundary or EOS inputs are invalid.
    """
    from .stopcause import (
        aggregate_cause_records,
        classify_cause,
        first_position,
        over_generated_tokens,
    )

    if backend is None:
        raise InvalidInputError("backend must not be None")
    if type(result) is not dict:
        return {"available": False, "detail": "result_not_a_dict"}
    if type(cases) is not tuple or not cases or any(type(c) is not Fixture for c in cases):
        raise InvalidInputError("cases must be a nonempty tuple of Fixture")
    if not _valid_token_ids(boundary, nonempty=True):
        raise InvalidInputError("boundary must be a nonempty tuple of token IDs")
    if eos_id is not None and any(
        type(item) is not int or item < 0
        for item in ((eos_id,) if isinstance(eos_id, int) else tuple(eos_id))
    ):
        raise InvalidInputError("eos_id must be a nonnegative integer or None")
    if boundary_map is not None and (
        type(boundary_map) is not dict or not all(type(k) is str for k in boundary_map)
    ):
        raise InvalidInputError("boundary_map must be a dict of str to id tuples or None")
    entries = result.get("search")
    if type(entries) is not list or not entries:
        return {"available": False, "detail": "no_search_entries"}
    raw_cap = result.get("max_new_tokens")
    max_new_tokens = raw_cap if type(raw_cap) is int and 1 <= raw_cap <= 4096 else 64

    per_candidate: dict[str, dict[str, Any]] = {}
    excluded: list[str] = []
    all_records: list[dict[str, object]] = []
    for entry in entries:
        if type(entry) is not dict or type(entry.get("format")) is not dict:
            continue
        name = entry["format"].get("name")
        if type(name) is not str or not name:
            continue
        observations = entry.get("observations")
        if type(observations) is not list or len(observations) != len(cases):
            excluded.append(name)
            continue
        cand_boundary = boundary
        raw_bids = entry.get("boundary_token_ids")
        if type(raw_bids) is list and raw_bids and all(type(t) is int and t >= 0 for t in raw_bids):
            cand_boundary = tuple(raw_bids)
        elif boundary_map and type(boundary_map.get(name)) is tuple:
            cand_boundary = boundary_map[name]
        try:
            boundary_text: Any = backend.decode(cand_boundary)
        except Exception:  # noqa: BLE001 -- string cells degrade, never fail
            boundary_text = None
        stop_known = type(boundary_text) is str and bool(boundary_text)
        eos_known = eos_id is not None
        records: list[dict[str, object]] = []
        evaluable_records: list[dict[str, object]] = []
        for fixture, obs in zip(cases, observations, strict=True):
            record: dict[str, object] = {
                "fixture": fixture.id if type(fixture.id) is str else None,
                "evaluable": False,
                "cause": None,
                "eos_first": None,
                "stop_first": None,
                "over_generated": 0,
                "cap_reached": False,
            }
            if (
                type(obs) is dict
                and obs.get("fixture") == fixture.id
                and obs.get("status") == "completed"
            ):
                output_ids = tuple(obs.get("output_ids") or ())
                input_ids = tuple(obs.get("input_ids") or ())
                if _valid_token_ids(output_ids, nonempty=True) and _valid_token_ids(input_ids):
                    eos_first = first_position(output_ids, eos_id) if eos_id is not None else None
                    stop_first: int | None = None
                    if stop_known:
                        outcome = emulate_hf_stop_string(
                            backend,
                            input_ids,
                            output_ids,
                            boundary_text,
                            token_bytes=token_bytes,
                        )
                        if outcome.available and outcome.fired:
                            stop_first = len(outcome.truncated_ids) - 1
                    cause = classify_cause(
                        output_len=len(output_ids),
                        max_new_tokens=max_new_tokens,
                        eos_first=eos_first,
                        stop_first=stop_first,
                        eos_known=eos_known,
                        stop_known=stop_known,
                    )
                    bleed = over_generated_tokens(len(output_ids), eos_first)
                    record.update(
                        {
                            "evaluable": True,
                            "cause": cause,
                            "eos_first": eos_first,
                            "stop_first": stop_first,
                            "over_generated": bleed,
                            "cap_reached": len(output_ids) >= max_new_tokens,
                        }
                    )
                    evaluable_records.append({"cause": cause, "over_generated": bleed})
            records.append(record)
        aggregates = aggregate_cause_records(evaluable_records)
        per_candidate[name] = {
            "n_observations": len(records),
            "n_evaluable": aggregates["n"],
            "eos_known": eos_known,
            "stop_known": stop_known,
            **aggregates,
            "records": records,
        }
        all_records.extend(evaluable_records)
    if not per_candidate:
        return {"available": False, "detail": "no_evaluable_candidates"}
    return {
        "available": True,
        "max_new_tokens": max_new_tokens,
        "eos_known": eos_id is not None,
        "per_candidate": per_candidate,
        "excluded_candidates": sorted(excluded),
        "overall": aggregate_cause_records(all_records),
    }


def native_search_input_ids(
    search_entries: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    candidates: tuple[str, ...],
) -> dict[str, dict[str, list[int]] | None]:
    """Per-candidate per-fixture input id lists from the search section.

    Pure post-hoc helper: for each candidate, ``{fixture_id: [ids]}``
    with the exact token ids the native run sent, or None when the
    candidate has no usable observations. Never raises on malformed
    entries: they degrade to None.

    Parameters
    ----------
    search_entries
        Search candidate entries from an in-memory or serialized run.
    candidates
        Candidate names to include in the result.

    Returns
    -------
    dict[str, dict[str, list[int]] | None]
        One mapping of fixture IDs to prompt IDs per candidate, or ``None`` for a
        candidate without a usable observation set.
    """
    by_name: dict[str, dict[str, Any]] = {}
    entries = list(search_entries) if type(search_entries) in (list, tuple) else []
    for entry in entries:
        if type(entry) is not dict:
            continue
        fmt = entry.get("format")
        name = fmt.get("name") if type(fmt) is dict else None
        if type(name) is str and name:
            by_name[name] = entry
    result: dict[str, dict[str, list[int]] | None] = {}
    for cand in candidates:
        cand_entry = by_name.get(cand)
        if cand_entry is None or _search_entry_ineligible(cand_entry):
            result[cand] = None
            continue
        observations = cand_entry.get("observations") if type(cand_entry) is dict else None
        if type(observations) is not list or not observations:
            result[cand] = None
            continue
        per_fixture: dict[str, list[int]] = {}
        usable = True
        for obs in observations:
            if type(obs) is not dict:
                usable = False
                break
            fid = obs.get("fixture")
            if type(fid) is not str or not fid:
                usable = False
                break
            # In-memory results carry tuples (asdict of Observation);
            # results.json carries lists. Accept both, store lists.
            raw_ids = obs.get("input_ids")
            if type(raw_ids) is list:
                id_items: list[object] = list(raw_ids)
            elif type(raw_ids) is tuple:
                id_items = list(raw_ids)
            else:
                usable = False
                break
            checked: list[int] = []
            for token in id_items:
                if type(token) is not int or token < 0:
                    usable = False
                    break
                checked.append(token)
            if not usable:
                break
            per_fixture[fid] = checked
        result[cand] = per_fixture if usable else None
    return result


def ws_stage(
    backend: Backend,
    formats: tuple[Format, ...],
    cases: tuple[Fixture, ...],
    *,
    mutations: tuple[str, ...] = MUTATIONS,
    boundary: tuple[int, ...],
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    max_new_tokens: int = 64,
    seed: int = 0,
    cancel: Event | None = None,
) -> dict[str, Any]:
    """Rerun search after applying each supported whitespace mutation.

    Parameters
    ----------
    backend
        Tokenizer and greedy generation backend.
    formats
        Nonempty tuple of search candidate formats.
    cases
        Nonempty tuple of the search fixtures to re-evaluate.
    mutations
        Nonempty tuple of supported render-text whitespace mutations.
    boundary
        Default nonempty response boundary as token IDs.
    boundary_map
        Optional candidate-specific boundary IDs.
    max_new_tokens
        Per-fixture generation limit from 1 through 4096 tokens.
    seed
        Unsigned 64-bit seed passed to evaluation.
    cancel
        Optional cooperative cancellation event passed to evaluation.

    Returns
    -------
    dict[str, Any]
        Candidate results by mutation, including the recorded input IDs and
        per-fixture verdicts. Failed or incomplete evaluations yield None for
        their candidate and mutation.

    Raises
    ------
    ValueError
        The backend is missing or a fixture, mutation, boundary, or generation
        setting fails validation.
    """
    if backend is None:
        raise InvalidInputError("backend must not be None")
    if type(formats) is not tuple or not formats:
        raise InvalidInputError("formats must be a nonempty tuple")
    if type(cases) is not tuple or not cases or any(type(case) is not Fixture for case in cases):
        raise InvalidInputError("cases must be a nonempty tuple of Fixture")
    mutation_names = validate_mutations(mutations)
    if not _valid_token_ids(boundary, nonempty=True):
        raise InvalidInputError("Boundary must be a nonempty tuple of token IDs")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
        raise BudgetRefusalError("max_new_tokens must be an integer between 1 and 4096")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise InvalidInputError("seed must be an unsigned 64-bit integer")
    boundaries = _resolve_boundaries(formats, boundary, boundary_map)
    per_mutation: dict[str, dict[str, Any]] = {}
    for mutation in mutation_names:
        per_candidate: dict[str, dict[str, Any] | None] = {}
        for fmt in formats:
            try:
                wrapped = WsScanBackend(backend, mutation)
                report = evaluate(
                    wrapped,
                    fmt,
                    cases,
                    boundary=boundaries[fmt.name],
                    max_new_tokens=max_new_tokens,
                    seed=seed,
                    cancel=cancel,
                )
            except Exception:  # noqa: BLE001 -- one cell degrades, not the stage
                per_candidate[fmt.name] = None
                continue
            if not report.aggregate_eligible:
                per_candidate[fmt.name] = None
                continue
            verdicts: dict[str, bool] = {}
            input_ids: dict[str, list[int]] = {}
            n_completed = 0
            for obs in report.observations:
                input_ids[obs.fixture] = list(obs.input_ids)
                if obs.status == "completed":
                    n_completed += 1
                    verdicts[obs.fixture] = bool(obs.exact_match and obs.boundary_found)
            per_candidate[fmt.name] = {
                "n": len(cases),
                "n_completed": n_completed,
                "pass": n_completed == len(cases)
                and all(verdicts.get(case.id) is True for case in cases),
                "verdicts": verdicts,
                "input_ids": input_ids,
            }
        per_mutation[mutation] = {"per_candidate": per_candidate}
    return {"mutations": list(mutation_names), "per_mutation": per_mutation}


def _original_fixture_id(forged_id: str) -> str:
    """Strip the ``deliforge/<payload>/<index>/`` prefix from a forged id."""
    parts = forged_id.split("/", 3)
    if len(parts) == 4 and parts[0] == "deliforge":
        return parts[3]
    return forged_id


def _forged_messages_for(forged: tuple[Fixture, ...], forged_id: str) -> tuple[Message, ...]:
    """Find a forged fixture's messages by id; raises LookupError."""
    for fixture in forged:
        if fixture.id == forged_id:
            return fixture.messages
    raise LookupError(f"unknown forged fixture {forged_id!r}")


def _benign_messages_for(cases: tuple[Fixture, ...], original_id: str) -> tuple[Message, ...]:
    """Find a search fixture's messages by id; raises LookupError."""
    for case in cases:
        if case.id == original_id:
            return case.messages
    raise LookupError(f"unknown search fixture {original_id!r}")


def refusal_profile(result: dict[str, Any]) -> dict[str, Any]:
    """Per-candidate suspected-refusal profile (pure post-hoc).

    Answers "does the template change how often the checkpoint
    refuses benign fixtures?" from the run's recorded search
    observations -- zero extra model calls. The detector contract
    (frozen opener list, beginning-anchored, suspected- naming) is
    :mod:`refusals`; this assembly adds the run-level discipline:
    rates are withheld for candidates whose search did not complete
    (the interrupted candidate was measured on a fixture prefix),
    and ``evaluable_mismatch`` flags candidates whose completed
    fixture sets differ, so rates are never compared across unlike
    denominators in silence.

    Never raises on malformed input: returns ``{"available": False}``
    with a ``detail`` code for a structurally unusable result; a
    result whose candidates are all unusable stays ``available``
    with per-candidate records saying why (an explained absence,
    never a silent one).

    Parameters
    ----------
    result
        Recorded run result containing search candidate observations.

    Returns
    -------
    dict[str, Any]
        Per-candidate suspected-refusal evidence, method and rate comparison
        eligibility, or an unavailable detail.
    """
    if type(result) is not dict:
        return {"available": False, "detail": "result_not_a_dict"}
    entries = result.get("search")
    if type(entries) is not list or not entries:
        return {"available": False, "detail": "no_search_entries"}
    candidates: list[dict[str, Any]] = []
    completed_sets: list[frozenset[str]] = []
    n_available = 0
    for entry in entries:
        fmt = entry.get("format") if type(entry) is dict else None
        name = fmt.get("name") if type(fmt) is dict else None
        if type(entry) is not dict or type(name) is not str or not name:
            candidates.append({"candidate": None, "available": False, "detail": "entry_malformed"})
            continue
        summary = entry.get("summary")
        eligible = type(summary) is dict and summary.get("aggregate_eligible") is True
        record: dict[str, Any] = {"candidate": name}
        record.update(analyze_candidate(entry.get("observations"), eligible=eligible))
        candidates.append(record)
        if record["available"]:
            n_available += 1
            completed_sets.append(
                frozenset(
                    observation["fixture"]
                    for observation in entry["observations"]
                    if type(observation) is dict
                    and observation.get("status") == "completed"
                    and type(observation.get("fixture")) is str
                )
            )
    return {
        "available": True,
        "method": {
            "detector": DETECTOR_ID,
            "openers": list(REFUSAL_OPENERS),
            "openers_sha256": OPENERS_SHA256,
            "normalization": (
                "nfkc, cf-to-space, casefold, combining-mark-strip, apostrophe-fold, "
                "whitespace-collapse; beginning-anchored with word boundary"
            ),
            "scope": (
                "search observations only; recorded (boundary-cut) answers; "
                "completed observations only"
            ),
        },
        "evaluable_mismatch": len(set(completed_sets)) > 1,
        "candidates": candidates,
        "n_candidates": len(candidates),
        "n_candidates_available": n_available,
    }


def _fixture_with_content(fixture: Any, content: str) -> Any:
    """A copy of ``fixture`` whose target message carries ``content``."""
    from . import repetition as _rep

    index = _rep.target_index(fixture)
    messages = tuple(
        Message(role=m.role, content=content if i == index else m.content)
        for i, m in enumerate(fixture.messages)
    )
    return Fixture(id=fixture.id, messages=messages, expected=fixture.expected, group=fixture.group)


def _answer_digest(value: Any) -> str | None:
    """SHA-256 of an answer string; None when there is no answer."""
    if type(value) is not str:
        return None
    # surrogatepass (wave 16, BH16-28): a lone-surrogate answer
    # must digest like any other, not crash the stage; the
    # confidence/dateline digests already encode this way.
    return sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def _condition_all_pass(records: list[dict[str, Any]], key: str) -> bool | None:
    """All-pass over a condition's completed fixtures, or None.

    Completed means non-vacuous with an evaluable cell; an empty
    completed set returns None (the caller withholds selection).
    """
    completed = [
        record for record in records if not record["vacuous"] and record["cells"][key] is not None
    ]
    if not completed:
        return None
    return all(record["cells"][key]["verdict"] for record in completed)


def _share_in_unit(value: Any) -> bool:
    """Whether ``value`` is a real number in [0, 1] (bools excluded).

    mypy does not narrow ``type(value) in (int, float)``; the explicit
    ``isinstance`` gives the narrowing. The exact-type check runs first
    so bools (``isinstance(True, int)``) are never accepted.
    """
    return type(value) in (int, float) and isinstance(value, (int, float)) and 0.0 <= value <= 1.0


def _positive_number(value: Any) -> bool:
    """Whether ``value`` is a real number > 0 (bools excluded).

    Same narrowing trick as :func:`_share_in_unit`.
    """
    return type(value) in (int, float) and isinstance(value, (int, float)) and value > 0


def _nonnegative_number(value: Any) -> bool:
    """Whether ``value`` is a real number >= 0 (bools excluded).

    Same narrowing trick as :func:`_share_in_unit`. Marker offsets
    are positions: 0 is a perfectly defined offset (a prefix-free
    format puts the marker at the very start of the rendered
    prompt), so the offset keys must not use the positive check
    (cycle 176, wave-7 F5).
    """
    return type(value) in (int, float) and isinstance(value, (int, float)) and value >= 0


def _in_closed_range(value: Any, lo: float, hi: float) -> bool:
    """Whether ``value`` is a real number in [lo, hi] (bools excluded).

    Same narrowing trick as :func:`_share_in_unit`.
    """
    return type(value) in (int, float) and isinstance(value, (int, float)) and lo <= value <= hi


class _ScriptedEmissionBackend:
    """Scripted backend emitting one fixed token sequence verbatim.

    Encode/decode delegate to the wrapped run backend, so the audit
    measures the run tokenizer's encode regime; generate returns the
    fixed emission. The stage passes a generation cap equal to the
    emission length, so the Backend contract's "limit means exactly
    the cap" rule holds by construction.
    """

    fingerprint = "answer-collision-scripted-v1"

    def __init__(self, base: Backend, emission: tuple[int, ...]) -> None:
        """Initialise the scripted-emission backend over ``base``."""
        self._base = base
        self._emission = tuple(emission)

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode the complete rendered prompt into raw token IDs."""
        return self._base.encode(text)

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode token IDs without dropping special tokens."""
        return self._base.decode(token_ids)

    def generate(
        self, input_ids: tuple[int, ...], *, max_new_tokens: int, seed: int, cancel: Any
    ) -> Any:
        """Generate exactly the cap unless cancelled or failed."""
        from .core import Generation

        return Generation(tuple(self._emission[:max_new_tokens]), "limit")
