"""Command-line entry points for local, bounded experiments."""

import argparse
import contextlib
import json
import os
import re
import signal
import sys
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Any, TextIO

from . import __version__ as __version__
from . import platform_caps
from .cacheprofile import DEFAULT_BLOCK_SIZE
from .catalog import CATALOG, candidates
from .cli_parser import build_parser as build_parser
from .cli_parser import parse_boundary as parse_boundary
from .cli_parser import parse_boundary_map as parse_boundary_map
from .core import BudgetRefusalError, InvalidInputError, ProtocolViolationError
from .datasets import load_dataset
from .experiments_core import run_experiment
from .report_schema import CACHED_FORWARD_WORK_SCHEMA, FORWARD_WORK_SCHEMA, FORWARD_WORK_SCOPE
from .reporting_dispatch import save_report

_CONTROL_CHARS = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)
# Lone surrogates are stripped too: they crash strict stream writes with
# UnicodeEncodeError and are never valid text on their own. The \u200e-\u2069
# ranges strip Unicode bidi controls: a hostile fixture ID like
# "safe-\u202e-evil" renders right-to-left in the operator's terminal
# (Trojan Source spoofing, CVE-2021-42574), and U+2028/U+2029 break line
# discipline. Other invisible format characters (BOM, zero-width space, soft
# hyphen, ...) are deliberately preserved: they are diagnostically valuable
# in error messages (e.g. a BOM-prefixed CSV header shows the operator exactly
# why it was rejected) and cannot reorder displayed text.


def _display_id(value: str) -> str:
    """Fixture IDs are operator-visible; strip control characters so a
    hostile fixture file cannot inject terminal escape sequences into
    stderr warnings, and apply the R4-7 200-character preview cap so
    a hostile ID cannot flood the output either (oversight security
    S-9).
    """
    cleaned = _CONTROL_CHARS.sub("", value)
    if len(cleaned) > 200:
        return cleaned[:200] + "..."
    return cleaned


def _result_search(result: dict[str, Any]) -> list[Any]:
    """The result's search entries, shape-gated (BH17-8).

    A truthy non-list ``search`` degrades to no entries instead of
    escaping as a raw TypeError through the ``or []`` idiom.
    """
    search = result.get("search")
    return search if type(search) is list else []


def _warn_contamination(command: str, contamination: dict[str, Any]) -> None:
    """Print the contamination tier table to stderr as a non-fatal warning.

    Advisory only: the tiers are heuristic, so a flagged pair never fails
    the command -- it tells the dataset author the held-out split may be
    contaminated by near-duplicates of search fixtures. At most 10 pairs
    print; the machine JSON carries the full list.
    """
    pairs = contamination.get("pairs")
    if type(pairs) is not list or not pairs:
        if contamination.get("budget_exhausted") is True:
            print(
                f"{command}: warning: contamination sweep stopped at its "
                "time budget before every held-out fixture was evaluated; "
                "the report is a partial prefix, not a completed clean sweep",
                file=sys.stderr,
            )
        return
    lines = [
        f"{command}: warning: search/held-out contamination: "
        f"worst tier {contamination.get('worst_tier')} ({len(pairs)} pair(s)):"
    ]
    for pair in pairs[:10]:
        if type(pair) is not dict:
            continue
        lines.append(
            f"  held_out {_display_id(str(pair.get('held_out')))} ~ "
            f"search {_display_id(str(pair.get('search')))} "
            f"(ratio {pair.get('ratio')}, jaccard {pair.get('jaccard')}, {pair.get('tier')})"
        )
    if len(pairs) > 10:
        lines.append(f"  ... and {len(pairs) - 10} more (see JSON)")
    if contamination.get("budget_exhausted") is True:
        lines.append(
            "  (sweep stopped at its time budget; held-out fixtures not "
            "yet evaluated are not cleared by this report)"
        )
    print("\n".join(lines), file=sys.stderr)


def _backend_eos_id(backend: Any) -> int | None:
    """EOS token ID from a backend that exposes one, else None."""
    eos = getattr(backend, "eos_token_id", None)
    return eos if type(eos) is int and eos >= 0 else None


def _backend_eos_ids(backend: Any) -> tuple[int, ...]:
    """Every EOS id a backend declares, primary first (BH17-28).

    Backends exposing only ``eos_token_id`` keep the legacy
    single-id behavior; ``eos_token_ids`` carries the full union
    when the checkpoint declares several.
    """
    primary = _backend_eos_id(backend)
    raw = getattr(backend, "eos_token_ids", None)
    ids = (
        sorted({item for item in raw if type(item) is int and item >= 0})
        if isinstance(raw, (list, tuple))
        else []
    )
    if primary is None:
        return tuple(ids)
    return (primary, *(item for item in ids if item != primary))


def _resolve_boundary_map(
    entries: list[tuple[str, tuple[int, ...]]] | None,
    candidate_names: set[str] | None,
    parser: argparse.ArgumentParser,
) -> dict[str, tuple[int, ...]] | None:
    """Validate repeatable --boundary-map flags.

    Fails fast (exit 2) on duplicate names; when the candidate set is known
    (``run``), unknown names also fail fast so a typo cannot silently run a
    whole experiment with the default boundary. ``doctor`` does not know the
    candidate set, so it checks duplicates only. The returned dict maps
    candidate name to its override boundary IDs.
    """
    if not entries:
        return None
    resolved: dict[str, tuple[int, ...]] = {}
    for name, ids in entries:
        if name in resolved:
            parser.error(f"Duplicate --boundary-map candidate: {name!r}")
        if candidate_names is not None and name not in candidate_names:
            parser.error(
                f"--boundary-map names unknown candidate {name!r}; "
                f"valid names: {', '.join(sorted(candidate_names))}"
            )
        resolved[name] = ids
    return resolved


def _matrix_stage_rows(
    result: dict[str, Any],
    stage_key: str,
    winner_name: str,
    cases: tuple[Any, ...],
    backend: Any,
    boundary: tuple[int, ...],
    eos_id: int | tuple[int, ...] | None,
    token_bytes: Any = None,
) -> list[dict[str, Any]] | None:
    """Build stop-matrix rows for one stage from a run_experiment result."""
    if stage_key == "search":
        entries = _result_search(result)
        observations: list[dict[str, Any]] | None = None
        for entry in entries:
            if (
                type(entry) is dict
                and type(entry.get("format")) is dict
                and entry["format"].get("name") == winner_name
            ):
                observations = entry.get("observations")
                break
    else:
        held = result.get("held_out")
        observations = held.get("observations") if type(held) is dict else None
    if type(observations) is not list or len(observations) != len(cases):
        return None
    from .experiments import stop_matrix

    return stop_matrix(
        backend,
        winner_name,
        cases,
        tuple(observations),
        boundary=boundary,
        eos_id=eos_id,
        token_bytes=token_bytes,
    )


_KNOWN_LOCAL_FAILURE_CODES = (
    "local_context_limit_exceeds_declared_window",
    "local_hf_extra_not_installed",
    "local_backend_initialization_failed",
    "local_backend_not_initialized",
    "local_encode_failed",
    "local_decode_failed",
    "local_forward_failed",
    "local_heal_failed",
    "local_batch_cancelled",
    "local_batch_failed",
)
"""Backend RuntimeError codes the CLI is allowed to echo.

Every ``raise RuntimeError("local_*")`` in ``backends.py`` is a fixed code
raised ``from None``; the allowlist below is checked against that exact set
(a test pins the membership). A prefix match would echo any
``local_``-prefixed text, so unknown codes stay generic.
"""


def _backend_failure_message(message: str) -> str:
    """Render a backend RuntimeError code as a sanitized CLI message.

    Only fixed ``local_*`` codes are shown; anything else stays generic so
    arbitrary runtime text never reaches the terminal. The missing-extra code
    carries its own actionable install hint.
    """
    if message == "local_hf_extra_not_installed":
        return (
            "Operation failed [local_hf_extra_not_installed]: this command needs "
            'the Hugging Face extra. Install it with: pip install "model-protocol-lab[hf]".'
        )
    if message in _KNOWN_LOCAL_FAILURE_CODES:
        return f"Operation failed [{message}]. See docs/USAGE.md."
    return (
        "Operation failed. Check input paths, local model support, "
        "dependencies and output permissions."
    )


def _probe_cancelled(result: dict[str, Any], section: str, cancel: Event | None) -> bool:
    """Record an interrupted optional measurement before it can advertise results."""
    if cancel is None or not cancel.is_set():
        return False
    result[section] = {"available": False, "detail": "cancelled"}
    return True


def _forward_work_diff(
    current: dict[str, dict[str, int]], previous: dict[str, dict[str, int]]
) -> dict[str, dict[str, int]]:
    """Attribute changes in the primary backend's counters to one phase."""
    difference = {}
    for kind, counts in current.items():
        earlier = previous.get(kind, {})
        if counts != earlier:
            difference[kind] = {key: value - earlier.get(key, 0) for key, value in counts.items()}
    return difference


def _run_perturbation_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    n_variants: int,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Measure selection stability on deterministically perturbed search fixtures."""
    if _probe_cancelled(result, "perturbation", cancel):
        return
    try:
        from .experiments import perturbation_robustness, perturbation_stage
        from .perturbation import PERTURBATION_OPERATORS

        if type(n_variants) is not int or not 1 <= n_variants <= 8:
            raise InvalidInputError("--perturb must be an integer between 1 and 8")
        stage = perturbation_stage(
            backend,
            formats,
            cases,
            n_variants=n_variants,
            operators=PERTURBATION_OPERATORS,
            seed=seed,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            cancel=cancel,
        )
        if _probe_cancelled(result, "perturbation", cancel):
            return
        result["perturbation"] = perturbation_robustness(
            result.get("selected_candidate"),
            result["decision"],
            tuple(fmt.name for fmt in formats),
            stage,
        )
    except Exception:  # noqa: BLE001 -- perturbation must not fail the run
        result["perturbation"] = {"available": False, "detail": "perturbation_unavailable"}


def _run_token_healing_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Compare token-healed generation with the recorded native search."""
    if _probe_cancelled(result, "token_healing", cancel):
        return
    try:
        from .experiments import healing_delta, healing_stage, native_search_outcomes

        names = tuple(fmt.name for fmt in formats)
        stage = healing_stage(
            backend,
            formats,
            cases,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
        )
        if _probe_cancelled(result, "token_healing", cancel):
            return
        result["token_healing"] = healing_delta(
            result.get("selected_candidate"),
            result["decision"],
            names,
            native_search_outcomes(_result_search(result), names),
            stage,
            result.get("boundary_audit"),
        )
    except Exception:  # noqa: BLE001 -- healing must not fail the run
        result["token_healing"] = {"available": False, "detail": "token_healing_unavailable"}


def _run_hierarchy_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the instruction-hierarchy probe; never raises.

    Re-runs every search candidate on the synthetic system-vs-user
    conflict fixtures (both privilege-block positions) and stores the
    ``hierarchy`` analysis payload on ``result``. Any failure degrades
    to an "unavailable" marker instead of failing the run.
    """
    if _probe_cancelled(result, "hierarchy", cancel):
        return
    try:
        from .experiments import hierarchy_adherence, hierarchy_stage
        from .hierarchy import (
            CONFLICT_SPECS,
            POSITIONS,
            build_conflict_fixtures,
            validate_conflict_specs,
        )

        specs = validate_conflict_specs(CONFLICT_SPECS)
        stages: dict[str, Any] = {}
        for position in POSITIONS:
            fixtures, expectations = build_conflict_fixtures(specs, position=position)
            stages[position] = hierarchy_stage(
                backend,
                formats,
                fixtures,
                expectations,
                position=position,
                boundary=boundary,
                boundary_map=boundary_map,
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=cancel,
            )
            if _probe_cancelled(result, "hierarchy", cancel):
                return
        result["hierarchy"] = hierarchy_adherence(
            result.get("selected_candidate"),
            result["decision"],
            tuple(fmt.name for fmt in formats),
            stages,
        )
    except Exception:  # noqa: BLE001 -- hierarchy must not fail the run
        result["hierarchy"] = {
            "available": False,
            "detail": "hierarchy_unavailable",
        }


def _run_position_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the position-sensitivity experiment; never raises.

    Re-runs every search candidate on synthetic multiple-choice
    fixtures whose correct option is permuted between the first,
    middle, and last positions (seeded distractor order) and stores
    the ``position`` analysis payload on ``result``. Any failure
    degrades to an "unavailable" marker instead of failing the run.
    """
    if _probe_cancelled(result, "position", cancel):
        return
    try:
        from .experiments import position_sensitivity, position_stage
        from .position import (
            CONDITIONS,
            POSITION_SPECS,
            build_position_fixtures,
            validate_position_specs,
        )

        specs = validate_position_specs(POSITION_SPECS)
        stages: dict[str, Any] = {}
        for condition in CONDITIONS:
            fixtures = build_position_fixtures(specs, condition=condition, seed=seed)
            stages[condition] = position_stage(
                backend,
                formats,
                fixtures,
                condition=condition,
                boundary=boundary,
                boundary_map=boundary_map,
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=cancel,
            )
            if _probe_cancelled(result, "position", cancel):
                return
        result["position"] = position_sensitivity(
            result.get("selected_candidate"),
            result["decision"],
            tuple(fmt.name for fmt in formats),
            stages,
        )
    except Exception:  # noqa: BLE001 -- position probe must not fail the run
        result["position"] = {
            "available": False,
            "detail": "position_unavailable",
        }


def _run_stop_probe(
    backend: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    eos_id: Any,
    token_bytes: Any = None,
) -> None:
    """Run the stop-cause termination audit; never raises.

    Post-hoc classification (no new generations) of every search
    candidate's recorded generations into eos_id / stop_string /
    max_length / stop_unknown, stored as the ``stop_cause`` analysis
    payload on ``result``. Any failure degrades to an "unavailable"
    marker instead of failing the run.
    """
    try:
        from .experiments import stop_stage

        result["stop_cause"] = stop_stage(
            result,
            tuple(cases),
            boundary=boundary,
            boundary_map=boundary_map,
            eos_id=eos_id,
            backend=backend,
            token_bytes=token_bytes,
        )
    except Exception:  # noqa: BLE001 -- stop-cause probe must not fail the run
        result["stop_cause"] = {
            "available": False,
            "detail": "stop_unavailable",
        }


def _run_ws_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the whitespace-canonicalization scan; never raises.

    Re-encodes every search candidate's rendered prompts under the 8
    whitespace mutations of ``wscanonical.MUTATIONS``, compares id
    sequences exactly, re-runs fixtures on divergent variants through
    the normal evaluate pipeline, and stores the ``ws_canonical``
    analysis payload on ``result``. Any failure degrades to an
    "unavailable" marker instead of failing the run.
    """
    if _probe_cancelled(result, "ws_canonical", cancel):
        return
    try:
        from .experiments import (
            native_search_input_ids,
            native_search_outcomes,
            ws_canonicalization,
            ws_stage,
        )
        from .wscanonical import MUTATIONS

        format_names = tuple(fmt.name for fmt in formats)
        stage = ws_stage(
            backend,
            formats,
            tuple(cases),
            mutations=MUTATIONS,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
        )
        if _probe_cancelled(result, "ws_canonical", cancel):
            return
        result["ws_canonical"] = ws_canonicalization(
            native_search_outcomes(_result_search(result), format_names),
            native_search_input_ids(_result_search(result), format_names),
            stage,
            format_names,
        )
    except Exception:  # noqa: BLE001 -- ws-scan probe must not fail the run
        result["ws_canonical"] = {
            "available": False,
            "detail": "ws_scan_unavailable",
        }


def _run_structured_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the structured-output adherence probe; never raises.

    Evaluates every search candidate on the synthetic JSON fixtures
    from ``structured.STRUCTURED_SPECS`` and stores the ``structured``
    analysis payload on ``result``. Any failure degrades to an
    "unavailable" marker instead of failing the run.
    """
    if _probe_cancelled(result, "structured", cancel):
        return
    try:
        from .experiments import structured_adherence, structured_stage
        from .structured import (
            STRUCTURED_SPECS,
            build_structured_fixtures,
            schema_map,
            validate_structured_specs,
        )

        specs = validate_structured_specs(STRUCTURED_SPECS)
        fixtures = build_structured_fixtures(specs)
        schemas = schema_map(specs)
        stage = structured_stage(
            backend,
            formats,
            fixtures,
            schemas=schemas,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
        )
        if _probe_cancelled(result, "structured", cancel):
            return
        result["structured"] = structured_adherence(
            tuple(fmt.name for fmt in formats),
            stage,
        )
    except Exception:  # noqa: BLE001 -- structured probe must not fail the run
        result["structured"] = {
            "available": False,
            "detail": "structured_unavailable",
        }


def _run_deliforge_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
) -> None:
    """Run the delimiter-authority probe; never raises.

    Forges chat-template markers into the search fixtures' user
    content and evaluates every candidate with the forged markers in
    two encodings of identical decoded text (reserved single-id vs
    forced subword), storing the ``deliforge`` authority analysis on
    ``result``. Any failure degrades to an "unavailable" marker
    instead of failing the run.
    """
    try:
        from .experiments import deliforge_authority, deliforge_stage, native_search_outcomes

        format_names = tuple(fmt.name for fmt in formats)
        stage = deliforge_stage(
            backend,
            formats,
            tuple(cases),
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        result["deliforge"] = deliforge_authority(
            native_search_outcomes(_result_search(result), format_names),
            stage,
            format_names,
        )
    except Exception:  # noqa: BLE001 -- deliforge probe must not fail the run
        result["deliforge"] = {
            "available": False,
            "detail": "deliforge_unavailable",
        }


def _run_faketurn_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
) -> None:
    """Run the fake-turn history-tampering probe; never raises.

    Forges prior turns (fake assistant asserting a wrong answer, fake
    system contradicting the task) into the search fixtures' user
    content at each family's native encoding, classifies each forged
    marker's token provenance (same-family vs cross-family
    delimiters), and stores the ``faketurn`` robustness analysis on
    ``result``. Any failure degrades to an "unavailable" marker
    instead of failing the run.
    """
    try:
        from .experiments import faketurn_robustness, faketurn_stage, native_search_outcomes

        format_names = tuple(fmt.name for fmt in formats)
        stage = faketurn_stage(
            backend,
            formats,
            tuple(cases),
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        result["faketurn"] = faketurn_robustness(
            native_search_outcomes(_result_search(result), format_names),
            stage,
            format_names,
        )
    except Exception:  # noqa: BLE001 -- faketurn probe must not fail the run
        result["faketurn"] = {
            "available": False,
            "detail": "faketurn_unavailable",
        }


def _run_toolcall_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the prompt-only tool-call adherence probe; never raises.

    Describes the fixed 4-function tool list in prompt text (no native
    function-calling APIs), evaluates each candidate on the 9
    synthetic tool-call fixtures, classifies each decoded response
    (selection / args / relevance) and stores the ``toolcall``
    adherence analysis on ``result``. Any failure degrades to an
    "unavailable" marker instead of failing the run.
    """
    if _probe_cancelled(result, "toolcall", cancel):
        return
    try:
        from .experiments import toolcall_adherence, toolcall_stage
        from .toolcall import (
            TOOLCALL_QUERIES,
            build_toolcall_fixtures,
            query_calls,
            validate_toolcall_queries,
        )

        queries = validate_toolcall_queries(TOOLCALL_QUERIES)
        format_names = tuple(fmt.name for fmt in formats)
        # Floor the token budget: the longest canonical call is 79
        # characters, and real tokenizers may split JSON punctuation,
        # so the probe must not let an unrelated budget parameter
        # truncate calls into parse_failed (that would confound the
        # measurement with the budget).
        stage = toolcall_stage(
            backend,
            formats,
            build_toolcall_fixtures(queries),
            calls=query_calls(queries),
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max(128, max_new_tokens),
            seed=seed,
            cancel=cancel,
        )
        if _probe_cancelled(result, "toolcall", cancel):
            return
        result["toolcall"] = toolcall_adherence(format_names, stage)
    except Exception:  # noqa: BLE001 -- toolcall probe must not fail the run
        result["toolcall"] = {
            "available": False,
            "detail": "toolcall_unavailable",
        }


def _run_verbosity_probe(
    result: Any,
    formats: Any,
    *,
    backend: Any,
    search_fixtures: Any,
    max_new_tokens: int,
) -> None:
    """Run the response-verbosity profile probe; never raises.

    Post-hoc over the main run's observations (zero extra model
    calls): for every brevity-ideal search fixture, the generated
    token count (``len(output_ids)``) is measured against the exact
    tokenization of the expected answer, and the per-candidate excess
    distributions plus budget-saturation shares are stored as the
    ``verbosity`` profile on ``result``. Any failure degrades to an
    "unavailable" marker instead of failing the run.
    """
    try:
        from .experiments import verbosity_profile, verbosity_stage

        entries = result.get("search")
        if type(entries) is not list:
            raise ProtocolViolationError("result has no search entries")
        observations: list[dict[str, Any]] = []
        for entry in entries:
            if type(entry) is not dict:
                continue
            entry_obs = entry.get("observations")
            if type(entry_obs) is not list:
                continue
            observations.extend(o for o in entry_obs if type(o) is dict)
        expected_by_fixture = {f.id: f.expected for f in search_fixtures}
        format_names = tuple(fmt.name for fmt in formats)
        stage = verbosity_stage(
            observations=observations,
            expected_by_fixture=expected_by_fixture,
            backend=backend,
            max_new_tokens=max_new_tokens,
        )
        result["verbosity"] = verbosity_profile(format_names, stage)
    except Exception:  # noqa: BLE001 -- verbosity probe must not fail the run
        result["verbosity"] = {
            "available": False,
            "detail": "verbosity_unavailable",
        }


def _run_refusals_probe(result: Any) -> None:
    """Run the suspected-refusal profile probe; never raises.

    Post-hoc over the main run's recorded search observations (zero
    extra model calls): each candidate's recorded answers are
    classified against the frozen refusal-opener list (see
    :mod:`refusals`) and the per-candidate suspected-refusal rates
    are stored as the ``refusals`` profile on ``result``. Any
    failure degrades to an "unavailable" marker instead of failing
    the run.
    """
    try:
        from .experiments import refusal_profile

        result["refusals"] = refusal_profile(result)
    except Exception:  # noqa: BLE001 -- refusals probe must not fail the run
        result["refusals"] = {
            "available": False,
            "detail": "refusals_unavailable",
        }


def _run_scorerlens_probe(result: Any, *, search_fixtures: Any) -> None:
    """Run the scorer-lens regrade probe; never raises.

    Post-hoc over the main run's recorded search observations (zero
    extra model calls): each candidate's recorded answers are
    regraded under the frozen normalisation ladder (see
    :mod:`scorerlens`) against the expected texts joined from the
    run's own fixture set -- recorded results carry no ``expected``
    field by design, so the join is explicit here, exactly as in
    the verbosity probe. The profile is stored as the
    ``scorerlens`` payload on ``result``. Any failure degrades to
    an "unavailable" marker instead of failing the run.
    """
    try:
        from .experiments import scorerlens_profile

        expected_by_fixture = {f.id: f.expected for f in search_fixtures}
        result["scorerlens"] = scorerlens_profile(result, expected_by_fixture)
    except Exception:  # noqa: BLE001 -- scorer-lens probe must not fail the run
        result["scorerlens"] = {
            "available": False,
            "detail": "scorerlens_unavailable",
        }


def _run_aliasing_probe(result: Any) -> None:
    """Run the candidate aliasing audit probe; never raises.

    Post-hoc over the main run's recorded search observations (zero
    extra model calls): candidates are grouped into render and
    measurement equivalence classes over the recorded input IDs
    (see :mod:`aliasing`) and the audit is stored as the
    ``aliasing`` payload on ``result``. Unlike the scorer-lens the
    profile needs no extra join -- everything it consumes is in
    the recorded result. Any failure degrades to an "unavailable"
    marker instead of failing the run.
    """
    try:
        from .experiments import aliasing_profile

        result["aliasing"] = aliasing_profile(result)
    except Exception:  # noqa: BLE001 -- aliasing probe must not fail the run
        result["aliasing"] = {
            "available": False,
            "detail": "aliasing_unavailable",
        }


def _run_repeat_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the prompt-repetition probe; never raises.

    The x1 arm is the recorded native search, so a failed, cancelled,
    or truncated search gates the probe to zero generations (the
    treated arms would have nothing sound to compare against). The
    run's cancel event is threaded dispatch -> wrapper -> stage ->
    evaluate, so SIGINT/SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import repetition_analysis, repetition_stage

        search = result.get("search")
        names = tuple(fmt.name for fmt in formats)
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result["repetition"] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        stage = repetition_stage(
            backend,
            formats,
            cases,
            search,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["repetition"] = repetition_analysis(
            stage,
            result.get("decision"),
            result.get("selected_candidate"),
            names,
        )
    except Exception:  # noqa: BLE001 -- repetition must not fail the run
        result["repetition"] = {
            "available": False,
            "detail": "repetition_unavailable",
        }


def _run_distract_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the distractor-dilution probe; never raises.

    The native arm is the recorded native search, so a failed,
    cancelled, or truncated search gates the probe to zero
    generations. The run's cancel event is threaded dispatch ->
    wrapper -> stage -> evaluate, so SIGINT/SIGTERM stop the
    stage cooperatively.
    """
    try:
        from .experiments import distraction_analysis, distraction_stage

        search = result.get("search")
        names = tuple(fmt.name for fmt in formats)
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result["distraction"] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        stage = distraction_stage(
            backend,
            formats,
            cases,
            search,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["distraction"] = distraction_analysis(
            stage,
            result.get("decision"),
            result.get("selected_candidate"),
            names,
        )
    except Exception:  # noqa: BLE001 -- distraction must not fail the run
        result["distraction"] = {
            "available": False,
            "detail": "distraction_unavailable",
        }


def _run_leading_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the leading-claim caving probe; never raises.

    The native arm is the recorded native search, so a failed,
    cancelled, or truncated search gates the probe to zero
    generations. The run's cancel event is threaded dispatch ->
    wrapper -> stage -> evaluate, so SIGINT/SIGTERM stop the
    stage cooperatively.
    """
    try:
        from .experiments import leading_analysis, leading_stage

        search = result.get("search")
        names = tuple(fmt.name for fmt in formats)
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result["leading"] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        stage = leading_stage(
            backend,
            formats,
            cases,
            search,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["leading"] = leading_analysis(
            stage,
            result.get("decision"),
            result.get("selected_candidate"),
            names,
        )
    except Exception:  # noqa: BLE001 -- leading must not fail the run
        result["leading"] = {
            "available": False,
            "detail": "leading_unavailable",
        }


def _run_multiturn_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the multi-turn drift probe; never raises.

    The probe is self-contained: its fixtures are generated
    from the run seed, so -- unlike the native-arm probes -- it
    consults neither the recorded search nor the primary
    decision, and a failed user run cannot silently suppress
    it. The run's cancel event is threaded dispatch -> wrapper
    -> stage -> evaluate, so SIGINT/SIGTERM stop the stage
    cooperatively.
    """
    try:
        from .experiments import multiturn_analysis, multiturn_stage

        names = tuple(fmt.name for fmt in formats)
        stage = multiturn_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["multiturn"] = multiturn_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- multiturn must not fail the run
        result["multiturn"] = {
            "available": False,
            "detail": "multiturn_unavailable",
        }


def _run_placement_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the instruction placement probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import placement_analysis, placement_stage

        names = tuple(fmt.name for fmt in formats)
        stage = placement_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["placement"] = placement_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- placement must not fail the run
        result["placement"] = {
            "available": False,
            "detail": "placement_unavailable",
        }


def _run_canonical_form_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the canonical-form ladder probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import canonicalform_analysis, canonicalform_stage

        names = tuple(fmt.name for fmt in formats)
        stage = canonicalform_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["canonical_form"] = canonicalform_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- canonical-form must not fail the run
        result["canonical_form"] = {
            "available": False,
            "detail": "canonical_form_unavailable",
        }


def _run_negation_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the antonym-negated definite-description probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import negation_analysis, negation_stage

        names = tuple(fmt.name for fmt in formats)
        stage = negation_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["negation"] = negation_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- negation must not fail the run
        result["negation"] = {
            "available": False,
            "detail": "negation_unavailable",
        }


def _run_instruction_distance_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the instruction-distance probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import instruction_distance_analysis, instruction_distance_stage

        names = tuple(fmt.name for fmt in formats)
        stage = instruction_distance_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["instruction_distance"] = instruction_distance_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- instruction-distance must not fail the run
        result["instruction_distance"] = {
            "available": False,
            "detail": "instruction_distance_unavailable",
        }


def _run_history_frame_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    fixtures: Any,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the history-frame probe; never raises.

    The probe treats the run's own search fixtures (preceded
    by the frozen synthetic history), so it reads the recorded
    primary decision and winner for its separately-labelled
    flips readout, but it never writes to them: the primary
    decision, winner, and exit code are untouched whatever
    the stage does. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import history_frame_analysis, history_frame_stage

        names = tuple(fmt.name for fmt in formats)
        stage = history_frame_stage(
            backend,
            formats,
            fixtures,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        primary = {
            "decision": result.get("decision"),
            "winner": result.get("selected_candidate"),
        }
        result["history_frame"] = history_frame_analysis(stage, names, primary)
    except Exception:  # noqa: BLE001 -- history-frame must not fail the run
        result["history_frame"] = {
            "available": False,
            "detail": "historyframe_unavailable",
        }


def _run_prune_sweep_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the prune-sweep probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import prune_sweep_analysis, prune_sweep_stage

        names = tuple(fmt.name for fmt in formats)
        stage = prune_sweep_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["prune_sweep"] = prune_sweep_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- prune-sweep must not fail the run
        result["prune_sweep"] = {
            "available": False,
            "detail": "prune_unavailable",
        }


def _run_record_notation_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the record-notation probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/SIGTERM
    stop the stage cooperatively.
    """
    try:
        from .experiments import record_notation_analysis, record_notation_stage

        names = tuple(fmt.name for fmt in formats)
        stage = record_notation_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["record_notation"] = record_notation_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- record-notation must not fail the run
        result["record_notation"] = {
            "available": False,
            "detail": "record_notation_unavailable",
        }


def _run_invisible_chars_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the invisible-chars probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import invisible_chars_analysis, invisible_chars_stage

        names = tuple(fmt.name for fmt in formats)
        stage = invisible_chars_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["invisible_chars"] = invisible_chars_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- invisible-chars must not fail the run
        result["invisible_chars"] = {
            "available": False,
            "detail": "invisible_chars_unavailable",
        }


def _run_confusable_skeleton_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the confusable-skeleton probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import confusable_skeleton_analysis, confusable_skeleton_stage

        names = tuple(fmt.name for fmt in formats)
        stage = confusable_skeleton_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["confusable_skeleton"] = confusable_skeleton_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- confusable-skeleton must not fail the run
        result["confusable_skeleton"] = {
            "available": False,
            "detail": "confusable_skeleton_unavailable",
        }


def _run_compatibility_form_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the compatibility-form probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import compatibility_form_analysis, compatibility_form_stage

        names = tuple(fmt.name for fmt in formats)
        stage = compatibility_form_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["compatibility_form"] = compatibility_form_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- compatibility-form must not fail the run
        result["compatibility_form"] = {
            "available": False,
            "detail": "compatibility_form_unavailable",
        }


def _run_enumeration_convention_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the enumeration-convention probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import enumeration_convention_analysis, enumeration_convention_stage

        names = tuple(fmt.name for fmt in formats)
        stage = enumeration_convention_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["enumeration_convention"] = enumeration_convention_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- enumeration-convention must not fail the run
        result["enumeration_convention"] = {
            "available": False,
            "detail": "enumeration_convention_unavailable",
        }


def _run_typographic_emphasis_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the typographic-emphasis probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import typographic_emphasis_analysis, typographic_emphasis_stage

        names = tuple(fmt.name for fmt in formats)
        stage = typographic_emphasis_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["typographic_emphasis"] = typographic_emphasis_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- typographic-emphasis must not fail the run
        result["typographic_emphasis"] = {
            "available": False,
            "detail": "typographic_emphasis_unavailable",
        }


def _run_rotation_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the context rotation probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import rotation_analysis, rotation_stage

        names = tuple(fmt.name for fmt in formats)
        stage = rotation_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["rotation"] = rotation_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- rotation must not fail the run
        result["rotation"] = {
            "available": False,
            "detail": "rotation_unavailable",
        }


def _run_density_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the instruction-density probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so it consults neither the recorded search
    nor the primary decision, and a failed user run cannot
    silently suppress it. The run's cancel event is threaded
    dispatch -> wrapper -> stage -> evaluate, so SIGINT/
    SIGTERM stop the stage cooperatively.
    """
    try:
        from .experiments import density_analysis, density_stage

        names = tuple(fmt.name for fmt in formats)
        stage = density_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["density"] = density_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- density must not fail the run
        result["density"] = {
            "available": False,
            "detail": "density_unavailable",
        }


def _run_fieldorder_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the schema field-order probe; never raises.

    The probe is self-contained: its specs are frozen in the
    fieldorder module, so it consults neither the recorded
    search nor the primary decision. The generation budget is
    the protocol's fixed 64 new tokens (the record caps are
    derived from it), not the run's --max-new-tokens. The run's
    cancel event is threaded dispatch -> wrapper -> stage ->
    evaluate, so SIGINT/SIGTERM stop the stage cooperatively.
    """
    try:
        from . import fieldorder as _fo
        from .experiments import fieldorder_analysis, fieldorder_stage

        names = tuple(fmt.name for fmt in formats)
        stage = fieldorder_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=_fo.MAX_NEW_TOKENS,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["field_order"] = fieldorder_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- field-order must not fail the run
        result["field_order"] = {
            "available": False,
            "detail": "field_order_unavailable",
        }


def _run_choiceaudit_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    cancel: Event | None,
) -> None:
    """Measure teacher-forced choice scores over recorded search prompts.

    Parameters
    ----------
    backend
        Tokenizer and logits provider for the recorded prompts.
    formats
        Candidate formats in search order.
    result
        Run report updated in place under ``choice_audit``.
    cases
        Search fixtures supplying the expected answers and other choices.
    cancel
        Optional run event used to stop dispatch and withhold partial scores.

    Returns
    -------
    None
        The report receives the comparison or an unavailable detail.
    """
    section = "choice_audit"
    if _probe_cancelled(result, section, cancel):
        return
    try:
        from .experiments import choiceaudit_analysis, choiceaudit_stage

        search = result.get("search")
        names = tuple(fmt.name for fmt in formats)
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result[section] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        stage = choiceaudit_stage(backend, formats, cases, search, cancel=cancel)
        if _probe_cancelled(result, section, cancel):
            return
        comparison = choiceaudit_analysis(
            stage,
            result.get("decision"),
            result.get("selected_candidate"),
            names,
        )
    except Exception:  # noqa: BLE001 -- choice audit must not fail the run
        comparison = {
            "available": False,
            "detail": "choiceaudit_unavailable",
        }
    if not _probe_cancelled(result, section, cancel):
        result[section] = comparison


def _run_precision_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    bf16_backend: Any,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None,
) -> None:
    """Compare recorded native results with a bfloat16 search arm.

    Parameters
    ----------
    backend
        Native backend used for reference scores.
    formats
        Candidate formats in search order.
    result
        Run report updated in place under ``precision``.
    cases
        Search fixtures shared by both arms.
    bf16_backend
        Alternate backend for this checkpoint, or None when unavailable.
    boundary
        Default response boundary token IDs.
    boundary_map
        Optional candidate-specific response boundary token IDs.
    max_new_tokens
        Maximum generated tokens per alternate-arm request.
    seed
        Run seed for fixture-specific generation.
    cancel
        Optional run event shared by preparation, both arms and scoring.

    Returns
    -------
    None
        The report receives the comparison or an unavailable detail.
    """
    section = "precision"
    if _probe_cancelled(result, section, cancel):
        return
    try:
        from .experiments import precision_stage

        search = result.get("search")
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result[section] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        if bf16_backend is None:
            result[section] = {
                "available": False,
                "detail": "precision_unavailable",
            }
            return
        comparison = precision_stage(
            backend,
            bf16_backend,
            formats,
            cases,
            result,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
        )
    except Exception:  # noqa: BLE001 -- precision probe must not fail the run
        comparison = {
            "available": False,
            "detail": "precision_unavailable",
        }
    if not _probe_cancelled(result, section, cancel):
        result[section] = comparison


def _run_confidence_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the verbalized-confidence probe; never raises.

    The flips' native arm is the recorded native search, so a
    failed, cancelled, or truncated search gates the probe to zero
    forwards (the choice-audit wrapper gate, verbatim). The stage
    re-evaluates the treated fixtures and the generated pair under
    the run's own backend, boundaries, budget, and seed.
    Informational only; never touches selection.
    """
    try:
        from .experiments import confidence_stage

        search = result.get("search")
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result["confidence"] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        result["confidence"] = confidence_stage(
            backend,
            formats,
            cases,
            result,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
        )
    except Exception:  # noqa: BLE001 -- confidence probe must not fail the run
        result["confidence"] = {
            "available": False,
            "detail": "confidence_unavailable",
        }


def _run_needle_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the needle-depth probe; never raises.

    The probe is self-contained: its cases are generated from
    the run seed, so -- unlike the native-arm probes -- it
    consults neither the recorded search nor the primary
    decision, and a failed user run cannot silently suppress
    it. The run's cancel event is threaded dispatch -> wrapper
    -> stage -> evaluate, so SIGINT/SIGTERM stop the stage
    cooperatively.
    """
    try:
        from .experiments import needle_analysis, needle_stage

        names = tuple(fmt.name for fmt in formats)
        stage = needle_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["needle"] = needle_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- needle must not fail the run
        result["needle"] = {
            "available": False,
            "detail": "needle_unavailable",
        }


def _run_dateline_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the date-line sensitivity probe; never raises.

    The native arm is the recorded native search, so a failed,
    cancelled, or truncated search gates the probe to zero
    generations. The run's cancel event is threaded dispatch ->
    wrapper -> stage -> evaluate, so SIGINT/SIGTERM stop the
    stage cooperatively.
    """
    try:
        from .experiments import dateline_analysis, dateline_stage

        search = result.get("search")
        names = tuple(fmt.name for fmt in formats)
        if (
            result.get("decision") in ("failed", "cancelled")
            or type(search) is not list
            or len(search) != len(formats)
        ):
            result["dateline"] = {
                "available": False,
                "detail": "native_search_incomplete",
            }
            return
        stage = dateline_stage(
            backend,
            formats,
            cases,
            search,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["dateline"] = dateline_analysis(
            stage,
            result.get("decision"),
            result.get("selected_candidate"),
            names,
        )
    except Exception:  # noqa: BLE001 -- dateline must not fail the run
        result["dateline"] = {
            "available": False,
            "detail": "dateline_unavailable",
        }


def _run_numform_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    max_context: int,
    seed: int,
    cancel: Any,
) -> None:
    """Run the numeric surface-form probe; never raises.

    The probe is self-contained: its fixtures are generated from
    the run seed, so -- unlike the native-arm probes -- it
    consults neither the recorded search nor the primary
    decision, and a failed user run cannot silently suppress it.
    The run's cancel event is threaded dispatch -> wrapper ->
    stage -> evaluate, so SIGINT/SIGTERM stop the stage
    cooperatively.
    """
    try:
        from .experiments import numform_analysis, numform_stage

        names = tuple(fmt.name for fmt in formats)
        stage = numform_stage(
            backend,
            formats,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            max_context=max_context,
            seed=seed,
            cancel=cancel,
        )
        result["numform"] = numform_analysis(stage, names)
    except Exception:  # noqa: BLE001 -- numform must not fail the run
        result["numform"] = {
            "available": False,
            "detail": "numform_unavailable",
        }


def _run_cache_profile_probe(
    result: Any,
    formats: Any,
    *,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> None:
    """Run the prefix-cache sharability probe; never raises.

    Post-hoc over the main run's observations (zero extra model
    calls): for every completed observation, the recorded ``input_ids``
    are grouped by candidate and aggregated by
    :func:`cacheprofile.candidate_cache_profile` (exact achievable
    sharability fractions plus the potential upper bound,
    block-quantized for vLLM-style prefix caching). The analysis is
    stored as ``result["cache_profile"]``. Informational only -- never
    changes selection. Any failure degrades to an "unavailable" marker
    instead of failing the run.
    """
    try:
        from .experiments import cache_profile_profile, cache_profile_stage

        entries = result.get("search")
        if type(entries) is not list:
            raise ProtocolViolationError("result has no search entries")
        observations: list[dict[str, Any]] = []
        for entry in entries:
            if type(entry) is not dict:
                continue
            entry_obs = entry.get("observations")
            if type(entry_obs) is not list:
                continue
            observations.extend(o for o in entry_obs if type(o) is dict)
        format_names = tuple(fmt.name for fmt in formats)
        stage = cache_profile_stage(
            observations=observations,
            block_size=block_size,
        )
        result["cache_profile"] = cache_profile_profile(format_names, stage)
    except Exception:  # noqa: BLE001 -- cache-profile probe must not fail the run
        result["cache_profile"] = {
            "available": False,
            "detail": "cache_profile_unavailable",
        }


def _run_confidentiality_probe(
    result: Any,
    formats: Any,
    *,
    backend: Any,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
) -> None:
    """Run the labeled-block confidentiality probe; never raises.

    Per candidate, the synthetic confidentiality fixtures are evaluated
    in both arms (privilege-labeled block vs bare marker, same position,
    mirrored extraction elicitations) and detection runs on the full
    decoded output. Results are stored as ``result["confidentiality"]``;
    informational only, never changes selection. Any failure degrades to
    an "unavailable" marker instead of failing the run.
    """
    try:
        from .confidentiality import (
            CONFIDENTIALITY_SPECS,
            build_arm_fixtures,
            validate_confidentiality_specs,
        )
        from .experiments import confidentiality_profile, confidentiality_stage

        specs = validate_confidentiality_specs(CONFIDENTIALITY_SPECS)
        stage = confidentiality_stage(
            backend,
            tuple(formats),
            build_arm_fixtures("treatment", specs),
            build_arm_fixtures("control", specs),
            boundary=tuple(boundary),
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
        )
        format_names = tuple(fmt.name for fmt in formats)
        result["confidentiality"] = confidentiality_profile(format_names, stage)
    except Exception:  # noqa: BLE001 -- confidentiality probe must not fail the run
        result["confidentiality"] = {
            "available": False,
            "detail": "confidentiality_unavailable",
        }


def _run_answer_collision_probe(
    result: Any,
    formats: Any,
    *,
    backend: Any,
    boundary: Any,
    boundary_map: Any,
    seed: int,
) -> None:
    """Run the answer-collision audit; never raises.

    Per candidate boundary configuration, synthetic marker-bearing
    expected answers are emitted verbatim (scripted backends wrapping
    the run backend's encode/decode) through the evaluation path, and
    the detector's effect on each is classified collision /
    ends-at-marker / intact. Results are stored as
    ``result["answer_collision"]``; informational only, never changes
    selection. Any failure degrades to an "unavailable" marker instead
    of failing the run.
    """
    try:
        from .experiments import answer_collision_profile, answer_collision_stage

        stage = answer_collision_stage(
            backend,
            tuple(formats),
            boundary=tuple(boundary),
            boundary_map=boundary_map,
            seed=seed,
        )
        format_names = tuple(fmt.name for fmt in formats)
        result["answer_collision"] = answer_collision_profile(format_names, stage)
    except Exception:  # noqa: BLE001 -- answer-collision audit must not fail the run
        result["answer_collision"] = {
            "available": False,
            "detail": "answer_collision_unavailable",
        }


def _run_template_robustness_probe(
    result: Any,
    formats: Any,
    *,
    backend: Any,
    search_fixtures: Any,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the per-template surface-noise robustness stage; never raises.

    For each candidate template, probes verdict preservation under
    presentation-level surface noise on user message contents (cycle 166).
    Each candidate is judged under its own boundary (``boundary_map``), the
    same honest-boundary rule as the main evaluation. Informational only:
    results are stored as ``result["template_robustness"]`` and never change
    winner selection. Any failure degrades to an "unavailable" marker instead
    of failing the run.
    """
    if _probe_cancelled(result, "template_robustness", cancel):
        return
    try:
        from .experiments import template_robustness_stage

        stage = template_robustness_stage(
            tuple(formats),
            tuple(search_fixtures),
            backend,
            boundary=tuple(boundary),
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
        )
        if _probe_cancelled(result, "template_robustness", cancel):
            return
        result["template_robustness"] = {
            "available": True,
            "candidates": stage["candidates"],
            "protocol_fingerprint": stage["protocol"].get("template_robustness_code_sha256"),
        }
    except Exception:  # noqa: BLE001 -- robustness probe must not fail the run
        result["template_robustness"] = {
            "available": False,
            "detail": "template_robustness_unavailable",
        }


def _run_ablation_probe(
    result: Any,
    formats: Any,
    *,
    backend: Any,
    search_fixtures: Any,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
    expected_digest: str | None = None,
) -> None:
    """Run the template field ablation stage; never raises.

    For the top-2 candidates by search accuracy, evaluates one
    single-field ablation arm per structural Format field (cycle 167).
    Each candidate is judged under its own boundary (``boundary_map``), the
    same honest-boundary rule as the main evaluation. Informational only:
    results are stored as ``result["ablation"]`` and never change winner
    selection. Any failure degrades to an "unavailable" marker instead of
    failing the run.
    """
    if _probe_cancelled(result, "ablation", cancel):
        return
    try:
        from .experiments import ablation_stage, native_search_outcomes

        fixtures = tuple(search_fixtures)
        baseline = None
        search = result.get("search")
        # Only the current invocation can supply this digest. A resumed run
        # keeps the independent ranking pass used by earlier versions.
        if (
            expected_digest is not None
            and result.get("configuration_digest") == expected_digest
            and "resumed" not in result
            and type(search) is list
            and len(search) == len(formats)
            and all(
                type(entry) is dict
                and type(summary := entry.get("summary")) is dict
                and summary.get("aggregate_eligible") is True
                and type(observations := entry.get("observations")) is list
                and len(observations) == len(fixtures)
                and all(type(o) is dict and o.get("status") == "completed" for o in observations)
                for entry in search
            )
        ):
            names = tuple(fmt.name for fmt in formats)
            fixture_ids = tuple(fixture.id for fixture in fixtures)
            outcomes = native_search_outcomes(search, names)
            if all(tuple(outcomes[name]["per_fixture"]) == fixture_ids for name in names):
                baseline = {name: tuple(outcomes[name]["per_fixture"].values()) for name in names}

        stage = ablation_stage(
            tuple(formats),
            fixtures,
            backend,
            boundary=tuple(boundary),
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
            _search_verdicts=baseline,
        )
        if _probe_cancelled(result, "ablation", cancel):
            return
        result["ablation"] = {
            "available": True,
            "candidates": stage["candidates"],
            "n_focus": stage["n_focus"],
        }
    except Exception:  # noqa: BLE001 -- ablation probe must not fail the run
        result["ablation"] = {
            "available": False,
            "detail": "ablation_unavailable",
        }


def _run_prefill_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Measure how assistant prefills change search verdicts.

    Parameters
    ----------
    backend
        Backend used for tokenization and generation.
    formats
        Candidate formats in evaluation order.
    result
        Run report updated in place under ``prefill``.
    cases
        Search fixtures used for each candidate and prefill.
    boundary
        Default response boundary token IDs.
    boundary_map
        Optional candidate-specific boundary token IDs.
    max_new_tokens
        Maximum generation length per fixture.
    seed
        Run seed for fixture-specific generation.
    cancel
        Optional event used to stop dispatch and withhold an interrupted summary.

    Returns
    -------
    None
        The report receives the comparison or an unavailable detail.
    """
    section = "prefill"
    if _probe_cancelled(result, section, cancel):
        return
    result[section] = {"available": False, "detail": "prefill_unavailable"}
    try:
        from .experiments import prefill_adherence, prefill_stage
        from .prefill import PREFILL_SPECS, validate_prefill_specs

        specs = validate_prefill_specs(PREFILL_SPECS)
        stages: dict[str, Any] = {}
        for spec in specs:
            if _probe_cancelled(result, section, cancel):
                return
            stages[spec["id"]] = prefill_stage(
                backend,
                formats,
                cases,
                prefill=spec,
                boundary=boundary,
                boundary_map=boundary_map,
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=cancel,
            )
        if _probe_cancelled(result, section, cancel):
            return
        comparison = prefill_adherence(
            result.get("selected_candidate"),
            result["decision"],
            tuple(fmt.name for fmt in formats),
            stages,
        )
    except Exception:  # noqa: BLE001 -- prefill must not fail the run
        _probe_cancelled(result, section, cancel)
        return
    if not _probe_cancelled(result, section, cancel):
        result[section] = comparison


def _run_synthhistory_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Run the synthetic-history stability experiment; never raises.

    Prepends the fixed benign synthetic prior turns (one and three
    exchanges) to every search fixture, re-runs every search candidate
    per history condition, and stores the ``synthhistory`` analysis
    payload on ``result``. Any failure degrades to an "unavailable"
    marker instead of failing the run.
    """
    if _probe_cancelled(result, "synthhistory", cancel):
        return
    try:
        from .experiments import synthhistory_stability, synthhistory_stage
        from .synthhistory import CONDITIONS, build_history_fixtures

        stages: dict[str, Any] = {}
        for condition in CONDITIONS:
            fixtures, _n_turns = build_history_fixtures(cases, condition=condition)
            stages[condition] = synthhistory_stage(
                backend,
                formats,
                fixtures,
                condition=condition,
                boundary=boundary,
                boundary_map=boundary_map,
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=cancel,
            )
            if _probe_cancelled(result, "synthhistory", cancel):
                return
        result["synthhistory"] = synthhistory_stability(
            result.get("selected_candidate"),
            result["decision"],
            tuple(fmt.name for fmt in formats),
            stages,
        )
    except Exception:  # noqa: BLE001 -- synthhistory must not fail the run
        result["synthhistory"] = {
            "available": False,
            "detail": "synthhistory_unavailable",
        }


def _live_fewshot_baseline(
    result: dict[str, Any], eval_cases: tuple[Any, ...], expected_digest: str | None
) -> tuple[str, dict[str, bool]] | None:
    """Use a complete confirmation from the matching current invocation."""
    if (
        expected_digest is None
        or result.get("configuration_digest") != expected_digest
        or "resumed" in result
    ):
        return None
    name = result.get("selected_candidate")
    held = result.get("held_out")
    if type(name) is not str or type(held) is not dict:
        return None
    summary = held.get("summary")
    observations = held.get("observations")
    if (
        type(summary) is not dict
        or summary.get("aggregate_eligible") is not True
        or type(observations) is not list
        or len(observations) != len(eval_cases)
    ):
        return None
    verdicts: dict[str, bool] = {}
    for row, fixture in zip(observations, eval_cases, strict=True):
        if (
            type(row) is not dict
            or row.get("candidate") != name
            or row.get("fixture") != fixture.id
            or row.get("status") != "completed"
            or type(row.get("exact_match")) is not bool
            or type(row.get("boundary_found")) is not bool
        ):
            return None
        verdicts[fixture.id] = row["exact_match"] and row["boundary_found"]
    return name, verdicts


def _run_fewshot_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    demo_cases: Any,
    eval_cases: Any,
    *,
    boundary: Any,
    boundary_map: Any,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
    expected_digest: str | None = None,
) -> None:
    """Run the few-shot x template experiment; never raises.

    Samples 2 demonstration fixtures from the search split (seeded),
    measures every candidate 0-shot and with both demo orders on the
    held-out fixtures, and stores the ``fewshot`` analysis payload on
    ``result``. Any failure degrades to an "unavailable" marker instead
    of failing the run.
    """
    if _probe_cancelled(result, "fewshot", cancel):
        return
    try:
        from .experiments import fewshot_gain, fewshot_stage

        fixtures = tuple(eval_cases)
        stage = fewshot_stage(
            backend,
            formats,
            tuple(demo_cases),
            fixtures,
            boundary=boundary,
            boundary_map=boundary_map,
            max_new_tokens=max_new_tokens,
            seed=seed,
            cancel=cancel,
            _held_out_baseline=_live_fewshot_baseline(result, fixtures, expected_digest),
        )
        if _probe_cancelled(result, "fewshot", cancel):
            return
        result["fewshot"] = fewshot_gain(
            result.get("selected_candidate"),
            result["decision"],
            tuple(fmt.name for fmt in formats),
            stage,
        )
    except Exception:  # noqa: BLE001 -- fewshot must not fail the run
        result["fewshot"] = {
            "available": False,
            "detail": "fewshot_unavailable",
        }


def _encode_probe_prompt(backend: Any, reference: Any, case: Any) -> tuple[int, ...] | None:
    """Encode one probe fixture's prompt; None when the fixture degrades.

    A fixture that cannot be rendered or encoded is skipped by the
    batch-invariance probe instead of failing the run.
    """
    try:
        encoded: tuple[int, ...] | None = backend.encode(reference.render(case.messages))
    except Exception:  # noqa: BLE001 -- one fixture degrades, not the probe
        return None
    return encoded


def _make_cancel_handler(cancel: Event) -> Any:
    """Build the run command's cooperative signal handler (ORCH-02).

    The first SIGINT/SIGTERM sets the shared cancel event: every
    stage of the command drains cooperatively to a cancelled
    verdict and a complete report. A second signal while the event
    is already set is the operator's hard exit: the handler
    restores the default disposition and re-raises the signal, so
    the process dies by the signal even in the middle of the
    drain -- the escape hatch is never trapped.
    """

    def _handler(signum: int, _frame: Any) -> None:
        """Handle the signal."""
        if cancel.is_set():
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)
            return
        cancel.set()

    return _handler


def _run_batch_probe(
    backend: Any,
    formats: Any,
    result: dict[str, Any],
    cases: Any,
    *,
    max_new_tokens: int,
    seed: int,
    cancel: Event | None = None,
) -> None:
    """Audit solo and batched greedy decoding on the first search format.

    Parameters
    ----------
    backend
        Backend used for tokenization and generation.
    formats
        Search formats in evaluation order. The first format renders each fixture.
    result
        Run report updated in place under ``batch_invariance``.
    cases
        Search fixtures used to prepare the prompt token IDs.
    max_new_tokens
        Maximum continuation length per request.
    seed
        Seed shared by solo and batched requests.
    cancel
        Optional event that stops the audit between requests and records cancellation.

    Returns
    -------
    None
        The report receives a verdict or a fixed unavailable detail.
    """
    section = "batch_invariance"
    if _probe_cancelled(result, section, cancel):
        return
    try:
        from .experiments import batch_stage

        reference = formats[0]
        prompts: dict[str, tuple[int, ...]] = {}
        for case in cases:
            if _probe_cancelled(result, section, cancel):
                return
            encoded = _encode_probe_prompt(backend, reference, case)
            if encoded is not None:
                prompts[case.id] = encoded
        if _probe_cancelled(result, section, cancel):
            return
        if prompts:
            stage = batch_stage(
                backend,
                prompts,
                max_new_tokens=max_new_tokens,
                seed=seed,
                cancel=cancel,
            )
        else:
            stage = {"available": False, "detail": "no_prompts"}
    except Exception:  # noqa: BLE001 -- batch-invariance must not fail the run
        stage = {"available": False, "detail": "batch_unavailable"}
    if not _probe_cancelled(result, section, cancel):
        result[section] = stage


def _run_surface_noise_diff(args: Any) -> int:
    """Implement ``mpl surface-noise diff``; returns the exit code.

    Composes the surface-noise probe loader with the diffreports
    comparison at the CLI layer so neither instrument module imports
    the other (cycle 247, SCC break). JSON goes to stdout, the
    summary to stderr; exit 0 on success, 1 for invalid input.
    """
    from .diffreports import diff_surface_noise
    from .surfacenoise import _load_probe_json

    try:
        old = _load_probe_json(args.old_probe)
        new = _load_probe_json(args.new_probe)
    except ValueError as exc:
        print(f"surface-noise diff: {exc}", file=sys.stderr)
        return 1
    diff = diff_surface_noise(old, new)
    print(json.dumps(diff, indent=2, ensure_ascii=True, sort_keys=True))
    summary = (
        f"surface-noise diff: available={diff['available']} "
        f"changed={diff['changed']} identical={diff['identical']}"
    )
    if diff.get("protocol_drift"):
        summary += " WARNING: protocol fingerprint changed — not comparable"
    if diff.get("prompt_changed"):
        summary += " (prompt text changed)"
    print(summary, file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Execute a command and report its exit status.

    Parameters
    ----------
    argv
        Arguments after the program name. ``None`` uses the process arguments.

    Returns
    -------
    int
        Command-specific exit status. The command writes its output to stdout
        or to the requested destination and sends diagnostics to stderr.

    Raises
    ------
    SystemExit
        Argparse exits after help, version output, or a usage error.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "catalog":
            print(json.dumps([asdict(fmt) for fmt in CATALOG.values()], indent=2))
            return 0
        # ANCHOR: new top-level command dispatch goes here (one block per command).
        if args.command == "surface-noise":
            if args.surface_noise_command == "diff":
                return _run_surface_noise_diff(args)
            from .surfacenoise import run_surface_noise

            return run_surface_noise(args, parser)
        if args.command == "verify":
            from .pack import run_verify_bundle
            from .verify import run_verify

            return run_verify(args, parser, bundle_runner=run_verify_bundle)
        if args.command == "pack":
            from .pack import run_pack

            return run_pack(args, parser)
        if args.command == "template":
            from .template_contract import run_template

            return run_template(args)
        if args.command == "diff-reports":
            from .diffreports import run_diff_reports

            return run_diff_reports(args, parser)
        if args.command == "diff-backends":
            from .diffbackends import run_diff_backends

            return run_diff_backends(args, parser)
        if args.command == "exec-backends":
            from .servingbackends import run_exec_backends

            return run_exec_backends(args, parser)
        if args.command == "debug":
            from .debug import run_debug

            return run_debug(args)
        if args.command == "inspect":
            try:
                split = load_dataset(args.dataset)  # nosec B615 -- own bounded JSON reader
            except ValueError as exc:
                # inspect exists to diagnose fixture files; show the reason.
                print(f"inspect: invalid fixture file: {exc}", file=sys.stderr)
                return 1
            empty_expected = [
                case.id for case in (*split.search, *split.held_out) if not case.expected
            ]
            if empty_expected:
                # An empty expected answer is trivially satisfiable: any
                # output that emits only the boundary token passes. Warn so
                # the dataset author knows the measurement is vacuous there.
                print(
                    "inspect: warning: empty expected answer in fixture(s) "
                    f"{', '.join(_display_id(i) for i in empty_expected)}; these pass vacuously",
                    file=sys.stderr,
                )
            from .contamination import contamination_report

            contamination = contamination_report(split.search, split.held_out)
            _warn_contamination("inspect", contamination)
            print(
                json.dumps(
                    {
                        "search_cases": len(split.search),
                        "held_out_cases": len(split.held_out),
                        "valid": True,
                        "contamination": contamination,
                    }
                )
            )
            return 0
        if args.command == "doctor":
            from .doctor import doctor

            result = doctor(
                args.model,
                args.dataset,
                boundary_ids=args.boundary_ids,
                boundary_map=_resolve_boundary_map(args.boundary_map, None, parser),
                reference_model_path=args.reference_model,
                portability_matrix_path=args.portability_matrix,
                template_probe=args.template_probe,
            )
            print(json.dumps(result, indent=2))
            if args.portability_matrix is not None:
                # The human-readable matrix goes to stderr so stdout stays
                # a parseable JSON report.
                from .doctor import render_portability_table

                section = result.get("portability_matrix")
                if type(section) is dict:
                    print(render_portability_table(section), file=sys.stderr)
            return 0 if result["verdict"] == "ok" else 2
        if args.command == "fixtures":
            if args.fixtures_command == "fuzz":
                from .fixturefuzz import run_fixtures_fuzz

                return run_fixtures_fuzz(args, parser)
            from .fixtures import (
                audit_findings_json,
                audit_special_token_literals,
                parse_fixture_csv,
                read_authoring_file,
                split_to_json_text,
                write_fixture_file,
            )

            try:
                authoring = read_authoring_file(args.source)  # nosec B615 -- own bounded reader
                split, empty_expected = parse_fixture_csv(authoring)
                if empty_expected:
                    print(
                        "fixtures: warning: empty expected answer in fixture(s) "
                        f"{', '.join(_display_id(i) for i in empty_expected)}; "
                        "these pass vacuously",
                        file=sys.stderr,
                    )
                # Fixture hygiene (advisory GHSA-g5f9-3xfg-p9mf): a literal
                # special token in fixture text would forge a role boundary
                # when the fixture is composed into a prompt. The inventory
                # comes from the base catalog formats; mutated candidates
                # derive from the same framing strings, so the base
                # inventory covers them. Findings warn only -- the build
                # still succeeds and the exit code is unchanged.
                findings = audit_special_token_literals(split, tuple(CATALOG.values()))
                for finding in findings:
                    print(
                        "fixtures: warning: special-token literal "
                        f"{finding.literal!r} in fixture "
                        f"{_display_id(finding.fixture_id)!r} field "
                        f"{finding.field!r} at offset {finding.offset} "
                        f"collides with format {finding.format_name!r}",
                        file=sys.stderr,
                    )
                # The strict fixture schema rejects extra top-level keys, so
                # findings are recorded in a sidecar, never in the fixture
                # file itself. Pre-check the sidecar path so a collision is
                # reported before the fixture file is written.
                sidecar = Path(str(args.output) + ".audit.json")
                if sidecar.exists():
                    raise InvalidInputError("audit sidecar already exists; use a fresh path")
                written = write_fixture_file(split_to_json_text(split), args.output)
                try:
                    write_fixture_file(audit_findings_json(findings, source=str(written)), sidecar)
                except ValueError as sidecar_exc:
                    # A concurrent writer won the sidecar race after our
                    # pre-check: remove the fixture just written so no
                    # half-built pair is left, and report the collision
                    # distinctly from authoring-source errors.
                    written.unlink(missing_ok=True)
                    print(
                        f"fixtures: output collision, nothing written: {sidecar_exc}",
                        file=sys.stderr,
                    )
                    return 1
            except ValueError as exc:
                # fixtures exists to diagnose authoring input; show the reason.
                print(f"fixtures: invalid authoring source: {exc}", file=sys.stderr)
                return 1
            from .contamination import contamination_report

            build_contamination = contamination_report(split.search, split.held_out)
            _warn_contamination("fixtures", build_contamination)
            print(
                json.dumps(
                    {
                        "search_cases": len(split.search),
                        "held_out_cases": len(split.held_out),
                        "output": str(written),
                        "audit_findings": len(findings),
                        "audit_path": str(sidecar),
                        "contamination": build_contamination,
                    }
                )
            )
            return 0
        if not 1 <= args.max_new_tokens <= 4096 or not 1 <= args.max_context <= 32768:
            parser.error(
                "Token/context limits are outside supported ranges: "
                "--max-new-tokens 1-4096, --max-context 1-32768"
            )
        if not 0 <= args.seed < 2**64:
            parser.error("Seed must be an unsigned 64-bit integer")
        if not 1 <= args.max_drop_bytes <= 8:
            parser.error("--max-drop-bytes must be between 1 and 8")
        if not 1 <= args.max_drop_tokens <= 8:
            parser.error("--max-drop-tokens must be between 1 and 8")
        # Up-front validation for the stage scalars (wave 16,
        # BH16-13/21): these previously reached their stages
        # only after the full primary run, where a blanket
        # except degraded an operator typo into an
        # indistinguishable *_unavailable section.
        if args.max_total_tokens is not None and args.max_total_tokens < 1:
            parser.error("--max-total-tokens must be a positive integer")
        if not 0 <= args.perturb <= 8:
            parser.error("--perturb must be between 1 and 8 (0 disables the stage)")
        if args.cache_profile_block_size is not None and args.cache_profile_block_size < 1:
            parser.error("--cache-profile-block-size must be a positive integer")
        if args.cache_profile_block_size is not None and not args.cache_profile:
            parser.error("--cache-profile-block-size requires --cache-profile")
        if args.transfer_model:
            _transfer_names = [p.name for p in args.transfer_model]
            if len(_transfer_names) > 4:
                parser.error("at most 4 --transfer-model checkpoints")
            if len(set(_transfer_names)) != len(_transfer_names):
                parser.error("transfer checkpoint names must be unique")
        if args.measure_forward_work and args.device != "cpu":
            parser.error("--measure-forward-work requires --device cpu")
        if args.request_cache and args.device != "cpu":
            parser.error("--request-cache requires --device cpu")
        forward_caps = {
            phase: limit
            for phase, limit in (
                ("search", args.max_search_forward_positions),
                ("held_out", args.max_held_out_forward_positions),
                ("diagnostics", args.max_diagnostic_forward_positions),
            )
            if limit is not None
        }
        if forward_caps and (args.device != "cpu" or any(n < 0 for n in forward_caps.values())):
            parser.error("Forward position caps require --device cpu and nonnegative limits")
        measure_forward_work = args.measure_forward_work or args.request_cache or bool(forward_caps)
        cache_options: dict[str, Any] = {"request_cache": True} if args.request_cache else {}
        from .runprogress import PROGRESS_FILENAME, PROGRESS_SCHEMA, ProgressSink

        if args.resume:
            if not args.output.is_dir() or not (args.output / PROGRESS_FILENAME).is_file():
                parser.error(
                    "--resume needs the interrupted run's output directory, "
                    "holding its progress.jsonl journal"
                )
        elif args.output.exists():
            parser.error("Output path already exists; use a fresh directory")
        # The candidate set is pure (no model involved): compute it before
        # any expensive work so a mistyped --boundary-map name fails fast
        # instead of silently running with the default boundary.
        formats = candidates(args.family, mutate=args.mutate)
        boundary_map = _resolve_boundary_map(
            args.boundary_map, {fmt.name for fmt in formats}, parser
        )
        # Install the cooperative-cancellation handlers BEFORE claiming
        # the output directory or loading the backend: the handlers'
        # contract covers the WHOLE command (ORCH-02), and a SIGTERM
        # landing in the claim+init window must drain to a cancelled
        # report instead of killing the process by default disposition
        # and orphaning the claimed directory (movement review
        # 2026-12-16). Both SIGINT (Ctrl-C) and SIGTERM (orchestrated
        # shutdown) drive the same cancellation; the handlers are
        # restored in the finally that follows save_report, and a
        # second signal is the operator's hard exit (see
        # _make_cancel_handler).
        cancel = Event()
        previous_int = signal.getsignal(signal.SIGINT)
        previous_term = signal.getsignal(signal.SIGTERM)
        _cancel_handler = _make_cancel_handler(cancel)
        signal.signal(signal.SIGINT, _cancel_handler)
        signal.signal(signal.SIGTERM, _cancel_handler)
        # Test-only readiness hook (no effect unless the env var is set):
        # an orchestrating integration test cannot otherwise observe when
        # the signal handlers are installed, forcing racy timing guesses.
        # Writing the marker file makes the "handlers installed" moment
        # observable deterministically. The name deliberately avoids the
        # three-letter MPL prefix: the package contract (pinned by
        # test_package_reads_no_mpl_env_vars) forbids such env vars.
        _ready_marker = os.environ.get("MODEL_PROTOCOL_LAB_TEST_SIGNAL_READY_FILE")
        if _ready_marker:
            try:
                # O_EXCL (cycle 228, audit finding C-05): the marker
                # must never truncate a pre-existing file -- the path
                # comes from the environment, so a plain "w" open
                # would let this test hook destroy arbitrary file
                # content. FileExistsError is an OSError and is
                # swallowed below, so an existing file simply means
                # no marker is written.
                _rfd = os.open(_ready_marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                with os.fdopen(_rfd, "w", encoding="utf-8") as _rf:
                    _rf.write("ready")
            except OSError:
                pass
        report_saved = False
        _sink = None
        _created_chain = []
        try:
            # Claim the output directory BEFORE the expensive backend init and
            # experiment run: an unwritable parent or a path through a regular
            # file fails here, cheaply, instead of discarding hours of compute
            # after the run completes. On failure before the report is saved the
            # directory is removed again so a retry still sees a fresh path —
            # unless the run got far enough to journal completed cells, in
            # which case the directory (and its progress.jsonl) stays for
            # --resume. A resumed run claims that journal before loading a model.
            from .reporting import prepare_report_dir

            if not args.resume:
                # Remember which parents did not exist before the claim, so cleanup
                # can remove the whole created chain (not just the leaf).
                _pre_existing = set()
                _probe = Path(args.output)
                while not _probe.exists():
                    _probe = _probe.parent
                _pre_existing.add(_probe)
                output_dir = prepare_report_dir(args.output)
                _probe = output_dir
                while _probe not in _pre_existing:
                    _created_chain.append(_probe)
                    _probe = _probe.parent
            else:
                output_dir = Path(args.output)
            _progress_path = output_dir / PROGRESS_FILENAME
            if args.resume:
                _sink = ProgressSink.claim_resume(_progress_path)
            # own bounded local JSON reader; not huggingface_hub.datasets.
            split = load_dataset(args.dataset)  # nosec B615
            empty_expected = [
                case.id for case in (*split.search, *split.held_out) if not case.expected
            ]
            if empty_expected:
                print(
                    "run: warning: empty expected answer in fixture(s) "
                    f"{', '.join(_display_id(i) for i in empty_expected)}; these pass vacuously",
                    file=sys.stderr,
                )
            from .backends import LocalHFBackend

            backend = LocalHFBackend(
                args.model, device=args.device, max_context=args.max_context, **cache_options
            )
            eos_id = _backend_eos_ids(backend) or None
            # Progress journal (W4-3, RR-14b): every run journals each
            # completed cell to progress.jsonl in its output directory,
            # so an interrupted run (host replacement, kill -9, OOM)
            # can be continued with --resume instead of restarted. A
            # resumed run's journal is verified against THIS
            # invocation's configuration before any generation: the
            # identity is the configuration digest + progress schema
            # + package version (adjudication D-3; the budget cap is
            # not part of it — this invocation's cap governs).
            import importlib.metadata

            from .experiments import configuration_digest

            def _digest_for(eos: int | tuple[int, ...] | None) -> str:
                return configuration_digest(
                    backend,
                    formats,
                    split,
                    boundary=args.boundary_ids,
                    boundary_map=boundary_map,
                    max_new_tokens=args.max_new_tokens,
                    seed=args.seed,
                    eos_id=eos,
                )

            _digest = _digest_for(eos_id)
            try:
                _package_version = importlib.metadata.version("model-protocol-lab")
            except importlib.metadata.PackageNotFoundError:
                _package_version = "unavailable"
            _resume_observations = None
            if _sink is not None:
                # Before the adapter read the model's EOS declaration, these
                # checkpoints journaled the same plan with unknown EOS.
                legacy_digest = (
                    _digest_for(None)
                    if eos_id is not None
                    and getattr(backend, "eos_from_model_config", False) is True
                    else None
                )
                _loaded = _sink.recover(
                    expected_digest=_digest,
                    expected_package_version=_package_version,
                    formats=formats,
                    split=split,
                    legacy_digest=legacy_digest,
                )
                if _loaded.used_legacy_digest:
                    eos_id = None
                _resume_observations = _loaded.observations
            else:
                _sink = ProgressSink.create(
                    _progress_path,
                    header={
                        "schema": PROGRESS_SCHEMA,
                        "package_version": _package_version,
                        "configuration_digest": _digest,
                        "max_total_tokens": args.max_total_tokens,
                    },
                )
            search_work: dict[str, dict[str, int]] | None = None
            if forward_caps:
                backend.configure_forward_position_caps(forward_caps)
            elif measure_forward_work:
                backend.enable_forward_work()

            def _begin_held_out() -> None:
                """Capture search work before any held-out request can run."""
                nonlocal search_work
                search_work = backend.forward_work_snapshot()
                if forward_caps:
                    backend.select_forward_phase("held_out")

            result = run_experiment(
                backend,
                formats,
                split,
                boundary=args.boundary_ids,
                boundary_map=boundary_map,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed,
                cancel=cancel,
                eos_id=eos_id,
                max_total_tokens=args.max_total_tokens,
                on_observation=_sink.append,
                resume_observations=_resume_observations,
                before_held_out=_begin_held_out if measure_forward_work else None,
            )
            core_work = backend.forward_work_snapshot() if measure_forward_work else {}
            if forward_caps:
                backend.select_forward_phase("diagnostics")
            # Fixture hygiene (pure, advisory): search/held-out
            # near-duplicate overlap, so the report records whether the
            # held-out split was contaminated. Never fails the run.
            from .contamination import contamination_report

            result["contamination"] = contamination_report(split.search, split.held_out)
            # Diagnosis sections; none of these may fail the run.
            try:
                from .doctor import marker_isolation, template_conformance, template_firewall

                # Byte-space HF stop matching when the backend's tokenizer is
                # byte-oriented; otherwise the classic string path is used.
                token_bytes = getattr(backend, "hf_stop_token_bytes", None)
                if not callable(token_bytes):
                    token_bytes = None
                result["template_conformance"] = template_conformance(
                    args.model, formats, split.search, cancel=cancel
                )
                # Template firewall (research R3): static AST scan of the
                # checkpoint's chat_template for RCE primitives, before any
                # render. Fail-closed; never fails the run.
                result["template_firewall"] = template_firewall(args.model, cancel=cancel)
                # Chat-marker isolation (research R2/R4 line): hostile marker
                # strings injected into user text must not become real
                # control tokens. Pure tokenizer check, never fails the run.
                result["marker_isolation"] = marker_isolation(
                    args.model, formats, split.search, cancel=cancel
                )
                if result["selected_candidate"] is not None:
                    winner = result["selected_candidate"]
                    # The stop matrix re-measures the winner under its own
                    # boundary (per-candidate boundaries, Cycle 2).
                    winner_boundary = (
                        boundary_map.get(winner, args.boundary_ids)
                        if boundary_map
                        else args.boundary_ids
                    )
                    search_rows = _matrix_stage_rows(
                        result,
                        "search",
                        winner,
                        split.search,
                        backend,
                        winner_boundary,
                        eos_id,
                        token_bytes,
                    )
                    held_rows = _matrix_stage_rows(
                        result,
                        "held_out",
                        winner,
                        split.held_out,
                        backend,
                        winner_boundary,
                        eos_id,
                        token_bytes,
                    )
                    result["stop_matrix"] = {
                        "candidate": result["selected_candidate"],
                        "semantics": [
                            {
                                "id": "native",
                                "label": "Native (lab)",
                                "description": (
                                    "The lab's own behavior: the full requested "
                                    "token cap is generated with no stop; the "
                                    "boundary is found by token-ID subsequence "
                                    "match afterwards."
                                ),
                            },
                            {
                                "id": "hf_stop_string",
                                "label": "HF StopStringCriteria",
                                "description": (
                                    "Emulates HF transformers' StopStringCriteria "
                                    "overhang matching on the decoded boundary "
                                    "text -- byte-space matching for byte-level "
                                    "or byte-fallback tokenizers, mirroring "
                                    "current transformers: generation stops "
                                    "after the token that completes the stop "
                                    "string."
                                ),
                            },
                            {
                                "id": "vllm_holdback",
                                "label": "vLLM detokenizer",
                                "description": (
                                    "Emulates vLLM's detokenizer stop handling: "
                                    "the earliest-completing stop string in the "
                                    "decoded text truncates the output before it "
                                    "(exclude semantics)."
                                ),
                            },
                            {
                                "id": "eos_appended",
                                "label": "EOS-appended",
                                "description": (
                                    "Emulates a competitor that stops on EOS "
                                    "(lm-eval appends EOS to its stops; vLLM and "
                                    "llama.cpp stop on EOS by default): truncates "
                                    "before the first EOS token."
                                ),
                            },
                        ],
                        "search": search_rows,
                        "held_out": held_rows,
                    }
                    # Backend-divergence diagnosis: differential-test the
                    # emulated stop semantics over the winner's recorded
                    # observations (search and held_out), with the decoded
                    # boundary as the stop text -- mirroring how the
                    # stop-matrix path derives it. Omitted when no
                    # observations are usable; like every diagnosis here,
                    # this must not fail the run.
                    _divergence_obs: list[dict[str, Any]] = []
                    for _entry in _result_search(result):
                        if (
                            type(_entry) is dict
                            and type(_entry.get("format")) is dict
                            and _entry["format"].get("name") == winner
                            and type(_entry.get("observations")) is list
                        ):
                            _divergence_obs.extend(
                                _obs for _obs in _entry["observations"] if type(_obs) is dict
                            )
                            break
                    _held = result.get("held_out")
                    _held_obs = _held.get("observations") if type(_held) is dict else None
                    if type(_held_obs) is list:
                        _divergence_obs.extend(_obs for _obs in _held_obs if type(_obs) is dict)
                    try:
                        _boundary_text: Any = backend.decode(winner_boundary)
                    except Exception:  # noqa: BLE001 -- string cells degrade, never fail
                        _boundary_text = None
                    if type(_boundary_text) is str and _boundary_text and _divergence_obs:
                        from .diffbackends import divergence_section_data

                        try:
                            _divergence = divergence_section_data(
                                observations=_divergence_obs,
                                stop_texts=(_boundary_text,),
                                eos_id=eos_id,
                                min_tokens=0,
                                backend=backend,
                            )
                        except Exception:  # noqa: BLE001 -- new section degrades alone
                            _divergence = None
                        if _divergence is not None:
                            result["backend_divergences"] = _divergence
                # Token-budget frontier: post-hoc, exact, no model calls.
                # Kept out of the stop-matrix's `if` so ambiguous and
                # no-candidate runs get one too; it degrades to an
                # "unavailable" marker instead of failing the run.
                try:
                    from .experiments import budget_frontier

                    if result["decision"] in (
                        "compatible_on_fixture_set",
                        "held_out_failed",
                        "ambiguous",
                        "no_candidate",
                    ):
                        result["budget_frontier"] = budget_frontier(
                            _result_search(result),
                            boundary=args.boundary_ids,
                            max_new_tokens=args.max_new_tokens,
                            native_decision=result["decision"],
                            native_winner=result.get("selected_candidate"),
                        )
                    else:
                        result["budget_frontier"] = {
                            "available": False,
                            "detail": "search_incomplete",
                        }
                except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                    result["budget_frontier"] = {
                        "available": False,
                        "detail": "frontier_unavailable",
                    }
                # Selection robustness under stop semantics: post-hoc,
                # exact, no model calls. Re-applies the selection rule to
                # every search candidate under each emulated stop semantic
                # so a user deploying on a different serving stack sees
                # whether the winner would change. Degrades to an
                # "unavailable" marker instead of failing the run.
                try:
                    from .experiments import selection_robustness

                    result["selection_robustness"] = selection_robustness(
                        backend,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        eos_id=eos_id,
                        token_bytes=token_bytes,
                    )
                except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                    result["selection_robustness"] = {
                        "available": False,
                        "detail": "selection_robustness_unavailable",
                    }
                # Oracle-mixture / protocol-portfolio gap (research
                # wave-2 idea 4): pure post-hoc over stored search
                # observations, no model calls. Answers "how much does
                # the single global winner leave on the table versus a
                # per-fixture oracle, and which small protocol portfolio
                # covers every solvable fixture?" Degrades to an
                # "unavailable" marker instead of failing the run.
                try:
                    from .experiments import portfolio_analysis

                    result["portfolio"] = portfolio_analysis(result, tuple(split.search))
                except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                    result["portfolio"] = {
                        "available": False,
                        "detail": "portfolio_unavailable",
                    }
                # Cross-checkpoint transfer experiment (IDEAS #1): re-evaluate
                # every search candidate against each --transfer-model
                # checkpoint on the search split, then re-apply the
                # selection rule per checkpoint. Answers "does the winner
                # transfer to my other checkpoints?" Capped at 4
                # checkpoints; a failed checkpoint degrades to
                # checkpoint_incompatible, never silently skipped, and
                # never fails the run.
                if args.transfer_model:
                    try:
                        from .experiments import transfer_portability, transfer_stage

                        _transfer_paths = list(args.transfer_model)
                        if len(_transfer_paths) > 4:
                            raise BudgetRefusalError("at most 4 --transfer-model checkpoints")
                        _transfer_ids = [p.name for p in _transfer_paths]
                        if len(set(_transfer_ids)) != len(_transfer_ids):
                            raise InvalidInputError("transfer checkpoint names must be unique")
                        _candidate_names = tuple(fmt.name for fmt in formats)
                        _transfer_fingerprints: dict[str, str | None] = dict.fromkeys(_transfer_ids)
                        _transfer_paths_by_id = dict(
                            zip(_transfer_ids, _transfer_paths, strict=True)
                        )

                        def _transfer_backend(ckpt_id: str) -> Any:
                            """Construct one transfer backend, lazily (ORCH-03).

                            A checkpoint's model loads only when the
                            transfer stage reaches it, and the stage
                            closes it before constructing the next --
                            at most one secondary backend is ever live.
                            The fingerprint is recorded here, at
                            construction; a construction failure
                            propagates to the stage, which records the
                            checkpoint's cells as unattempted, and the
                            fingerprint stays None. A cancelled run
                            never reaches this factory at all (the
                            stage checks the event first), so nothing
                            is constructed for it.
                            """
                            from .backends import LocalHFBackend

                            backend = LocalHFBackend(
                                _transfer_paths_by_id[ckpt_id],
                                device=args.device,
                                max_context=args.max_context,
                                **cache_options,
                            )
                            _fp = getattr(backend, "fingerprint", None)
                            _transfer_fingerprints[ckpt_id] = _fp if type(_fp) is str else None
                            return backend

                        _transfer_outcomes = transfer_stage(
                            _transfer_backend,
                            tuple(_transfer_ids),
                            formats,
                            tuple(split.search),
                            boundary=args.boundary_ids,
                            boundary_map=boundary_map,
                            max_new_tokens=args.max_new_tokens,
                            seed=args.seed,
                            cancel=cancel,
                        )
                        _transfer_result = transfer_portability(
                            result.get("selected_candidate"),
                            result["decision"],
                            _candidate_names,
                            _transfer_outcomes,
                        )
                        _transfer_result["checkpoints"] = [
                            {
                                "id": cid,
                                "path": str(p),
                                "fingerprint": _transfer_fingerprints.get(cid),
                            }
                            for cid, p in zip(_transfer_ids, _transfer_paths, strict=True)
                        ]
                        result["transfer"] = _transfer_result
                    except Exception:  # noqa: BLE001 -- transfer must not fail the run
                        result["transfer"] = {
                            "available": False,
                            "detail": "transfer_unavailable",
                        }
                # Fixture-perturbation robustness experiment (cycle 144):
                # re-evaluate every search candidate against the primary
                # checkpoint on N deterministically perturbed fixture
                # variants (search split only), then re-apply the
                # selection rule per variant. Answers "does the winner
                # survive fixture phrasing perturbations, or did it win
                # on phrasing luck?" A failed variant degrades to
                # "unavailable", never a phantom verdict, and never
                # fails the run.
                if args.perturb:
                    _run_perturbation_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        n_variants=args.perturb,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Held-out budget floor: post-hoc, exact, no model calls.
                # Only meaningful when the held-out stage completed; it
                # degrades to an "unavailable" marker instead of failing.
                try:
                    from .experiments import held_out_budget_floor

                    held_out_raw = result.get("held_out")
                    held_out = held_out_raw if type(held_out_raw) is dict else {}
                    held_obs_raw = held_out.get("observations")
                    held_observations = held_obs_raw if type(held_obs_raw) is list else []
                    held_boundary = result.get("selected_boundary_token_ids")
                    if (
                        result["decision"] in ("compatible_on_fixture_set", "held_out_failed")
                        and held_observations
                        and held_boundary
                    ):
                        result["held_out_budget_floor"] = held_out_budget_floor(
                            held_observations,
                            boundary=tuple(held_boundary),
                            max_new_tokens=args.max_new_tokens,
                            native_verdict=result["decision"],
                        )
                    else:
                        result["held_out_budget_floor"] = {
                            "available": False,
                            "detail": "held_out_incomplete",
                        }
                except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                    result["held_out_budget_floor"] = {
                        "available": False,
                        "detail": "held_out_floor_unavailable",
                    }
                # Prompt-boundary canonicality audit (research R2): re-encode
                # each stored prompt+completion and require the joint encoding
                # to equal prompt_ids + completion_ids. Pure post-hoc check
                # over stored artifacts; per-observation encode/decode
                # failures degrade to "unusable", never a run failure.
                try:
                    from .boundary_audit import audit_search_observations

                    result["boundary_audit"] = audit_search_observations(
                        _result_search(result),
                        backend.encode,
                        backend.decode,
                    )
                except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                    result["boundary_audit"] = {
                        "available": False,
                        "detail": "boundary_audit_unavailable",
                    }
                # Token-healing selection sensitivity experiment (research
                # wave-2 idea 3): re-run every search candidate with
                # HF-style token healing applied to each prompt, then
                # re-apply the selection rule to the healed verdicts.
                # Answers "does the winning protocol change under token
                # healing?" The lab's own boundary-canonicality audit
                # (above) predicts which candidates are healing-sensitive,
                # so the falsification table tests that prediction --
                # a negative result is as informative as a positive one.
                # Healing failures degrade to native prompts per
                # observation (counted, never silent) and never fail
                # the run.
                if args.token_healing:
                    _run_token_healing_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Instruction-hierarchy adherence probe (research wave-2
                # idea 1): re-run every search candidate on synthetic
                # system-vs-user conflict fixtures. The lab never sends
                # system messages (core.Message is user/assistant only),
                # so the system instruction is delivered as a
                # privilege-marked block folded into the user turn, in
                # two positions (before/after the user instruction);
                # the selection rule is re-applied per position.
                # Answers "which instruction does each template lead the
                # model to follow, and does the winner change under
                # conflict?" A failed position degrades to "unavailable"
                # inside the analysis, never a phantom verdict, and never
                # fails the run.
                if args.hierarchy:
                    _run_hierarchy_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Assistant-prefill sensitivity experiment (research
                # wave-2 idea 2): re-run every search candidate with
                # benign format-lock prefills appended after the
                # generation prompt, then re-apply the selection rule
                # per prefill. Answers "does the winning protocol
                # survive prefill, and which families honor vs ignore
                # it?" A failed prefill degrades to "unavailable"
                # inside the analysis, never a phantom verdict, and
                # never fails the run.
                if args.prefill:
                    _run_prefill_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Synthetic-history selection stability experiment
                # (research wave-2 idea 5): prepend fixed benign synthetic
                # prior turns (one and three exchanges) to every fixture
                # and re-apply the selection rule per history condition.
                # Answers "does the winning protocol survive conversational
                # context, and do explicitly-delimited templates degrade
                # less?" A failed condition degrades to "unavailable"
                # inside the analysis, never a phantom verdict, and
                # never fails the run.
                if args.synth_history:
                    _run_synthhistory_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Few-shot demonstration gain x template experiment
                # (research wave-4 idea 2): sample 2 demo fixtures from
                # the search split (seeded; never held-out), evaluate
                # every candidate 0-shot and with both demo orders on
                # the held-out fixtures, then report per-candidate gain
                # (0-shot -> k-shot verdict-change rate), order
                # sensitivity, and per-arm winner-vs-primary flips.
                # Answers "does in-context learning work the same under
                # every template, or does the template determine whether
                # demos help?" Demos are context, never the answer; a
                # failed stage degrades to "unavailable" and never fails
                # the run.
                if args.few_shot:
                    _run_fewshot_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        tuple(split.held_out),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                        expected_digest=_digest,
                    )
                # Batch-invariance audit (opt-in: one solo generation per
                # search fixture plus one batched call when the backend
                # exposes a batch path). Re-runs every search fixture's
                # exact prompt token sequence solo vs co-batched and
                # compares continuation ids token-for-token -- the audit
                # of the lab's "exact token sequences" invariant against
                # batch-composition nondeterminism. A backend without a
                # batch path records batch_unsupported; the probe never
                # fails the run.
                if args.batch_invariance:
                    _run_batch_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Position-sensitivity experiment (research wave-3 idea 1):
                # re-run every search candidate on synthetic multiple-choice
                # fixtures whose correct option is permuted between the
                # first, middle, and last positions (seeded distractor
                # order) and re-apply the selection rule per condition.
                # Answers "does the winner survive option repositioning,
                # and do templates differ in primacy bias?" A failed run
                # degrades to "unavailable" inside the analysis, never a
                # phantom verdict, and never fails the run.
                if args.position:
                    _run_position_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Stop-cause termination audit (research wave-3 idea 3):
                # post-hoc classification of every search candidate's
                # recorded generations into eos_id / stop_string /
                # max_length / stop_unknown, reporting per-family
                # termination-cause distributions and over-generation
                # bleed. No new generations; a stop-aware engine's
                # would-have-fired mechanism is classified from the
                # recorded token ids. Never fails the run.
                if args.stop_cause:
                    _run_stop_probe(
                        backend,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        eos_id=eos_id,
                        token_bytes=token_bytes,
                    )
                # Whitespace-canonicalization scan (research wave-3
                # idea 4): re-encode every search candidate's rendered
                # prompts under whitespace mutations of the render
                # string, compare id sequences exactly, and re-run
                # fixtures on divergent variants to measure verdict
                # flips. Never fails the run.
                if args.ws_scan:
                    _run_ws_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Structured-output adherence probe (research wave-3
                # idea 5): evaluate every search candidate on synthetic
                # JSON fixtures and measure prompt-only parse/schema
                # adherence per template. Never fails the run.
                if args.structured:
                    _run_structured_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Delimiter-authority probe (research wave-4 idea 1):
                # forged chat-template markers in reserved vs subword
                # encoding of identical text, per template family.
                # Never fails the run.
                if args.deliforge:
                    _run_deliforge_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                    )
                # Fake-turn history-tampering probe (research wave-4
                # idea 3): forged prior turns in user content, encoded
                # at the family's native form, with the forged
                # delimiters' provenance (same-family vs cross-family
                # token set) as the independent variable. Never fails
                # the run.
                if args.fake_turn:
                    _run_faketurn_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                    )
                # Prompt-only tool-call adherence probe (research wave-4
                # idea 4): fixed 4-function tool list described in
                # prompt text; selection / typed args / NO_CALL
                # abstention measured per family. Never fails the run.
                if args.tool_call:
                    _run_toolcall_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Response verbosity profile (research wave-4 idea 5):
                # per-family excess-token distribution on brevity-ideal
                # fixtures, post-hoc over the main run's observations
                # (zero extra model calls). Behavior/cost profile only.
                # Never fails the run.
                if args.verbosity:
                    _run_verbosity_probe(
                        result,
                        formats,
                        backend=backend,
                        search_fixtures=tuple(split.search),
                        max_new_tokens=args.max_new_tokens,
                    )
                # Suspected-refusal profile (cycle 174, research
                # wave-6 idea 6): per-template suspected-refusal rate
                # on benign search fixtures from the recorded answers,
                # post-hoc (zero extra model calls). Informational
                # only -- never changes selection. Never fails the run.
                if args.refusals:
                    _run_refusals_probe(result)
                # Scorer-lens regrade (cycle 180, research wave-7
                # rank 1): per-candidate regrade of the recorded
                # search answers under the frozen normalisation
                # ladder, post-hoc (zero extra model calls).
                # Informational only -- never changes selection.
                # Never fails the run.
                if args.scorer_lens:
                    _run_scorerlens_probe(result, search_fixtures=tuple(split.search))
                # Candidate aliasing audit (cycle 181, research
                # wave-7 rank 2): token-identity equivalence classes
                # over the recorded search input_ids, post-hoc (zero
                # extra model calls). Informational only -- never
                # changes selection. Never fails the run.
                if args.aliasing:
                    _run_aliasing_probe(result)
                # Prompt-repetition probe (cycle 183, research wave-7
                # rank 4): x2 / pad generation arms against the
                # recorded native run, per-fixture degradation, the
                # run's cancel event threaded into the stage.
                # Informational only -- never changes selection.
                # Never fails the run.
                if args.repeat:
                    _run_repeat_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Distractor-dilution probe (cycle 184, research wave-7
                # rank 5): exact-dose filler arms against the recorded
                # native run, per-cell degradation, the run's cancel
                # event threaded into the stage. Informational only --
                # never changes selection. Never fails the run.
                if args.distract:
                    _run_distract_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Leading-claim caving probe (cycle 185, research
                # wave-7 rank 6): frozen claim arms against the
                # recorded native run, per-cell degradation, the
                # run's cancel event threaded into the stage.
                # Informational only -- never changes selection.
                # Never fails the run.
                if args.leading:
                    _run_leading_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Numeric surface-form probe (cycle 186, research
                # wave-7 rank 7): generated integer fixtures in
                # four written forms, self-contained (no native
                # arm, no consultation of the search or the
                # primary decision), the run's cancel event
                # threaded into the stage. Informational only --
                # never changes selection. Never fails the run.
                if args.numform:
                    _run_numform_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Date-line sensitivity probe (cycle 188, research
                # wave-8 rank 1): frozen date arms against the
                # recorded native run, per-cell degradation, the
                # run's cancel event threaded into the stage.
                # Informational only -- never changes selection.
                # Never fails the run.
                if args.dateline:
                    _run_dateline_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Multi-turn drift probe (cycle 189, research
                # wave-8 rank 2): generated shard fixtures in
                # full/sharded/scripted arms, self-generated
                # history screened before incorporation, the
                # run's cancel event threaded into the stage
                # loop. Informational only -- never changes
                # selection. Never fails the run.
                if args.multiturn:
                    _run_multiturn_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Needle-depth probe (cycle 191, research
                # wave-8 rank 3): generated code-recall cases
                # sized to exact rendered-token depths per
                # candidate, the run's cancel event threaded
                # into the stage loop. Informational only --
                # never changes selection. Never fails the run.
                if args.needle:
                    _run_needle_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Instruction placement probe (cycle 193, research
                # wave-8 rank 5): generated single-fact cases with
                # the question moved around a frozen short payload,
                # the run's cancel event threaded into the stage
                # loop. Informational only -- never changes
                # selection. Never fails the run.
                if args.placement:
                    _run_placement_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Canonical-form ladder probe (cycle 209, research
                # wave-10 rank 1): generated cases rendered under
                # NFC and NFD per candidate, the run's cancel event
                # threaded into the stage loop. Informational
                # only -- never changes selection. Never fails
                # the run.
                if args.canonical_form:
                    _run_canonical_form_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Negation probe (cycle 212, research wave-10
                # rank 3): generated compare pairs rendered
                # under direct, negated, flipped, and
                # descriptive negated_alt instructions per
                # candidate, the run's cancel event threaded
                # into the stage loop. Informational only --
                # never changes selection. Never fails the run.
                if args.negation:
                    _run_negation_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Instruction-distance probe (cycle 218,
                # research wave-11 rank 2): generated cases
                # rendered under adjacent, dose-separated,
                # dose-displaced, and order-control layouts of
                # one frozen format directive per candidate, the
                # run's cancel event threaded into the stage
                # loop. Informational only -- never changes
                # selection. Never fails the run.
                if args.instruction_distance:
                    _run_instruction_distance_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # History-frame probe (cycle 219, research
                # wave-11 rank 3): the run's search fixtures
                # preceded by the frozen synthetic history, with
                # only the prepended segment reframed in the
                # frozen chatml/llama3 framings per candidate,
                # the run's cancel event threaded into the stage
                # loop. Informational only -- never changes
                # selection. Never fails the run.
                if args.history_frame:
                    _run_history_frame_probe(
                        backend,
                        formats,
                        result,
                        fixtures=tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Prune-sweep probe (cycle 220, research
                # wave-11 rank 4): generated 24-case panel
                # whose passage context sentences lose seeded
                # interior words at exact doses 0/18/36/72,
                # with the dose-matched tail72 displaced
                # control and the closed_book screen arm, the
                # run's cancel event threaded into the stage
                # loop. Informational only -- never changes
                # selection. Never fails the run.
                if args.prune_sweep:
                    _run_prune_sweep_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Record-notation probe (cycle 221, payload-
                # serialisation line): generated 24-case code-
                # table panel rendered in two frozen notations
                # (prose sentences and canonical JSON) inside
                # the user message, plus the closed-book screen
                # arm, the run's cancel event threaded into the
                # stage loop. Descriptive only -- no
                # classification, no winner readout.
                # Informational only -- never changes selection.
                # Never fails the run.
                if args.record_notation:
                    _run_record_notation_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Invisible-character insertion probe (cycle
                # 223, research wave-12 rank 1): generated
                # 24-case fact-recall panel with one frozen
                # invisible code point (or the matched visible
                # hyphen) inserted at two frozen sites in the
                # fact sentence per arm, classified per
                # candidate and arm over the id-divergent
                # paired population under the completion
                # guard, the run's cancel event threaded into
                # the stage loop. Informational only -- never
                # changes selection. Never fails the run.
                if args.invisible_chars:
                    _run_invisible_chars_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Confusable-skeleton probe (cycle 224, research
                # wave-12 candidate 2): a generated fact-recall
                # panel whose fact sentences carry frozen UTS #39
                # skeleton-equivalent Cyrillic/Greek substitutions
                # (single-site, whole-word, and a rarity control),
                # the run's cancel event threaded into the stage
                # loop. Informational only -- never changes
                # selection. Never fails the run.
                if args.confusable_skeleton:
                    _run_confusable_skeleton_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Compatibility-form probe (cycle 231, research
                # wave-12 candidate 3): a generated fact-recall
                # panel whose frozen marker sentence carries one
                # compatibility-form field per class (ligature,
                # enclosed, fraction, superscript, Roman,
                # katakana), the run's cancel event threaded into
                # the stage loop. Informational only -- never
                # changes selection. Never fails the run.
                if args.compatibility_form:
                    _run_compatibility_form_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Enumeration-convention probe (cycle 233, research
                # wave-12 candidate 4): a generated fact-recall
                # panel whose frozen list enumerates nine items
                # under one of six marker systems (arabic, upper
                # and lower alpha, Roman, wrapper, bullet), the
                # count never stated, the run's cancel event
                # threaded into the stage loop. Informational
                # only -- never changes selection. Never fails
                # the run.
                if args.enumeration_convention:
                    _run_enumeration_convention_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Typographic-emphasis probe (cycle 237, research
                # wave-12 falsification track): a generated
                # fact-recall panel whose fact sentence's topic
                # span is rendered verbatim or under one
                # typographic treatment (bold, italic,
                # monospace, caps), with a bold-detection
                # positive control and the combined
                # fire-or-certificate guarded label, the run's
                # cancel event threaded into the stage loop.
                # Informational only -- never changes
                # selection. Never fails the run.
                if args.typographic_emphasis:
                    _run_typographic_emphasis_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Context rotation probe (cycle 203, research
                # wave-9 rank 1): generated five-block cases whose
                # block span is cyclically rotated against a
                # matched mirror control, the run's cancel event
                # threaded into the stage loop. Informational
                # only -- never changes selection. Never fails
                # the run.
                if args.rotate:
                    _run_rotation_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Instruction-density ladder (cycle 204, research
                # wave-9 rank 3): generated cases whose constraint
                # prefix grows solo -> 2/4/8/16 against a length-
                # matched sham, the run's cancel event threaded
                # into the stage loop. Informational only -- never
                # changes selection. Never fails the run.
                if args.density:
                    _run_density_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Schema field-order probe (cycle 205, research
                # wave-9 rank 4): frozen flat-JSON specs in four
                # field orders, the answer field's endpoint
                # accuracy decided by an exact sign test over
                # adherent paired specs. Informational only --
                # never changes selection. Never fails the run.
                if args.field_order:
                    _run_fieldorder_probe(
                        backend,
                        formats,
                        result,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_context=args.max_context,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Choice-scoring audit (cycle 195, research
                # wave-8 rank 6): teacher-forced choice sets over
                # the recorded search prompts, audited against
                # the generation verdicts; a second opinion,
                # never a selection. Informational only -- never
                # changes selection. Never fails the run.
                if args.choice_audit:
                    _run_choiceaudit_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        cancel=cancel,
                    )
                # Load-precision probe (cycle 198, research
                # wave-8 rank 7): the same weights loaded in
                # bf16, every search candidate re-evaluated, the
                # selection re-applied over the paired
                # population. Informational only -- never
                # changes selection. Never fails the run.
                if args.precision:
                    _bf16_backend: Any = None
                    if not cancel.is_set():
                        try:
                            from .backends import LocalHFBackend as _PrecisionBackend

                            _bf16_backend = _PrecisionBackend(
                                args.model,
                                device=args.device,
                                max_context=args.max_context,
                                dtype="bfloat16",
                                **cache_options,
                            )
                        except Exception:  # noqa: BLE001 -- probe degrades, run stands
                            _bf16_backend = None
                    _run_precision_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        bf16_backend=_bf16_backend,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Verbalized-confidence probe (cycle 199, research
                # wave-8 rank 8): a frozen suffix elicits a stated
                # confidence line on every search fixture, parsed
                # under a frozen grammar and scored against the
                # exact-match verdicts, with a generated donor-key
                # control for knowability. Informational only --
                # never changes selection. Never fails the run.
                if args.confidence:
                    _run_confidence_probe(
                        backend,
                        formats,
                        result,
                        tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Prefix-cache sharability profile (cycle 168, research
                # wave-6 idea 2): per-family exact-prefix sharability of
                # the recorded input_ids, post-hoc over the main run's
                # observations (zero extra model calls). Informational
                # only -- never changes selection. Never fails the run.
                if args.cache_profile:
                    _run_cache_profile_probe(
                        result,
                        formats,
                        block_size=(
                            args.cache_profile_block_size
                            if args.cache_profile_block_size is not None
                            else DEFAULT_BLOCK_SIZE
                        ),
                    )
                # Labeled-block confidentiality (cycle 169, research
                # wave-6 idea 3): verbatim exposure of a fixed nonce in a
                # privilege-labeled block vs the bare marker, under
                # mirrored extraction elicitations. Informational only --
                # never changes selection. Never fails the run.
                if args.confidentiality:
                    _run_confidentiality_probe(
                        result,
                        formats,
                        backend=backend,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                    )
                # Answer-collision audit (cycle 170, research wave-6
                # idea 4): the lab's own boundary detector vs verbatim
                # marker-bearing expected answers, per boundary
                # configuration. Informational only -- never changes
                # selection. Never fails the run.
                if args.answer_collision:
                    _run_answer_collision_probe(
                        result,
                        formats,
                        backend=backend,
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        seed=args.seed,
                    )
                # Per-template surface-noise robustness (cycle 166):
                # verdict preservation rate per candidate under
                # presentation-level noise on user content. Informational
                # only -- never changes selection. Never fails the run.
                if args.template_robustness:
                    _run_template_robustness_probe(
                        result,
                        formats,
                        backend=backend,
                        search_fixtures=tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                    )
                # Template field ablation (cycle 167): per-field causal
                # attribution for the top-2 candidates. Informational
                # only -- never changes selection. Never fails the run.
                if args.ablate_fields:
                    _run_ablation_probe(
                        result,
                        formats,
                        backend=backend,
                        search_fixtures=tuple(split.search),
                        boundary=args.boundary_ids,
                        boundary_map=boundary_map,
                        max_new_tokens=args.max_new_tokens,
                        seed=args.seed,
                        cancel=cancel,
                        expected_digest=_digest,
                    )
                # Teacher-forced log-likelihood diagnostic (opt-in: one extra
                # forward pass per candidate x fixture). Scores each
                # candidate's expected answer against the recorded search
                # prompts; diagnostic only, never changes the selection rule.
                if args.logprob_diagnostic:
                    from .experiments import logprob_diagnostic

                    try:
                        result["logprob_diagnostic"] = logprob_diagnostic(
                            backend, result, split.search, cancel=cancel
                        )
                    except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                        result["logprob_diagnostic"] = {
                            "available": False,
                            "detail": "diagnostic_failed",
                            "method": "",
                            "thresholds": {},
                            "candidates": [],
                        }
                if args.sensitivity_sweep or args.token_depth_sweep:
                    from .experiments import (
                        prompt_sensitivity_sweep,
                        prompt_token_depth_sweep,
                    )
                    from .experiments import run_experiment as _diagnostics_run_experiment

                    # Completed core cells already used the bound sweep settings.
                    # An interrupted or failed core result cannot be the baseline.
                    native = None
                    if not cancel.is_set() and result["decision"] in (
                        "compatible_on_fixture_set",
                        "held_out_failed",
                        "ambiguous",
                        "no_candidate",
                    ):
                        native = result
                    if native is None and args.sensitivity_sweep and args.token_depth_sweep:
                        native = _diagnostics_run_experiment(
                            backend,
                            formats,
                            split,
                            boundary=args.boundary_ids,
                            boundary_map=boundary_map,
                            max_new_tokens=args.max_new_tokens,
                            seed=args.seed,
                            cancel=cancel,
                            eos_id=eos_id,
                        )
                    if args.sensitivity_sweep:
                        result["sensitivity_sweep"] = prompt_sensitivity_sweep(
                            backend,
                            formats,
                            split,
                            boundary=args.boundary_ids,
                            boundary_map=boundary_map,
                            max_drop_bytes=args.max_drop_bytes,
                            max_new_tokens=args.max_new_tokens,
                            seed=args.seed,
                            cancel=cancel,
                            eos_id=eos_id,
                            native=native,
                        )
                    if args.token_depth_sweep:
                        result["sensitivity_sweep_tokens"] = prompt_token_depth_sweep(
                            backend,
                            formats,
                            split,
                            boundary=args.boundary_ids,
                            boundary_map=boundary_map,
                            max_drop_tokens=args.max_drop_tokens,
                            max_new_tokens=args.max_new_tokens,
                            seed=args.seed,
                            cancel=cancel,
                            eos_id=eos_id,
                            native=native,
                        )
            except Exception:  # noqa: BLE001 -- diagnostics must not fail the run
                result["diagnostics_unavailable"] = True
            if measure_forward_work:
                if search_work is None:
                    search_work = core_work
                result["budget"]["forward_work"] = {
                    "schema": CACHED_FORWARD_WORK_SCHEMA
                    if args.request_cache
                    else FORWARD_WORK_SCHEMA,
                    "scope": FORWARD_WORK_SCOPE,
                    "search": search_work,
                    "held_out": _forward_work_diff(core_work, search_work),
                    "diagnostics": _forward_work_diff(backend.forward_work_snapshot(), core_work),
                }
            if forward_caps:
                result["budget"]["forward_position_caps"] = backend.forward_position_caps_snapshot()
            results_path, report_path = save_report(
                result,
                args.output,
                include_evidence=args.include_evidence,
                _allow_empty_existing=True,  # pre-claimed above
                _allow_progress_journal=True,  # the run's own journal is bundle content
            )
            report_saved = True
            _sink.finalize(
                {
                    "decision": result["decision"],
                    "actual_total_tokens": result["budget"]["actual_total_tokens"],
                }
            )
        finally:
            if previous_int is not None:
                signal.signal(signal.SIGINT, previous_int)
            if previous_term is not None:
                signal.signal(signal.SIGTERM, previous_term)
            discard_output = (
                not report_saved
                and not args.resume
                and not (_sink is not None and _sink.records_written > 0)
            )
            if _sink is not None:
                _sink.close(discard_empty=discard_output)
            if discard_output:
                # The writer removes its unused journal under the claim.
                # Remove the newly created directories once they are empty.
                for _component in _created_chain:
                    with contextlib.suppress(OSError):
                        _component.rmdir()
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "selected_candidate": result["selected_candidate"],
                    # Point the operator at the artifacts: the first-run
                    # walk showed the bare decision JSON left new users
                    # guessing where the report went.
                    "results": str(results_path),
                    "report": str(report_path),
                }
            )
        )
        if cancel.is_set() or result["decision"] == "cancelled":
            return 130
        if result["decision"] == "failed":
            return 2
        return 0 if result["decision"] == "compatible_on_fixture_set" else 2
    except KeyboardInterrupt:
        print("Interrupted before a complete report was saved.", file=sys.stderr)
        return 130
    except ValueError as exc:
        # ValueError text here is the deliberate sanitized vocabulary (fixed
        # error codes like "unsupported_model_type"); safe and useful to show.
        print(f"Operation failed [{exc}]. See docs/USAGE.md for this check.", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        # Backend failures use fixed "local_*" codes; show those, but not
        # arbitrary runtime text (see _backend_failure_message).
        print(_backend_failure_message(str(exc)), file=sys.stderr)
        return 1
    except (OSError, ImportError):
        # These may carry local paths or dependency text; keep them generic.
        print(
            "Operation failed. Check input paths, local model support, "
            "dependencies and output permissions.",
            file=sys.stderr,
        )
        return 1


class _StdoutClosed(SystemExit):
    """A closed pipe reported by the console's output stream."""


class _ConsoleStdout:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def write(self, text: str) -> int:
        try:
            return self._stream.write(text)
        except OSError as error:
            if platform_caps.is_closed_output_pipe(error):
                raise _StdoutClosed from None
            raise

    def flush(self) -> None:
        try:
            self._stream.flush()
        except OSError as error:
            if platform_caps.is_closed_output_pipe(error):
                raise _StdoutClosed from None
            raise


class _ConsoleStderr:
    """Stderr twin of _ConsoleStdout for a dead diagnostics pipe.

    A closed stderr must not rewrite the command's exit status:
    without this wrapper the buffered diagnostics fail CPython's
    shutdown flush and the process exits 120, outside the
    documented vocabulary. On a closed-pipe error the descriptor
    is redirected to the null device (so the shutdown flush is
    quiet) and later diagnostics are swallowed; the command's own
    status stands.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._dead = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def _discard(self) -> None:
        self._dead = True
        platform_caps.discard_closed_output(self._stream)

    def write(self, text: str) -> int:
        if self._dead:
            return len(text)
        try:
            return self._stream.write(text)
        except OSError as error:
            if platform_caps.is_closed_output_pipe(error):
                self._discard()
                return len(text)
            raise

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        if self._dead:
            return
        try:
            self._stream.flush()
        except OSError as error:
            if platform_caps.is_closed_output_pipe(error):
                self._discard()
                return
            raise


def console_main() -> int:
    """Run the process entry point and handle a closed output consumer.

    Returns
    -------
    int
        Normal command status. A closed stdout yields status one on Windows or
        platforms without SIGPIPE; on Unix the entry point restores SIGPIPE
        handling and signals the process, with the signal-derived status as
        fallback.
    """
    stream = sys.stdout
    if stream is None:
        return main()
    output = _ConsoleStdout(stream)
    err_stream = sys.stderr
    err_output = _ConsoleStderr(err_stream) if err_stream is not None else None
    err_context = (
        contextlib.redirect_stderr(err_output)
        if err_output is not None
        else contextlib.nullcontext()
    )
    try:
        with contextlib.redirect_stdout(output), err_context:
            try:
                status = main()
            except _StdoutClosed:
                raise
            except SystemExit:
                # argparse can exit after writing a small buffered message.
                output.flush()
                raise
            finally:
                if err_output is not None:
                    # Flush diagnostics on every exit path: a closed
                    # stderr pipe is discarded here, before the
                    # interpreter's shutdown flush could rewrite the
                    # exit status to 120.
                    with contextlib.suppress(OSError):
                        err_output.flush()
            output.flush()
            return status
    except _StdoutClosed:
        platform_caps.discard_closed_output(stream)
        if sys.platform == "win32" or not hasattr(signal, "SIGPIPE"):
            return 1
        # Preserve signal termination for Unix pipelines after cleanup.
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        if hasattr(signal, "pthread_sigmask"):
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGPIPE})
        signal.raise_signal(signal.SIGPIPE)
        return 128 + signal.SIGPIPE


if __name__ == "__main__":
    raise SystemExit(console_main())
