"""Cross-family dispatch for reporting (cycle 247, SCC break).

The functions that compose the reporting core with its four family
modules live here so the core and the families form a DAG: families
import the core, this module imports both, and the facade re-exports
everything. Behavior is unchanged from the pre-split lazy-import
arrangement.
"""

import contextlib
import hashlib
import json
import os
from html import escape
from pathlib import Path
from typing import Any

from .core import InvalidInputError
from .reporting_core import (
    _CSP,
    _CSS,
    _DECISION_CLASS,
    _DECISION_HELP,
    _SCRIPT,
    _backend_divergence_section,
    _check_report_admission,
    _conformance_section,
    _decisive_section,
    _escape_text,
    _failure_diagnosis,
    _fsync_directory,
    _logprob_section,
    _marker_isolation_section,
    _outcome_grid_section,
    _public_view,
    _search_rows,
    _selection_margin_line,
    _short_fingerprint,
    _stop_matrix_section,
    _sweep_section,
    _taxonomy_note,
    _template_firewall_section,
    _toc,
    _token_depth_section,
    _token_overhead_section,
    _write_staged,
    attach_diagnostics,
    prepare_report_dir,
)
from .reporting_forms import (
    _choiceaudit_section,
    _confidence_section,
    _dateline_section,
    _density_section,
    _field_order_section,
    _leading_section,
    _numform_section,
    _position_section,
    _precision_section,
    _rotation_section,
)
from .reporting_probes import (
    _aliasing_section,
    _distraction_section,
    _faketurn_section,
    _hierarchy_section,
    _history_frame_section,
    _instruction_distance_section,
    _multiturn_section,
    _needle_section,
    _placement_section,
    _prefill_section,
    _prune_sweep_section,
    _repetition_section,
    _structured_section,
    _toolcall_section,
)
from .reporting_runlevel import (
    _ablation_section,
    _answer_collision_section,
    _batchinv_section,
    _boundary_audit_section,
    _cache_profile_section,
    _confidentiality_section,
    _contamination_line,
    _deliforge_section,
    _fewshot_section,
    _frontier_section,
    _held_out_section,
    _negation_section,
    _perturbation_section,
    _portfolio_section,
    _refusals_section,
    _scorerlens_section,
    _selection_robustness_section,
    _serving_backends_section,
    _stopcause_section,
    _synthhistory_section,
    _template_robustness_section,
    _token_healing_section,
    _transfer_section,
    _verbosity_section,
)
from .reporting_text import (
    _canonical_form_section,
    _compatibility_form_section,
    _confusable_skeleton_section,
    _enumeration_convention_section,
    _invisible_chars_section,
    _record_notation_section,
    _typographic_emphasis_section,
    _wscanonical_section,
)


def _config_section(result: dict[str, Any]) -> str:
    """Return the config section."""
    fingerprint = _short_fingerprint(result.get("backend_fingerprint"))
    # Per-candidate boundaries (Cycle 2): when every candidate was measured
    # with the same sequence the config shows one line, as before; when they
    # differ, each candidate's own boundary is listed explicitly.
    per_candidate: list[tuple[str, str]] = []
    for run in result.get("search") or []:
        if type(run) is not dict:
            continue
        name = (run.get("format") or {}).get("name", "?")
        ids = run.get("boundary_token_ids")
        per_candidate.append(
            (str(name), ", ".join(str(token) for token in ids) if type(ids) is list else "?")
        )
    distinct = {ids for _, ids in per_candidate}
    if len(distinct) == 1:
        boundary_items: tuple[tuple[str, str], ...] = (
            ("Boundary token IDs", next(iter(distinct))),
        )
    else:
        boundary_items = tuple((f"Boundary token IDs ({name})", ids) for name, ids in per_candidate)
    items = (
        ("Selection rule", str(result.get("selection_rule", ""))),
        ("Measurement", str(result.get("measurement", ""))),
        ("Seed", str(result.get("seed", ""))),
        ("Max new tokens", str(result.get("max_new_tokens", ""))),
        *boundary_items,
        ("Candidates", str(len(result.get("search") or []))),
        ("Fixture hygiene", _contamination_line(result.get("contamination"))),
        ("Backend fingerprint", fingerprint),
        ("Statistical confidence", str(result.get("statistical_confidence", ""))),
        ("Compute comparison", str(result.get("compute_comparison", ""))),
    )
    terms = "".join(
        "<dt>" + _escape_text(key) + "</dt><dd>" + _escape_text(value) + "</dd>"
        for key, value in items
    )
    return (
        '<section id="run-configuration"><h2>Run configuration</h2>'
        '<dl class="config">'
        + terms
        + "</dl>"
        + '<details name="config-details">'
        + '<summary>Full backend fingerprint</summary><p class="mono">'
        + _escape_text(str(result.get("backend_fingerprint", "")))
        + "</p></details></section>"
    )


def render_html(result: dict[str, Any]) -> str:
    """Render a self-contained HTML report with escaped report content.

    Parameters
    ----------
    result : dict[str, Any]
        Experiment output enriched with diagnostics, as returned by
        :func:`attach_diagnostics`.

    Returns
    -------
    str
        Complete HTML document with embedded styles and offline navigation.
    """
    decision = str(result.get("decision", ""))
    dclass = _DECISION_CLASS.get(decision, "neutral")
    dhelp = _DECISION_HELP.get(decision, "Unrecognized decision value.")
    taxonomy_note = _taxonomy_note(result)
    diagnosis = _failure_diagnosis(result)
    margin_line = _selection_margin_line(result)
    banner_help = (
        escape(dhelp)
        + ('</p><p class="decision-help">' + escape(taxonomy_note) if taxonomy_note else "")
        + ('</p><p class="decision-help">' + escape(diagnosis) if diagnosis else "")
        + ('</p><p class="decision-help">' + margin_line if margin_line else "")
    )
    config_html = _config_section(result)
    search_html = (
        '<section id="search-candidates"><h2>Search-stage candidates</h2>'
        '<div class="table-wrap">'
        '<table class="sortable">'
        "<caption>Candidate summary: exact answer plus explicit boundary pass "
        "rate across search fixtures.</caption>"
        '<thead><tr><th scope="col">Candidate</th>'
        '<th scope="col">Pass rate</th><th scope="col">Status</th>'
        '<th scope="col">Attempts</th><th scope="col">Boundary IDs</th>'
        '<th scope="col">Details</th>'
        "</tr></thead><tbody>" + _search_rows(result) + "</tbody></table></div></section>"
    )
    outcome_html = _outcome_grid_section(result)
    decisive_html = _decisive_section(result)
    overhead_html = _token_overhead_section(result)
    conformance_html = _conformance_section(result)
    stop_matrix_html = _stop_matrix_section(result)
    selection_robustness_html = _selection_robustness_section(result)
    divergence_html = _backend_divergence_section(result)
    frontier_html = _frontier_section(result)
    boundary_audit_html = _boundary_audit_section(result)
    marker_isolation_html = _marker_isolation_section(result)
    template_firewall_html = _template_firewall_section(result)
    transfer_html = _transfer_section(result)
    perturbation_html = _perturbation_section(result)
    healing_html = _token_healing_section(result)
    hierarchy_html = _hierarchy_section(result)
    prefill_html = _prefill_section(result)
    portfolio_html = _portfolio_section(result)
    synthhistory_html = _synthhistory_section(result)
    batchinv_html = _batchinv_section(result)
    position_html = _position_section(result)
    stopcause_html = _stopcause_section(result)
    wscanonical_html = _wscanonical_section(result)
    structured_html = _structured_section(result)
    deliforge_html = _deliforge_section(result)
    fewshot_html = _fewshot_section(result)
    faketurn_html = _faketurn_section(result)
    toolcall_html = _toolcall_section(result)
    verbosity_html = _verbosity_section(result)
    refusals_html = _refusals_section(result)
    scorerlens_html = _scorerlens_section(result)
    aliasing_html = _aliasing_section(result)
    repetition_html = _repetition_section(result)
    distraction_html = _distraction_section(result)
    leading_html = _leading_section(result)
    numform_html = _numform_section(result)
    dateline_html = _dateline_section(result)
    multiturn_html = _multiturn_section(result)
    needle_html = _needle_section(result)
    placement_html = _placement_section(result)
    canonical_form_html = _canonical_form_section(result)
    negation_html = _negation_section(result)
    instruction_distance_html = _instruction_distance_section(result)
    history_frame_html = _history_frame_section(result)
    prune_sweep_html = _prune_sweep_section(result)
    record_notation_html = _record_notation_section(result)
    invisible_chars_html = _invisible_chars_section(result)
    confusable_skeleton_html = _confusable_skeleton_section(result)
    compatibility_form_html = _compatibility_form_section(result)
    enumeration_convention_html = _enumeration_convention_section(result)
    typographic_emphasis_html = _typographic_emphasis_section(result)
    choiceaudit_html = _choiceaudit_section(result)
    precision_html = _precision_section(result)
    confidence_html = _confidence_section(result)
    rotation_html = _rotation_section(result)
    density_html = _density_section(result)
    field_order_html = _field_order_section(result)
    cache_profile_html = _cache_profile_section(result)
    confidentiality_html = _confidentiality_section(result)
    answer_collision_html = _answer_collision_section(result)
    serving_backends_html = _serving_backends_section(result)
    template_robustness_html = _template_robustness_section(result)
    ablation_html = _ablation_section(result)
    sweep_html = _sweep_section(result)
    token_depth_html = _token_depth_section(result)
    logprob_html = _logprob_section(result)
    held_out_html = _held_out_section(result)
    toc = _toc(
        [
            ("run-configuration", "Run configuration", config_html),
            ("search-candidates", "Search-stage candidates", search_html),
            ("per-fixture-outcomes", "Per-fixture outcomes", outcome_html),
            ("decisive-fixtures", "Decisive fixtures", decisive_html),
            ("token-overhead", "Token overhead", overhead_html),
            ("template-conformance", "Template conformance", conformance_html),
            ("stop-behavior-matrix", "Stop-behavior isolation matrix", stop_matrix_html),
            (
                "selection-robustness",
                "Selection robustness under stop semantics",
                selection_robustness_html,
            ),
            ("backend-divergence", "Backend divergence", divergence_html),
            ("token-budget-frontier", "Token-budget frontier", frontier_html),
            ("boundary-canonicality", "Prompt-boundary canonicality", boundary_audit_html),
            ("marker-isolation", "Chat-marker isolation", marker_isolation_html),
            ("template-firewall", "Template firewall", template_firewall_html),
            ("transfer", "Cross-checkpoint transfer", transfer_html),
            (
                "perturbation-robustness",
                "Fixture-perturbation robustness",
                perturbation_html,
            ),
            (
                "token-healing",
                "Token-healing selection sensitivity",
                healing_html,
            ),
            (
                "instruction-hierarchy",
                "Instruction-hierarchy adherence",
                hierarchy_html,
            ),
            (
                "prefill-sensitivity",
                "Assistant-prefill sensitivity",
                prefill_html,
            ),
            (
                "protocol-portfolio",
                "Protocol portfolio",
                portfolio_html,
            ),
            (
                "synthetic-history",
                "Synthetic-history selection stability",
                synthhistory_html,
            ),
            (
                "batch-invariance",
                "Batch-invariance audit",
                batchinv_html,
            ),
            (
                "position-sensitivity",
                "Position sensitivity",
                position_html,
            ),
            (
                "stop-cause",
                "Stop-cause termination audit",
                stopcause_html,
            ),
            (
                "whitespace-canonicalization",
                "Whitespace canonicalization",
                wscanonical_html,
            ),
            (
                "structured-adherence",
                "Structured-output adherence",
                structured_html,
            ),
            (
                "delimiter-authority",
                "Delimiter authority",
                deliforge_html,
            ),
            (
                "few-shot",
                "Few-shot \u00d7 template",
                fewshot_html,
            ),
            (
                "history-tampering",
                "Fake-turn history tampering",
                faketurn_html,
            ),
            (
                "tool-calls",
                "Prompt-only tool-call adherence",
                toolcall_html,
            ),
            (
                "verbosity",
                "Response verbosity profile",
                verbosity_html,
            ),
            (
                "refusals",
                "Suspected-refusal profile",
                refusals_html,
            ),
            (
                "scorerlens",
                "Scorer-lens regrade",
                scorerlens_html,
            ),
            (
                "aliasing",
                "Candidate aliasing audit",
                aliasing_html,
            ),
            (
                "repetition",
                "Prompt repetition",
                repetition_html,
            ),
            (
                "distraction",
                "Distractor dilution",
                distraction_html,
            ),
            (
                "leading",
                "Leading-claim caving",
                leading_html,
            ),
            (
                "numform",
                "Numeric surface form",
                numform_html,
            ),
            (
                "dateline",
                "Date-line sensitivity",
                dateline_html,
            ),
            (
                "multiturn",
                "Multi-turn drift",
                multiturn_html,
            ),
            (
                "needle",
                "Needle depth",
                needle_html,
            ),
            (
                "placement",
                "Question/payload placement",
                placement_html,
            ),
            (
                "canonical-form",
                "Canonical-form sensitivity (NFC vs NFD)",
                canonical_form_html,
            ),
            (
                "negation",
                "Antonym-negated definite-description discordance",
                negation_html,
            ),
            (
                "instruction-distance",
                "Instruction distance (directive-to-question separation)",
                instruction_distance_html,
            ),
            (
                "history-frame",
                "History frame (foreign framing of the prepended history)",
                history_frame_html,
            ),
            (
                "prune-sweep",
                "Prune sweep (seeded interior word loss from a frozen passage)",
                prune_sweep_html,
            ),
            (
                "record-notation",
                "Record notation (prose sentences vs canonical JSON)",
                record_notation_html,
            ),
            (
                "invisible-chars",
                "Invisible characters (frozen invisible-code-point insertion)",
                invisible_chars_html,
            ),
            (
                "confusable-skeleton",
                "Confusable skeleton (frozen UTS #39 skeleton-class substitution)",
                confusable_skeleton_html,
            ),
            (
                "compatibility-form",
                "Compatibility form (frozen UAX #15 compatibility-class substitution)",
                compatibility_form_html,
            ),
            (
                "enumeration-convention",
                "Enumeration convention (marker-system substitution on a frozen list)",
                enumeration_convention_html,
            ),
            (
                "typographic-emphasis",
                "Typographic emphasis (span treatment on a frozen fact carrier)",
                typographic_emphasis_html,
            ),
            (
                "choice-audit",
                "Choice-scoring audit (second opinion)",
                choiceaudit_html,
            ),
            (
                "precision",
                "Load precision (fp32 vs bf16)",
                precision_html,
            ),
            (
                "confidence",
                "Verbalized confidence",
                confidence_html,
            ),
            (
                "rotation",
                "Context rotation",
                rotation_html,
            ),
            (
                "density",
                "Instruction density",
                density_html,
            ),
            (
                "field_order",
                "Schema field order",
                field_order_html,
            ),
            (
                "cache-profile",
                "Prefix-cache sharability profile",
                cache_profile_html,
            ),
            (
                "confidentiality",
                "Labeled-block confidentiality",
                confidentiality_html,
            ),
            (
                "answer-collision",
                "Answer-collision audit",
                answer_collision_html,
            ),
            (
                "serving-backends",
                "Serving-stack measurement (exec-backends)",
                serving_backends_html,
            ),
            (
                "template-robustness",
                "Template surface-noise robustness",
                template_robustness_html,
            ),
            (
                "field-ablation",
                "Template field ablation",
                ablation_html,
            ),
            ("sensitivity-sweep", "Prompt-boundary sensitivity sweep", sweep_html),
            ("token-depth-sweep", "Token-depth sensitivity sweep", token_depth_html),
            ("logprob-diagnostic", "Log-likelihood diagnostic", logprob_html),
            ("held-out-stage", "Held-out stage", held_out_html),
        ]
    )
    return (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="' + _CSP + '">'
        "<title>Model Protocol Lab report</title>"
        "<style>" + _CSS + "</style>"
        "</head>"
        "<body><main>"
        "<header><h1>Model Protocol Lab</h1>"
        '<p class="subtitle">Exact-answer and explicit-boundary measurements '
        "on the supplied fixtures.</p></header>"
        + toc
        + '<section class="decision '
        + dclass
        + '" aria-label="Run decision">'
        '<div class="decision-label">Decision</div>'
        '<div class="decision-value">' + escape(decision) + "</div>"
        '<p class="decision-help">'
        + banner_help
        + "</p></section>"
        + config_html
        + search_html
        + outcome_html
        + decisive_html
        + overhead_html
        + conformance_html
        + stop_matrix_html
        + selection_robustness_html
        + divergence_html
        + frontier_html
        + boundary_audit_html
        + marker_isolation_html
        + template_firewall_html
        + transfer_html
        + perturbation_html
        + healing_html
        + hierarchy_html
        + prefill_html
        + portfolio_html
        + synthhistory_html
        + batchinv_html
        + position_html
        + stopcause_html
        + wscanonical_html
        + structured_html
        + deliforge_html
        + fewshot_html
        + faketurn_html
        + toolcall_html
        + verbosity_html
        + refusals_html
        + scorerlens_html
        + aliasing_html
        + repetition_html
        + distraction_html
        + leading_html
        + numform_html
        + dateline_html
        + multiturn_html
        + needle_html
        + placement_html
        + canonical_form_html
        + negation_html
        + instruction_distance_html
        + history_frame_html
        + prune_sweep_html
        + record_notation_html
        + invisible_chars_html
        + confusable_skeleton_html
        + compatibility_form_html
        + enumeration_convention_html
        + typographic_emphasis_html
        + choiceaudit_html
        + precision_html
        + confidence_html
        + rotation_html
        + density_html
        + field_order_html
        + cache_profile_html
        + confidentiality_html
        + answer_collision_html
        + serving_backends_html
        + template_robustness_html
        + ablation_html
        + sweep_html
        + token_depth_html
        + logprob_html
        + held_out_html
        + "<footer>"
        "<p>This report provides no confidence interval, universal "
        "compatibility guarantee, or equal-compute claim. Token counts are "
        "retained input/output counts, not equal-compute accounting.</p>"
        "<p>Raw prompts, answers and token traces are excluded from this HTML "
        "view.</p>"
        "</footer></main>"
        "<script>" + _SCRIPT + "</script>"
        "</body></html>"
    )


def save_report(
    result: dict[str, Any],
    directory: str | Path,
    *,
    include_evidence: bool = False,
    _allow_empty_existing: bool = False,
    _allow_progress_journal: bool = False,
) -> tuple[Path, Path]:
    """Render and publish a bound JSON and HTML report pair.

    Parameters
    ----------
    result : dict[str, Any]
        Experiment dict with the supported report schema and sections. The
        writer adds derived diagnostics to a copy.
    directory : str or Path
        Destination for ``results.json`` and ``report.html``. The default
        contract expects a fresh directory.
    include_evidence : bool, default False
        Include raw observations in the JSON export when true. The default
        projects the result to its public view.
    _allow_empty_existing : bool, default False
        Internal option for an empty directory already claimed by the CLI.
    _allow_progress_journal : bool, default False
        Internal option to admit a claimed directory with its recovery journal.

    Returns
    -------
    tuple[Path, Path]
        JSON path followed by HTML path. The writer stages and syncs files
        with mode ``0o600`` on POSIX, then renames HTML first. JSON commits
        the pair with the SHA-256 digest of the published HTML.

    Raises
    ------
    ValueError
        The input fails report admission or cannot be serialized as strict JSON.
    FileExistsError
        The destination already exists outside the admitted claim rules, or
        its leaf is a symlink.
    OSError
        Staging or publication failed. The writer attempts to remove partial output.
    """
    if not isinstance(directory, (str, Path)):
        # BH17-19: prepare_report_dir(123) raises TypeError,
        # outside save_report's documented vocabulary.
        raise InvalidInputError("report directory must be a path")
    if type(include_evidence) is not bool:
        raise InvalidInputError("include_evidence must be a boolean")
    _check_report_admission(result)
    # Automatic diagnostics: pure functions of the recorded search
    # outcomes, attached to a copy so the caller's dict is untouched. The
    # JSON keeps them (they are safe aggregates) while _public_view strips
    # the raw observations they were computed from.
    enriched = attach_diagnostics(result)
    public = _public_view(enriched, include_evidence)
    html_text = render_html(enriched)
    # The pair stamp binds the JSON to the exact HTML bytes about
    # to be published beside it; consumers verify it before
    # trusting the pair (diffreports.report_pair_incomplete).
    public["report_pair"] = {
        "html_sha256": hashlib.sha256(html_text.encode("utf-8")).hexdigest(),
        "complete": True,
    }
    json_text = json.dumps(public, ensure_ascii=True, allow_nan=False, indent=2)
    # Restrictive permissions: reports may contain sensitive evidence
    # (--include-evidence). The directory and files are readable only by the
    # invoking user, regardless of the process umask.
    target = prepare_report_dir(
        directory,
        _allow_empty_existing=_allow_empty_existing,
        _allow_progress_journal=_allow_progress_journal,
    )
    json_path, html_path = target / "results.json", target / "report.html"
    staged: list[Path] = []
    published: list[Path] = []
    try:
        for final_path, text in ((html_path, html_text), (json_path, json_text)):
            part_path = final_path.with_name(final_path.name + ".part")
            _write_staged(part_path, text)
            staged.append(part_path)
        # Publish HTML first and the stamped JSON last: the final
        # results.json is the commit point of the pair.
        for part_path, final_path in (
            (staged[0], html_path),
            (staged[1], json_path),
        ):
            os.replace(part_path, final_path)
            published.append(final_path)
        staged.clear()
        _fsync_directory(target)
    except BaseException:
        # A failed save never leaves a half-built report pair:
        # remove the staging files and any already-published
        # sibling, mirroring fixtures.write_fixture_file's
        # discipline.
        for done in (*staged, *published):
            with contextlib.suppress(OSError):
                os.unlink(done)
        raise
    return json_path, html_path
