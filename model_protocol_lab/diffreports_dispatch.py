"""Cross-family dispatch for diff reports (cycle 247, SCC break).

The three functions that compose the diffreports core with its four
family modules live here so the core and the families form a DAG:
families import the core, this module imports both, and the facade
re-exports everything. Behavior is unchanged from the pre-split
lazy-import arrangement.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .core import AdmissionError
from .diffreports_core import (
    GATE_ENV_VAR,
    SECTION_DIFF_KEYS,
    _classify_gate,
    _compact,
    _decision_bound,
    _degrade_evidence_excluded,
    _diff_junit_suites,
    _diff_labeled_block,
    _display_id,
    _drift,
    _fixture_set_drift,
    _held_counts,
    _held_verdict,
    _payload_section,
    _render_junit,
    _render_labeled_block_summary,
    _resolve_gate_threshold,
    _search_accounting,
    _section_states,
    _stage_evidence,
    _verdicts_evaluable,
    _write_junit,
    load_results,
)
from .diffreports_forms import (
    _render_position_summary,
    diff_choiceaudit,
    diff_confidence,
    diff_dateline,
    diff_density,
    diff_field_order,
    diff_leading,
    diff_numform,
    diff_position,
    diff_precision,
    diff_rotation,
)
from .diffreports_probes import (
    _render_faketurn_summary,
    _render_hierarchy_summary,
    _render_prefill_summary,
    _render_structured_summary,
    _render_toolcall_summary,
    diff_aliasing,
    diff_distraction,
    diff_faketurn,
    diff_hierarchy,
    diff_history_frame,
    diff_instruction_distance,
    diff_multiturn,
    diff_needle,
    diff_placement,
    diff_prefill,
    diff_prune_sweep,
    diff_repetition,
    diff_structured,
    diff_toolcall,
)
from .diffreports_runlevel import (
    _render_ablation_summary,
    _render_answer_collision_summary,
    _render_batchinv_summary,
    _render_boundary_audit_summary,
    _render_cache_profile_summary,
    _render_contamination_summary,
    _render_deliforge_summary,
    _render_fewshot_summary,
    _render_frontier_summary,
    _render_healing_summary,
    _render_held_out_floor_summary,
    _render_negation_summary,
    _render_perturbation_summary,
    _render_refusals_summary,
    _render_robustness_summary,
    _render_stop_cause_summary,
    _render_synthhistory_summary,
    _render_template_robustness_summary,
    _render_transfer_summary,
    _render_verbosity_summary,
    diff_ablation,
    diff_answer_collision,
    diff_batchinv,
    diff_boundary_audit,
    diff_budgets,
    diff_cache_profile,
    diff_contamination,
    diff_deliforge,
    diff_fewshot,
    diff_frontiers,
    diff_held_out_floor,
    diff_negation,
    diff_perturbation,
    diff_portfolio,
    diff_refusals,
    diff_scorerlens,
    diff_selection_robustness,
    diff_serving_backends,
    diff_stop_cause,
    diff_synthhistory,
    diff_template_robustness,
    diff_token_healing,
    diff_transfer,
    diff_verbosity,
)
from .diffreports_text import (
    _render_ws_canonical_summary,
    diff_canonicalform,
    diff_compatibility_form,
    diff_confusable_skeleton,
    diff_enumeration_convention,
    diff_invisible_chars,
    diff_record_notation,
    diff_typographic_emphasis,
    diff_ws_canonical,
)
from .report_schema import supports_report_schema


def diff_reports(
    old: dict[str, Any],
    new: dict[str, Any],
    *,
    all_fixtures: bool = False,
    old_label: str = "old",
    new_label: str = "new",
) -> dict[str, Any]:
    """Compare two admitted results objects using their recorded evidence.

    Parameters
    ----------
    old
        Baseline results mapping accepted by the report reader.
    new
        Candidate results mapping accepted by the report reader.
    all_fixtures
        Include fixture rows whose outcomes agree across the two reports.
    old_label
        Display label for the baseline source.
    new_label
        Display label for the candidate source.

    Returns
    -------
    dict[str, Any]
        Derived decision, selection, configuration, and fixture changes,
        plus the available optional analyses. Results are deterministic and
        consume no model or network work.

    Raises
    ------
    ValueError
        A report declares an unsupported schema version.
    """
    if not supports_report_schema(old) or not supports_report_schema(new):
        raise AdmissionError("results_unsupported_schema_version")
    # A missing/non-string decision is not a crash: it is an
    # unbound decision axis (BH17-13), compared raw for change
    # purposes and never trusted for a verdict.
    old_decision = old.get("decision")
    new_decision = new.get("decision")
    old_winner = old.get("selected_candidate")
    new_winner = new.get("selected_candidate")
    # Normalize "" to None, matching _held_verdict (which treats a falsy
    # winner as absent): otherwise two winnerless runs disagree across axes.
    old_winner = old_winner if type(old_winner) is str and old_winner else None
    new_winner = new_winner if type(new_winner) is str and new_winner else None

    # Candidate verdict flips on search and held-out. Verdicts are
    # observation-bound and malformed/duplicated entries are
    # accounted as dropped (BH17-15/16); the stored decisions are
    # recomputed from the evidence before either can support an
    # identical verdict (BH17-13/14).
    old_search, old_planned, old_dropped, _old_duplicated = _search_accounting(old)
    new_search, new_planned, new_dropped, _new_duplicated = _search_accounting(new)
    decision_unbound = not (_decision_bound(old) and _decision_bound(new))
    verdicts_evaluable = _verdicts_evaluable(old) and _verdicts_evaluable(new)
    old_held_name, old_held = _held_verdict(old)
    new_held_name, new_held = _held_verdict(new)
    verdict_changes: list[dict[str, str]] = []
    for name in sorted(set(old_search) | set(new_search)):
        old_v = old_search.get(name, "absent")
        new_v = new_search.get(name, "absent")
        if old_v != new_v:
            verdict_changes.append(
                {"candidate": name, "stage": "search", "old": old_v, "new": new_v}
            )
    for name in sorted({n for n in (old_held_name, new_held_name) if n is not None}):
        old_v = old_held if name == old_held_name else "absent"
        new_v = new_held if name == new_held_name else "absent"
        if old_v != new_v:
            verdict_changes.append(
                {"candidate": name, "stage": "held_out", "old": old_v, "new": new_v}
            )
    changed_candidates = sorted({change["candidate"] for change in verdict_changes})

    # Per-fixture outcome diffs (evidence-gated).
    old_evidence: dict[str, dict[str, dict[str, str]]] = {}
    new_evidence: dict[str, dict[str, dict[str, str]]] = {}
    skipped: dict[str, int] = {"old": 0, "new": 0}
    evidence_present = {"old": False, "new": False}
    for stage in ("search", "held_out"):
        old_map, old_skip, old_ok = _stage_evidence(old, stage)
        new_map, new_skip, new_ok = _stage_evidence(new, stage)
        old_evidence[stage], new_evidence[stage] = old_map, new_map
        skipped["old"] += old_skip
        skipped["new"] += new_skip
        evidence_present["old"] = evidence_present["old"] or old_ok
        evidence_present["new"] = evidence_present["new"] or new_ok

    fixture_diffs: list[dict[str, str]] = []
    changed_fixture_diffs: list[dict[str, str]] = []
    if evidence_present["old"] and evidence_present["new"]:
        for stage in ("search", "held_out"):
            for name in sorted(set(old_evidence[stage]) | set(new_evidence[stage])):
                old_out = old_evidence[stage].get(name, {})
                new_out = new_evidence[stage].get(name, {})
                for fixture in sorted(set(old_out) | set(new_out)):
                    old_o = old_out.get(fixture, "absent")
                    new_o = new_out.get(fixture, "absent")
                    entry = {
                        "stage": stage,
                        "candidate": name,
                        "fixture": fixture,
                        "old": old_o,
                        "new": new_o,
                    }
                    if old_o != new_o:
                        changed_fixture_diffs.append(entry)
                    if all_fixtures or old_o != new_o:
                        fixture_diffs.append(entry)
    # Fixed ordering: (stage, candidate, fixture) is a total order over the
    # compared cells, so the output list order is deterministic regardless
    # of dict/set iteration.
    fixture_diffs.sort(key=lambda e: (e["stage"], e["candidate"], e["fixture"]))
    changed_fixture_diffs.sort(key=lambda e: (e["stage"], e["candidate"], e["fixture"]))
    flips = [
        entry
        for entry in changed_fixture_diffs
        if entry["old"] in ("pass", "fail") and entry["new"] in ("pass", "fail")
    ]

    config_drift = _drift(old, new)
    # Per-candidate planned-fixture counts: a "pass" verdict means "all
    # *planned* fixtures passed", so planned 2 vs 50 silently comparing
    # identical would be a lie of omission. Candidates present on only one
    # side already produce a verdict flip ("absent"), so this covers only
    # the both-sides intersection. Field order is fixed: after the
    # _drift() fields, sorted by candidate name, then the held-out
    # stage's counts for the common selected candidate (RR-09: the
    # held-out stage gets the same evidence-strength comparison).
    for name in sorted(set(old_planned) & set(new_planned)):
        if old_planned[name] != new_planned[name]:
            config_drift.append(
                {"field": f"planned:{name}", "old": old_planned[name], "new": new_planned[name]}
            )
    old_held_name_counts, old_held_counts = _held_counts(old)
    new_held_name_counts, new_held_counts = _held_counts(new)
    if old_held_name_counts is not None and old_held_name_counts == new_held_name_counts:
        for field in ("planned", "attempted"):
            if old_held_counts[field] != new_held_counts[field]:
                config_drift.append(
                    {
                        "field": f"held_out_{field}:{old_held_name_counts}",
                        "old": old_held_counts[field],
                        "new": new_held_counts[field],
                    }
                )
    if evidence_present["old"] and evidence_present["new"]:
        config_drift.extend(_fixture_set_drift(old_evidence, new_evidence))

    decision_changed = old_decision != new_decision
    winner_changed = old_winner != new_winner
    # Evidence-presence asymmetry feeds the identical verdict: when only one
    # side carries --include-evidence observations there is a whole axis
    # (per-fixture outcomes) that could not be compared, so the runs are
    # not "identical on every compared axis" -- and the summary line below
    # now names the axes that were actually compared instead of asserting a
    # totality that may not hold.
    evidence_asymmetric = evidence_present["old"] != evidence_present["new"]
    frontier_diff = diff_frontiers(old.get("budget_frontier"), new.get("budget_frontier"))
    frontier_asymmetric = frontier_diff["available"] not in ("both", "neither")
    held_out_floor_diff = diff_held_out_floor(
        old.get("held_out_budget_floor"), new.get("held_out_budget_floor")
    )
    held_out_floor_asymmetric = held_out_floor_diff["available"] not in (
        "both",
        "neither",
    )
    # The budget ledger differ takes the whole results dicts: its
    # recorded actuals are validated by recomputation from each side's
    # own observations before comparison (see diff_budgets).
    budget_diff = diff_budgets(old.get("budget"), new.get("budget"), old, new)
    budget_asymmetric = budget_diff["available"] not in ("both", "neither")
    boundary_audit_diff = diff_boundary_audit(old.get("boundary_audit"), new.get("boundary_audit"))
    boundary_audit_asymmetric = boundary_audit_diff["available"] not in (
        "both",
        "neither",
    )
    robustness_diff = diff_selection_robustness(
        old.get("selection_robustness"), new.get("selection_robustness")
    )
    robustness_asymmetric = robustness_diff["available"] not in (
        "both",
        "neither",
    )
    transfer_diff = diff_transfer(old.get("transfer"), new.get("transfer"))
    transfer_asymmetric = transfer_diff["available"] not in (
        "both",
        "neither",
    )
    contamination_diff = diff_contamination(old.get("contamination"), new.get("contamination"))
    contamination_asymmetric = contamination_diff["available"] not in (
        "both",
        "neither",
    )
    perturbation_diff = diff_perturbation(old.get("perturbation"), new.get("perturbation"))
    perturbation_asymmetric = perturbation_diff["available"] not in (
        "both",
        "neither",
    )
    healing_diff = diff_token_healing(old.get("token_healing"), new.get("token_healing"))
    healing_asymmetric = healing_diff["available"] not in (
        "both",
        "neither",
    )
    hierarchy_diff = diff_hierarchy(old.get("hierarchy"), new.get("hierarchy"))
    hierarchy_asymmetric = hierarchy_diff["available"] not in (
        "both",
        "neither",
    )
    prefill_diff = diff_prefill(old.get("prefill"), new.get("prefill"))
    prefill_asymmetric = prefill_diff["available"] not in (
        "both",
        "neither",
    )
    portfolio_diff = diff_portfolio(old.get("portfolio"), new.get("portfolio"))
    portfolio_asymmetric = portfolio_diff["available"] not in (
        "both",
        "neither",
    )
    synthhistory_diff = diff_synthhistory(old.get("synthhistory"), new.get("synthhistory"))
    synthhistory_asymmetric = synthhistory_diff["available"] not in (
        "both",
        "neither",
    )
    batchinv_diff = diff_batchinv(old.get("batch_invariance"), new.get("batch_invariance"))
    batchinv_asymmetric = batchinv_diff["available"] not in (
        "both",
        "neither",
    )
    position_diff = diff_position(old.get("position"), new.get("position"))
    position_asymmetric = position_diff["available"] not in (
        "both",
        "neither",
    )
    stopcause_diff = diff_stop_cause(old.get("stop_cause"), new.get("stop_cause"))
    stopcause_asymmetric = stopcause_diff["available"] not in (
        "both",
        "neither",
    )
    wscan_diff = diff_ws_canonical(old.get("ws_canonical"), new.get("ws_canonical"))
    wscan_asymmetric = wscan_diff["available"] not in (
        "both",
        "neither",
    )
    structured_diff = diff_structured(old.get("structured"), new.get("structured"))
    structured_asymmetric = structured_diff["available"] not in (
        "both",
        "neither",
    )
    deliforge_diff = diff_deliforge(old.get("deliforge"), new.get("deliforge"))
    deliforge_asymmetric = deliforge_diff["available"] not in (
        "both",
        "neither",
    )
    fewshot_diff = diff_fewshot(old.get("fewshot"), new.get("fewshot"))
    fewshot_asymmetric = fewshot_diff["available"] not in (
        "both",
        "neither",
    )
    faketurn_diff = diff_faketurn(old.get("faketurn"), new.get("faketurn"))
    faketurn_asymmetric = faketurn_diff["available"] not in (
        "both",
        "neither",
    )
    toolcall_diff = diff_toolcall(old.get("toolcall"), new.get("toolcall"))
    toolcall_asymmetric = toolcall_diff["available"] not in (
        "both",
        "neither",
    )
    verbosity_diff = diff_verbosity(old.get("verbosity"), new.get("verbosity"))
    refusals_diff = diff_refusals(old.get("refusals"), new.get("refusals"))
    scorerlens_diff = diff_scorerlens(old.get("scorerlens"), new.get("scorerlens"))
    aliasing_diff = diff_aliasing(old.get("aliasing"), new.get("aliasing"))
    repetition_diff = diff_repetition(old.get("repetition"), new.get("repetition"))
    distraction_diff = diff_distraction(old.get("distraction"), new.get("distraction"))
    leading_diff = diff_leading(old.get("leading"), new.get("leading"))
    numform_diff = diff_numform(old.get("numform"), new.get("numform"))
    numform_diff = _degrade_evidence_excluded(old, new, "numform", numform_diff)
    dateline_diff = diff_dateline(old.get("dateline"), new.get("dateline"))
    multiturn_diff = diff_multiturn(old.get("multiturn"), new.get("multiturn"))
    needle_diff = diff_needle(old.get("needle"), new.get("needle"))
    placement_diff = diff_placement(old.get("placement"), new.get("placement"))
    canonical_form_diff = diff_canonicalform(old.get("canonical_form"), new.get("canonical_form"))
    instruction_distance_diff = diff_instruction_distance(
        old.get("instruction_distance"), new.get("instruction_distance")
    )
    history_frame_diff = diff_history_frame(old.get("history_frame"), new.get("history_frame"))
    prune_sweep_diff = diff_prune_sweep(old.get("prune_sweep"), new.get("prune_sweep"))
    record_notation_diff = diff_record_notation(
        old.get("record_notation"), new.get("record_notation")
    )
    record_notation_diff = _degrade_evidence_excluded(
        old, new, "record_notation", record_notation_diff
    )
    invisible_chars_diff = diff_invisible_chars(
        old.get("invisible_chars"), new.get("invisible_chars")
    )
    invisible_chars_diff = _degrade_evidence_excluded(
        old, new, "invisible_chars", invisible_chars_diff
    )
    confusable_skeleton_diff = diff_confusable_skeleton(
        old.get("confusable_skeleton"), new.get("confusable_skeleton")
    )
    confusable_skeleton_diff = _degrade_evidence_excluded(
        old, new, "confusable_skeleton", confusable_skeleton_diff
    )
    compatibility_form_diff = diff_compatibility_form(
        old.get("compatibility_form"), new.get("compatibility_form")
    )
    compatibility_form_diff = _degrade_evidence_excluded(
        old, new, "compatibility_form", compatibility_form_diff
    )
    enumeration_convention_diff = diff_enumeration_convention(
        old.get("enumeration_convention"), new.get("enumeration_convention")
    )
    enumeration_convention_diff = _degrade_evidence_excluded(
        old, new, "enumeration_convention", enumeration_convention_diff
    )
    typographic_emphasis_diff = diff_typographic_emphasis(
        old.get("typographic_emphasis"), new.get("typographic_emphasis")
    )
    typographic_emphasis_diff = _degrade_evidence_excluded(
        old, new, "typographic_emphasis", typographic_emphasis_diff
    )
    choiceaudit_diff = diff_choiceaudit(old.get("choice_audit"), new.get("choice_audit"))
    precision_diff = diff_precision(old.get("precision"), new.get("precision"))
    confidence_diff = diff_confidence(old.get("confidence"), new.get("confidence"))
    rotation_diff = diff_rotation(old.get("rotation"), new.get("rotation"))
    density_diff = diff_density(old.get("density"), new.get("density"))
    field_order_diff = diff_field_order(old.get("field_order"), new.get("field_order"))
    cache_profile_diff = diff_cache_profile(old.get("cache_profile"), new.get("cache_profile"))
    template_robustness_diff = diff_template_robustness(
        old.get("template_robustness"), new.get("template_robustness")
    )
    ablation_diff = diff_ablation(old.get("ablation"), new.get("ablation"))
    # The labeled-block section is carried as data, by key (see
    # _payload_section); its diff and asymmetry live in these two maps
    # alongside the section-named locals of every other section.
    section_diffs: dict[str, dict[str, Any]] = {}
    section_asymmetric: dict[str, bool] = {}
    section_diffs["confidentiality"] = _diff_labeled_block(
        _payload_section(old, "confidentiality"),
        _payload_section(new, "confidentiality"),
    )
    answer_collision_diff = diff_answer_collision(
        old.get("answer_collision"), new.get("answer_collision")
    )
    serving_backends_diff = diff_serving_backends(
        old.get("serving_backends"), new.get("serving_backends")
    )
    serving_backends_diff = _degrade_evidence_excluded(
        old, new, "serving_backends", serving_backends_diff
    )
    negation_diff = diff_negation(old.get("negation"), new.get("negation"))
    negation_asymmetric = negation_diff["available"] not in (
        "both",
        "neither",
    )
    ablation_asymmetric = ablation_diff["available"] not in (
        "both",
        "neither",
    )
    section_asymmetric["confidentiality"] = _payload_section(section_diffs, "confidentiality")[
        "available"
    ] not in (
        "both",
        "neither",
    )
    answer_collision_asymmetric = answer_collision_diff["available"] not in (
        "both",
        "neither",
    )
    serving_backends_asymmetric = serving_backends_diff["available"] not in (
        "both",
        "neither",
    )
    verbosity_asymmetric = verbosity_diff["available"] not in (
        "both",
        "neither",
    )
    refusals_asymmetric = refusals_diff["available"] not in (
        "both",
        "neither",
    )
    scorerlens_asymmetric = scorerlens_diff["available"] not in (
        "both",
        "neither",
    )
    aliasing_asymmetric = aliasing_diff["available"] not in (
        "both",
        "neither",
    )
    repetition_asymmetric = repetition_diff["available"] not in (
        "both",
        "neither",
    )
    distraction_asymmetric = distraction_diff["available"] not in (
        "both",
        "neither",
    )
    leading_asymmetric = leading_diff["available"] not in (
        "both",
        "neither",
    )
    numform_asymmetric = numform_diff["available"] not in (
        "both",
        "neither",
    )
    dateline_asymmetric = dateline_diff["available"] not in (
        "both",
        "neither",
    )
    multiturn_asymmetric = multiturn_diff["available"] not in (
        "both",
        "neither",
    )
    needle_asymmetric = needle_diff["available"] not in (
        "both",
        "neither",
    )
    placement_asymmetric = placement_diff["available"] not in (
        "both",
        "neither",
    )
    canonical_form_asymmetric = canonical_form_diff["available"] not in (
        "both",
        "neither",
    )
    instruction_distance_asymmetric = instruction_distance_diff["available"] not in (
        "both",
        "neither",
    )
    history_frame_asymmetric = history_frame_diff["available"] not in (
        "both",
        "neither",
    )
    prune_sweep_asymmetric = prune_sweep_diff["available"] not in (
        "both",
        "neither",
    )
    record_notation_asymmetric = record_notation_diff["available"] not in (
        "both",
        "neither",
    )
    invisible_chars_asymmetric = invisible_chars_diff["available"] not in (
        "both",
        "neither",
    )
    confusable_skeleton_asymmetric = confusable_skeleton_diff["available"] not in (
        "both",
        "neither",
    )
    compatibility_form_asymmetric = compatibility_form_diff["available"] not in (
        "both",
        "neither",
    )
    enumeration_convention_asymmetric = enumeration_convention_diff["available"] not in (
        "both",
        "neither",
    )
    typographic_emphasis_asymmetric = typographic_emphasis_diff["available"] not in (
        "both",
        "neither",
    )
    choiceaudit_asymmetric = choiceaudit_diff["available"] not in (
        "both",
        "neither",
    )
    precision_asymmetric = precision_diff["available"] not in (
        "both",
        "neither",
    )
    confidence_asymmetric = confidence_diff["available"] not in (
        "both",
        "neither",
    )
    rotation_asymmetric = rotation_diff["available"] not in (
        "both",
        "neither",
    )
    density_asymmetric = density_diff["available"] not in (
        "both",
        "neither",
    )
    field_order_asymmetric = field_order_diff["available"] not in (
        "both",
        "neither",
    )
    cache_profile_asymmetric = cache_profile_diff["available"] not in (
        "both",
        "neither",
    )
    template_robustness_asymmetric = template_robustness_diff["available"] not in (
        "both",
        "neither",
    )
    # Section-state publication (RR-09): the map below carries the
    # same diff dicts the result dict publishes, keyed by diff key;
    # the census test pins its keys against the registry so a
    # section cannot join the result without joining the states.
    section_diffs_by_key = {
        "frontier": frontier_diff,
        "held_out_floor": held_out_floor_diff,
        "budget": budget_diff,
        "boundary_audit": boundary_audit_diff,
        "selection_robustness": robustness_diff,
        "transfer": transfer_diff,
        "contamination": contamination_diff,
        "perturbation": perturbation_diff,
        "token_healing": healing_diff,
        "hierarchy": hierarchy_diff,
        "prefill": prefill_diff,
        "portfolio": portfolio_diff,
        "synthhistory": synthhistory_diff,
        "batch_invariance": batchinv_diff,
        "position": position_diff,
        "stop_cause": stopcause_diff,
        "ws_canonical": wscan_diff,
        "structured": structured_diff,
        "deliforge": deliforge_diff,
        "fewshot": fewshot_diff,
        "faketurn": faketurn_diff,
        "toolcall": toolcall_diff,
        "verbosity": verbosity_diff,
        "refusals": refusals_diff,
        "scorerlens": scorerlens_diff,
        "aliasing": aliasing_diff,
        "repetition": repetition_diff,
        "distraction": distraction_diff,
        "leading": leading_diff,
        "numform": numform_diff,
        "dateline": dateline_diff,
        "multiturn": multiturn_diff,
        "needle": needle_diff,
        "placement": placement_diff,
        "canonical_form": canonical_form_diff,
        "instruction_distance": instruction_distance_diff,
        "history_frame": history_frame_diff,
        "prune_sweep": prune_sweep_diff,
        "record_notation": record_notation_diff,
        "invisible_chars": invisible_chars_diff,
        "confusable_skeleton": confusable_skeleton_diff,
        "compatibility_form": compatibility_form_diff,
        "enumeration_convention": enumeration_convention_diff,
        "typographic_emphasis": typographic_emphasis_diff,
        "choice_audit": choiceaudit_diff,
        "precision": precision_diff,
        "confidence": confidence_diff,
        "rotation": rotation_diff,
        "density": density_diff,
        "field_order": field_order_diff,
        "cache_profile": cache_profile_diff,
        "template_robustness": template_robustness_diff,
        "ablation": ablation_diff,
        "confidentiality": _payload_section(section_diffs, "confidentiality"),
        "answer_collision": answer_collision_diff,
        "serving_backends": serving_backends_diff,
        "negation": negation_diff,
    }
    section_states, unvalidated_drift_sections = _section_states(old, new, section_diffs_by_key)
    identical = (
        not decision_changed
        and not winner_changed
        and not verdict_changes
        and not changed_fixture_diffs
        and not config_drift
        and not evidence_asymmetric
        and not decision_unbound
        and verdicts_evaluable
        and old_dropped == 0
        and new_dropped == 0
        and not frontier_diff["changed"]
        and not frontier_asymmetric
        and not held_out_floor_diff["changed"]
        and not held_out_floor_asymmetric
        and not budget_diff["changed"]
        and not budget_asymmetric
        and not boundary_audit_diff["changed"]
        and not boundary_audit_asymmetric
        and not robustness_diff["changed"]
        and not robustness_asymmetric
        and not transfer_diff["changed"]
        and not transfer_asymmetric
        and not contamination_diff["changed"]
        and not contamination_asymmetric
        and not perturbation_diff["changed"]
        and not perturbation_asymmetric
        and not healing_diff["changed"]
        and not healing_asymmetric
        and not hierarchy_diff["changed"]
        and not hierarchy_asymmetric
        and not prefill_diff["changed"]
        and not prefill_asymmetric
        and not portfolio_diff["changed"]
        and not portfolio_asymmetric
        and not synthhistory_diff["changed"]
        and not synthhistory_asymmetric
        and not batchinv_diff["changed"]
        and not batchinv_asymmetric
        and not position_diff["changed"]
        and not position_asymmetric
        and not stopcause_diff["changed"]
        and not stopcause_asymmetric
        and not wscan_diff["changed"]
        and not wscan_asymmetric
        and not structured_diff["changed"]
        and not structured_asymmetric
        and not deliforge_diff["changed"]
        and not deliforge_asymmetric
        and not fewshot_diff["changed"]
        and not fewshot_asymmetric
        and not faketurn_diff["changed"]
        and not faketurn_asymmetric
        and not toolcall_diff["changed"]
        and not toolcall_asymmetric
        and not verbosity_diff["changed"]
        and not verbosity_asymmetric
        and not refusals_diff["changed"]
        and not refusals_asymmetric
        and not cache_profile_diff["changed"]
        and not cache_profile_asymmetric
        and not template_robustness_diff["changed"]
        and not template_robustness_asymmetric
        and not ablation_diff["changed"]
        and not ablation_asymmetric
        and not _payload_section(section_diffs, "confidentiality")["changed"]
        and not _payload_section(section_asymmetric, "confidentiality")
        and not answer_collision_diff["changed"]
        and not answer_collision_asymmetric
        and not serving_backends_diff["changed"]
        and not serving_backends_asymmetric
        and not negation_diff["changed"]
        and not negation_asymmetric
        and not scorerlens_diff["changed"]
        and not scorerlens_asymmetric
        and not aliasing_diff["changed"]
        and not aliasing_asymmetric
        and not repetition_diff["changed"]
        and not repetition_asymmetric
        and not distraction_diff["changed"]
        and not distraction_asymmetric
        and not leading_diff["changed"]
        and not leading_asymmetric
        and not numform_diff["changed"]
        and not numform_asymmetric
        and not dateline_diff["changed"]
        and not dateline_asymmetric
        and not multiturn_diff["changed"]
        and not multiturn_asymmetric
        and not needle_diff["changed"]
        and not needle_asymmetric
        and not placement_diff["changed"]
        and not placement_asymmetric
        and not canonical_form_diff["changed"]
        and not canonical_form_asymmetric
        and not instruction_distance_diff["changed"]
        and not instruction_distance_asymmetric
        and not history_frame_diff["changed"]
        and not history_frame_asymmetric
        and not prune_sweep_diff["changed"]
        and not prune_sweep_asymmetric
        and not record_notation_diff["changed"]
        and not record_notation_asymmetric
        and not invisible_chars_diff["changed"]
        and not invisible_chars_asymmetric
        and not confusable_skeleton_diff["changed"]
        and not confusable_skeleton_asymmetric
        and not compatibility_form_diff["changed"]
        and not compatibility_form_asymmetric
        and not enumeration_convention_diff["changed"]
        and not enumeration_convention_asymmetric
        and not typographic_emphasis_diff["changed"]
        and not typographic_emphasis_asymmetric
        and not choiceaudit_diff["changed"]
        and not choiceaudit_asymmetric
        and not precision_diff["changed"]
        and not precision_asymmetric
        and not confidence_diff["changed"]
        and not confidence_asymmetric
        and not rotation_diff["changed"]
        and not rotation_asymmetric
        and not density_diff["changed"]
        and not density_asymmetric
        and not field_order_diff["changed"]
        and not field_order_asymmetric
        and not unvalidated_drift_sections
    )
    summary = {
        "decision_changed": decision_changed,
        "winner_changed": winner_changed,
        "candidates_changed_status": len(changed_candidates),
        "fixtures_flipped": len(flips),
        "config_drift_warnings": len(config_drift),
        "evidence_asymmetric": evidence_asymmetric,
        "decision_unbound": decision_unbound,
        "verdicts_evaluable": verdicts_evaluable,
        "frontier_changed": frontier_diff["changed"],
        "frontier_asymmetric": frontier_asymmetric,
        "held_out_floor_changed": held_out_floor_diff["changed"],
        "held_out_floor_asymmetric": held_out_floor_asymmetric,
        "budget_changed": budget_diff["changed"],
        "budget_asymmetric": budget_asymmetric,
        "boundary_audit_changed": boundary_audit_diff["changed"],
        "boundary_audit_asymmetric": boundary_audit_asymmetric,
        "selection_robustness_changed": robustness_diff["changed"],
        "selection_robustness_asymmetric": robustness_asymmetric,
        "transfer_changed": transfer_diff["changed"],
        "transfer_asymmetric": transfer_asymmetric,
        "contamination_changed": contamination_diff["changed"],
        "contamination_asymmetric": contamination_asymmetric,
        "perturbation_changed": perturbation_diff["changed"],
        "perturbation_asymmetric": perturbation_asymmetric,
        "healing_changed": healing_diff["changed"],
        "healing_asymmetric": healing_asymmetric,
        "hierarchy_changed": hierarchy_diff["changed"],
        "hierarchy_asymmetric": hierarchy_asymmetric,
        "prefill_changed": prefill_diff["changed"],
        "prefill_asymmetric": prefill_asymmetric,
        "portfolio_changed": portfolio_diff["changed"],
        "portfolio_asymmetric": portfolio_asymmetric,
        "synthhistory_changed": synthhistory_diff["changed"],
        "synthhistory_asymmetric": synthhistory_asymmetric,
        "batch_invariance_changed": batchinv_diff["changed"],
        "batch_invariance_asymmetric": batchinv_asymmetric,
        "position_changed": position_diff["changed"],
        "position_asymmetric": position_asymmetric,
        "stop_cause_changed": stopcause_diff["changed"],
        "stop_cause_asymmetric": stopcause_asymmetric,
        "ws_canonical_changed": wscan_diff["changed"],
        "ws_canonical_asymmetric": wscan_asymmetric,
        "structured_changed": structured_diff["changed"],
        "structured_asymmetric": structured_asymmetric,
        "deliforge_changed": deliforge_diff["changed"],
        "deliforge_asymmetric": deliforge_asymmetric,
        "fewshot_changed": fewshot_diff["changed"],
        "fewshot_asymmetric": fewshot_asymmetric,
        "faketurn_changed": faketurn_diff["changed"],
        "faketurn_asymmetric": faketurn_asymmetric,
        "toolcall_changed": toolcall_diff["changed"],
        "toolcall_asymmetric": toolcall_asymmetric,
        "verbosity_changed": verbosity_diff["changed"],
        "verbosity_asymmetric": verbosity_asymmetric,
        "refusals_changed": refusals_diff["changed"],
        "refusals_asymmetric": refusals_asymmetric,
        "cache_profile_changed": cache_profile_diff["changed"],
        "cache_profile_asymmetric": cache_profile_asymmetric,
        "template_robustness_changed": template_robustness_diff["changed"],
        "template_robustness_asymmetric": template_robustness_asymmetric,
        "ablation_changed": ablation_diff["changed"],
        "ablation_asymmetric": ablation_asymmetric,
        "confidentiality_changed": _payload_section(section_diffs, "confidentiality")["changed"],
        "confidentiality_asymmetric": _payload_section(section_asymmetric, "confidentiality"),
        "answer_collision_changed": answer_collision_diff["changed"],
        "answer_collision_asymmetric": answer_collision_asymmetric,
        "serving_backends_changed": serving_backends_diff["changed"],
        "serving_backends_asymmetric": serving_backends_asymmetric,
        "negation_changed": negation_diff["changed"],
        "negation_asymmetric": negation_asymmetric,
        "scorerlens_changed": scorerlens_diff["changed"],
        "scorerlens_asymmetric": scorerlens_asymmetric,
        "aliasing_changed": aliasing_diff["changed"],
        "aliasing_asymmetric": aliasing_asymmetric,
        "repetition_changed": repetition_diff["changed"],
        "repetition_asymmetric": repetition_asymmetric,
        "distraction_changed": distraction_diff["changed"],
        "distraction_asymmetric": distraction_asymmetric,
        "leading_changed": leading_diff["changed"],
        "leading_asymmetric": leading_asymmetric,
        "numform_changed": numform_diff["changed"],
        "numform_asymmetric": numform_asymmetric,
        "dateline_changed": dateline_diff["changed"],
        "dateline_asymmetric": dateline_asymmetric,
        "multiturn_changed": multiturn_diff["changed"],
        "multiturn_asymmetric": multiturn_asymmetric,
        "needle_changed": needle_diff["changed"],
        "needle_asymmetric": needle_asymmetric,
        "placement_changed": placement_diff["changed"],
        "placement_asymmetric": placement_asymmetric,
        "canonical_form_changed": canonical_form_diff["changed"],
        "canonical_form_asymmetric": canonical_form_asymmetric,
        "instruction_distance_changed": instruction_distance_diff["changed"],
        "instruction_distance_asymmetric": instruction_distance_asymmetric,
        "history_frame_changed": history_frame_diff["changed"],
        "history_frame_asymmetric": history_frame_asymmetric,
        "prune_sweep_changed": prune_sweep_diff["changed"],
        "prune_sweep_asymmetric": prune_sweep_asymmetric,
        "record_notation_changed": record_notation_diff["changed"],
        "record_notation_asymmetric": record_notation_asymmetric,
        "invisible_chars_changed": invisible_chars_diff["changed"],
        "invisible_chars_asymmetric": invisible_chars_asymmetric,
        "confusable_skeleton_changed": confusable_skeleton_diff["changed"],
        "confusable_skeleton_asymmetric": confusable_skeleton_asymmetric,
        "compatibility_form_changed": compatibility_form_diff["changed"],
        "compatibility_form_asymmetric": compatibility_form_asymmetric,
        "enumeration_convention_changed": enumeration_convention_diff["changed"],
        "enumeration_convention_asymmetric": enumeration_convention_asymmetric,
        "typographic_emphasis_changed": typographic_emphasis_diff["changed"],
        "typographic_emphasis_asymmetric": typographic_emphasis_asymmetric,
        "choice_audit_changed": choiceaudit_diff["changed"],
        "choice_audit_asymmetric": choiceaudit_asymmetric,
        "precision_changed": precision_diff["changed"],
        "precision_asymmetric": precision_asymmetric,
        "confidence_changed": confidence_diff["changed"],
        "confidence_asymmetric": confidence_asymmetric,
        "rotation_changed": rotation_diff["changed"],
        "rotation_asymmetric": rotation_asymmetric,
        "density_changed": density_diff["changed"],
        "density_asymmetric": density_asymmetric,
        "field_order_changed": field_order_diff["changed"],
        "field_order_asymmetric": field_order_asymmetric,
        "identical": identical,
        "unvalidated_drift_sections": unvalidated_drift_sections,
    }
    return {
        "tool": "diff-reports",
        "old": {"source": old_label},
        "new": {"source": new_label},
        "decision": {"old": old_decision, "new": new_decision, "changed": decision_changed},
        "winner": {"old": old_winner, "new": new_winner, "changed": winner_changed},
        "frontier": frontier_diff,
        "held_out_floor": held_out_floor_diff,
        "budget": budget_diff,
        "boundary_audit": boundary_audit_diff,
        "selection_robustness": robustness_diff,
        "transfer": transfer_diff,
        "contamination": contamination_diff,
        "perturbation": perturbation_diff,
        "token_healing": healing_diff,
        "hierarchy": hierarchy_diff,
        "prefill": prefill_diff,
        "portfolio": portfolio_diff,
        "synthhistory": synthhistory_diff,
        "batch_invariance": batchinv_diff,
        "position": position_diff,
        "stop_cause": stopcause_diff,
        "ws_canonical": wscan_diff,
        "structured": structured_diff,
        "deliforge": deliforge_diff,
        "fewshot": fewshot_diff,
        "faketurn": faketurn_diff,
        "toolcall": toolcall_diff,
        "verbosity": verbosity_diff,
        "refusals": refusals_diff,
        "scorerlens": scorerlens_diff,
        "aliasing": aliasing_diff,
        "repetition": repetition_diff,
        "distraction": distraction_diff,
        "leading": leading_diff,
        "numform": numform_diff,
        "dateline": dateline_diff,
        "multiturn": multiturn_diff,
        "needle": needle_diff,
        "placement": placement_diff,
        "canonical_form": canonical_form_diff,
        "instruction_distance": instruction_distance_diff,
        "history_frame": history_frame_diff,
        "prune_sweep": prune_sweep_diff,
        "record_notation": record_notation_diff,
        "invisible_chars": invisible_chars_diff,
        "confusable_skeleton": confusable_skeleton_diff,
        "compatibility_form": compatibility_form_diff,
        "enumeration_convention": enumeration_convention_diff,
        "typographic_emphasis": typographic_emphasis_diff,
        "choice_audit": choiceaudit_diff,
        "precision": precision_diff,
        "confidence": confidence_diff,
        "rotation": rotation_diff,
        "density": density_diff,
        "field_order": field_order_diff,
        "cache_profile": cache_profile_diff,
        "template_robustness": template_robustness_diff,
        "ablation": ablation_diff,
        "confidentiality": _payload_section(section_diffs, "confidentiality"),
        "answer_collision": answer_collision_diff,
        "serving_backends": serving_backends_diff,
        "negation": negation_diff,
        "section_states": section_states,
        "config_drift": config_drift,
        "candidate_verdicts": verdict_changes,
        "evidence": {
            "old": evidence_present["old"],
            "new": evidence_present["new"],
            "skipped_observations": skipped,
            "dropped_entries": {"old": old_dropped, "new": new_dropped},
        },
        "fixture_diffs": fixture_diffs,
        "fixture_diffs_include_unchanged": all_fixtures,
        "summary": summary,
    }


def render_summary(diff: dict[str, Any]) -> str:
    """Render a derived report comparison as text.

    Parameters
    ----------
    diff
        Derived diff object containing the comparison evidence and statuses.

    Returns
    -------
    str
        Multiline comparison summary for the text output stream.
    """
    lines = [
        # Source labels arrive from the compared files' caller (CLI paths
        # by default) and decisions arrive from the compared files
        # themselves; both are sanitized like every other
        # operator-visible identifier.
        f"diff-reports: {_display_id(diff['old']['source'])} vs "
        f"{_display_id(diff['new']['source'])}",
    ]
    drift = diff["config_drift"]
    if drift:
        lines.append("WARNING: run configurations differ -- results may not be comparable:")
        for entry in drift:
            # The planned-drift field is built as f"planned:{name}" from a
            # raw candidate name in the compared files, so the field is
            # sanitized like every other operator-visible identifier. Fixed
            # fields (families, fixtures:search, ...) are unaffected by the
            # strip, so sanitizing at render covers every drift field type.
            lines.append(
                f"  - {_display_id(entry['field'])}: {_compact(entry['old'])} -> "
                f"{_compact(entry['new'])}"
            )
    decision = diff["decision"]
    lines.append(f"Decision: {_display_id(decision['old'])} -> {_display_id(decision['new'])}")
    winner = diff["winner"]
    old_w = winner["old"] if winner["old"] is not None else "(none)"
    new_w = winner["new"] if winner["new"] is not None else "(none)"
    lines.append(f"Winner: {_display_id(old_w)} -> {_display_id(new_w)}")
    lines.extend(_render_frontier_summary(diff["frontier"]))
    lines.extend(_render_held_out_floor_summary(diff["held_out_floor"]))
    lines.extend(_render_boundary_audit_summary(diff["boundary_audit"]))
    lines.extend(_render_robustness_summary(diff.get("selection_robustness")))
    lines.extend(_render_transfer_summary(diff.get("transfer")))
    lines.extend(_render_contamination_summary(diff.get("contamination")))
    lines.extend(_render_perturbation_summary(diff.get("perturbation")))
    lines.extend(_render_healing_summary(diff.get("token_healing")))
    lines.extend(_render_hierarchy_summary(diff.get("hierarchy")))
    lines.extend(_render_prefill_summary(diff.get("prefill")))
    lines.extend(_render_synthhistory_summary(diff.get("synthhistory")))
    lines.extend(_render_batchinv_summary(diff.get("batch_invariance")))
    lines.extend(_render_position_summary(diff.get("position")))
    lines.extend(_render_stop_cause_summary(diff.get("stop_cause")))
    lines.extend(_render_ws_canonical_summary(diff.get("ws_canonical")))
    lines.extend(_render_structured_summary(diff.get("structured")))
    lines.extend(_render_deliforge_summary(diff.get("deliforge")))
    lines.extend(_render_fewshot_summary(diff.get("fewshot")))
    lines.extend(_render_faketurn_summary(diff.get("faketurn")))
    lines.extend(_render_toolcall_summary(diff.get("toolcall")))
    lines.extend(_render_verbosity_summary(diff.get("verbosity")))
    lines.extend(_render_refusals_summary(diff.get("refusals")))
    lines.extend(_render_cache_profile_summary(diff.get("cache_profile")))
    lines.extend(_render_template_robustness_summary(diff.get("template_robustness")))
    lines.extend(_render_ablation_summary(diff.get("ablation")))
    lines.extend(_render_labeled_block_summary(_payload_section(diff, "confidentiality")))
    lines.extend(_render_answer_collision_summary(diff.get("answer_collision")))
    lines.extend(_render_negation_summary(diff.get("negation")))
    unvalidated = (diff.get("summary") or {}).get("unvalidated_drift_sections") or []
    if unvalidated:
        lines.append(
            "Unvalidated section drift (payloads differ but neither side "
            f"validates): {', '.join(_display_id(name) for name in unvalidated)}"
        )
    verdicts = diff["candidate_verdicts"]
    if verdicts:
        lines.append(f"Candidate verdict changes ({len(verdicts)}):")
        for change in verdicts:
            lines.append(
                f"  {change['stage']}/{_display_id(change['candidate'])}: "
                f"{change['old']} -> {change['new']}"
            )
    evidence = diff["evidence"]
    summary = diff["summary"]
    if evidence["old"] and evidence["new"]:
        diffs = diff["fixture_diffs"]
        changed = [d for d in diffs if d["old"] != d["new"]]
        lines.append(f"Fixture outcome diffs ({len(changed)} changed):")
        for entry in changed:
            lines.append(
                f"  {entry['stage']}/{_display_id(entry['candidate'])}/"
                f"{_display_id(entry['fixture'])}: {entry['old']} -> {entry['new']}"
            )
        if not changed:
            lines.append("  (none)")
    else:
        missing = [side for side in ("old", "new") if not evidence[side]]
        lines.append(
            "Per-fixture comparison unavailable: "
            + ", ".join(f"{side} run has no --include-evidence observations" for side in missing)
        )
    if summary["identical"]:
        axes = ["decision", "winner", "candidate verdicts", "configuration"]
        if evidence["old"] and evidence["new"]:
            axes.append("per-fixture evidence")
        if diff["frontier"]["available"] == "both":
            axes.append("token-budget frontier")
        if diff["held_out_floor"]["available"] == "both":
            axes.append("held-out budget floor")
        if diff["budget"]["available"] == "both":
            axes.append("run budget ledger")
        if diff["perturbation"]["available"] == "both":
            axes.append("fixture-perturbation robustness")
        if diff["token_healing"]["available"] == "both":
            axes.append("token-healing sensitivity")
        if diff["hierarchy"]["available"] == "both":
            axes.append("instruction-hierarchy adherence")
        if diff["prefill"]["available"] == "both":
            axes.append("assistant-prefill sensitivity")
        if diff["portfolio"]["available"] == "both":
            axes.append("protocol-portfolio gap")
        # Name every remaining compared section (BH17 lead): the
        # identical claim covers all of them, so the axis list must
        # not silently omit the ones without a bespoke label above.
        _axis_labels = {
            "boundary_audit": "prompt-boundary canonicality",
            "selection_robustness": "selection robustness",
            "ws_canonical": "whitespace canonicalization",
            "batch_invariance": "batch invariance",
            "stop_cause": "stop cause",
            "canonical_form": "canonical form",
            "instruction_distance": "instruction distance",
            "history_frame": "history frame",
            "prune_sweep": "prune sweep",
            "record_notation": "record notation",
            "invisible_chars": "invisible characters",
            "confusable_skeleton": "confusable skeleton",
            "compatibility_form": "compatibility form",
            "enumeration_convention": "enumeration convention",
            "typographic_emphasis": "typographic emphasis",
            "choice_audit": "choice audit",
            "field_order": "field order",
            "cache_profile": "cache profile",
            "template_robustness": "template robustness",
            "answer_collision": "answer collision",
            "serving_backends": "serving backends",
        }
        _named_axes = {
            "frontier",
            "held_out_floor",
            "budget",
            "perturbation",
            "token_healing",
            "hierarchy",
            "prefill",
            "portfolio",
        }
        for _diff_key in SECTION_DIFF_KEYS.values():
            if _diff_key in _named_axes:
                continue
            _section = diff.get(_diff_key)
            if type(_section) is dict and _section.get("available") == "both":
                axes.append(_axis_labels.get(_diff_key, _diff_key.replace("_", " ")))
        lines.append(
            "No differences: the two runs are identical on every compared axis "
            f"({', '.join(axes)})."
        )
    else:
        if summary.get("decision_unbound"):
            lines.append(
                "Decision axis unbound: a stored decision/winner does not "
                "recompute from the recorded evidence, so the decision "
                "comparison proves nothing."
            )
        dropped = evidence.get("dropped_entries") or {}
        if dropped.get("old") or dropped.get("new"):
            lines.append(
                "Dropped search entries (malformed or duplicated, not "
                f"compared): old {dropped.get('old', 0)}, new {dropped.get('new', 0)}."
            )
        if summary.get("verdicts_evaluable") is False:
            lines.append(
                "No evaluable candidate verdicts on at least one side: "
                "the comparison exercised no pass/fail denominator."
            )
        lines.append(
            "Summary: "
            f"decision {'CHANGED' if summary['decision_changed'] else 'unchanged'}, "
            f"winner {'CHANGED' if summary['winner_changed'] else 'unchanged'}, "
            f"frontier {'CHANGED' if summary['frontier_changed'] else 'unchanged'}, "
            f"{summary['candidates_changed_status']} candidate(s) changed verdict, "
            f"{summary['fixtures_flipped']} fixture(s) flipped, "
            f"{summary['config_drift_warnings']} config drift warning(s)."
        )
    return "\n".join(lines)


def _junit_refusal(junit_path: Any, input_paths: tuple[Any, ...]) -> str | None:
    """Why a junit path must not be written, or None when it may.

    BH17-19: a wrong-typed junit path is unwritable (the outputs
    still print first); a junit path resolving to one of the input
    files is refused outright so the comparison can never destroy
    its own evidence. Directory inputs resolve to their
    ``results.json`` member.
    """
    if junit_path is None:
        return None
    if not isinstance(junit_path, (str, Path)):
        return "junit_unwritable"
    target = Path(junit_path)
    for raw in input_paths:
        if not isinstance(raw, (str, Path)):
            continue
        candidate = Path(raw)
        if candidate.is_dir():
            candidate = candidate / "results.json"
        try:
            same = os.path.samefile(target, candidate)
        except (OSError, ValueError):
            # ValueError: NUL-bearing junit path; it cannot name an
            # input file, and _write_junit reports it unwritable.
            same = False
        if same:
            return "junit_overwrites_input"
    return None


def run_diff_reports(args: argparse.Namespace, _parser: argparse.ArgumentParser) -> int:
    """Read two reports and emit their derived comparison.

    Parameters
    ----------
    args
        Parsed result paths and options for fixture detail, regression gating,
        and optional JUnit output.
    _parser
        Root parser used to report incompatible command options.

    Returns
    -------
    int
        Zero after a successful comparison. Gate mode returns two for a
        regression or unavailable gate verdict. An unreadable report, invalid
        gate setting, or failed JUnit write returns one. A standalone
        threshold without gate mode is a usage error.

    Notes
    -----
    The JSON diff goes to stdout and the human summary to stderr. Both are
    built from the derived comparison. JUnit uses the same comparison and
    gate result.
    """
    # BH17-19: wrong-typed arguments stay inside the documented
    # vocabulary. A non-bool gate/all is a usage error (never
    # truthiness-coerced: gate="false" must not enable the gate).
    gate_mode = getattr(args, "gate", False)
    if type(gate_mode) is not bool:
        message = "--gate must be a boolean flag"
        if _parser is not None:
            _parser.error(message)
        print(f"diff-reports: {message}", file=sys.stderr)
        return 2
    all_fixtures = getattr(args, "all", False)
    if type(all_fixtures) is not bool:
        message = "--all must be a boolean flag"
        if _parser is not None:
            _parser.error(message)
        print(f"diff-reports: {message}", file=sys.stderr)
        return 2
    junit_path = getattr(args, "junit", None)
    if getattr(args, "max_regressions", None) is not None and not gate_mode:
        # A threshold the user set must never be silently ignored.
        message = "--max-regressions requires --gate"
        if _parser is not None:
            _parser.error(message)
        print(f"diff-reports: {message}", file=sys.stderr)
        return 2
    max_regressions = 0
    threshold_source = "default"
    if gate_mode:
        resolved = _resolve_gate_threshold(args, _parser)
        if resolved is None:
            print(
                f"diff-reports: {GATE_ENV_VAR} must be a non-negative integer",
                file=sys.stderr,
            )
            return 1
        max_regressions, threshold_source = resolved
    loaded: dict[str, dict[str, Any]] = {}
    old_path = getattr(args, "old_results", None)
    new_path = getattr(args, "new_results", None)
    for side, path in (("old", old_path), ("new", new_path)):
        if path is None:
            print(f"diff-reports: results_path_missing ({side} input)", file=sys.stderr)
            return 1
        try:
            loaded[side] = load_results(path)
        except ValueError as exc:
            # Fixed error vocabulary from load_results; safe to show and
            # never a traceback.
            print(f"diff-reports: {exc} ({side} input)", file=sys.stderr)
            return 1
    diff = diff_reports(
        loaded["old"],
        loaded["new"],
        all_fixtures=all_fixtures,
        old_label=str(old_path),
        new_label=str(new_path),
    )
    # Both outputs are fully built before either is emitted (RR-02):
    # a pair whose summary rendering failed after the JSON had been
    # printed left a valid JSON artifact next to a traceback and a
    # nonzero exit -- a partial-success artifact. Building first keeps
    # the command all-or-nothing.
    gate = _classify_gate(diff, max_regressions, threshold_source) if gate_mode else None
    printed = {**diff, "gate": gate} if gate is not None else diff
    diff_text = json.dumps(printed, indent=2, ensure_ascii=True, sort_keys=True)
    summary_text = render_summary(diff)
    junit_refusal = _junit_refusal(junit_path, (old_path, new_path))
    if junit_path is not None and (
        junit_refusal is not None
        or not _write_junit(junit_path, _render_junit(_diff_junit_suites(diff, gate)))
    ):
        # The comparison itself succeeded, so its outputs still print;
        # the unwritable JUnit path is an operational failure (exit 1)
        # and no partial XML file is left behind.
        print(diff_text)
        print(summary_text, file=sys.stderr)
        print(
            f"diff-reports: {junit_refusal or 'junit_unwritable'} ({junit_path})",
            file=sys.stderr,
        )
        return 1
    print(diff_text)
    print(summary_text, file=sys.stderr)
    if gate is not None and gate["verdict"] in ("regression", "unavailable"):
        return 2
    return 0
