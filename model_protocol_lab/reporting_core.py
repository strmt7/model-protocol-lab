"""Build local JSON evidence and self-contained HTML reports."""

import base64
import contextlib
import hashlib
import json
import math
import os
import re
from html import escape
from pathlib import Path
from typing import Any

from .core import InvalidInputError
from .report_schema import (
    MAX_DIVERGENCE_OBSERVATIONS,
    MAX_REPORT_DEPTH,
    exceeds_depth,
    invalid_forward_budget_field,
    supports_report_schema,
)

# Controls stripped before any payload text reaches the report:
# C0/C1, lone surrogates, and the bidi/format controls (BH17-11) --
# the same set the CLI and debug surfaces strip, so a candidate name
# cannot visually reorder the text around it.
_CONTROL_CHARS = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def _escape_text(value: Any) -> str:
    """HTML-escape a payload-derived string with controls stripped."""
    return escape(_CONTROL_CHARS.sub("", str(value)))


_SCRIPT = """/* Sortable tables (progressive enhancement): inert without JavaScript --
   the report is unchanged and fully readable; with it, <table class="sortable">
   header buttons sort rows by the data-sort key of each cell. */
(function () {
  if (!document.querySelectorAll) return;
  document.documentElement.classList.add("has-js");
  function key(cell) {
    if (!cell) return "";
    var k = cell.getAttribute("data-sort");
    return k === null ? cell.textContent.trim() : k;
  }
  function cmp(x, y) {
    var a = parseFloat(x), b = parseFloat(y);
    if (x !== "" && y !== "" && !isNaN(a) && !isNaN(b)) return a - b;
    return x < y ? -1 : x > y ? 1 : 0;
  }
  document.querySelectorAll("table.sortable").forEach(function (table) {
    var body = table.tBodies[0];
    if (!body) return;
    table.querySelectorAll("thead th").forEach(function (th, index) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-label", "Sort by " + th.textContent.trim());
      while (th.firstChild) button.appendChild(th.firstChild);
      th.appendChild(button);
      th.addEventListener("click", function () {
        var asc = th.getAttribute("aria-sort") !== "ascending";
        var rows = Array.prototype.slice.call(body.rows).sort(function (r, s) {
          return cmp(key(r.cells[index]), key(s.cells[index]));
        });
        if (!asc) rows.reverse();
        rows.forEach(function (r) { body.appendChild(r); });
        table.querySelectorAll("thead th").forEach(function (h) {
          h.removeAttribute("aria-sort");
        });
        th.setAttribute("aria-sort", asc ? "ascending" : "descending");
      });
    });
  });
})();
"""


_SCRIPT_SHA256 = base64.b64encode(hashlib.sha256(_SCRIPT.encode("utf-8")).digest()).decode("ascii")


_CSP = (
    "default-src 'none'; script-src 'sha256-"
    + _SCRIPT_SHA256
    + "'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
)


_CSS = (
    ":root{color-scheme:dark}"
    "*{box-sizing:border-box}"
    "body{font:16px/1.6 system-ui,-apple-system,'Segoe UI',sans-serif;"
    "max-width:1100px;margin:0 auto;padding:2rem 1.25rem;"
    "background:#0f172a;color:#f1f5f9}"
    "header h1{font-size:1.9rem;margin:0 0 .25rem}"
    ".subtitle{color:#a9bcd2;margin:0 0 2rem;max-width:75ch}"
    ".decision{border-radius:.75rem;padding:1.25rem 1.5rem;margin:0 0 2rem;"
    "border:1px solid #334155;border-left-width:.4rem}"
    ".decision.pass{border-left-color:#22c55e;background:#052e16}"
    ".decision.fail{border-left-color:#ef4444;background:#450a0a}"
    ".decision.neutral{border-left-color:#a9bcd2;background:#1e293b}"
    ".decision-label{font-size:.8rem;text-transform:uppercase;"
    "letter-spacing:.08em;color:#a9bcd2}"
    ".decision-value{font-size:1.6rem;font-weight:700;margin:.15rem 0 .5rem;"
    "overflow-wrap:anywhere}"
    ".decision-help{margin:0;color:#cbd5e1;max-width:70ch}"
    "section{margin:0 0 2.5rem}"
    "h2{font-size:1.25rem;margin:0 0 1rem;padding-bottom:.5rem;"
    "border-bottom:1px solid #334155}"
    "dl.config{display:grid;grid-template-columns:minmax(11rem,15rem) 1fr;"
    "gap:.4rem 1rem;margin:0}"
    "dl.config dt{color:#a9bcd2}"
    "dl.config dd{margin:0;font-variant-numeric:tabular-nums;"
    "overflow-wrap:anywhere}"
    ".table-wrap{overflow-x:auto;border-radius:.75rem;border:1px solid #334155}"
    "table{border-collapse:collapse;width:100%;background:#1e293b}"
    "caption{text-align:left;padding:.75rem 1rem;color:#a9bcd2;font-size:.9rem;"
    "background:#0f172a}"
    "th,td{padding:.8rem 1rem;text-align:left;border-top:1px solid #334155;"
    "vertical-align:middle}"
    "thead th{border-top:0;background:#0f172a;color:#a9bcd2;font-size:.8rem;"
    "text-transform:uppercase;letter-spacing:.06em;white-space:nowrap}"
    "tbody th{font-weight:600;overflow-wrap:anywhere}"
    ".badge{display:inline-block;padding:.2rem .7rem;border-radius:999px;"
    "font-size:.85rem;font-weight:600;color:#f8fafc;white-space:nowrap}"
    ".badge.pass{background:#166534}.badge.fail{background:#991b1b}"
    ".badge.neutral{background:#475569}"
    ".attribution{display:block;margin-top:.25rem;font-size:.85rem;color:#a9bcd2}"
    ".attribution code{font-family:ui-monospace,monospace;font-size:.8rem;"
    "color:#e2e8f0}"
    ".bar{display:inline-block;width:8rem;height:.6rem;border-radius:999px;"
    "background:#334155;vertical-align:middle;margin-right:.6rem;overflow:hidden}"
    ".bar-fill{display:block;height:100%;border-radius:999px}"
    ".bar-fill.pass{background:#22c55e}.bar-fill.fail{background:#ef4444}"
    ".bar-fill.neutral{background:#a9bcd2}"
    ".glyph-ok{color:#22c55e;font-weight:700}"
    ".glyph-bad{color:#ef4444;font-weight:700}"
    ".glyph-na{color:#a9bcd2}"
    ".spark{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
    "letter-spacing:.15em;white-space:nowrap}"
    ".rate-text{font-variant-numeric:tabular-nums;white-space:nowrap}"
    ".mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.85em;"
    "overflow-wrap:anywhere}"
    ".cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(10rem,1fr));"
    "gap:1rem;margin:0 0 1rem}"
    ".card{background:#1e293b;border:1px solid #334155;border-radius:.75rem;"
    "padding:1rem 1.25rem}"
    ".card .k{font-size:.8rem;color:#a9bcd2;text-transform:uppercase;"
    "letter-spacing:.06em}"
    ".card .v{font-size:1.4rem;font-weight:700;font-variant-numeric:tabular-nums;"
    "overflow-wrap:anywhere}"
    "details{margin-top:.4rem}"
    "summary{cursor:pointer;color:#a9bcd2}"
    "footer{color:#a9bcd2;font-size:.9rem;border-top:1px solid #334155;"
    "padding-top:1.5rem}"
    "footer p{max-width:75ch}"
    "@media (max-width:640px){body{padding:1.25rem .75rem}"
    "dl.config{grid-template-columns:1fr}}"
    "html.has-js table.sortable thead th{cursor:pointer}"
    "html.has-js table.sortable thead th:hover{text-decoration:underline}"
    "table.sortable thead th button{appearance:none;padding:0;border:0;background:none;"
    "color:inherit;font:inherit;letter-spacing:inherit;text-transform:inherit;"
    "text-align:inherit;cursor:pointer}"
    "table.sortable thead th button:focus-visible{outline:2px solid #38bdf8;outline-offset:2px}"
    'table.sortable thead th[aria-sort=ascending]::after{content:" \\25B2"}'
    'table.sortable thead th[aria-sort=descending]::after{content:" \\25BC"}'
    "nav.toc{background:#0f172a;"
    "border:1px solid #334155;border-radius:.75rem;padding:.75rem 1.25rem;margin:0 0 2rem}"
    "nav.toc ul{list-style:none;display:flex;flex-wrap:wrap;gap:.2rem 1.25rem;"
    "margin:0;padding:0}"
    "nav.toc a{color:#a9bcd2;font-size:.9rem}"
    "section{scroll-margin-top:1rem}"
    "section:target{outline:2px solid #38bdf8;outline-offset:.4rem;border-radius:.25rem}"
    ".spark-svg{display:block;max-width:100%;height:auto}"
    ".spark-svg rect{fill:#38bdf8}"
    ".frontier-svg{display:block;max-width:100%;height:auto}"
    ".chart-wrap{overflow-x:auto;border:1px solid #334155;border-radius:.75rem;"
    "padding:1rem;background:#0f172a;margin:0 0 1rem}"
    ".chart-note{color:#a9bcd2;font-size:.9rem;max-width:75ch}"
    "@media print{:root{color-scheme:light}"
    "body{background:#fff;color:#111;max-width:none}"
    ".decision{border:2px solid #111;background:#fff!important}"
    ".decision-help,.subtitle,footer,dl.config dt{color:#333}"
    "table{background:#fff}th,td{border-color:#999}thead th{background:#eee;color:#111}}"
)


_DECISION_CLASS = {
    "compatible_on_fixture_set": "pass",
    "ambiguous": "neutral",
    "no_candidate": "neutral",
    "held_out_failed": "fail",
    "cancelled": "neutral",
    "failed": "fail",
}


_DECISION_HELP = {
    "compatible_on_fixture_set": (
        "The sole search winner also passed the supplied held-out cases under "
        "this exact run configuration. This does not recover the model's "
        "training template or establish general compatibility."
    ),
    "ambiguous": (
        "More than one candidate passed every search fixture. The lab abstains "
        "instead of guessing; the held-out set was not used to break the tie."
    ),
    "no_candidate": (
        "No candidate passed every search fixture. The lab abstains; nothing "
        "was promoted to held-out evaluation."
    ),
    "held_out_failed": (
        "The search winner did not pass the held-out cases, so compatibility is not claimed."
    ),
    "cancelled": (
        "The run was cancelled before completion. Partial evidence is retained "
        "but cannot support a decision."
    ),
    "failed": (
        "The run failed before completion. Partial evidence is retained but "
        "cannot support a decision."
    ),
}


_FAILURE_GUIDANCE = {
    # Sanitized backend failure codes (fixed vocabulary) mapped to operator
    # guidance. Surfaced in the decision banner when a run fails, so the
    # cause is visible without --include-evidence.
    "context_limit_exceeded": (
        "Prompt tokens plus --max-new-tokens exceeded the checkpoint's "
        "declared context window. Retry with a smaller --max-new-tokens "
        "(the doctor suggestion sizes it to fit the fixtures)."
    ),
    "forward_position_cap_exceeded": (
        "The next model request exceeded this phase's remaining CPU forward positions. "
        "See the phase cap in results.json."
    ),
    "render_failed": ("A fixture prompt could not be rendered. Re-run doctor on the dataset."),
    "encode_failed": (
        "A rendered prompt could not be encoded with the checkpoint "
        "tokenizer. Re-run doctor against this checkpoint."
    ),
    "invalid_input_ids": (
        "The backend rejected the encoded prompt. Re-run doctor "
        "--boundary-ids against this checkpoint."
    ),
    "generate_failed": (
        "Generation failed inside the backend. Check --device and that the "
        "checkpoint assets are intact (re-run doctor)."
    ),
    "backend_reported_error": (
        "The backend reported an error during generation. Check --device and "
        "the checkpoint assets (re-run doctor)."
    ),
    "invalid_or_empty_input": (
        "The backend rejected the encoded prompt as empty or out of "
        "vocabulary. Re-run doctor against this checkpoint."
    ),
    "invalid_output_cap": (
        "The requested --max-new-tokens is outside the backend's accepted "
        "range. Use a value between 1 and 4096."
    ),
    "invalid_seed": "The requested --seed is outside the accepted range.",
    "invalid_cancellation_event": "Internal error: the cancellation event was invalid.",
}


def _failure_diagnosis(result: dict[str, Any]) -> str:
    """Actionable failure-cause line for the decision banner.

    Only for decision "failed": names the sanitized backend failure code(s)
    behind the failure with operator guidance. The codes are a fixed
    vocabulary, so this is safe in the default evidence-excluded report.
    """
    if str(result.get("decision", "")) != "failed":
        return ""
    codes: list[str] = []
    entries = result.get("search")
    if type(entries) is list:
        for entry in entries:
            summary = entry.get("summary") if type(entry) is dict else None
            code = summary.get("failure_code") if type(summary) is dict else None
            if type(code) is str and code and code not in codes:
                codes.append(code)
    held = result.get("held_out")
    if type(held) is dict:
        summary = held.get("summary")
        code = summary.get("failure_code") if type(summary) is dict else None
        if type(code) is str and code and code not in codes:
            codes.append(code)
    if not codes:
        return ""
    parts = []
    for code in codes:
        guidance = _FAILURE_GUIDANCE.get(code)
        if guidance is None:
            guidance = (
                "The backend reported this failure; re-run doctor and check the checkpoint assets."
            )
        parts.append(f"{code}: {guidance}")
    return "Failure diagnosis: " + " ".join(parts)


def _public_view(result: dict[str, Any], include_evidence: bool) -> dict[str, Any]:
    """Return the public view."""
    if exceeds_depth(result, MAX_REPORT_DEPTH):
        raise InvalidInputError("report payload nesting too deep")
    try:
        clean: dict[str, Any] = json.loads(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except RecursionError:
        # BH17-17: over-deep payloads exhaust the serializer stack;
        # refuse in the documented vocabulary, without echoing the
        # interpreter's message.
        raise InvalidInputError("report payload nesting too deep") from None
    except (TypeError, ValueError) as exc:
        # A core value JSON cannot serialize (or a nonfinite float
        # under allow_nan=False) is not a writable report envelope:
        # refuse it in save_report's documented vocabulary
        # (wave-10 L1), before anything is written.
        raise InvalidInputError(f"report payload is not JSON-serializable: {exc}") from exc
    if not include_evidence:
        # Shape-guarded like every other consumer of these core
        # values (wave-10 L1): a malformed ``search``/``held_out``
        # carries no observations to strip, never a crash.
        search = clean.get("search")
        if type(search) is list:
            for run in search:
                if type(run) is dict:
                    run.pop("observations", None)
        held_out = clean.get("held_out")
        if type(held_out) is dict:
            held_out.pop("observations", None)
        _strip_raw_diagnostics(clean)
    clean["raw_evidence_included"] = include_evidence
    return clean


_WITHHELD_DIAGNOSTIC_DETAIL = "[withheld without --include-evidence]"


_ANSWER_TEXT_SECTIONS = (
    "prune_sweep",
    "record_notation",
    "invisible_chars",
    "confusable_skeleton",
    "compatibility_form",
    "enumeration_convention",
    "typographic_emphasis",
    "numform",
)


_SERVING_CONFIG_ALLOWLIST = frozenset(
    {
        "protocol",
        "stack",
        "build_info",
        "total_slots",
        "model_path_digest",
        "checkpoint_sha256",
        "declared_eos_ids",
        "generation_settings_digest",
        "posture",
        "cache_probe",
        "tier_a",
        # The vLLM arm's closed key set (W6 Step 10): every added
        # key is digest/scalar-only by construction — version
        # strings, a module digest, the platform pair, the six
        # pinned environment values, the engine's scalar read-backs,
        # a digest of the engine's default sampling parameters, the
        # detokenizer variant name, the Tier-A tuple, and the abort
        # probe's scalars. Keys carrying raw paths or URLs are
        # excluded by the adapter's closed-set ruling itself, not
        # by this projection.
        "vllm_version",
        "torch_version",
        "transformers_version",
        "vllm_module_digest",
        "platform",
        "env",
        "engine",
        "default_sampling_params_digest",
        "detokenizer_variant",
        "tier_a_vllm",
        "abort_probe",
    }
)


def _strip_answer_text(section: dict[str, Any]) -> None:
    """Remove ``answer_text`` from a section's records.

    The field sits on the record itself (numform) or on the
    per-arm cells of each record (the other instrument
    sections); both shapes are walked, plus any section-level
    record list. Aggregates and digests stay: they carry no raw
    text.
    """

    def _from_record(record: Any) -> None:
        if type(record) is not dict:
            return
        record.pop("answer_text", None)
        cells = record.get("cells")
        if type(cells) is dict:
            for cell in cells.values():
                if type(cell) is dict:
                    cell.pop("answer_text", None)

    records = section.get("records")
    if type(records) is list:
        for record in records:
            _from_record(record)
    candidates = section.get("candidates")
    if type(candidates) is dict:
        for entry in candidates.values():
            if type(entry) is not dict:
                continue
            entry_records = entry.get("records")
            if type(entry_records) is list:
                for record in entry_records:
                    _from_record(record)


def _strip_raw_diagnostics(clean: dict[str, Any]) -> None:
    """Remove raw-evidence carriers from an evidence-excluded public view.

    ``observations`` (stripped by the caller) are not the only place raw
    content hides in a result dict:

    - ``template_conformance`` records, per divergent segment, the token-ID
      subsequences of the rendered prompt (``hand_ids``/``template_ids``) --
      decoding them reconstructs the prompt text;
    - ``backend_divergences`` embeds the decoded stop text (the expected
      answer) in ``stop_texts``/``stop_text``, and raw generated text in the
      free-text ``detail`` of kept-vs-stripped findings;
    - ``transfer`` checkpoints carry the operator-supplied filesystem
      ``path`` of each checkpoint;
    - ``serving_backends`` records carry the exact prompt/returned
      token-ID streams, and its identity ``config`` is backend-reported
      free-form data, reduced here to an allowlist;
    - the instrument sections in ``_ANSWER_TEXT_SECTIONS`` carry the raw
      decoded answer in each record's ``answer_text``.

    None of these may reach the public JSON without ``--include-evidence``.
    Spans, counts, classes and severities stay: they carry no raw content.
    The evidence-included path is untouched.
    """
    conformance = clean.get("template_conformance")
    if type(conformance) is dict:
        diffs = conformance.get("diffs")
        if type(diffs) is list:
            for entry in diffs:
                if type(entry) is not dict:
                    continue
                segments = entry.get("diff")
                if type(segments) is list:
                    for segment in segments:
                        if type(segment) is not dict:
                            continue
                        segment.pop("hand_ids", None)
                        segment.pop("template_ids", None)
    divergences = clean.get("backend_divergences")
    if type(divergences) is dict:
        divergences.pop("stop_texts", None)
        per_fixture = divergences.get("per_fixture")
        if type(per_fixture) is list:
            for entry in per_fixture:
                if type(entry) is not dict:
                    continue
                findings = entry.get("divergences")
                if type(findings) is list:
                    for finding in findings:
                        if type(finding) is not dict:
                            continue
                        finding.pop("stop_text", None)
                        if "detail" in finding:
                            finding["detail"] = _WITHHELD_DIAGNOSTIC_DETAIL
    transfer = clean.get("transfer")
    if type(transfer) is dict:
        checkpoints = transfer.get("checkpoints")
        if type(checkpoints) is list:
            for checkpoint in checkpoints:
                if type(checkpoint) is dict:
                    checkpoint.pop("path", None)
    serving = clean.get("serving_backends")
    if type(serving) is dict:
        records = serving.get("records")
        if type(records) is list:
            for record in records:
                if type(record) is dict:
                    record.pop("prompt_ids", None)
                    record.pop("returned_ids", None)
        identity = serving.get("identity")
        if type(identity) is dict:
            config = identity.get("config")
            if type(config) is dict:
                identity["config"] = {
                    key: value for key, value in config.items() if key in _SERVING_CONFIG_ALLOWLIST
                }
    for key in _ANSWER_TEXT_SECTIONS:
        section = clean.get(key)
        if type(section) is dict:
            _strip_answer_text(section)


def _short_fingerprint(value: object) -> str:
    """Return the short fingerprint."""
    text = value if type(value) is str else ""
    short = text[:19]
    return short + "\u2026" if len(text) > 19 else short


def _sort_key(value: Any) -> str:
    """Lexicographic data-sort key for a sortable table cell.

    Ints and floats are emitted plain so the inline sorter compares them
    numerically; anything else sorts as text. The "?" placeholder used for
    missing values sorts as empty.
    """
    if type(value) is int or type(value) is float:
        return str(value)
    text = str(value)
    return "" if text == "?" else text


def _toc(entries: list[tuple[str, str, str]]) -> str:
    """Sticky table of contents linking to the sections actually rendered.

    Each entry is (anchor, title, section HTML); entries whose section
    rendered empty are skipped, so the TOC never points at a missing id.
    Anchors and titles are fixed literals, never model-derived text.
    """
    items = "".join(
        '<li><a href="#' + anchor + '">' + title + "</a></li>"
        for anchor, title, html in entries
        if html
    )
    if not items:
        return ""
    return '<nav class="toc" aria-label="Report sections"><ul>' + items + "</ul></nav>"


def _taxonomy_note(result: dict[str, Any]) -> str:
    """One-line failure-taxonomy citation for the decision banner."""
    taxonomy = result.get("failure_taxonomy")
    if type(taxonomy) is not dict:
        return ""
    if str(result.get("decision", "")) == "compatible_on_fixture_set":
        return ""
    totals: dict[str, int] = {}
    per_candidate = taxonomy.get("per_candidate")
    if type(per_candidate) is dict:
        for counts in per_candidate.values():
            if type(counts) is not dict:
                continue
            for mode, count in counts.items():
                if type(count) is int and count > 0:
                    totals[str(mode)] = totals.get(str(mode), 0) + count
    held_out = taxonomy.get("held_out")
    if type(held_out) is dict:
        for mode, count in held_out.items():
            if type(count) is int and count > 0:
                totals[str(mode)] = totals.get(str(mode), 0) + count
    if not totals:
        if str(result.get("decision", "")) in ("cancelled", "failed"):
            return (
                "Failure-mode taxonomy: the run did not complete, so there "
                "are no observations to classify."
            )
        return "Failure-mode taxonomy: no failing observations recorded."
    parts = ", ".join(f"{mode} \u00d7{totals[mode]}" for mode in sorted(totals))
    return f"Failure-mode taxonomy: {parts}."


def _conformance_section(result: dict[str, Any]) -> str:
    # Every payload-derived value below goes through _escape_text
    # (C0/C1 strip before escaping), like the other main paths: before
    # cycle 202 this section used bare escape() and let ESC/NUL/BEL
    # bytes from payload strings reach report.html verbatim — the
    # exact class oversight S-14 removed elsewhere.
    """Return the conformance section."""
    conformance = result.get("template_conformance")
    if type(conformance) is not dict:
        return ""
    status = conformance.get("status")
    if status == "no_template_declared":
        body = (
            "<p>No chat template is declared in the checkpoint's "
            "tokenizer_config.json, so hand-rendered hypotheses could not be "
            "checked against the template's own rendering.</p>"
        )
    elif status != "ok":
        body = (
            "<p>Template-conformance check unavailable: "
            + _escape_text(conformance.get("detail", ""))
            + ".</p>"
        )
    else:
        rows = []
        diffs = conformance.get("diffs")
        for entry in diffs if type(diffs) is list else ():
            if type(entry) is not dict:
                continue
            if entry.get("status") != "ok":
                cell = '<span class="badge neutral">unavailable</span>'
                diff_key = "unavailable"
            else:
                segments_raw = entry.get("diff")
                segments = segments_raw if type(segments_raw) is list else []
                if not segments:
                    cell = '<span class="badge pass">identical</span>'
                    diff_key = "identical"
                else:
                    detail_items = []
                    for segment in segments:
                        if type(segment) is not dict:
                            continue
                        # Spans only: the token-ID subsequences would
                        # reconstruct the rendered prompt, so they are never
                        # embedded in this HTML view (see docs/USAGE.md).
                        detail_items.append(
                            "hand "
                            + _escape_text(segment.get("hand_span"))
                            + " \u2194 template "
                            + _escape_text(segment.get("template_span"))
                        )
                    cell = (
                        '<span class="badge fail">'
                        + escape(f"{len(segments)} divergent segment(s)")
                        + "</span>"
                        + '<details name="conformance-details">'
                        + '<summary class="mono">segments</summary>'
                        '<p class="mono">' + "<br>".join(detail_items) + "</p></details>"
                    )
                    diff_key = "divergent"
            rows.append(
                '<tr><th scope="row" data-sort="'
                + _escape_text(entry.get("format", "?"))
                + '">'
                + _escape_text(entry.get("format", "?"))
                + '</th><td data-sort="'
                + _escape_text(entry.get("fixture", "?"))
                + '">'
                + _escape_text(entry.get("fixture", "?"))
                + '</td><td data-sort="'
                + _escape_text(_sort_key(entry.get("hand_tokens")))
                + '">'
                + _escape_text(entry.get("hand_tokens", "?"))
                + '</td><td data-sort="'
                + _escape_text(_sort_key(entry.get("template_tokens")))
                + '">'
                + _escape_text(entry.get("template_tokens", "?"))
                + '</td><td data-sort="'
                + diff_key
                + '">'
                + cell
                + "</td></tr>"
            )
        if not rows:
            body = "<p>No format/fixture pairs were checked.</p>"
        else:
            body = (
                '<div class="table-wrap"><table class="sortable">'
                "<caption>Hand-rendered hypothesis vs the checkpoint tokenizer's "
                "own chat-template rendering, compared as exact token-ID "
                "sequences.</caption>"
                '<thead><tr><th scope="col">Candidate</th><th scope="col">Fixture</th>'
                '<th scope="col">Hand tokens</th><th scope="col">Template tokens</th>'
                '<th scope="col">Diff</th></tr></thead><tbody>'
                + "".join(rows)
                + "</tbody></table></div>"
            )
    return (
        '<section id="template-conformance"><h2>Template conformance</h2>'
        + body
        + "<p>Each hand-rendered "
        'hypothesis is encoded with <span class="mono">add_special_tokens=False</span> '
        "and compared token-ID by token-ID against the checkpoint's own "
        '<span class="mono">apply_chat_template</span> output for the same '
        "messages. A divergent segment lists the positions that differ -- the "
        "token-ID subsequences themselves are withheld from this HTML view; "
        "an identical rendering reports an empty "
        "diff.</p></section>"
    )


def _matrix_cell_html(cell: dict[str, Any] | None) -> str:
    """Return the matrix cell html."""
    if type(cell) is not dict or not cell.get("available"):
        detail = cell.get("detail", "unavailable") if type(cell) is dict else "unavailable"
        return '<span class="badge neutral">n/a</span> ' + escape(f"({detail})")
    color = "pass" if cell.get("pass") else "fail"
    label = "pass" if cell.get("pass") else "fail"
    fired = " \u00b7 stop fired" if cell.get("fired") else ""
    return (
        '<span class="badge ' + color + '">' + label + "</span>"
        '<span class="mono">' + escape(fired) + "</span>"
    )


def _stop_matrix_section(result: dict[str, Any]) -> str:
    """Return the stop matrix section."""
    matrix = result.get("stop_matrix")
    if type(matrix) is not dict:
        return ""
    semantics = matrix.get("semantics")
    if type(semantics) is not list or not semantics:
        return ""
    semantic_ids = [s.get("id") for s in semantics if type(s) is dict and type(s.get("id")) is str]
    other_semantics = [s for s in semantics if type(s) is dict and s.get("id") != "native"]
    header = "".join(
        '<th scope="col">' + escape(str(s.get("label", s.get("id", "?")))) + "</th>"
        for s in other_semantics
    )

    def stage_table(stage: str, rows: object) -> str:
        """Return the stage table."""
        body_rows = []
        if type(rows) is list:
            for row in rows:
                if type(row) is not dict:
                    continue
                native = row.get("native_pass")
                native_cell = (
                    '<span class="badge pass">pass</span>'
                    if native
                    else '<span class="badge fail">fail</span>'
                )
                cells = row.get("cells") or {}
                flips_raw = row.get("flips")
                flips = flips_raw if type(flips_raw) is list else []
                flip_note = (
                    '<span class="mono">' + escape(", ".join(str(f) for f in flips)) + "</span>"
                    if type(flips) is list and flips
                    else '<span class="mono">\u2014</span>'
                )
                body_rows.append(
                    '<tr><th scope="row">'
                    + escape(str(row.get("fixture", "?")))
                    + "</th><td>"
                    + native_cell
                    + "</td>"
                    + "".join(
                        "<td>"
                        + _matrix_cell_html(cells.get(sid) if type(cells) is dict else None)
                        + "</td>"
                        for sid in semantic_ids
                        if sid != "native"
                    )
                    + "<td>"
                    + flip_note
                    + "</td></tr>"
                )
        if not body_rows:
            return "<p>No rows for this stage.</p>"
        return (
            '<div class="table-wrap"><table>'
            + f"<caption>Stop-behavior isolation matrix, {escape(stage)} stage.</caption>"
            '<thead><tr><th scope="col">Fixture</th><th scope="col">Native (lab)</th>'
            + header
            + '<th scope="col">Flips vs native</th></tr></thead><tbody>'
            + "".join(body_rows)
            + "</tbody></table></div>"
        )

    legend = "".join(
        "<dt>"
        + escape(str(s.get("label", s.get("id", "?"))))
        + "</dt><dd>"
        + escape(str(s.get("description", "")))
        + "</dd>"
        for s in semantics
        if type(s) is dict
    )
    sections = ""
    for stage in ("search", "held_out"):
        rows = matrix.get(stage)
        if rows is None:
            continue
        sections += f"<h3>{escape(stage.replace('_', ' ').title())} stage</h3>" + stage_table(
            stage, rows
        )
    return (
        '<section id="stop-behavior-matrix"><h2>Stop-behavior isolation matrix</h2>'
        "<p>The frozen winner's recorded outputs, re-measured under emulated "
        "competitor stop semantics. Each cell recomputes the lab's pass rule "
        "(exact answer and token-ID boundary) on the output as truncated by "
        "that semantic; a flip means the semantic would have changed the "
        "verdict. Emulations are post-hoc truncations of the greedy "
        "N-token outputs.</p>" + sections + '<dl class="config">' + legend + "</dl></section>"
    )


def _backend_divergence_section(result: dict[str, Any]) -> str:
    """Backend stop-semantics divergence section.

    Renders ``result["backend_divergences"]`` (built by
    ``diffbackends.divergence_section_data`` from the winner's recorded
    observations): the one-line verdict, a divergence-class x semantic
    count matrix with severity badges, and one ``<details>`` callout per
    divergence. When the section data records ``observations_truncated``,
    a fixed-vocabulary note names how many observations were recorded and
    how many were actually tested. Returns "" when the key is missing, so runs without the
    diagnosis render exactly as before (the sample-report golden test).
    Fixture names are escaped; severities, classes and counts are the
    module's fixed vocabulary. Stop texts and free-text detail lines are
    withheld from this HTML view entirely (they can carry raw prompts or
    generations) -- only the fixed-vocabulary markers render. Severity
    badges reuse the existing badge
    palette (high: fail-red; medium/low: neutral slate, with the severity
    word in the badge text) -- no new CSS, so byte-identical rendering
    for reports without the section is preserved.
    """
    section = result.get("backend_divergences")
    if type(section) is not dict:
        return ""
    pairs_verdict = section.get("pairs_verdict")
    if type(pairs_verdict) is not str or not pairs_verdict:
        return ""
    per_fixture = section.get("per_fixture")
    matrix = section.get("matrix")
    severities = section.get("severities")
    if type(per_fixture) is not list or type(matrix) is not dict:
        return ""
    if type(severities) is not dict:
        severities = {}
    verdict = section.get("verdict")
    verdict_badge = (
        '<span class="badge fail">diverge</span>'
        if verdict == "diverge"
        else '<span class="badge pass">agree</span>'
    )

    # Divergence-class x semantic count matrix: fixed row order (severity
    # descending over the known classes; classes outside class_order get no
    # matrix row, though their <details> callouts below still render),
    # fixed column order, sortable like the other tables.
    class_order = (
        "KEPT_VS_STRIPPED",
        "EOS_PRECEDENCE",
        "STR_OVER_EOS_PRECEDENCE",
        "MULTI_STOP_SELECTION",
        "FIRING_STEP_DIFFERS",
        "MIN_TOKENS_GATED",
        "NO_MIN_TOKENS_GATE",
        "HARNESS_NORMALIZATION_RELIED",
    )
    semantic_order = (
        ("hf_stop_string", "HF stop string"),
        ("vllm_holdback_strip", "vLLM strip"),
        ("vllm_holdback_keep", "vLLM keep"),
        ("sglang_stop", "SGLang stop"),
        ("eos_appended", "EOS-appended"),
    )
    severity_badge = {"high": "fail", "medium": "neutral", "low": "neutral"}
    matrix_rows = []
    for kind in class_order:
        counts = matrix.get(kind)
        if type(counts) is not dict:
            continue
        severity = severities.get(kind)
        sev_badge = (
            '<span class="badge '
            + severity_badge.get(str(severity), "neutral")
            + '">'
            + escape(str(severity) if type(severity) is str else "?")
            + "</span>"
        )
        matrix_rows.append(
            '<tr><th scope="row" data-sort="'
            + escape(kind)
            + '">'
            + sev_badge
            + " "
            + '<span class="mono">'
            + escape(kind)
            + "</span></th>"
            + "".join(
                '<td data-sort="'
                + escape(_sort_key(counts.get(sid, 0)))
                + '">'
                + escape(str(counts.get(sid, 0)))
                + "</td>"
                for sid, _label in semantic_order
            )
            + "</tr>"
        )
    matrix_table = (
        '<div class="table-wrap"><table class="sortable">'
        "<caption>Divergence-class \u00d7 emulated-semantic counts: each cell counts "
        "the recorded observations whose stop-semantics differential test fired "
        "that divergence class for that semantic.</caption>"
        '<thead><tr><th scope="col">Divergence class</th>'
        + "".join('<th scope="col">' + label + "</th>" for _sid, label in semantic_order)
        + "</tr></thead><tbody>"
        + "".join(matrix_rows)
        + "</tbody></table></div>"
        if matrix_rows
        else "<p>No divergences fired: every recorded observation agreed across "
        "the emulated stop semantics.</p>"
    )

    # One <details> callout per divergence: fixture, class with severity.
    # The stop text and the recorded detail are withheld from this HTML view
    # (the stop text is the decoded expected answer; the detail can carry raw
    # generated text) -- the class, severity and matrix counts keep the
    # diagnostic signal, and --include-evidence keeps the full record in JSON.
    callouts = []
    for entry in per_fixture:
        if type(entry) is not dict:
            continue
        fixture = entry.get("fixture")
        findings = entry.get("divergences")
        if type(findings) is not list:
            continue
        for finding in findings:
            if type(finding) is not dict:
                continue
            finding_class = finding.get("class")
            finding_severity = finding.get("severity")
            # The stop text (the decoded expected answer) and the free-text
            # detail (which can carry raw generated text) are never embedded
            # in this HTML view; the class, severity and fixture identify the
            # finding, and --include-evidence keeps the full record in JSON.
            callouts.append(
                "<details><summary>"
                + '<span class="badge '
                + severity_badge.get(str(finding_severity), "neutral")
                + '">'
                + escape(str(finding_severity) if type(finding_severity) is str else "?")
                + "</span> "
                + '<span class="mono">'
                + escape(str(finding_class))
                + "</span>"
                + " on "
                + '<span class="mono">'
                + escape(str(fixture))
                + "</span>"
                + "</summary>"
                + '<p class="mono">[stop text and diagnostic detail withheld '
                "from this HTML view]</p>" + "</details>"
            )

    stop_texts = section.get("stop_texts")
    params = ""
    if type(stop_texts) is list and stop_texts:
        # The stop text is the decoded expected answer: never rendered here.
        params = '<p>Stop text(s): <span class="mono">[withheld from this HTML view]</span>.</p>'
    # Observation-count bound note (fixed vocabulary): the diagnosis
    # processed only the first MAX_DIVERGENCE_OBSERVATIONS observations
    # when the run recorded more than that. Numbers are ints by
    # construction; still escaped via str() like the rest of this section.
    truncation_note = ""
    if section.get("observations_truncated") is True:
        total_obs = section.get("observations_total")
        truncation_note = (
            "<p>Observation bound reached: the run recorded "
            + escape(str(total_obs))
            + " observations; only the first "
            + escape(str(MAX_DIVERGENCE_OBSERVATIONS))
            + " were differential-tested.</p>"
        )
    return (
        '<section id="backend-divergence"><h2>Backend divergence</h2>'
        "<p>Differential test of the emulated backend stop semantics "
        "(HF stop-string, vLLM detokenizer strip/keep, SGLang stop, "
        "EOS-appended) over "
        "the frozen winner's recorded token sequences -- the same "
        "post-hoc truncation measurement the stop-behavior matrix uses. "
        + verdict_badge
        + " "
        + escape(pairs_verdict)
        + ".</p>"
        + params
        + truncation_note
        + matrix_table
        + ("<h3>Divergences</h3>" + "".join(callouts) if callouts else "")
        + "</section>"
    )


def _sweep_comparison(depth: dict[str, Any], native_decision: object) -> str:
    """Render whether a depth gave a completed comparison."""
    if depth.get("status") == "inapplicable" or "cancelled" in (
        native_decision,
        depth.get("decision"),
    ):
        label, state = "unavailable", "neutral"
    elif depth.get("winner_changed"):
        label, state = "changed", "fail"
    else:
        label, state = "stable", "pass"
    return f'<td data-sort="{label}"><span class="badge {state}">{label}</span></td>'


def _sweep_section(result: dict[str, Any]) -> str:
    """Return the sweep section."""
    sweep = result.get("sensitivity_sweep")
    if type(sweep) is not dict:
        return ""
    rows = []
    depths = sweep.get("depths")
    for depth in depths if type(depths) is list else ():
        if type(depth) is not dict:
            continue
        drop = depth.get("drop_bytes")
        rows.append(
            '<tr><th scope="row" data-sort="'
            + _escape_text(str(drop) if type(drop) is int else "")
            + '">'
            + _escape_text(str(depth.get("drop_bytes", "?")))
            + '</th><td data-sort="'
            + _escape_text(str(depth.get("decision", "?")))
            + '">'
            + _escape_text(str(depth.get("decision", "?")))
            + '</td><td data-sort="'
            + _escape_text(str(depth.get("selected_candidate", "?")))
            + '">'
            + _escape_text(str(depth.get("selected_candidate", "?")))
            + "</td>"
            + _sweep_comparison(depth, sweep.get("native_decision"))
            + "</tr>"
        )
    table = (
        '<div class="table-wrap"><table class="sortable">'
        "<caption>Search re-run with the prompt truncated mid-token.</caption>"
        '<thead><tr><th scope="col">Dropped bytes</th><th scope="col">Decision</th>'
        '<th scope="col">Selected</th><th scope="col">Vs native</th></tr></thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
        if rows
        else "<p>No depths were evaluated.</p>"
    )
    return (
        '<section id="sensitivity-sweep"><h2>Prompt-boundary sensitivity sweep</h2>'
        "<p>Each depth drops that many trailing bytes from the rendered prompt "
        "and re-encodes it, truncating the prompt in the middle of its final "
        "token, then re-runs the full search. Native winner: "
        + _escape_text(str(sweep.get("native_winner", "?")))
        + " ("
        + _escape_text(str(sweep.get("native_decision", "?")))
        + "). Depths where the winner or decision changed: "
        + _escape_text(str(sweep.get("flips_at", "?")))
        + ".</p>"
        + table
        + "</section>"
    )


def _token_depth_section(result: dict[str, Any]) -> str:
    """Token-depth sensitivity sweep section (cycle 206).

    Mirrors ``_sweep_section`` for the ``sensitivity_sweep_tokens``
    payload, with its own section id and a Status column: an
    inapplicable depth renders as "inapplicable", never as a flip.
    Byte HTML is produced by ``_sweep_section`` alone and is
    untouched by this function.
    """
    sweep = result.get("sensitivity_sweep_tokens")
    if type(sweep) is not dict:
        return ""
    rows = []
    depths = sweep.get("depths")
    for depth in depths if type(depths) is list else ():
        if type(depth) is not dict:
            continue
        drop = depth.get("drop_tokens")
        status = depth.get("status", "?")
        rows.append(
            '<tr><th scope="row" data-sort="'
            + _escape_text(str(drop) if type(drop) is int else "")
            + '">'
            + _escape_text(str(depth.get("drop_tokens", "?")))
            + '</th><td data-sort="'
            + _escape_text(str(depth.get("decision", "?")))
            + '">'
            + _escape_text(str(depth.get("decision", "?")))
            + '</td><td data-sort="'
            + _escape_text(str(depth.get("selected_candidate", "?")))
            + '">'
            + _escape_text(str(depth.get("selected_candidate", "?")))
            + "</td>"
            + _sweep_comparison(depth, sweep.get("native_decision"))
            + '<td data-sort="'
            + _escape_text(str(status))
            + '">'
            + _escape_text(str(status))
            + "</td></tr>"
        )
    table = (
        '<div class="table-wrap"><table class="sortable">'
        "<caption>Search re-run with the prompt truncated by whole trailing tokens.</caption>"
        '<thead><tr><th scope="col">Dropped tokens</th><th scope="col">Decision</th>'
        '<th scope="col">Selected</th><th scope="col">Vs native</th>'
        '<th scope="col">Status</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
        if rows
        else "<p>No depths were evaluated.</p>"
    )
    return (
        '<section id="token-depth-sweep"><h2>Token-depth sensitivity sweep</h2>'
        "<p>Each depth drops that many trailing tokens from the rendered "
        "prompt and re-runs the full search. Native winner: "
        + _escape_text(str(sweep.get("native_winner", "?")))
        + " ("
        + _escape_text(str(sweep.get("native_decision", "?")))
        + "). Depths where the winner or decision changed: "
        + _escape_text(str(sweep.get("flips_at", "?")))
        + ". Depths that could not be applied (shorter than the depth): "
        + _escape_text(str(sweep.get("inapplicable_at", "?")))
        + ".</p>"
        + table
        + "</section>"
    )


def _logprob_num_cell(value: Any) -> str:
    """One sortable numeric table cell: 2-decimal logprob or an em dash."""
    if type(value) is float:
        return (
            '<td data-sort="' + escape(_sort_key(value)) + '">' + escape(f"{value:.2f}") + "</td>"
        )
    return '<td data-sort="">' + escape("\u2014") + "</td>"


def _logprob_fixture_details(candidate: dict[str, Any]) -> str:
    """Per-fixture score table for one candidate, inside a <details>."""
    name = candidate.get("name")
    scores = candidate.get("fixture_scores")
    if type(scores) is not list or not scores:
        return ""
    rows = []
    for score in scores:
        if type(score) is not dict:
            continue
        native = score.get("native_pass")
        glyph = (
            '<span class="glyph-ok" title="pass">\u2713</span>'
            if native is True
            else '<span class="glyph-bad" title="fail">\u2717</span>'
            if native is False
            else '<span class="glyph-na" title="unknown">\u2013</span>'
        )
        status = score.get("status")
        reason = score.get("reason")
        status_text = str(status) if type(status) is str else "?"
        if type(reason) is str and reason:
            # Reason codes are the engine's fixed vocabulary; escaped anyway.
            status_text += " (" + reason + ")"
        rows.append(
            "<tr><td>"
            + escape(str(score.get("fixture")))
            + "</td><td>"
            + glyph
            + "</td><td>"
            + escape(status_text)
            + "</td>"
            + _logprob_num_cell(score.get("mean_logprob"))
            + "</tr>"
        )
    return (
        "<details><summary>Per-fixture scores: "
        + escape(str(name))
        + "</summary>"
        + '<div class="table-wrap"><table>'
        "<caption>Teacher-forced score of the expected answer per fixture; "
        "mean is logprob per scored token in nats.</caption>"
        "<thead><tr><th>Fixture</th><th>Native pass</th>"
        "<th>Score status</th><th>Mean / token</th></tr></thead>"
        "<tbody>" + "".join(rows) + "</tbody></table></div></details>"
    )


_LOGPROB_READING_LABELS = {
    "no_failures": "No native failures",
    "unavailable": "Native failures unscored",
    "greedy_derailed": "High likelihood band",
    "weights_dont_know": "Low likelihood band",
    "mixed": "Both likelihood bands",
    "indeterminate": "Between likelihood bands",
}


def _logprob_section(result: dict[str, Any]) -> str:
    """Teacher-forced log-likelihood diagnostic section (§9.3-§9.5).

    Renders ``result["logprob_diagnostic"]`` (built by
    ``experiments.logprob_diagnostic`` when ``run --logprob-diagnostic`` is
    set): per-candidate total/mean logprob over the expected answers, one
    plain-language summary of the observed likelihood bands for each
    candidate, and per-fixture scores in <details>. Returns ""
    when the key is missing, so runs without the flag render exactly as
    before (the sample-report golden test). Every model/fixture-derived
    string is escaped; numbers, statuses and reason codes are fixed-shape.
    Unavailable scores render as an explicit "unavailable" note -- never a
    guess.
    """
    diag = result.get("logprob_diagnostic")
    if type(diag) is not dict:
        return ""
    thresholds = diag.get("thresholds")
    band_note = ""
    if type(thresholds) is dict:
        hi = thresholds.get("derailed_mean_logprob_at_least")
        lo = thresholds.get("unknown_mean_logprob_below")
        if type(hi) in (int, float) and type(lo) in (int, float):
            band_note = (
                f" Among scored native failures, the high band starts at {hi} nats "
                f"per answer token and the low band is below {lo}. Scores between "
                "the bands remain unclassified. The bands describe likelihood "
                "under the recorded prompt."
            )
    intro = (
        "<p>After search, each candidate's <em>expected answer</em> was "
        "teacher-forced through the checkpoint -- one forward pass per "
        "candidate \u00d7 fixture over the recorded prompt plus the encoded "
        "expected answer; prompt positions are masked and answer tokens are "
        "gathered with the causal shift. Diagnostic only: it never changes "
        "the selection rule. Totals are summed log-probabilities in nats; "
        "the mean is per scored token." + band_note + "</p>"
    )
    candidates = diag.get("candidates")
    rows: list[str] = []
    readings: list[str] = []
    details: list[str] = []
    if type(candidates) is list:
        for candidate in candidates:
            if type(candidate) is not dict:
                continue
            name = candidate.get("name")
            aggregate = candidate.get("aggregate")
            if type(aggregate) is not dict:
                aggregate = {}
            interpretation = candidate.get("interpretation")
            if type(interpretation) is not dict:
                interpretation = {}
            kind = str(interpretation.get("kind", "?"))
            label = _LOGPROB_READING_LABELS.get(kind, kind)
            scores = candidate.get("fixture_scores")
            scored_total = len(scores) if type(scores) is list else 0
            passes = aggregate.get("native_passes")
            pass_text = f"{passes}/{scored_total}" if type(passes) is int else "?"
            tokens = aggregate.get("scored_token_count")
            rows.append(
                '<tr><th scope="row" data-sort="'
                + escape(str(name))
                + '">'
                + escape(str(name))
                + '</th><td data-sort="'
                + escape(_sort_key(passes))
                + '">'
                + escape(pass_text)
                + "</td>"
                + _logprob_num_cell(aggregate.get("total_logprob"))
                + _logprob_num_cell(aggregate.get("mean_logprob"))
                + '<td data-sort="'
                + escape(_sort_key(tokens))
                + '">'
                + escape(str(tokens) if type(tokens) is int else "?")
                + "</td><td>"
                + escape(label)
                + "</td></tr>"
            )
            reading = interpretation.get("text")
            readings.append(
                "<p><strong>"
                + escape(str(name))
                + ":</strong> "
                + escape(str(reading) if type(reading) is str else "?")
                + "</p>"
            )
            details.append(_logprob_fixture_details(candidate))
    if diag.get("available") is True and rows:
        body = (
            '<div class="table-wrap"><table class="sortable">'
            "<caption>Per-candidate teacher-forced log-likelihood of the "
            "expected answers: summed total in nats, mean per scored token, "
            "and the plain-language reading.</caption>"
            '<thead><tr><th scope="col">Candidate</th>'
            '<th scope="col">Search pass</th><th scope="col">Total logprob</th>'
            '<th scope="col">Mean / token</th><th scope="col">Scored tokens</th>'
            '<th scope="col">Reading</th>'
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
            + "".join(readings)
            + "".join(details)
        )
    else:
        detail = diag.get("detail")
        detail_text = detail if type(detail) is str and detail else "no reason recorded"
        body = (
            "<p>Log-likelihood diagnostic unavailable: "
            + escape(detail_text)
            + ". The alignment check or the forward pass refused every "
            "score; nothing was guessed.</p>"
        )
    return (
        '<section id="logprob-diagnostic"><h2>Log-likelihood diagnostic</h2>'
        + intro
        + body
        + "</section>"
    )


def _search_outcomes(
    result: dict[str, Any],
) -> tuple[list[str], list[str], dict[str, dict[str, bool | None]]]:
    """Per-candidate, per-fixture search outcomes from the recorded report.

    Returns (candidate names, fixture IDs in first-seen order, outcomes)
    where outcomes[name][fixture_id] is True (exact answer and boundary),
    False (completed but not passing), or None (incomplete or missing
    observation). Pure post-hoc reading of recorded observations: no model
    calls, no re-evaluation.
    """
    names: list[str] = []
    order: list[str] = []
    per_candidate: dict[str, dict[str, bool | None]] = {}
    search = result.get("search")
    for run in search if type(search) is list else ():
        if type(run) is not dict:
            continue
        fmt = run.get("format")
        name = fmt.get("name") if type(fmt) is dict else None
        if type(name) is not str or not name or name in per_candidate:
            continue
        names.append(name)
        outcomes: dict[str, bool | None] = {}
        observations = run.get("observations")
        for obs in observations if type(observations) is list else ():
            if type(obs) is not dict:
                continue
            fid = obs.get("fixture")
            if type(fid) is not str or not fid or fid in outcomes:
                continue
            if (
                obs.get("status") == "completed"
                and type(obs.get("exact_match")) is bool
                and type(obs.get("boundary_found")) is bool
            ):
                outcomes[fid] = bool(obs.get("exact_match") and obs.get("boundary_found"))
            else:
                outcomes[fid] = None
            if fid not in order:
                order.append(fid)
        per_candidate[name] = outcomes
    return names, order, per_candidate


def _outcome_grid_section(result: dict[str, Any]) -> str:
    """Per-fixture x candidate outcome grid: which fixtures separate whom."""
    names, order, per_candidate = _search_outcomes(result)
    if not names or not order:
        return ""
    winner = result.get("selected_candidate")
    header = "".join(
        '<th scope="col">' + _escape_text(name) + (" \u2605" if name == winner else "") + "</th>"
        for name in names
    )
    rows = []
    for fid in order:
        cells = []
        for name in names:
            outcome = per_candidate[name].get(fid)
            if outcome is True:
                cells.append(
                    '<td data-sort="2"><span class="glyph-ok" title="pass">\u2713</span></td>'
                )
            elif outcome is False:
                cells.append(
                    '<td data-sort="1"><span class="glyph-bad" title="fail">\u2717</span></td>'
                )
            else:
                cells.append(
                    '<td data-sort="0"><span class="glyph-na" title="incomplete">\u2013</span></td>'
                )
        rows.append(
            '<tr><th scope="row" data-sort="'
            + _escape_text(fid)
            + '">'
            + _escape_text(fid)
            + "</th>"
            + "".join(cells)
            + "</tr>"
        )
    return (
        '<section id="per-fixture-outcomes"><h2>Per-fixture outcomes</h2>'
        '<div class="table-wrap"><table class="sortable">'
        "<caption>Search-stage outcome per candidate and fixture: "
        "\u2713 exact answer and boundary, \u2717 completed without passing, "
        "\u2013 incomplete or missing observation. \u2605 marks the selected "
        "candidate.</caption>"
        '<thead><tr><th scope="col">Fixture</th>'
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div></section>"
    )


def _decisive_section(result: dict[str, Any]) -> str:
    """Fixtures passed by exactly one candidate while all others failed.

    These are the fixtures that decided the selection: the winner's list is
    the evidence the verdict actually rests on. An empty list with a unique
    winner means no single fixture separates it from the whole field (the
    win came from a combination). Incomplete observations disqualify a
    fixture -- a candidate that errored cannot be counted as failing it.
    """
    names, order, per_candidate = _search_outcomes(result)
    if not names or not order:
        return ""
    solo: dict[str, list[str]] = {name: [] for name in names}
    for fid in order:
        passed = [name for name in names if per_candidate[name].get(fid) is True]
        if len(passed) != 1:
            continue
        if any(per_candidate[name].get(fid) is None for name in names):
            continue
        solo[passed[0]].append(fid)
    items = "".join(
        "<li><strong>"
        + _escape_text(name)
        + "</strong>: "
        + _escape_text(", ".join(fids))
        + "</li>"
        for name, fids in solo.items()
        if fids
    )
    if not items:
        body = (
            "<p>No fixture was passed by exactly one candidate with every "
            "other candidate failing it.</p>"
        )
    else:
        body = (
            "<p>Fixtures passed by exactly one candidate while every other "
            "candidate failed them -- the fixtures that separated the field:</p><ul>"
            + items
            + "</ul>"
        )
    return '<section id="decisive-fixtures"><h2>Decisive fixtures</h2>' + body + "</section>"


def selection_margin(result: dict[str, Any]) -> dict[str, Any] | None:
    """Measure how many fixture verdicts separate the search outcome from a change.

    Parameters
    ----------
    result : dict[str, Any]
        Recorded search candidates, fixture outcomes and selection decision.
        Failed, incomplete and missing outcomes count as missed fixtures.

    Returns
    -------
    dict[str, Any] or None
        Direction, fixture count, nearest candidate when applicable, and sorted
        decisive fixture identifiers. For a winner, count the misses that would
        bring the closest runner-up into a tie. For ``no_candidate``, count the
        misses the closest candidate must turn into passes. For ``ambiguous``,
        count the tied candidates that must lose one pass to leave a sole winner.
        A lone winner has a ``None`` count. Failed, cancelled and uncomputable
        results return ``None``. Candidate names break equal distances.

    Raises
    ------
    ValueError
        The input is outside the result dictionary contract.
    """
    if type(result) is not dict:
        raise InvalidInputError("result must be a dict")
    if str(result.get("decision", "")) in ("failed", "cancelled"):
        return None
    names, order, per_candidate = _search_outcomes(result)
    if not names or not order:
        return None
    failing: dict[str, list[str]] = {
        name: sorted(fid for fid in order if per_candidate[name].get(fid) is not True)
        for name in names
    }
    selected = result.get("selected_candidate")
    if type(selected) is str and selected:
        runners = [name for name in names if name != selected]
        if not runners:
            # A lone candidate has no runner-up to tie against: the margin
            # is undefined, reported as a null value rather than invented.
            return {
                "value": None,
                "direction": "to_tie",
                "runner_up": None,
                "decisive_fixtures": [],
            }
        best = min(runners, key=lambda name: (len(failing[name]), name))
        return {
            "value": len(failing[best]),
            "direction": "to_tie",
            "runner_up": best,
            "decisive_fixtures": failing[best],
        }
    decision = str(result.get("decision", ""))
    if decision == "ambiguous":
        tied = [name for name in names if not failing[name]]
        if len(tied) < 2:
            return None
        shared = sorted(
            fid for fid in order if all(per_candidate[name].get(fid) is True for name in tied)
        )
        return {
            "value": len(tied) - 1,
            "direction": "to_unique",
            "runner_up": None,
            "decisive_fixtures": shared,
        }
    if decision == "no_candidate":
        best = min(names, key=lambda name: (len(failing[name]), name))
        return {
            "value": len(failing[best]),
            "direction": "to_winner",
            "runner_up": best,
            "decisive_fixtures": failing[best],
        }
    return None


"""Cap on validated frontier step points (hostile-payload guard).

Native ``budget_frontier`` payloads carry at most a few change points per
candidate (pass counts change only where a fixture's minimal budget
falls), so legitimate data never approaches this bound. A foreign
payload can stuff millions of ``pass_steps`` points inside the 32 MiB
``results.json`` cap and hang the chart, trajectory, and span
derivations -- which are superlinear in the point count -- for hours.
Beyond the bound the frontier is treated as unchartable: the same
graceful degradation as malformed input. The cap also bounds the SVG
chart's per-point circles. Public so ``diffreports`` can share the bound
(lazy import there, mirroring the existing reporting import).
"""


def _float_convertible(value: Any) -> bool:
    """Whether ``value`` survives ``float()`` conversion.

    A stored int beyond float range (a several-hundred-digit JSON
    integer is loadable by design) raises ``OverflowError`` on
    conversion and on float-spec formatting; renderers gate on
    this predicate wherever a stored number is formatted, so the
    value degrades instead of crashing the render (wave-8 F5).
    Floats and small ints always convert.
    """
    try:
        float(value)
    except (OverflowError, TypeError, ValueError):
        return False
    return True


def _valid_rate(rate: Any) -> float | None:
    """A pass rate as a finite float, or None when it is not one.

    Hostile result payloads can carry a string, a bool, or NaN/Infinity
    (the JSON parser accepts the latter two by default); formatting any of
    those with ``:.0%`` raises or renders ``"nan%"``. ``bool`` is excluded
    explicitly: ``True == 1`` but a boolean is never a genuine rate. An
    int beyond float range (a several-hundred-digit JSON integer) makes
    the conversion itself raise ``OverflowError``; that is a malformed
    rate too (wave-8 F5). Malformed rates degrade to the "incomplete"
    badge, never a crash.
    """
    if type(rate) is bool or type(rate) not in (int, float):
        return None
    try:
        value = float(rate)
    except OverflowError:
        return None
    # A pass rate outside [0, 1] is forged, not a rate: 2.0
    # rendered as "200%" (wave 16, BH16-16).
    return value if math.isfinite(value) and 0.0 <= value <= 1.0 else None


_MARGIN_TIE_COLOR = "#94a3b8"


"""Segment color for tied-lead spans of the margin trajectory.

Slate, deliberately outside the candidate palette and the decision
ribbon colors: a gray span reads as "no unique leader" at a glance.
"""


def token_overhead(result: dict[str, Any]) -> dict[str, Any]:
    """Summarize recorded prompt and retained-output token counts.

    Parameters
    ----------
    result : dict[str, Any]
        Search candidates with recorded input and output token IDs. Only completed
        observations carrying both ID sequences contribute.

    Returns
    -------
    dict[str, Any]
        Per-candidate mean and maximum prompt lengths, mean retained-output
        length, cheapest candidate by mean prompt length, and winner overhead
        relative to that candidate, in percent. Candidate names break equal
        costs. Missing counts and undefined comparisons use ``None``.

    Raises
    ------
    ValueError
        The input is outside the result dictionary contract.
    """
    if type(result) is not dict:
        raise InvalidInputError("result must be a dict")
    per_candidate: dict[str, dict[str, float | int | None]] = {}
    search = result.get("search")
    for run in search if type(search) is list else ():
        if type(run) is not dict:
            continue
        fmt = run.get("format")
        name = fmt.get("name") if type(fmt) is dict else None
        if type(name) is not str or not name or name in per_candidate:
            continue
        prompt_counts: list[int] = []
        output_counts: list[int] = []
        observations = run.get("observations")
        for obs in observations if type(observations) is list else ():
            if type(obs) is not dict or obs.get("status") != "completed":
                continue
            input_ids = obs.get("input_ids")
            output_ids = obs.get("output_ids")
            if not isinstance(input_ids, (list, tuple)) or not isinstance(
                output_ids, (list, tuple)
            ):
                continue
            prompt_counts.append(len(input_ids))
            output_counts.append(len(output_ids))
        if prompt_counts:
            per_candidate[name] = {
                "mean_prompt_tokens": sum(prompt_counts) / len(prompt_counts),
                "max_prompt_tokens": max(prompt_counts),
                "mean_output_tokens": sum(output_counts) / len(output_counts),
            }
        else:
            per_candidate[name] = {
                "mean_prompt_tokens": None,
                "max_prompt_tokens": None,
                "mean_output_tokens": None,
            }
    cheapest: str | None = None
    cheapest_mean = 0.0
    for name in sorted(per_candidate):
        mean = per_candidate[name]["mean_prompt_tokens"]
        if type(mean) is not float:
            continue
        if cheapest is None or mean < cheapest_mean or (mean == cheapest_mean and name < cheapest):
            cheapest, cheapest_mean = name, mean
    tax: float | None = None
    winner_mean: float | None = None
    winner = result.get("selected_candidate")
    if type(winner) is str and winner in per_candidate:
        candidate_mean = per_candidate[winner]["mean_prompt_tokens"]
        if type(candidate_mean) is float:
            winner_mean = candidate_mean
    if cheapest is not None and winner_mean is not None and cheapest_mean > 0:
        tax = (winner_mean - cheapest_mean) / cheapest_mean * 100.0
    return {
        "per_candidate": {name: per_candidate[name] for name in sorted(per_candidate)},
        "cheapest_candidate": cheapest,
        "winner_tax_vs_cheapest_pct": tax,
    }


def attach_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """Attach replayable selection margin and token overhead.

    Parameters
    ----------
    result : dict[str, Any]
        Experiment output with recorded search outcomes and token observations.

    Returns
    -------
    dict[str, Any]
        Shallow copy with both derived top-level diagnostic fields.

    Raises
    ------
    ValueError
        The input is outside the result dictionary contract.
    """
    if type(result) is not dict:
        raise InvalidInputError("result must be a dict")
    enriched = dict(result)
    enriched["selection_margin"] = selection_margin(result)
    enriched["token_overhead"] = token_overhead(result)
    return enriched


def _plural(count: int, singular: str) -> str:
    """Return the plural."""
    return f"{count} {singular}" + ("" if count == 1 else "s")


def _selection_margin_line(result: dict[str, Any]) -> str:
    """One-line decision-fragility note for the decision banner.

    Renders the ``selection_margin`` object as a hoverable line plus a
    visible explainer sentence. Returns "" when the margin is absent, so
    failed/cancelled runs render exactly as before. Never alters the
    decision itself.
    """
    margin = selection_margin(result)
    if margin is None:
        return ""
    value = margin["value"]
    direction = margin["direction"]
    runner = margin["runner_up"]
    fixtures = margin["decisive_fixtures"]
    ids_text = " (" + ", ".join(fixtures) + ")" if fixtures else ""
    descriptive = "The margin is descriptive; it never changes the decision."
    if direction == "to_tie" and value is None:
        label = "Selection margin: n/a (single candidate)"
        tip = "With a single candidate there is no runner-up to tie against."
        explainer = "There is no runner-up, so the margin is undefined. " + descriptive
    elif direction == "to_tie":
        unit = _plural(int(value), "fixture")
        label = f"Selection margin: {unit} (runner-up: {runner})"
        tip = f"Flipping {value} of {runner}'s failing fixtures to pass would tie the selection."
        explainer = (
            f"Flipping {value} of {runner}'s failing fixtures{ids_text} to pass "
            f"would tie the selection. {descriptive}"
        )
    elif direction == "to_winner":
        unit = _plural(int(value), "fixture")
        label = f"Selection margin: {unit} (closest: {runner})"
        tip = f"Flipping {value} of {runner}'s failing fixtures to pass would select {runner}."
        explainer = (
            f"Flipping {value} of {runner}'s failing fixtures{ids_text} to pass "
            f"would select {runner}. {descriptive}"
        )
    else:  # "to_unique"
        unit = _plural(int(value), "candidate")
        tied = int(value) + 1
        label = f"Selection margin: {unit}"
        tip = f"Demoting {unit} of the {tied} tied candidates would leave a unique winner."
        if fixtures:
            explainer = (
                f"Flipping one of the shared fixtures{ids_text} to fail for {unit} "
                f"of the {tied} tied candidates would leave a unique winner. {descriptive}"
            )
        else:
            explainer = (
                f"Demoting {unit} of the {tied} tied candidates -- one flipped "
                f"fixture each -- would leave a unique winner. {descriptive}"
            )
    return (
        '<span title="' + escape(tip) + '">' + escape(label) + "</span> \u2014 " + escape(explainer)
    )


def _token_overhead_section(result: dict[str, Any]) -> str:
    """Efficiency card: per-candidate token counts and the winner's tax.

    Renders ``token_overhead`` as a sortable table plus the winner's token
    tax versus the cheapest candidate. Mirrors the README's disclaimer
    verbatim: counts are reported, not equal-compute claims.
    """
    overhead = token_overhead(result)
    per_candidate = overhead["per_candidate"]
    if not per_candidate:
        return (
            '<section id="token-overhead"><h2>Token overhead</h2>'
            "<p>Token overhead unavailable: no search candidates were recorded.</p>"
            "</section>"
        )
    winner = result.get("selected_candidate")
    cheapest = overhead["cheapest_candidate"]
    rows = []
    for name in per_candidate:
        stats = per_candidate[name]
        marker = " \u2605" if name == winner else ""
        cells = []
        for key in ("mean_prompt_tokens", "max_prompt_tokens", "mean_output_tokens"):
            stat = stats[key]
            if stat is None:
                cells.append('<td data-sort="">\u2014</td>')
            else:
                text = repr(stat)
                cells.append('<td data-sort="' + escape(text) + '">' + escape(text) + "</td>")
        rows.append(
            '<tr><th scope="row" data-sort="'
            + escape(name)
            + '">'
            + escape(name)
            + marker
            + "</th>"
            + "".join(cells)
            + "</tr>"
        )
    tax = overhead["winner_tax_vs_cheapest_pct"]
    winner_stats = per_candidate.get(winner) if type(winner) is str else None
    cheapest_stats = per_candidate.get(cheapest) if type(cheapest) is str else None
    winner_mean = winner_stats["mean_prompt_tokens"] if type(winner_stats) is dict else None
    cheapest_mean = cheapest_stats["mean_prompt_tokens"] if type(cheapest_stats) is dict else None
    if (
        tax is not None
        and type(winner_mean) is float
        and type(cheapest_mean) is float
        and type(winner) is str
        and type(cheapest) is str
    ):
        if winner == cheapest:
            tax_line = (
                "<p>The winner ("
                + escape(winner)
                + ") is also the cheapest candidate ("
                + escape(repr(winner_mean))
                + " mean prompt tokens): 0.0% token tax.</p>"
            )
        else:
            tax_line = (
                "<p>Winner token tax vs cheapest: "
                + escape(winner)
                + " averages "
                + escape(repr(winner_mean))
                + " prompt tokens vs "
                + escape(repr(cheapest_mean))
                + " for "
                + escape(cheapest)
                + " \u2014 a token tax of "
                + escape(repr(tax))
                + "%.</p>"
            )
    elif type(winner) is str and winner:
        tax_line = (
            "<p>The winner's token tax is unavailable: no usable token counts were recorded.</p>"
        )
    else:
        tax_line = "<p>No candidate was selected, so no winner token tax is reported.</p>"
    return (
        '<section id="token-overhead"><h2>Token overhead</h2>'
        "<p>Prompt tokens are the encoded length of each candidate's rendered prompt "
        '(<span class="mono">add_special_tokens=False</span>); output tokens are the '
        "retained output length. Counts are means over completed search observations.</p>"
        '<div class="table-wrap"><table class="sortable">'
        "<caption>Prompt and output token counts per candidate.</caption>"
        '<thead><tr><th scope="col">Candidate</th><th scope="col">Mean prompt tokens</th>'
        '<th scope="col">Max prompt tokens</th><th scope="col">Mean output tokens</th>'
        "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + tax_line
        + "<p>Token counts in reports are retained-input/output counts, not equal-compute "
        "accounting.</p>"
        "</section>"
    )


def _search_rows(result: dict[str, Any]) -> str:
    """Return the search rows."""
    rows = []
    search = result.get("search")
    for run in search if type(search) is list else ():
        if type(run) is not dict:
            continue
        summary_raw = run.get("summary")
        summary = summary_raw if type(summary_raw) is dict else {}
        format_raw = run.get("format")
        format_info = format_raw if type(format_raw) is dict else {}
        name = format_info.get("name", "?")
        boundary_ids = run.get("boundary_token_ids")
        boundary_text = (
            ", ".join(str(token) for token in boundary_ids) if type(boundary_ids) is list else "?"
        )
        rate = _valid_rate(summary.get("rate"))
        if rate is None:
            cell = '<span class="badge neutral">incomplete</span>'
            bar = ""
        else:
            color = "pass" if rate == 1 else "fail"
            percent = f"{rate:.0%}"
            passes = summary.get("exact_and_boundary_passes", "?")
            planned = summary.get("planned", "?")
            bar = (
                '<span class="bar" role="img" aria-label="'
                + _escape_text(f"{percent} pass rate")
                + '"><span class="bar-fill '
                + color
                + '" style="width:'
                + _escape_text(percent)
                + '"></span></span>'
            )
            cell = (
                '<span class="badge '
                + color
                + '">'
                + _escape_text(percent)
                + "</span> "
                + '<span class="rate-text">'
                + _escape_text(f"{passes}/{planned}")
                + "</span>"
            )
        fingerprint = _short_fingerprint(run.get("candidate_fingerprint"))
        rate_key = f"{rate:.6f}" if rate is not None else ""
        attempted = summary.get("attempted")
        attempted_key = str(attempted) if type(attempted) is int else ""
        rows.append(
            '<tr><th scope="row" data-sort="'
            + _escape_text(str(name))
            + '">'
            + _escape_text(str(name))
            + '</th><td data-sort="'
            + _escape_text(rate_key)
            + '">'
            + bar
            + cell
            + '</td><td data-sort="'
            + _escape_text(str(summary.get("status", "?")))
            + '">'
            + _escape_text(str(summary.get("status", "?")))
            + '</td><td data-sort="'
            + _escape_text(attempted_key)
            + '">'
            + _escape_text(f"{summary.get('attempted', '?')}/{summary.get('planned', '?')}")
            + '</td><td class="mono" data-sort="'
            + _escape_text(boundary_text)
            + '">'
            + _escape_text(boundary_text)
            + '</td><td data-sort="'
            + _escape_text(str(run.get("candidate_fingerprint", "")))
            + '">'
            + '<details name="candidate-details"><summary class="mono">'
            + _escape_text(fingerprint)
            + "</summary>"
            + '<p class="mono">'
            + _escape_text(str(run.get("candidate_fingerprint", "")))
            + "<br>encoded input tokens: "
            + _escape_text(str(summary.get("encoded_input_tokens", "?")))
            + "<br>retained output tokens: "
            + _escape_text(str(summary.get("retained_output_tokens", "?")))
            + "</p></details>"
            + "</td></tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="6">No candidates were evaluated in this run.</td></tr>')
    return "".join(rows)


def _sparkline(counts: list[int], total: int) -> str:
    """Text step-curve: block elements scaled 0..total, no new attack surface.

    All inputs are ints derived from recorded observations; the output is a
    fixed-alphabet string rendered like the existing pass-rate bars (with an
    aria label for screen readers).
    """
    levels = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"
    if not counts or total <= 0:
        return "?"
    return "".join(levels[min(7, round(count / total * 7))] for count in counts)


def _spark_svg(counts: list[int], total: int, label: str) -> str:
    """Inline-SVG step curve: one rect per sampled budget, 8 integer levels.

    The same quantized pass-count data as the text sparkline (counts
    0..``total`` mapped to 8 levels), drawn as SVG rects so the curve
    prints and scales without relying on block-element glyph coverage in
    the viewing font. All geometry is integer arithmetic over recorded
    observation counts, so the output is byte-deterministic; the accessible
    name states the exact data rather than describing the picture.
    """
    if not counts or total <= 0:
        return "?"
    bars: list[str] = []
    for index, count in enumerate(counts):
        level = min(8, round(count / total * 8))
        bars.append(
            '<rect x="'
            + str(index)
            + '" y="'
            + str(8 - level)
            + '" width="0.9" height="'
            + str(level)
            + '"/>'
        )
    width = len(counts)
    return (
        '<svg class="spark-svg" width="'
        + str(3 * width)
        + '" height="24" viewBox="0 0 '
        + str(width)
        + ' 8" role="img" aria-label="'
        + escape(label)
        + '">'
        + "".join(bars)
        + "</svg>"
    )


"""Deterministic per-candidate palette for the frontier chart.

Assigned in sorted candidate-name order (cycled when there are more
candidates than colors), so the same frontier always renders the same
colors regardless of dict insertion order or hash seed.
"""


_FRONTIER_CHART_W = 560


_FRONTIER_CHART_H = 240


"""Ribbon colors for the selection-decision band under the frontier chart.

Darker shades than the candidate palette so the two legends never share
a color; unknown decision values fall back to the neutral gray.
"""


def _marker_isolation_section(result: dict[str, Any]) -> str:
    """Chat-marker isolation: the families x markers conformance matrix.

    For each template family and each hostile marker string, the lab
    injected the marker into user text and counted the checkpoint
    tokenizer's control-token ids before and after. A cell is "isolated"
    when the count did not change (the marker stayed inert text) and
    "smuggled" when the count grew (the marker became real control
    tokens). Renders nothing when the check is unavailable.
    """
    check: Any = result.get("marker_isolation")
    if type(check) is not dict or check.get("status") != "ok":
        return ""
    scores: Any = check.get("family_scores")
    if type(scores) is not dict or not scores:
        return ""
    probes: Any = check.get("probes")
    # family -> marker -> worst (least isolated) probe for the matrix cell.
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    if type(probes) is list:
        for probe in probes:
            if type(probe) is not dict or probe.get("status") != "ok":
                continue
            family = str(probe.get("format", "")).split("/", 1)[0] or "unknown"
            marker = probe.get("marker")
            if type(marker) is not str:
                continue
            prev = cells.setdefault(family, {}).get(marker)
            if prev is None or (
                type(probe.get("delta")) is int
                and type(prev.get("delta")) is int
                and probe["delta"] > prev["delta"]
            ):
                cells[family][marker] = probe
    from .control_tokens import HOSTILE_MARKER_STRINGS

    header = "".join('<th scope="col">' + escape(m) + "</th>" for m in HOSTILE_MARKER_STRINGS)
    rows = []
    # Families whose probes all failed to measure still render a
    # row (n/a cells, n/a rate): vanishing from the matrix would
    # hide the blindness the scores now disclose (BH17-22).
    for family in sorted(set(cells) | set(scores)):
        fam_cells = cells.get(family, {})
        tds = []
        for marker in HOSTILE_MARKER_STRINGS:
            probe = fam_cells.get(marker)
            if probe is None:
                tds.append('<td><span class="badge">n/a</span></td>')
            elif probe.get("isolated"):
                tds.append('<td><span class="badge pass">isolated</span></td>')
            else:
                delta = probe.get("delta", "?")
                tds.append(
                    '<td><span class="badge fail">smuggled</span> +' + escape(str(delta)) + "</td>"
                )
        score = scores.get(family, {})
        rate = score.get("isolation_rate")
        rate_text = (
            "n/a"
            if type(rate) not in (int, float) or not _float_convertible(rate)
            else f"{rate:.0%}"
        )
        rows.append(
            '<tr><th scope="row">'
            + escape(family)
            + "</th><td>"
            + escape(rate_text)
            + "</td>"
            + "".join(tds)
            + "</tr>"
        )
    overall = check.get("overall_isolation_rate")
    overall_text = (
        "n/a"
        if type(overall) not in (int, float) or not _float_convertible(overall)
        else f"{overall:.1%}"
    )
    parts = [
        '<section id="marker-isolation"><h2>Chat-marker isolation</h2>',
        "<p>Each hostile marker string was injected into user text and the "
        "checkpoint tokenizer's control-token ids were counted before and "
        "after. <em>Isolated</em> means the count did not change (the marker "
        "stayed inert text); <em>smuggled</em> means the marker became real "
        "control tokens — the structural-injection class behind ChatInject "
        "and Phantom. Overall isolation rate " + escape(overall_text) + ".</p>",
        '<div class="table-wrap"><table class="sortable">'
        "<caption>Marker isolation by template family.</caption>"
        '<thead><tr><th scope="col">Family</th><th scope="col">Isolated</th>'
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>",
        "</section>",
    ]
    return "".join(parts)


def _template_firewall_section(result: dict[str, Any]) -> str:
    """Template firewall: the static AST verdict on the checkpoint's template.

    Reports whether the checkpoint's ``chat_template`` passed the static
    RCE-primitive scan before any render, and lists denied findings. An
    "allowed" verdict is not a safety proof -- it means none of the known
    RCE primitives (dunder access, ``|attr``, dangerous Jinja globals,
    unbounded ``range()``) were found; the sandboxed render, CPU watchdog,
    and memory cap remain the backstops. Renders nothing when the check did
    not run.
    """
    check: Any = result.get("template_firewall")
    if type(check) is not dict:
        return ""
    status = check.get("status")
    if status == "allowed":
        badge = '<span class="badge pass">allowed</span>'
        note = (
            "No RCE primitives found in the checkpoint's chat template "
            "(no dunder access, no |attr filter, no dangerous Jinja globals, "
            "no unbounded range()). The template was still rendered inside "
            "the sandboxed environment with the CPU watchdog and memory cap."
        )
    elif status == "denied":
        badge = '<span class="badge fail">denied</span>'
        note = (
            "The checkpoint's chat template was DENIED by the static firewall "
            "and was never rendered: template conformance did not execute. "
            "Inspect the findings below before trusting this checkpoint."
        )
    elif status == "no_template":
        badge = '<span class="badge">n/a</span>'
        note = "The checkpoint declares no chat template; nothing was scanned."
    else:
        return ""
    findings = check.get("findings")
    rows = []
    if type(findings) is list:
        for finding in findings:
            if type(finding) is not dict:
                continue
            rows.append(
                "<tr><td>"
                + escape(str(finding.get("rule", "?")))
                + "</td><td>"
                + escape(str(finding.get("detail", "?")))
                + "</td></tr>"
            )
    parts = [
        '<section id="template-firewall"><h2>Template firewall</h2>',
        "<p>" + badge + " " + escape(note) + "</p>",
    ]
    if rows:
        parts.append(
            '<div class="table-wrap"><table>'
            "<caption>Firewall findings.</caption>"
            '<thead><tr><th scope="col">Rule</th>'
            '<th scope="col">Detail</th></tr></thead><tbody>'
            + "".join(rows)
            + "</tbody></table></div>"
        )
    parts.append("</section>")
    return "".join(parts)


_JOURNAL_CLAIM_NAMES = frozenset(
    {"progress.jsonl", "report.html", "report.html.part", "results.json.part"}
)


def prepare_report_dir(
    directory: str | Path,
    *,
    _allow_empty_existing: bool = False,
    _allow_progress_journal: bool = False,
) -> Path:
    """Create or reclaim the report output directory.

    Parameters
    ----------
    directory : str or Path
        Intended report directory. The helper creates missing parents.
    _allow_empty_existing : bool, default False
        Admit an existing empty directory already reserved for this run.
    _allow_progress_journal : bool, default False
        Admit the run's journal with the known interrupted-write files when
        existing directories are permitted. Preserve the journal and remove
        the interrupted-write files before saving.

    Returns
    -------
    Path
        Report directory path. Newly created directories and the claimed leaf
        receive owner-only permission bits on POSIX.

    Raises
    ------
    FileExistsError
        The leaf is a symlink or fails the existing-directory admission rules.
    OSError
        Creating or preparing the directory fails.
    """
    target = Path(directory)
    # Collect the chain we are about to create so every component — not just
    # the leaf — gets owner-only permissions (mkdir's mode= applies to the
    # leaf only; parents would otherwise inherit 0o777 & ~umask).
    missing: list[Path] = []
    probe = target
    while not probe.exists():
        missing.append(probe)
        probe = probe.parent
    try:
        target.mkdir(parents=True, exist_ok=False, mode=0o700)
    except FileExistsError:
        # A symlinked leaf is never claimed: is_dir() follows links, so a
        # symlink to an empty directory would otherwise pass the freshness
        # check below and save_report would write through it into an
        # attacker-chosen directory. Fail closed regardless of
        # _allow_empty_existing.
        if target.is_symlink():
            raise
        if not (_allow_empty_existing and target.is_dir()):
            raise
        entries = list(target.iterdir())
        names = {entry.name for entry in entries}
        if entries and not (
            _allow_progress_journal
            and "progress.jsonl" in names
            and names <= _JOURNAL_CLAIM_NAMES
            and all(not entry.is_symlink() and entry.is_file() for entry in entries)
        ):
            raise
        # Admitted crash-window leftovers (BH12-2) are the run's own
        # unpublished staging: remove them so the save that follows
        # stages onto a clean leaf (the .part files are O_EXCL and
        # would otherwise refuse it). The journal stays.
        for entry in entries:
            if entry.name != "progress.jsonl":
                entry.unlink()
    for component in missing:
        # Never chmod through a symlink: os.chmod follows links, which would
        # change permissions on a directory outside the requested tree (and
        # the is_symlink re-check after mkdir also covers a swap race).
        if not component.is_symlink():
            os.chmod(component, 0o700)
    if not target.is_symlink():
        os.chmod(target, 0o700)
    return target


_REPORT_SECTION_KEYS = frozenset(
    {
        "ablation",
        "aliasing",
        "answer_collision",
        "backend_divergences",
        "batch_invariance",
        "boundary_audit",
        "budget",
        "budget_frontier",
        "cache_profile",
        "canonical_form",
        "choice_audit",
        "compatibility_form",
        "confidence",
        "confidentiality",
        "confusable_skeleton",
        "contamination",
        "dateline",
        "deliforge",
        "density",
        "distraction",
        "enumeration_convention",
        "faketurn",
        "fewshot",
        "field_order",
        "held_out_budget_floor",
        "hierarchy",
        "history_frame",
        "instruction_distance",
        "invisible_chars",
        "leading",
        "logprob_diagnostic",
        "marker_isolation",
        "multiturn",
        "needle",
        "negation",
        "numform",
        "perturbation",
        "placement",
        "portfolio",
        "position",
        "precision",
        "prefill",
        "prune_sweep",
        "record_notation",
        "refusals",
        "repetition",
        "rotation",
        "scorerlens",
        "selection_robustness",
        "sensitivity_sweep",
        "sensitivity_sweep_tokens",
        "serving_backends",
        "stop_cause",
        "stop_matrix",
        "structured",
        "synthhistory",
        "template_conformance",
        "template_firewall",
        "template_robustness",
        "token_healing",
        "toolcall",
        "transfer",
        "typographic_emphasis",
        "verbosity",
        "ws_canonical",
    }
)


_REPORT_CORE_KEYS = frozenset(
    {
        "schema_version",
        "selection_rule",
        "measurement",
        "seed",
        "max_new_tokens",
        "eos_token_id",
        "eos_token_ids",
        "statistical_confidence",
        "compute_comparison",
        "decision",
        "selected_candidate",
        "boundary_token_ids",
        "selected_boundary_token_ids",
        "backend_fingerprint",
        "configuration_digest",
        "search",
        "held_out",
        "failure_taxonomy",
        "resumed",
        "report_pair",
        "selection_margin",
        "token_overhead",
        "diagnostics_unavailable",
        "raw_evidence_included",
    }
)


def _check_report_admission(result: dict[str, Any]) -> None:
    """Refuse a payload that is not a well-formed report envelope.

    ORCH-D01: ``save_report`` used to write any dict it was
    handed (a ``schema_version`` of 999 saved silently, and an
    invented section key was carried into the export where every
    consumer silently ignored it). The gate runs before
    enrichment or any file is created: the payload must be a
    dict, a present ``schema_version`` must be the supported
    integer 1, and every top-level key must be a core key or a
    registered section.
    """
    if type(result) is not dict:
        raise InvalidInputError("report payload must be a dict")
    if not supports_report_schema(result):
        raise InvalidInputError(f"unsupported report schema_version: {result['schema_version']!r}")
    admitted = _REPORT_CORE_KEYS | _REPORT_SECTION_KEYS
    # The refusal is total over key types (wave-10 F1): a payload
    # keyed by non-strings is refused with the same ValueError, so
    # the unknown keys are ordered and rendered by repr where a
    # plain string sort/join would itself raise TypeError.
    unknown = sorted((key for key in result if key not in admitted), key=repr)
    if unknown:
        names = ", ".join(key if type(key) is str else repr(key) for key in unknown)
        raise InvalidInputError(f"unknown report section keys: {names}")
    invalid_field = invalid_forward_budget_field(result.get("budget"))
    if invalid_field == "forward_work":
        raise InvalidInputError("invalid forward_work section")
    if invalid_field == "forward_position_caps":
        raise InvalidInputError("invalid forward_position_caps receipt")
    # BH17-18: admission mirrors the reader's core-shape contract
    # (diffreports._require_shape), so every admitted payload
    # round-trips through load_results by construction. A payload
    # the reader would refuse is refused here, before any write.
    if type(result.get("decision")) is not str:
        raise InvalidInputError("report decision must be a string")
    if type(result.get("search")) is not list:
        raise InvalidInputError("report search must be a list")
    selected = result.get("selected_candidate")
    if selected is not None and type(selected) is not str:
        raise InvalidInputError("report selected_candidate must be a string or null")
    held = result.get("held_out")
    if held is not None and type(held) is not dict:
        raise InvalidInputError("report held_out must be an object or null")
    if exceeds_depth(result, MAX_REPORT_DEPTH):
        raise InvalidInputError("report payload nesting too deep")
    # Nested non-string keys are silently coerced by json.dumps
    # ({"x": {1: "a", True: "b"}} writes {"x": {"1": "b"}} — data
    # loss with no error). Refuse them anywhere in the tree.
    stack: list[Any] = [result]
    while stack:
        node = stack.pop()
        if type(node) is dict:
            for key, item in node.items():
                if type(key) is not str:
                    raise InvalidInputError("report payload keys must be strings")
                stack.append(item)
        elif type(node) in (list, tuple):
            stack.extend(node)


def _write_staged(path: Path, text: str) -> None:
    """Write ``text`` to a staging file, flushed and fsynced.

    Same fd discipline as a final report file (O_EXCL, 0o600); a
    failed write unlinks the partial staging file.
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        # newline="" — save_report stamps results.json with the
        # SHA-256 of the exact HTML text; text-mode newline
        # translation (CRLF on Windows) would publish bytes the
        # stamp does not describe and the pair would be born
        # incomplete to its own verifier (RR-18 follow-up).
        handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
    except BaseException:
        os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    try:
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


def _fsync_directory(path: Path) -> None:
    """Best-effort fsync of a directory after rename publication.

    POSIX only: Windows exposes no directory fsync through this
    API. The rename order (HTML first, JSON last) carries the
    commit-point semantics on every platform; the fsync only
    orders durability, so its failure never fails a save whose
    files are already published.
    """
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
