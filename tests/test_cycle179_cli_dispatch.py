"""Parametrized CLI dispatch e2e for the run-probe flags (Cycle 179).

Before this cycle, each probe's CLI wiring was tested only by its own
cycle's tests, in whatever shape that cycle chose, and five flags
(--transfer-model, --perturb, --token-healing, --logprob-diagnostic,
--sensitivity-sweep) dispatch inline in the run flow with no per-flag
dispatch test at all. A renamed dest, a
dropped `if args.<flag>` branch, or a helper that stops attaching its
result key would have failed no test for most flags.

This file pins the dispatch layer for every stage flag, following
the cycle-174 pattern (flag parses -> probe attaches its profile ->
probe never raises):

- TestFlagParsing: every stage flag in STAGE_FLAGS sets its
  argparse dest when present and leaves it falsy when absent.
- TestHelperDispatch: the `_run_*_probe` helpers in cli.py (30
  after cycle 195 added choice-audit). With
  the helper's experiments functions stubbed to a sentinel, the
  helper attaches a non-marker payload under its result key; with
  the first experiments function stubbed to raise, the helper
  attaches exactly {"available": False, "detail": "<key>_unavailable"}
  and does not raise. The contrast between the two halves is the
  dispatch proof: the success payload can only appear if the flag's
  helper really called through to the stage/profile layer.
- TestInlineDispatch: the five inline flags driven through the real
  run flow (cycle-31 harness pattern: fake backend, fake
  run_experiment, stubbed stage functions), asserting the stage key
  lands on the result document.

The same file adds the tempdir mutation gates for ablation.py
(cycle-169 gate pattern), the last pure module whose exactness-
critical lines had no gate -- VALIDATION's "mutation gates for
every module" claim now holds for it.
"""

import contextlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event
from typing import Any
from unittest import mock

from model_protocol_lab import backends, experiments
from model_protocol_lab import cli as cli_module
from model_protocol_lab import doctor as doctor_mod
from model_protocol_lab import reporting as reporting_mod
from model_protocol_lab.core import Fixture, Format, Generation, Message

REPO_ROOT = Path(__file__).resolve().parent.parent

_FORMAT = Format(
    name="chatml",
    bos="",
    user_prefix="u:",
    assistant_prefix="a:",
    turn_end="</s>",
)
_FIXTURE = Fixture(
    id="f1",
    messages=(Message(role="user", content="hi"),),
    expected="yo",
    group="g1",
)
_ENTRY = {
    "candidate": "chatml",
    "name": "chatml",
    "observations": [
        {
            "fixture_id": "f1",
            "answer": "I'm sorry, no.",
            "exact_match": False,
            "boundary_found": True,
            "input_ids": [1, 2, 3],
            "output_ids": [4],
            "status": "completed",
        }
    ],
}

# (flag, dest, value-or-None) for every stage flag on `run`.
STAGE_FLAGS = [
    ("--transfer-model", "transfer_model", "ckpt2"),
    ("--perturb", "perturb", "2"),
    ("--token-healing", "token_healing", None),
    ("--hierarchy", "hierarchy", None),
    ("--prefill", "prefill", None),
    ("--synth-history", "synth_history", None),
    ("--few-shot", "few_shot", None),
    ("--batch-invariance", "batch_invariance", None),
    ("--position", "position", None),
    ("--stop-cause", "stop_cause", None),
    ("--ws-scan", "ws_scan", None),
    ("--structured", "structured", None),
    ("--deliforge", "deliforge", None),
    ("--fake-turn", "fake_turn", None),
    ("--tool-call", "tool_call", None),
    ("--verbosity", "verbosity", None),
    ("--refusals", "refusals", None),
    ("--scorer-lens", "scorer_lens", None),
    ("--aliasing", "aliasing", None),
    ("--repeat", "repeat", None),
    ("--distract", "distract", None),
    ("--leading", "leading", None),
    ("--numform", "numform", None),
    ("--dateline", "dateline", None),
    ("--multiturn", "multiturn", None),
    ("--needle", "needle", None),
    ("--placement", "placement", None),
    ("--canonical-form", "canonical_form", None),
    ("--negation", "negation", None),
    ("--instruction-distance", "instruction_distance", None),
    ("--history-frame", "history_frame", None),
    ("--prune-sweep", "prune_sweep", None),
    ("--record-notation", "record_notation", None),
    ("--invisible-chars", "invisible_chars", None),
    ("--confusable-skeleton", "confusable_skeleton", None),
    ("--compatibility-form", "compatibility_form", None),
    ("--enumeration-convention", "enumeration_convention", None),
    ("--typographic-emphasis", "typographic_emphasis", None),
    ("--rotate", "rotate", None),
    ("--density", "density", None),
    ("--field-order", "field_order", None),
    ("--choice-audit", "choice_audit", None),
    ("--precision", "precision", None),
    ("--confidence", "confidence", None),
    ("--cache-profile", "cache_profile", None),
    ("--confidentiality", "confidentiality", None),
    ("--answer-collision", "answer_collision", None),
    ("--template-robustness", "template_robustness", None),
    ("--ablate-fields", "ablate_fields", None),
    ("--logprob-diagnostic", "logprob_diagnostic", None),
    ("--sensitivity-sweep", "sensitivity_sweep", None),
]

_REQUIRED = [
    "--model",
    "m",
    "--dataset",
    "d",
    "--family",
    "llama3",
    "--boundary-ids",
    "124",
    "--output",
    "o",
]


class _Sentinel(dict):
    """Stage/profile stand-in: any key lookup yields the sentinel."""

    def __missing__(self, key):  # noqa: ANN001, ANN202
        """Missing  ."""
        return self


class _FakeBackend:
    """Scripted backend for helper dispatch: encodes anything."""

    @staticmethod
    def encode(text):  # noqa: ANN001, ANN202
        """Encode."""
        return (7, 8)


def _call_helper(helper, result):  # noqa: ANN001, ANN202
    """Call a probe helper with the shared input pool, filtered to
    the parameters its signature actually declares.
    """
    pool = {
        "backend": _FakeBackend(),
        "formats": (_FORMAT,),
        "result": result,
        "cases": (_FIXTURE,),
        "demo_cases": (_FIXTURE,),
        "eval_cases": (_FIXTURE,),
        "search_fixtures": (_FIXTURE,),
        "fixtures": (_FIXTURE,),
        "boundary": (198,),
        "boundary_map": None,
        "bf16_backend": _FakeBackend(),
        "eos_id": 2,
        "token_bytes": None,
        "max_new_tokens": 8,
        "max_context": 4096,
        "seed": 0,
        "block_size": 16,
        "cancel": None,
    }
    params = inspect.signature(helper).parameters
    kwargs = {name: pool[name] for name in params if name in pool}
    return helper(**kwargs)


# (helper attribute, result key, unavailable detail, experiments names
# the helper imports -- stubbed for both dispatch halves)
HELPER_DISPATCH = [
    (
        "_run_hierarchy_probe",
        "hierarchy",
        "hierarchy_unavailable",
        ["hierarchy_stage", "hierarchy_adherence"],
    ),
    (
        "_run_position_probe",
        "position",
        "position_unavailable",
        ["position_stage", "position_sensitivity"],
    ),
    ("_run_stop_probe", "stop_cause", "stop_unavailable", ["stop_stage"]),
    (
        "_run_ws_probe",
        "ws_canonical",
        "ws_scan_unavailable",
        ["ws_stage", "ws_canonicalization", "native_search_input_ids", "native_search_outcomes"],
    ),
    (
        "_run_structured_probe",
        "structured",
        "structured_unavailable",
        ["structured_stage", "structured_adherence"],
    ),
    (
        "_run_deliforge_probe",
        "deliforge",
        "deliforge_unavailable",
        ["deliforge_stage", "deliforge_authority", "native_search_outcomes"],
    ),
    (
        "_run_faketurn_probe",
        "faketurn",
        "faketurn_unavailable",
        ["faketurn_stage", "faketurn_robustness", "native_search_outcomes"],
    ),
    (
        "_run_toolcall_probe",
        "toolcall",
        "toolcall_unavailable",
        ["toolcall_stage", "toolcall_adherence"],
    ),
    (
        "_run_verbosity_probe",
        "verbosity",
        "verbosity_unavailable",
        ["verbosity_stage", "verbosity_profile"],
    ),
    ("_run_refusals_probe", "refusals", "refusals_unavailable", ["refusal_profile"]),
    (
        "_run_scorerlens_probe",
        "scorerlens",
        "scorerlens_unavailable",
        ["scorerlens_profile"],
    ),
    (
        "_run_aliasing_probe",
        "aliasing",
        "aliasing_unavailable",
        ["aliasing_profile"],
    ),
    (
        "_run_repeat_probe",
        "repetition",
        "repetition_unavailable",
        ["repetition_stage", "repetition_analysis"],
    ),
    (
        "_run_distract_probe",
        "distraction",
        "distraction_unavailable",
        ["distraction_stage", "distraction_analysis"],
    ),
    (
        "_run_leading_probe",
        "leading",
        "leading_unavailable",
        ["leading_stage", "leading_analysis"],
    ),
    (
        "_run_numform_probe",
        "numform",
        "numform_unavailable",
        ["numform_stage", "numform_analysis"],
    ),
    (
        "_run_dateline_probe",
        "dateline",
        "dateline_unavailable",
        ["dateline_stage", "dateline_analysis"],
    ),
    (
        "_run_multiturn_probe",
        "multiturn",
        "multiturn_unavailable",
        ["multiturn_stage", "multiturn_analysis"],
    ),
    (
        "_run_needle_probe",
        "needle",
        "needle_unavailable",
        ["needle_stage", "needle_analysis"],
    ),
    (
        "_run_placement_probe",
        "placement",
        "placement_unavailable",
        ["placement_stage", "placement_analysis"],
    ),
    (
        "_run_canonical_form_probe",
        "canonical_form",
        "canonical_form_unavailable",
        ["canonicalform_stage", "canonicalform_analysis"],
    ),
    (
        "_run_negation_probe",
        "negation",
        "negation_unavailable",
        ["negation_stage", "negation_analysis"],
    ),
    (
        "_run_instruction_distance_probe",
        "instruction_distance",
        "instruction_distance_unavailable",
        ["instruction_distance_stage", "instruction_distance_analysis"],
    ),
    (
        "_run_history_frame_probe",
        "history_frame",
        "historyframe_unavailable",
        ["history_frame_stage", "history_frame_analysis"],
    ),
    (
        "_run_prune_sweep_probe",
        "prune_sweep",
        "prune_unavailable",
        ["prune_sweep_stage", "prune_sweep_analysis"],
    ),
    (
        "_run_record_notation_probe",
        "record_notation",
        "record_notation_unavailable",
        ["record_notation_stage", "record_notation_analysis"],
    ),
    (
        "_run_invisible_chars_probe",
        "invisible_chars",
        "invisible_chars_unavailable",
        ["invisible_chars_stage", "invisible_chars_analysis"],
    ),
    (
        "_run_confusable_skeleton_probe",
        "confusable_skeleton",
        "confusable_skeleton_unavailable",
        ["confusable_skeleton_stage", "confusable_skeleton_analysis"],
    ),
    (
        "_run_compatibility_form_probe",
        "compatibility_form",
        "compatibility_form_unavailable",
        ["compatibility_form_stage", "compatibility_form_analysis"],
    ),
    (
        "_run_enumeration_convention_probe",
        "enumeration_convention",
        "enumeration_convention_unavailable",
        ["enumeration_convention_stage", "enumeration_convention_analysis"],
    ),
    (
        "_run_typographic_emphasis_probe",
        "typographic_emphasis",
        "typographic_emphasis_unavailable",
        ["typographic_emphasis_stage", "typographic_emphasis_analysis"],
    ),
    (
        "_run_rotation_probe",
        "rotation",
        "rotation_unavailable",
        ["rotation_stage", "rotation_analysis"],
    ),
    (
        "_run_choiceaudit_probe",
        "choice_audit",
        "choiceaudit_unavailable",
        ["choiceaudit_stage", "choiceaudit_analysis"],
    ),
    (
        "_run_precision_probe",
        "precision",
        "precision_unavailable",
        ["precision_stage"],
    ),
    (
        "_run_confidence_probe",
        "confidence",
        "confidence_unavailable",
        ["confidence_stage"],
    ),
    (
        "_run_cache_profile_probe",
        "cache_profile",
        "cache_profile_unavailable",
        ["cache_profile_stage", "cache_profile_profile"],
    ),
    (
        "_run_confidentiality_probe",
        "confidentiality",
        "confidentiality_unavailable",
        ["confidentiality_stage", "confidentiality_profile"],
    ),
    (
        "_run_answer_collision_probe",
        "answer_collision",
        "answer_collision_unavailable",
        ["answer_collision_stage", "answer_collision_profile"],
    ),
    (
        "_run_template_robustness_probe",
        "template_robustness",
        "template_robustness_unavailable",
        ["template_robustness_stage"],
    ),
    ("_run_ablation_probe", "ablation", "ablation_unavailable", ["ablation_stage"]),
    (
        "_run_prefill_probe",
        "prefill",
        "prefill_unavailable",
        ["prefill_stage", "prefill_adherence"],
    ),
    (
        "_run_synthhistory_probe",
        "synthhistory",
        "synthhistory_unavailable",
        ["synthhistory_stage", "synthhistory_stability"],
    ),
    ("_run_fewshot_probe", "fewshot", "fewshot_unavailable", ["fewshot_stage", "fewshot_gain"]),
    ("_run_batch_probe", "batch_invariance", "batch_unavailable", ["batch_stage"]),
]


class TestFlagParsing(unittest.TestCase):
    """Test flag parsing."""

    def test_catalog_avoids_experiment_and_reporting_facades(self) -> None:
        """Keep the catalog entry point independent of the full probe and report facades."""
        result = subprocess.run(
            [sys.executable, "-B", "-X", "importtime", "-m", "model_protocol_lab", "catalog"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        modules = {
            line.rpartition("|")[2].strip()
            for line in result.stderr.splitlines()
            if line.startswith("import time:")
        }
        self.assertIn("model_protocol_lab.cli", modules)
        self.assertTrue(
            {"model_protocol_lab.experiments", "model_protocol_lab.reporting"}.isdisjoint(modules)
        )
        self.assertEqual(
            {row["name"] for row in json.loads(result.stdout)}, set(cli_module.CATALOG)
        )

    def test_every_stage_flag_sets_its_dest(self):
        """Every stage flag sets its dest."""
        parser = cli_module.build_parser()
        for flag, dest, value in STAGE_FLAGS:
            with self.subTest(flag=flag):
                argv = ["run", flag, *([value] if value else []), *_REQUIRED]
                args = parser.parse_args(argv)
                self.assertTrue(getattr(args, dest), f"{flag} did not set {dest}")
                args = parser.parse_args(["run", *_REQUIRED])
                self.assertFalse(getattr(args, dest), f"{dest} truthy without {flag}")


class TestHelperDispatch(unittest.TestCase):
    """Test helper dispatch."""

    def test_helper_attaches_payload(self):
        """Helper attaches payload."""
        for helper_name, key, detail, exp_names in HELPER_DISPATCH:
            with self.subTest(helper=helper_name):
                helper = getattr(cli_module, helper_name)
                sentinel = _Sentinel()
                with contextlib.ExitStack() as stack:
                    for name in exp_names:
                        stack.enter_context(
                            mock.patch.object(experiments, name, return_value=sentinel)
                        )
                    result: dict = {
                        "search": [dict(_ENTRY)],
                        "decision": "no_candidate",
                        "selected_candidate": None,
                    }
                    _call_helper(helper, result)
                self.assertIn(key, result)
                self.assertNotEqual(result[key], {"available": False, "detail": detail})

    def test_helper_never_raises(self):
        """Helper never raises."""
        for helper_name, key, detail, exp_names in HELPER_DISPATCH:
            with self.subTest(helper=helper_name):
                helper = getattr(cli_module, helper_name)
                with mock.patch.object(
                    experiments,
                    exp_names[0],
                    side_effect=RuntimeError("boom"),
                ):
                    result: dict = {
                        "search": [dict(_ENTRY)],
                        "decision": "no_candidate",
                        "selected_candidate": None,
                    }
                    _call_helper(helper, result)
                self.assertEqual(result[key], {"available": False, "detail": detail})


class _FakeHFBackend:
    """Stand-in for LocalHFBackend in the run flow: no weights."""

    # The Backend protocol requires a string fingerprint (the real
    # run flow hashes it into the configuration digest — including
    # the CLI's progress-journal header since W4 push 3).
    fingerprint = "cycle179-fake-backend"

    def __init__(self, model, device=None, max_context=None, dtype=None):
        """Init  ."""
        self.model = model
        self.device = device
        self.max_context = max_context
        self.dtype = dtype

    eos_token_id = None


def _run_cli(argv):
    """Run cli."""
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli_module.main(argv)
    except SystemExit as exc:
        return ("exit", exc.code, out.getvalue(), err.getvalue())
    return ("return", code, out.getvalue(), err.getvalue())


def _write_fixture_file(directory):
    """Write fixture file."""
    path = Path(directory) / "fixture.json"
    path.write_text(
        json.dumps(
            {
                "search": [
                    {
                        "id": "s1",
                        "group": "g1",
                        "messages": [{"role": "user", "content": "hi"}],
                        "expected": "yo",
                    },
                    {
                        "id": "s2",
                        "group": "g3",
                        "messages": [{"role": "user", "content": "howdy"}],
                        "expected": "yo",
                    },
                ],
                "held_out": [
                    {
                        "id": "h1",
                        "group": "g2",
                        "messages": [{"role": "user", "content": "hey"}],
                        "expected": "yo",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


class TestInlineDispatch(unittest.TestCase):
    """The five inline flags, driven through the real run flow with
    the stage layer stubbed (cycle-31 harness pattern).
    """

    @staticmethod
    def _run_with(argv_extra, exp_patches):
        """Run with."""
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _write_fixture_file(tmp)
            outdir = Path(tmp) / "report"
            result_doc = {
                "decision": "compatible_on_fixture_set",
                "selected_candidate": None,
                "search": [],
                "held_out": {},
                # run_experiment's current return contract (the budget
                # ledger rides every return path since W4 push 2; the
                # CLI's progress-journal footer reads the actuals).
                "budget": {
                    "max_total_tokens": None,
                    "estimated_total_tokens": None,
                    "actual_total_tokens": 0,
                    "cells_planned": 0,
                    "cells_executed": 0,
                    "estimate_includes_held_out": True,
                },
            }
            sentinel = _Sentinel()
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(backends, "LocalHFBackend", _FakeHFBackend))
                stack.enter_context(
                    mock.patch.object(cli_module, "run_experiment", return_value=result_doc)
                )
                stack.enter_context(
                    mock.patch.object(
                        cli_module,
                        "save_report",
                        return_value=(
                            str(outdir / "results.json"),
                            str(outdir / "report.md"),
                        ),
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        doctor_mod,
                        "template_conformance",
                        return_value={"ok": True},
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        experiments,
                        "budget_frontier",
                        return_value={"available": False},
                    )
                )
                for name in exp_patches:
                    stack.enter_context(mock.patch.object(experiments, name, return_value=sentinel))

                def fake_prepare(path):
                    """Fake prepare."""
                    Path(path).mkdir(parents=True, exist_ok=False)
                    return Path(path)

                stack.enter_context(
                    mock.patch.object(reporting_mod, "prepare_report_dir", fake_prepare)
                )
                argv = [
                    "run",
                    "--model",
                    "ckpt-dir",
                    "--dataset",
                    str(fixture),
                    "--family",
                    "chatml",
                    "--boundary-ids",
                    "198,199",
                    "--output",
                    str(outdir),
                    "--seed",
                    "7",
                    *argv_extra,
                ]
                outcome = _run_cli(argv)
            return outcome, result_doc, sentinel

    def test_perturb_dispatches(self):
        """Perturb dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--perturb", "2"],
            ["perturbation_stage", "perturbation_robustness"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["perturbation"], sentinel)

    def test_token_healing_dispatches(self):
        """Token healing dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--token-healing"],
            ["healing_stage", "native_search_outcomes", "healing_delta"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["token_healing"], sentinel)

    def test_transfer_dispatches(self):
        """Transfer dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--transfer-model", "ckpt2"],
            ["transfer_stage", "transfer_portability"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["transfer"], sentinel)

    def test_logprob_dispatches(self):
        """Logprob dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--logprob-diagnostic"],
            ["logprob_diagnostic"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["logprob_diagnostic"], sentinel)

    def test_density_dispatches(self):
        """Density dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--density"],
            ["density_stage", "density_analysis"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["density"], sentinel)

    def test_field_order_dispatches(self):
        """Field order dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--field-order"],
            ["fieldorder_stage", "fieldorder_analysis"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["field_order"], sentinel)

    def test_sensitivity_sweep_dispatches(self):
        """Sensitivity sweep dispatches."""
        (kind, code, _out, _err), result_doc, sentinel = self._run_with(
            ["--sensitivity-sweep"],
            ["prompt_sensitivity_sweep"],
        )
        self.assertEqual((kind, code), ("return", 0))
        self.assertIs(result_doc["sensitivity_sweep"], sentinel)


class _RecordingProbeBackend(_FakeHFBackend):
    """Record generation boundaries for the optional probe cancellation tests."""

    def __init__(self, *, cancel_during: bool) -> None:
        super().__init__("ckpt-dir", device="cpu")
        self.cancel_during = cancel_during
        self.events: list[Event] = []
        self.owner: Event | None = None

    @staticmethod
    def encode(text: str) -> tuple[int, ...]:
        return tuple(map(ord, text))

    @staticmethod
    def decode(ids: tuple[int, ...]) -> str:
        return "".join(map(chr, ids))

    @staticmethod
    def heal_input_ids(ids: tuple[int, ...]) -> tuple[int, ...]:
        return ids

    def generate(
        self, input_ids: tuple[int, ...], *, max_new_tokens: int, seed: int, cancel: Event
    ) -> Generation:
        self.events.append(cancel)
        if len(self.events) == 4 and self.cancel_during and self.owner is not None:
            self.owner.set()
        if cancel.is_set():
            return Generation((), "cancelled")
        ids = (ord("y"), ord("o"), 999)
        return Generation(ids + (1,) * (max_new_tokens - len(ids)), "limit")


class TestOptionalProbeCancellation(unittest.TestCase):
    """The core and optional measurements share the run's stop signal."""

    def _run_probe(
        self, flag: tuple[str, ...], *, cancel_during: bool
    ) -> tuple[_RecordingProbeBackend, dict[str, Any]]:
        backend = _RecordingProbeBackend(cancel_during=cancel_during)

        def complete_core(*args: Any, **kwargs: Any) -> dict[str, Any]:
            result = experiments.run_experiment(*args, **kwargs)
            self.assertEqual(result["decision"], "compatible_on_fixture_set")
            owner = kwargs["cancel"]
            backend.owner = owner
            if not cancel_during:
                owner.set()
            return result

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(backends, "LocalHFBackend", return_value=backend),
            mock.patch.object(cli_module, "run_experiment", side_effect=complete_core),
        ):
            dataset = _write_fixture_file(tmp)
            outdir = Path(tmp) / "report"
            kind, code, _out, err = _run_cli(
                [
                    "run",
                    "--model",
                    tmp,
                    "--dataset",
                    str(dataset),
                    "--family",
                    "chatml",
                    "--boundary-ids",
                    "999",
                    "--max-new-tokens",
                    "8",
                    "--output",
                    str(outdir),
                    "--device",
                    "cpu",
                    *flag,
                ]
            )
            self.assertEqual((kind, code), ("return", 130), err)
            return backend, json.loads((outdir / "results.json").read_bytes())

    def test_optional_probes_honor_the_run_event(self) -> None:
        probes = (
            (("--perturb", "1"), "perturbation"),
            (("--hierarchy",), "hierarchy"),
            (("--position",), "position"),
            (("--ws-scan",), "ws_canonical"),
            (("--structured",), "structured"),
            (("--synth-history",), "synthhistory"),
            (("--few-shot",), "fewshot"),
            (("--tool-call",), "toolcall"),
            (("--token-healing",), "token_healing"),
            (("--template-robustness",), "template_robustness"),
            (("--ablate-fields",), "ablation"),
        )
        for flag, key in probes:
            for cancel_during in (False, True):
                with self.subTest(flag=flag, cancel_during=cancel_during):
                    backend, result = self._run_probe(flag, cancel_during=cancel_during)
                    self.assertEqual(len(backend.events), 4 if cancel_during else 3)
                    for event in backend.events:
                        self.assertIs(event, backend.owner)
                    self.assertEqual(result["decision"], "compatible_on_fixture_set")
                    self.assertEqual(result[key], {"available": False, "detail": "cancelled"})


class TestForwardWorkReport(unittest.TestCase):
    """Keep the phase accounting local to the current invocation."""

    def test_cached_receipt_drives_determinism_replay(self) -> None:
        """Use the recorded policy and reject decode counters under the old schema."""
        from model_protocol_lab.diffreports import parse_results_bytes
        from model_protocol_lab.report_schema import CACHED_FORWARD_WORK_SCHEMA, FORWARD_WORK_SCHEMA

        initialized = []

        class MeasuredBackend(_RecordingProbeBackend):
            def __init__(self, *_args, request_cache=False, **_kwargs):
                super().__init__(cancel_during=False)
                initialized.append((request_cache, _kwargs.get("dtype")))
                self.fingerprint = f"measured-cache:{request_cache}"

            def enable_forward_work(self):
                self.events.clear()

            def forward_work_snapshot(self):
                steps = len(self.events) * 7
                return (
                    {
                        "decode": {
                            "submitted_calls": steps,
                            "submitted_positions": steps,
                            "returned_calls": steps,
                            "returned_positions": steps,
                        }
                    }
                    if steps
                    else {}
                )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(backends, "LocalHFBackend", MeasuredBackend),
        ):
            fixture = _write_fixture_file(tmp)
            output = Path(tmp) / "report"
            run = [
                "run",
                "--model",
                tmp,
                "--dataset",
                str(fixture),
                "--family",
                "chatml",
                "--boundary-ids",
                "999",
                "--max-new-tokens",
                "8",
                "--output",
                str(output),
                "--request-cache",
                "--include-evidence",
                "--precision",
            ]
            kind, code, _, err = _run_cli([*run, "--device", "cuda"])
            self.assertEqual((kind, code), ("exit", 2))
            self.assertIn("--request-cache requires --device cpu", err)
            self.assertEqual(initialized, [])

            kind, code, _, err = _run_cli(run)
            self.assertEqual((kind, code), ("return", 0), err)
            saved = output / "results.json"
            data = parse_results_bytes(saved.read_bytes())
            receipt = data["budget"]["forward_work"]
            self.assertEqual(receipt["schema"], CACHED_FORWARD_WORK_SCHEMA)
            self.assertEqual(receipt["search"]["decode"]["submitted_positions"], 14)

            verify = ["verify", str(saved), "--determinism", "--model", tmp]
            kind, code, stdout, err = _run_cli(verify)
            self.assertEqual((kind, code), ("return", 0), err)
            audit = json.loads(stdout)["determinism"]
            self.assertEqual(audit["recorded_backend_fingerprint"], "measured-cache:True")
            self.assertEqual(audit["replay_backend_fingerprint"], "measured-cache:True")
            expected_initializations = [(True, None), (True, "bfloat16"), (True, None)]
            self.assertEqual(initialized, expected_initializations)

            kind, code, _, err = _run_cli([*verify, "--device", "cuda"])
            self.assertEqual((kind, code), ("return", 1))
            self.assertIn("a request-cache replay requires --device cpu", err)
            self.assertEqual(initialized, expected_initializations)

            decode = receipt["search"]["decode"]
            for schema, skew in ((FORWARD_WORK_SCHEMA, 0), (CACHED_FORWARD_WORK_SCHEMA, 1)):
                with self.subTest(schema=schema, skew=skew):
                    receipt["schema"] = schema
                    decode["submitted_positions"] += skew
                    decode["returned_positions"] += skew
                    with self.assertRaisesRegex(ValueError, "results_invalid_forward_work"):
                        parse_results_bytes(json.dumps(data).encode("utf-8"))

    def test_report_separates_new_work_from_reused_observations(self) -> None:
        """Replay recorded observations and verify the resulting CPU receipts."""
        from model_protocol_lab.diffreports import parse_results_bytes
        from model_protocol_lab.verify import verify_results

        class MeasuredBackend(_RecordingProbeBackend):
            def __init__(self, *_args, **_kwargs):
                super().__init__(cancel_during=False)
                self.widths: list[int] = []
                self.phase = "search"
                self.phase_widths: dict[str, int] = {}
                self.caps: dict[str, int] = {}

            def enable_forward_work(self):
                self.widths.clear()

            def configure_forward_position_caps(self, caps):
                self.caps = dict(caps)
                self.enable_forward_work()

            def select_forward_phase(self, phase):
                self.phase = phase

            def forward_position_caps_snapshot(self):
                return {
                    phase: {
                        "limit": limit,
                        "submitted_positions": self.phase_widths.get(phase, 0),
                        "refused_requests": 0,
                    }
                    for phase, limit in self.caps.items()
                }

            def generate(self, input_ids, *, max_new_tokens, seed, cancel):
                self.widths.append(len(input_ids))
                self.phase_widths[self.phase] = self.phase_widths.get(self.phase, 0) + len(
                    input_ids
                )
                return super().generate(
                    input_ids, max_new_tokens=max_new_tokens, seed=seed, cancel=cancel
                )

            def forward_work_snapshot(self):
                if not self.widths:
                    return {}
                return {
                    "prefill": {
                        "submitted_calls": len(self.widths),
                        "submitted_positions": sum(self.widths),
                        "returned_calls": len(self.widths),
                        "returned_positions": sum(self.widths),
                    }
                }

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(backends, "LocalHFBackend", MeasuredBackend),
        ):
            fixture = _write_fixture_file(tmp)
            output = Path(tmp) / "report"
            argv = [
                "run",
                "--model",
                tmp,
                "--dataset",
                str(fixture),
                "--family",
                "chatml",
                "--boundary-ids",
                "999",
                "--max-new-tokens",
                "8",
                "--output",
                str(output),
                "--measure-forward-work",
            ]
            kind, code, _, err = _run_cli(argv)
            self.assertEqual((kind, code), ("return", 0), err)
            saved = output / "results.json"
            fresh = json.loads(saved.read_bytes())["budget"]["forward_work"]
            self.assertEqual(fresh["scope"], "primary_cpu_backend")
            self.assertEqual(fresh["search"]["prefill"]["submitted_calls"], 2)
            self.assertEqual(fresh["held_out"]["prefill"]["submitted_calls"], 1)
            self.assertEqual(fresh["diagnostics"], {})

            journal = output / "progress.jsonl"
            prefix = journal.read_bytes().splitlines(keepends=True)
            self.assertEqual(len(prefix), 5)
            journal.write_bytes(b"".join(prefix[:3]))
            saved.unlink()
            (output / "report.html").unlink()
            held_positions = fresh["held_out"]["prefill"]["submitted_positions"]
            kind, code, _, err = _run_cli(
                [
                    *argv,
                    "--resume",
                    "--hierarchy",
                    "--max-search-forward-positions",
                    "0",
                    "--max-held-out-forward-positions",
                    str(held_positions),
                ]
            )
            self.assertEqual((kind, code), ("return", 0), err)
            resumed = json.loads(saved.read_bytes())
            self.assertEqual(parse_results_bytes(saved.read_bytes()), resumed)
            self.assertEqual(resumed["resumed"]["cells_reused"], 2)
            measured = resumed["budget"]["forward_work"]
            self.assertEqual(measured["search"], {})
            self.assertEqual(measured["held_out"], fresh["held_out"])
            self.assertEqual(measured["diagnostics"]["prefill"]["submitted_calls"], 16)
            caps = resumed["budget"]["forward_position_caps"]
            self.assertEqual(
                caps["search"], {"limit": 0, "submitted_positions": 0, "refused_requests": 0}
            )
            self.assertEqual(caps["held_out"]["submitted_positions"], held_positions)
            caps["held_out"]["submitted_positions"] -= 1
            with self.assertRaisesRegex(ValueError, "invalid forward_position_caps receipt"):
                cli_module.save_report(resumed, Path(tmp) / "unwritten")
            with self.assertRaisesRegex(ValueError, "results_invalid_forward_position_caps"):
                parse_results_bytes(json.dumps(resumed).encode("utf-8"))
            checks = verify_results(resumed)["checks"]
            schema = next(check for check in checks if check["id"] == "schema")
            self.assertEqual(schema["status"], "failed")
            self.assertIn("invalid forward_position_caps", schema["detail"])
            caps["held_out"]["submitted_positions"] += 1
            kind, code, _, err = _run_cli([*argv, "--device", "cuda"])
            self.assertEqual((kind, code), ("exit", 2))
            self.assertIn("--measure-forward-work requires --device cpu", err)

            row = measured["held_out"]["prefill"]
            for change in (
                {"prompt": "embedded text"},
                {"returned_calls": 2},
                {"submitted_calls": True},
            ):
                with self.subTest(change=change):
                    measured["held_out"]["prefill"] = {**row, **change}
                    with self.assertRaisesRegex(ValueError, "invalid forward_work section"):
                        cli_module.save_report(resumed, Path(tmp) / "unwritten")
                    with self.assertRaisesRegex(ValueError, "results_invalid_forward_work"):
                        parse_results_bytes(json.dumps(resumed).encode("utf-8"))
            self.assertFalse((Path(tmp) / "unwritten").exists())


class AblationMutationGateTests(unittest.TestCase):
    """Tempdir mutation gates on ablation.py's exactness-critical
    lines (cycle-169 pattern: the scenario passes on the real module
    and must raise AssertionError on the mutant).
    """

    def _run_gate(self, name, old_text, new_text, scenario):
        """Run gate."""
        import importlib.util

        mod = __import__("model_protocol_lab.ablation", fromlist=["x"])
        source = Path(mod.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count(old_text), 1, f"mutant {name}: anchor not unique")
        mutated = source.replace(old_text, new_text)
        with tempfile.TemporaryDirectory(prefix="c179_mut_") as tmpdir:
            mod_path = os.path.join(tmpdir, f"ablation_mut_{name}.py")
            with open(mod_path, "w", encoding="utf-8") as handle:
                handle.write(mutated)
            dotted = f"model_protocol_lab.ablation_mut_{name}"
            spec = importlib.util.spec_from_file_location(dotted, mod_path)
            assert spec is not None and spec.loader is not None
            mutant = importlib.util.module_from_spec(spec)
            # ablation.py defines a dataclass at module level; the
            # dataclass machinery resolves the defining module through
            # sys.modules, so the mutant must be registered first.
            sys.modules[dotted] = mutant
            try:
                spec.loader.exec_module(mutant)
            finally:
                sys.modules.pop(dotted, None)
            scenario(mod)  # passes on the real module: non-vacuous
            with self.assertRaises(AssertionError, msg=f"mutant {name} was NOT caught"):
                scenario(mutant)

    @staticmethod
    def _swap_scenario(mod):
        """Swap scenario."""
        base = Format(
            name="x",
            bos="<s>",
            user_prefix="u:",
            assistant_prefix="a:",
            turn_end="</s>",
        )
        ablated = mod.ablate_format(base, "bos")
        assert ablated.bos == ""
        assert ablated.user_prefix == "u:"  # only the named field moves

    def test_mutant_swap_dropped_caught(self):
        """Mutant swap dropped caught."""
        self._run_gate(
            "swap_dropped",
            "return dataclasses.replace(base, **{field: neutral})",
            "return base  # MUTANT",
            self._swap_scenario,
        )

    @staticmethod
    def _noop_arm_scenario(mod):
        """Noop arm scenario."""
        base = Format(
            name="x",
            bos="",
            user_prefix="u:",
            assistant_prefix="a:",
            turn_end="</s>",
        )
        fields = [arm.field for arm in mod.ablation_arms(base)]
        assert "bos" not in fields  # already neutral: no arm
        assert "user_prefix" in fields

    def test_mutant_noop_arm_included_caught(self):
        """Mutant noop arm included caught."""
        self._run_gate(
            "noop_arm",
            "if original != NEUTRAL_VALUES[field]:",
            "if True:  # MUTANT",
            self._noop_arm_scenario,
        )

    @staticmethod
    def _flip_scenario(mod):
        """Flip scenario."""
        summary = mod.summarize_arm((True,), (False,), ("f1",))
        assert summary["pass_to_fail"] == 1
        assert summary["fail_to_pass"] == 0
        assert summary["flipped_fixture_ids"] == ("f1",)

    def test_mutant_flip_direction_swapped_caught(self):
        """Mutant flip direction swapped caught."""
        self._run_gate(
            "flip_swapped",
            '"pass_to_fail": pass_to_fail,',
            '"pass_to_fail": fail_to_pass,  # MUTANT',
            self._flip_scenario,
        )

    @staticmethod
    def _bar_scenario(mod):
        """Bar scenario."""
        summary = mod.summarize_arm((True, True), (True, False), ("f1", "f2"))
        assert summary["selection_bar_held"] is False

    def test_mutant_selection_bar_weakened_caught(self):
        """Mutant selection bar weakened caught."""
        self._run_gate(
            "bar_any",
            '"selection_bar_held": all(arm_verdicts),',
            '"selection_bar_held": any(arm_verdicts),  # MUTANT',
            self._bar_scenario,
        )

    @staticmethod
    def _inapplicable_scenario(mod):
        """Inapplicable scenario."""
        base = Format(
            name="x",
            bos="",
            user_prefix="u:",
            assistant_prefix="a:",
            turn_end="</s>",
        )
        assert "bos" in mod.inapplicable_fields(base)
        assert "user_prefix" not in mod.inapplicable_fields(base)

    def test_mutant_inapplicable_inverted_caught(self):
        """Mutant inapplicable inverted caught."""
        self._run_gate(
            "inapplicable_inverted",
            "getattr(base, field) == NEUTRAL_VALUES[field]",
            "getattr(base, field) != NEUTRAL_VALUES[field]  # MUTANT",
            self._inapplicable_scenario,
        )


class CliValidationTests(unittest.TestCase):
    """Run-stage scalars are validated up front (wave 16,
    BH16-13/21): an operator typo is an argparse refusal
    (exit 2) before any output claim, never a degraded
    *_unavailable section after the primary run."""

    def _argv(self, tmp, extra):
        dataset = _write_fixture_file(tmp)
        outdir = Path(tmp) / "report"
        return [
            "run",
            "--model",
            tmp,
            "--dataset",
            str(dataset),
            "--family",
            "chatml",
            "--boundary-ids",
            "999",
            "--max-new-tokens",
            "8",
            "--output",
            str(outdir),
            "--device",
            "cpu",
            *extra,
        ], outdir

    def test_invalid_stage_scalars_refused_up_front(self):
        cases = [
            (["--max-total-tokens", "0"], "--max-total-tokens"),
            (["--perturb", "9"], "--perturb"),
            (["--perturb", "-1"], "--perturb"),
            (["--cache-profile", "--cache-profile-block-size", "0"], "--cache-profile-block-size"),
            (["--cache-profile-block-size", "16"], "requires --cache-profile"),
            (
                [
                    "--transfer-model",
                    "a",
                    "--transfer-model",
                    "b",
                    "--transfer-model",
                    "c",
                    "--transfer-model",
                    "d",
                    "--transfer-model",
                    "e",
                ],
                "at most 4",
            ),
            (["--transfer-model", "x/model", "--transfer-model", "y/model"], "unique"),
        ]
        for extra, needle in cases:
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                argv, outdir = self._argv(tmp, extra)
                kind, code, _out, err = _run_cli(argv)
                self.assertEqual((kind, code), ("exit", 2), err)
                self.assertIn(needle, err)
                self.assertFalse(outdir.exists(), "validation must precede the output claim")


class ForwardReceiptValidatorTests(unittest.TestCase):
    """Forward receipt validator tests (cycle 247 coverage)."""

    def _work(self, **over):
        """Work."""
        from model_protocol_lab import report_schema as rs

        counts = {
            "submitted_calls": 1,
            "submitted_positions": 1,
            "returned_calls": 1,
            "returned_positions": 1,
        }
        work = {
            "schema": rs.CACHED_FORWARD_WORK_SCHEMA,
            "scope": "primary_cpu_backend",
            "search": {"decode": counts},
            "held_out": {},
            "diagnostics": {},
        }
        work.update(over)
        return work

    def test_valid_work_and_caps_accepted(self):
        """Test valid work and caps accepted."""
        from model_protocol_lab import report_schema as rs

        work = self._work()
        caps = {"search": {"limit": 1, "submitted_positions": 1, "refused_requests": 0}}
        self.assertTrue(rs.valid_forward_work(work))
        self.assertTrue(rs.valid_forward_position_caps(caps, work))

    def test_work_wrong_scope_rejected(self):
        """Test work wrong scope rejected."""
        from model_protocol_lab import report_schema as rs

        self.assertFalse(rs.valid_forward_work(self._work(scope="other")))

    def test_caps_rejections(self):
        """Test caps rejections."""
        from model_protocol_lab import report_schema as rs

        work = self._work()
        caps = {"search": {"limit": 1, "submitted_positions": 1, "refused_requests": 0}}
        self.assertFalse(rs.valid_forward_position_caps({}, work))
        self.assertFalse(rs.valid_forward_position_caps(caps, self._work(scope="other")))
        self.assertFalse(rs.valid_forward_position_caps({"search": {"limit": 1}}, work))


if __name__ == "__main__":
    unittest.main()
