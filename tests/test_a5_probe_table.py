"""A5 probe-table pins: completeness, pairing, order (pilot proof file).

Spec: docs/USAGE.md run-probe flags + registry Instrument cli_flag rows.
The dispatch table must cover every registry probe flag exactly once,
each row must drive its own section, and table order is dispatch order.
"""

from __future__ import annotations

import contextlib
import inspect
import unittest
from unittest import mock

from model_protocol_lab import cli as cli_module
from model_protocol_lab import experiments
from model_protocol_lab.registry import INSTRUMENTS

# Historical dispatch order (main() probe blocks, pre-A5 census).
EXPECTED_DEST_ORDER = [
    "perturb",
    "token_healing",
    "hierarchy",
    "prefill",
    "synth_history",
    "few_shot",
    "batch_invariance",
    "position",
    "stop_cause",
    "ws_scan",
    "structured",
    "deliforge",
    "fake_turn",
    "tool_call",
    "verbosity",
    "refusals",
    "scorer_lens",
    "aliasing",
    "repeat",
    "distract",
    "leading",
    "numform",
    "dateline",
    "multiturn",
    "needle",
    "placement",
    "canonical_form",
    "negation",
    "instruction_distance",
    "history_frame",
    "prune_sweep",
    "record_notation",
    "invisible_chars",
    "confusable_skeleton",
    "compatibility_form",
    "enumeration_convention",
    "typographic_emphasis",
    "rotate",
    "density",
    "field_order",
    "choice_audit",
    "precision",
    "confidence",
    "cache_profile",
    "confidentiality",
    "answer_collision",
    "template_robustness",
    "ablate_fields",
]

# Registry cli_flag rows that stay inline (not _run_*_probe helpers).
INLINE_FLAGS = {
    "--transfer-model",
    "--sensitivity-sweep",
    "--token-depth-sweep",
    "--logprob-diagnostic",
}


def _flag_to_dest(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


class TestProbeTableCompleteness(unittest.TestCase):
    def test_registry_probe_flags_match_table(self) -> None:
        registry_dests = {
            _flag_to_dest(row.cli_flag)
            for row in INSTRUMENTS
            if row.cli_flag and row.cli_flag not in INLINE_FLAGS
        }
        table_dests = [spec.dest for spec in cli_module._PROBE_TABLE if spec.dest is not None]
        self.assertEqual(sorted(table_dests), sorted(registry_dests))
        self.assertEqual(len(table_dests), len(set(table_dests)), "duplicate table dest")

    def test_table_order_is_dispatch_order(self) -> None:
        table_dests = [spec.dest for spec in cli_module._PROBE_TABLE if spec.dest is not None]
        self.assertEqual(table_dests, EXPECTED_DEST_ORDER)

    def test_hooks_at_historical_positions(self) -> None:
        kinds = [
            ("hook" if spec.hook is not None else spec.dest) for spec in cli_module._PROBE_TABLE
        ]
        self.assertEqual(kinds[:4], ["perturb", "hook", "hook", "token_healing"])


class TestProbeTablePairing(unittest.TestCase):
    def test_each_row_drives_its_section(self) -> None:
        # Drive every row's helper through the pool filter with the
        # experiments layer stubbed to raise: the helper must attach
        # exactly its row's unavailable marker under its row's section.
        pool = _fake_pool()
        for spec in cli_module._PROBE_TABLE:
            if spec.dest is None:
                continue
            with self.subTest(dest=spec.dest):
                helper = getattr(cli_module, spec.helper)
                result: dict = {
                    "search": [dict(_ENTRY)],
                    "decision": "no_candidate",
                    "selected_candidate": None,
                }
                row_pool = dict(pool, result=result)
                params = inspect.signature(helper).parameters
                kwargs = {k: row_pool[k] for k in params if k in row_pool}
                with contextlib.ExitStack() as stack:
                    for name in _experiments_names(helper):
                        stack.enter_context(
                            mock.patch.object(experiments, name, side_effect=RuntimeError("boom"))
                        )
                    helper(**kwargs)
                self.assertIn(spec.section, result, f"{spec.dest} did not attach {spec.section}")
                marker = result[spec.section]
                if isinstance(marker, dict) and marker.get("available") is False:
                    self.assertIn(
                        marker.get("detail"),
                        (spec.detail, "native_search_incomplete", "no_prompts", "cancelled"),
                        f"{spec.dest} marker detail drifted",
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
        }
    ],
}


class _FakeBackend:
    @staticmethod
    def encode(text):  # noqa: ANN001, ANN202
        return (7, 8)


def _fake_pool() -> dict:
    from model_protocol_lab.core import Fixture, Format, Message

    fmt = Format(
        name="chatml",
        bos="",
        user_prefix="u:",
        assistant_prefix="a:",
        turn_end="</s>",
    )
    fixture = Fixture(
        id="f1",
        messages=(Message(role="user", content="hi"),),
        expected="yo",
        group="g1",
    )
    return {
        "backend": _FakeBackend(),
        "formats": (fmt,),
        "result": {},
        "cases": (fixture,),
        "demo_cases": (fixture,),
        "eval_cases": (fixture,),
        "search_fixtures": (fixture,),
        "fixtures": (fixture,),
        "boundary": (198,),
        "boundary_map": None,
        "eos_id": 2,
        "token_bytes": None,
        "max_new_tokens": 8,
        "max_context": 4096,
        "seed": 0,
        "cancel": None,
        "n_variants": 2,
        "block_size": 16,
        "expected_digest": None,
        "bf16_backend": _FakeBackend(),
    }


def _experiments_names(helper) -> list[str]:
    import ast

    src = inspect.getsource(helper)
    names = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("experiments"):
            names.extend(a.name for a in node.names)
    return names


class TestStageAnalysisScaffoldContract(unittest.TestCase):
    """F1 delegations wire stage -> analysis in that order (A5 P2).

    The pairing drive cannot distinguish a swapped stage/analysis
    pair (both doubles raise or both return sentinels), so this
    contract uses distinguishable doubles: the stage returns a
    marker object, the analysis records its first argument, and
    the delegation must hand the analysis exactly the stage's
    output and store the analysis's return under its section.
    """

    def _delegation_names(self, helper) -> tuple[str, str] | None:
        import ast

        src = inspect.getsource(helper)
        for node in ast.walk(ast.parse(src)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "_run_stage_analysis_probe"
            ):
                stage = getattr(node.args[3], "value", "")
                analysis = getattr(node.args[4], "value", "")
                return str(stage), str(analysis)
        return None

    def test_stage_output_feeds_analysis(self) -> None:
        pool = _fake_pool()
        checked = 0
        for spec in cli_module._PROBE_TABLE:
            if spec.dest is None:
                continue
            helper = getattr(cli_module, spec.helper)
            names = self._delegation_names(helper)
            if names is None:
                continue
            stage_name, analysis_name = names
            with self.subTest(dest=spec.dest):
                self.assertTrue(stage_name.endswith("_stage"), stage_name)
                self.assertTrue(analysis_name.endswith("_analysis"), analysis_name)
                stage_marker = object()
                seen: dict = {}

                def fake_stage(*args, _seen=seen, _marker=stage_marker, **kwargs):
                    _seen["stage_kwargs"] = kwargs
                    return _marker

                def fake_analysis(stage, names_arg, _seen=seen):
                    _seen["analysis_stage"] = stage
                    _seen["analysis_names"] = names_arg
                    return {"available": True, "from": "analysis"}

                result: dict = {}
                boundary_map_marker = {"chatml": (198,)}
                row_pool = dict(pool, result=result, boundary_map=boundary_map_marker)
                params = inspect.signature(helper).parameters
                kwargs = {k: row_pool[k] for k in params if k in row_pool}
                with (
                    mock.patch.object(experiments, stage_name, fake_stage),
                    mock.patch.object(experiments, analysis_name, fake_analysis),
                ):
                    helper(**kwargs)
                self.assertIs(seen.get("analysis_stage"), stage_marker)
                self.assertEqual(result.get(spec.section), {"available": True, "from": "analysis"})
                self.assertEqual(seen["stage_kwargs"].get("boundary"), (198,))
                self.assertIs(seen["stage_kwargs"].get("boundary_map"), boundary_map_marker)
                checked += 1
        self.assertGreaterEqual(checked, 16)


class TestDispatchHookBranches(unittest.TestCase):
    """Hook/prepare branch behaviour of the dispatch table (A5 P1/P2)."""

    def test_prepare_precision_cancelled_skips_backend(self) -> None:
        import threading

        cancel = threading.Event()
        cancel.set()
        pool = {"args": mock.Mock(), "cancel": cancel, "cache_options": {}}
        cli_module._prepare_precision(pool)
        self.assertIsNone(pool["bf16_backend"])

    def test_prepare_precision_backend_failure_degrades(self) -> None:
        import threading

        from model_protocol_lab import backends

        pool = {
            "args": mock.Mock(model="m", device="cpu", max_context=64),
            "cancel": threading.Event(),
            "cache_options": {},
        }
        with mock.patch.object(backends, "LocalHFBackend", side_effect=RuntimeError("boom")):
            cli_module._prepare_precision(pool)
        self.assertIsNone(pool["bf16_backend"])

    def test_held_out_floor_ineligible_decision_marker(self) -> None:
        pool = {
            "result": {"decision": "no_candidate", "held_out": {"observations": []}},
            "args": mock.Mock(max_new_tokens=8),
        }
        cli_module._inline_held_out_budget_floor(pool)
        self.assertEqual(
            pool["result"]["held_out_budget_floor"],
            {"available": False, "detail": "held_out_incomplete"},
        )

    def test_held_out_floor_failure_marker(self) -> None:
        pool = {
            "result": {
                "decision": "compatible_on_fixture_set",
                "held_out": {"observations": [{"x": 1}]},
                "selected_boundary_token_ids": [198],
            },
            "args": mock.Mock(max_new_tokens=8),
        }
        with mock.patch.object(
            experiments, "held_out_budget_floor", side_effect=RuntimeError("boom")
        ):
            cli_module._inline_held_out_budget_floor(pool)
        self.assertEqual(
            pool["result"]["held_out_budget_floor"],
            {"available": False, "detail": "held_out_floor_unavailable"},
        )

    def test_boundary_audit_failure_marker(self) -> None:
        from model_protocol_lab import boundary_audit

        pool = {"result": {"search": []}, "backend": mock.Mock()}
        with mock.patch.object(
            boundary_audit, "audit_search_observations", side_effect=RuntimeError("boom")
        ):
            cli_module._inline_boundary_audit(pool)
        self.assertEqual(
            pool["result"]["boundary_audit"],
            {"available": False, "detail": "boundary_audit_unavailable"},
        )

    def test_scaffold_analysis_failure_marker(self) -> None:
        pool = _fake_pool()
        result: dict = {}
        with (
            mock.patch.object(experiments, "density_stage", return_value=object()),
            mock.patch.object(experiments, "density_analysis", side_effect=RuntimeError("boom")),
        ):
            cli_module._run_density_probe(
                pool["backend"],
                pool["formats"],
                result,
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                max_context=4096,
                seed=0,
                cancel=None,
            )
        self.assertEqual(result["density"], {"available": False, "detail": "density_unavailable"})


class TestNativeSearchScaffoldContract(unittest.TestCase):
    """F3 delegations keep the native-search guard semantics (A5 P3)."""

    def _result(self, decision="compatible_on_fixture_set"):
        return {
            "search": [dict(_ENTRY)],
            "decision": decision,
            "selected_candidate": "chatml",
        }

    def test_guard_blocks_failed_search(self) -> None:
        pool = _fake_pool()
        result = self._result(decision="failed")
        cli_module._run_repeat_probe(
            pool["backend"],
            pool["formats"],
            result,
            pool["cases"],
            boundary=pool["boundary"],
            boundary_map=None,
            max_new_tokens=8,
            max_context=4096,
            seed=0,
            cancel=None,
        )
        self.assertEqual(
            result["repetition"],
            {"available": False, "detail": "native_search_incomplete"},
        )

    def test_guard_blocks_malformed_search(self) -> None:
        pool = _fake_pool()
        result = self._result()
        result["search"] = "not-a-list"
        cli_module._run_repeat_probe(
            pool["backend"],
            pool["formats"],
            result,
            pool["cases"],
            boundary=pool["boundary"],
            boundary_map=None,
            max_new_tokens=8,
            max_context=4096,
            seed=0,
            cancel=None,
        )
        self.assertEqual(
            result["repetition"],
            {"available": False, "detail": "native_search_incomplete"},
        )

    def test_analysis_receives_stage_decision_selected(self) -> None:
        pool = _fake_pool()
        result = self._result()
        stage_marker = object()
        seen: dict = {}

        def fake_stage(*args, **kwargs):
            seen["stage_args"] = args
            return stage_marker

        def fake_analysis(stage, decision, selected, names):
            seen["analysis"] = (stage, decision, selected, names)
            return {"available": True}

        with (
            mock.patch.object(experiments, "repetition_stage", fake_stage),
            mock.patch.object(experiments, "repetition_analysis", fake_analysis),
        ):
            cli_module._run_repeat_probe(
                pool["backend"],
                pool["formats"],
                result,
                pool["cases"],
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                max_context=4096,
                seed=0,
                cancel=None,
            )
        stage, decision, selected, names = seen["analysis"]
        self.assertIs(stage, stage_marker)
        self.assertEqual(decision, "compatible_on_fixture_set")
        self.assertEqual(selected, "chatml")
        self.assertEqual(names, ("chatml",))
        self.assertEqual(result["repetition"], {"available": True})

    def test_stage_only_receives_result(self) -> None:
        pool = _fake_pool()
        result = self._result()
        seen: dict = {}

        def fake_stage(backend, formats, cases, res, **kwargs):
            seen["res"] = res
            return {"available": True, "from": "stage"}

        with mock.patch.object(experiments, "confidence_stage", fake_stage):
            cli_module._run_confidence_probe(
                pool["backend"],
                pool["formats"],
                result,
                pool["cases"],
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                seed=0,
                cancel=None,
            )
        self.assertIs(seen["res"], result)
        self.assertEqual(result["confidence"], {"available": True, "from": "stage"})


class TestCancelPairScaffoldContract(unittest.TestCase):
    """F2 delegations keep cancel-pair semantics (A5 P4)."""

    def _result(self):
        return {
            "search": [dict(_ENTRY)],
            "decision": "compatible_on_fixture_set",
            "selected_candidate": "chatml",
        }

    def _call_perturbation(self, result, cancel, n_variants=2):
        pool = _fake_pool()
        cli_module._run_perturbation_probe(
            pool["backend"],
            pool["formats"],
            result,
            pool["cases"],
            n_variants=n_variants,
            boundary=pool["boundary"],
            boundary_map=None,
            max_new_tokens=8,
            seed=0,
            cancel=cancel,
        )

    def test_pre_cancelled_marker_skips_stage(self) -> None:
        import threading

        cancel = threading.Event()
        cancel.set()
        result = self._result()
        with mock.patch.object(experiments, "perturbation_stage") as stage:
            self._call_perturbation(result, cancel)
        stage.assert_not_called()
        self.assertEqual(result["perturbation"], {"available": False, "detail": "cancelled"})

    def test_post_stage_cancel_withholds_analysis(self) -> None:
        import threading

        cancel = threading.Event()
        result = self._result()
        stage_marker = object()

        def fake_stage(*args, **kwargs):
            cancel.set()
            return stage_marker

        with (
            mock.patch.object(experiments, "perturbation_stage", fake_stage),
            mock.patch.object(experiments, "perturbation_robustness") as analysis,
        ):
            self._call_perturbation(result, cancel)
        analysis.assert_not_called()
        self.assertEqual(result["perturbation"], {"available": False, "detail": "cancelled"})

    def test_stage_output_feeds_analysis(self) -> None:
        result = self._result()
        stage_marker = object()
        seen: dict = {}

        def fake_analysis(selected, decision, names, stage):
            seen["args"] = (selected, decision, names, stage)
            return {"available": True, "from": "analysis"}

        with (
            mock.patch.object(experiments, "perturbation_stage", return_value=stage_marker),
            mock.patch.object(experiments, "perturbation_robustness", fake_analysis),
        ):
            self._call_perturbation(result, None)
        selected, decision, names, stage = seen["args"]
        self.assertEqual(selected, "chatml")
        self.assertEqual(decision, "compatible_on_fixture_set")
        self.assertEqual(names, ("chatml",))
        self.assertIs(stage, stage_marker)
        self.assertEqual(result["perturbation"], {"available": True, "from": "analysis"})

    def test_stage_failure_marker(self) -> None:
        result = self._result()
        with mock.patch.object(experiments, "perturbation_stage", side_effect=RuntimeError("boom")):
            self._call_perturbation(result, None)
        self.assertEqual(
            result["perturbation"], {"available": False, "detail": "perturbation_unavailable"}
        )

    def test_analysis_failure_marker(self) -> None:
        result = self._result()
        with (
            mock.patch.object(experiments, "perturbation_stage", return_value=object()),
            mock.patch.object(
                experiments, "perturbation_robustness", side_effect=RuntimeError("boom")
            ),
        ):
            self._call_perturbation(result, None)
        self.assertEqual(
            result["perturbation"], {"available": False, "detail": "perturbation_unavailable"}
        )

    def test_invalid_perturb_variants_marker(self) -> None:
        result = self._result()
        with mock.patch.object(experiments, "perturbation_stage") as stage:
            self._call_perturbation(result, None, n_variants=9)
        stage.assert_not_called()
        self.assertEqual(
            result["perturbation"], {"available": False, "detail": "perturbation_unavailable"}
        )

    def test_loop_sentinel_withholds_analysis(self) -> None:
        import threading

        cancel = threading.Event()
        pool = _fake_pool()
        result = self._result()
        calls: list = []

        def fake_stage(*args, **kwargs):
            calls.append(kwargs.get("position"))
            cancel.set()
            return {"available": True}

        with (
            mock.patch.object(experiments, "hierarchy_stage", fake_stage),
            mock.patch.object(experiments, "hierarchy_adherence") as analysis,
        ):
            cli_module._run_hierarchy_probe(
                pool["backend"],
                pool["formats"],
                result,
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                seed=0,
                cancel=cancel,
            )
        self.assertEqual(len(calls), 1)
        analysis.assert_not_called()
        self.assertEqual(result["hierarchy"], {"available": False, "detail": "cancelled"})

    def test_sentinel_return_withholds_analysis_without_cancel(self) -> None:
        result: dict = {}
        calls: list = []

        def stage_fn():
            return cli_module._PROBE_CANCELLED

        def analysis_fn(stage):
            calls.append(stage)
            return {"available": True}

        cli_module._run_cancel_pair_probe(
            result, "probe", "probe_unavailable", None, stage_fn, analysis_fn
        )
        self.assertEqual(calls, [])
        self.assertNotIn("probe", result)

    def test_fewshot_baseline_requires_named_held_out(self) -> None:
        pool = _fake_pool()
        fixtures = tuple(pool["eval_cases"])
        self.assertIsNone(
            cli_module._live_fewshot_baseline(
                {"configuration_digest": "digest"}, fixtures, "digest"
            )
        )
        self.assertIsNone(
            cli_module._live_fewshot_baseline(
                {
                    "configuration_digest": "digest",
                    "selected_candidate": "chatml",
                    "held_out": [],
                },
                fixtures,
                "digest",
            )
        )

    def test_choiceaudit_pre_cancelled_marker_skips_stage(self) -> None:
        import threading

        cancel = threading.Event()
        cancel.set()
        pool = _fake_pool()
        result = self._result()
        with mock.patch.object(experiments, "choiceaudit_stage") as stage:
            cli_module._run_choiceaudit_probe(
                pool["backend"], pool["formats"], result, pool["cases"], cancel=cancel
            )
        stage.assert_not_called()
        self.assertEqual(result["choice_audit"], {"available": False, "detail": "cancelled"})

    def test_choiceaudit_post_stage_cancel_withholds_analysis(self) -> None:
        import threading

        cancel = threading.Event()
        pool = _fake_pool()
        result = self._result()

        def fake_stage(*args, **kwargs):
            cancel.set()
            return {"available": True}

        with (
            mock.patch.object(experiments, "choiceaudit_stage", fake_stage),
            mock.patch.object(experiments, "choiceaudit_analysis") as analysis,
        ):
            cli_module._run_choiceaudit_probe(
                pool["backend"], pool["formats"], result, pool["cases"], cancel=cancel
            )
        analysis.assert_not_called()
        self.assertEqual(result["choice_audit"], {"available": False, "detail": "cancelled"})


class TestProfileScaffoldContract(unittest.TestCase):
    """F5 delegations keep profile/post-hoc semantics (A5 P5)."""

    def test_profile_success_stores_value(self) -> None:
        result: dict = {}
        with mock.patch.object(
            experiments, "refusal_profile", return_value={"available": True}
        ) as profile:
            cli_module._run_refusals_probe(result)
        profile.assert_called_once_with(result)
        self.assertEqual(result["refusals"], {"available": True})

    def test_profile_failure_marker(self) -> None:
        result: dict = {}
        with mock.patch.object(experiments, "refusal_profile", side_effect=RuntimeError("boom")):
            cli_module._run_refusals_probe(result)
        self.assertEqual(result["refusals"], {"available": False, "detail": "refusals_unavailable"})

    def test_scorerlens_joins_expected_by_fixture(self) -> None:
        pool = _fake_pool()
        result: dict = {}
        seen: dict = {}

        def fake_profile(res, expected_by_fixture):
            seen["expected"] = expected_by_fixture
            return {"available": True}

        with mock.patch.object(experiments, "scorerlens_profile", fake_profile):
            cli_module._run_scorerlens_probe(result, search_fixtures=pool["search_fixtures"])
        self.assertEqual(seen["expected"], {"f1": "yo"})
        self.assertEqual(result["scorerlens"], {"available": True})

    def test_verbosity_missing_search_marker(self) -> None:
        pool = _fake_pool()
        result = {"search": "not-a-list"}
        cli_module._run_verbosity_probe(
            result,
            pool["formats"],
            backend=pool["backend"],
            search_fixtures=pool["search_fixtures"],
            max_new_tokens=8,
        )
        self.assertEqual(
            result["verbosity"], {"available": False, "detail": "verbosity_unavailable"}
        )

    def test_verbosity_walk_filters_non_dict_observations(self) -> None:
        pool = _fake_pool()
        result = {
            "search": [
                "not-a-dict",
                {"observations": "not-a-list"},
                {"observations": [{"fixture_id": "f1"}, "junk", {"fixture_id": "f2"}]},
            ]
        }
        seen: dict = {}

        def fake_stage(**kwargs):
            seen["observations"] = kwargs["observations"]
            seen["expected"] = kwargs["expected_by_fixture"]
            return {"stage": True}

        def fake_profile(names, stage):
            seen["profile"] = (names, stage)
            return {"available": True}

        with (
            mock.patch.object(experiments, "verbosity_stage", fake_stage),
            mock.patch.object(experiments, "verbosity_profile", fake_profile),
        ):
            cli_module._run_verbosity_probe(
                result,
                pool["formats"],
                backend=pool["backend"],
                search_fixtures=pool["search_fixtures"],
                max_new_tokens=8,
            )
        self.assertEqual(seen["observations"], [{"fixture_id": "f1"}, {"fixture_id": "f2"}])
        self.assertEqual(seen["expected"], {"f1": "yo"})
        self.assertEqual(seen["profile"], (("chatml",), {"stage": True}))
        self.assertEqual(result["verbosity"], {"available": True})

    def test_cache_profile_passes_block_size_and_walk(self) -> None:
        pool = _fake_pool()
        result = {"search": [{"observations": [{"fixture_id": "f1"}, 7]}]}
        seen: dict = {}

        def fake_stage(**kwargs):
            seen["stage_kwargs"] = kwargs
            return {"stage": True}

        def fake_profile(names, stage):
            seen["profile"] = (names, stage)
            return {"available": True}

        with (
            mock.patch.object(experiments, "cache_profile_stage", fake_stage),
            mock.patch.object(experiments, "cache_profile_profile", fake_profile),
        ):
            cli_module._run_cache_profile_probe(result, pool["formats"], block_size=32)
        self.assertEqual(seen["stage_kwargs"]["block_size"], 32)
        self.assertEqual(seen["stage_kwargs"]["observations"], [{"fixture_id": "f1"}])
        self.assertEqual(seen["profile"], (("chatml",), {"stage": True}))
        self.assertEqual(result["cache_profile"], {"available": True})

    def test_warn_contamination_budget_line_with_pairs(self) -> None:
        import io
        from contextlib import redirect_stderr

        contamination = {
            "worst_tier": "high",
            "budget_exhausted": True,
            "pairs": [
                {
                    "held_out": "h1",
                    "search": "s1",
                    "ratio": 0.9,
                    "jaccard": 0.8,
                    "tier": "high",
                }
            ],
        }
        buf = io.StringIO()
        with redirect_stderr(buf):
            cli_module._warn_contamination("run", contamination)
        out = buf.getvalue()
        self.assertIn("sweep stopped at its time budget", out)
        self.assertIn("held_out h1 ~ search s1", out)

    def test_stop_stage_receives_cases_tuple_and_boundary(self) -> None:
        pool = _fake_pool()
        result: dict = {}
        seen: dict = {}

        def fake_stage(res, cases, **kwargs):
            seen["cases"] = cases
            seen["kwargs"] = kwargs
            return {"available": True}

        with mock.patch.object(experiments, "stop_stage", fake_stage):
            cli_module._run_stop_probe(
                pool["backend"],
                result,
                pool["cases"],
                boundary=pool["boundary"],
                boundary_map=None,
                eos_id=2,
                token_bytes=None,
            )
        self.assertEqual(seen["cases"], tuple(pool["cases"]))
        self.assertEqual(seen["kwargs"]["boundary"], (198,))
        self.assertEqual(result["stop_cause"], {"available": True})


class TestSectionVarScaffoldContract(unittest.TestCase):
    """F4 customs + near-F1 delegations keep their semantics (A5 P6)."""

    def test_pre_cancel_skips_body_and_records_cancelled(self) -> None:
        import threading

        pool = _fake_pool()
        cancel = threading.Event()
        cancel.set()
        result = {"search": [{}], "decision": "no_candidate"}
        with mock.patch.object(experiments, "choiceaudit_stage") as stage:
            cli_module._run_choiceaudit_probe(
                pool["backend"], pool["formats"], result, pool["cases"], cancel=cancel
            )
        stage.assert_not_called()
        self.assertEqual(result["choice_audit"], {"available": False, "detail": "cancelled"})

    def test_guard_marker_stored(self) -> None:
        pool = _fake_pool()
        result = {"search": [], "decision": "no_candidate"}
        cli_module._run_choiceaudit_probe(
            pool["backend"], pool["formats"], result, pool["cases"], cancel=None
        )
        self.assertEqual(
            result["choice_audit"],
            {"available": False, "detail": "native_search_incomplete"},
        )

    def test_post_stage_cancel_withholds_analysis(self) -> None:
        import threading

        pool = _fake_pool()
        cancel = threading.Event()
        result = {"search": [{}], "decision": "no_candidate"}

        def stage_then_cancel(*args, **kwargs):
            cancel.set()
            return {"stage": True}

        with (
            mock.patch.object(experiments, "choiceaudit_stage", stage_then_cancel),
            mock.patch.object(experiments, "choiceaudit_analysis") as analysis,
        ):
            cli_module._run_choiceaudit_probe(
                pool["backend"], pool["formats"], result, pool["cases"], cancel=cancel
            )
        analysis.assert_not_called()
        self.assertEqual(result["choice_audit"], {"available": False, "detail": "cancelled"})

    def test_final_check_withholds_store(self) -> None:
        import threading

        pool = _fake_pool()
        cancel = threading.Event()
        result = {"search": [{}], "decision": "no_candidate"}

        def analysis_then_cancel(*args, **kwargs):
            cancel.set()
            return {"available": True}

        with (
            mock.patch.object(experiments, "choiceaudit_stage", return_value={"stage": True}),
            mock.patch.object(experiments, "choiceaudit_analysis", analysis_then_cancel),
        ):
            cli_module._run_choiceaudit_probe(
                pool["backend"], pool["formats"], result, pool["cases"], cancel=cancel
            )
        self.assertEqual(result["choice_audit"], {"available": False, "detail": "cancelled"})

    def test_precision_bf16_none_marker(self) -> None:
        pool = _fake_pool()
        result = {"search": [{}], "decision": "no_candidate"}
        cli_module._run_precision_probe(
            pool["backend"],
            pool["formats"],
            result,
            pool["cases"],
            bf16_backend=None,
            boundary=pool["boundary"],
            boundary_map=None,
            max_new_tokens=8,
            seed=1,
            cancel=None,
        )
        self.assertEqual(
            result["precision"], {"available": False, "detail": "precision_unavailable"}
        )

    def test_prefill_preseed_survives_exception(self) -> None:
        pool = _fake_pool()
        result = {"decision": "no_candidate", "selected_candidate": None}
        with mock.patch.object(experiments, "prefill_stage", side_effect=RuntimeError("boom")):
            cli_module._run_prefill_probe(
                pool["backend"],
                pool["formats"],
                result,
                pool["cases"],
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                seed=1,
                cancel=None,
            )
        self.assertEqual(result["prefill"], {"available": False, "detail": "prefill_unavailable"})

    def test_batch_no_prompts_marker(self) -> None:
        pool = _fake_pool()
        result: dict = {}
        with mock.patch.object(cli_module, "_encode_probe_prompt", return_value=None):
            cli_module._run_batch_probe(
                pool["backend"],
                pool["formats"],
                result,
                pool["cases"],
                max_new_tokens=8,
                seed=1,
                cancel=None,
            )
        self.assertEqual(result["batch_invariance"], {"available": False, "detail": "no_prompts"})

    def test_batch_loop_cancel_records_cancelled(self) -> None:
        import threading

        pool = _fake_pool()
        cancel = threading.Event()
        cancel.set()
        result: dict = {}
        cli_module._run_batch_probe(
            pool["backend"],
            pool["formats"],
            result,
            pool["cases"],
            max_new_tokens=8,
            seed=1,
            cancel=cancel,
        )
        self.assertEqual(result["batch_invariance"], {"available": False, "detail": "cancelled"})

    def test_deliforge_native_outcomes_feed_authority(self) -> None:
        pool = _fake_pool()
        result = {"search": [dict(_ENTRY)]}
        seen: dict = {}

        def fake_authority(outcomes, stage, names):
            seen["args"] = (outcomes, stage, names)
            return {"available": True}

        with (
            mock.patch.object(experiments, "deliforge_stage", return_value={"stage": True}),
            mock.patch.object(experiments, "native_search_outcomes", return_value={"n": 1}),
            mock.patch.object(experiments, "deliforge_authority", fake_authority),
        ):
            cli_module._run_deliforge_probe(
                pool["backend"],
                pool["formats"],
                result,
                pool["cases"],
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                seed=1,
            )
        self.assertEqual(seen["args"], ({"n": 1}, {"stage": True}, ("chatml",)))
        self.assertEqual(result["deliforge"], {"available": True})

    def test_fieldorder_uses_protocol_budget(self) -> None:
        from model_protocol_lab import fieldorder as _fo

        pool = _fake_pool()
        result: dict = {}
        seen: dict = {}

        def fake_stage(*args, **kwargs):
            seen["max_new_tokens"] = kwargs["max_new_tokens"]
            return {"stage": True}

        with (
            mock.patch.object(experiments, "fieldorder_stage", fake_stage),
            mock.patch.object(experiments, "fieldorder_analysis", return_value={"available": True}),
        ):
            cli_module._run_fieldorder_probe(
                pool["backend"],
                pool["formats"],
                result,
                boundary=pool["boundary"],
                boundary_map=None,
                max_context=64,
                seed=1,
                cancel=None,
            )
        self.assertEqual(seen["max_new_tokens"], _fo.MAX_NEW_TOKENS)
        self.assertEqual(result["field_order"], {"available": True})

    def test_history_frame_primary_readout(self) -> None:
        pool = _fake_pool()
        result = {"decision": "compatible_on_fixture_set", "selected_candidate": "chatml"}
        seen: dict = {}

        def fake_analysis(stage, names, primary):
            seen["primary"] = primary
            return {"available": True}

        with (
            mock.patch.object(experiments, "history_frame_stage", return_value={"stage": True}),
            mock.patch.object(experiments, "history_frame_analysis", fake_analysis),
        ):
            cli_module._run_history_frame_probe(
                pool["backend"],
                pool["formats"],
                result,
                fixtures=pool["search_fixtures"],
                boundary=pool["boundary"],
                boundary_map=None,
                max_new_tokens=8,
                max_context=64,
                seed=1,
                cancel=None,
            )
        self.assertEqual(
            seen["primary"],
            {"decision": "compatible_on_fixture_set", "winner": "chatml"},
        )
        self.assertEqual(result["history_frame"], {"available": True})


class DispatchIsolationTests(unittest.TestCase):
    """BH18-11: one broken probe never skips the remaining probes."""

    def test_raising_helper_degrades_own_section_and_dispatch_continues(self) -> None:
        import argparse
        import threading

        args = argparse.Namespace(
            **{spec.dest: False for spec in cli_module._PROBE_TABLE if spec.dest}
        )
        args.perturb = True
        args.token_healing = True
        result: dict = {"decision": "no_candidate"}
        pool = {
            "args": args,
            "result": result,
            "cancel": threading.Event(),
            "backend": None,
        }

        def boom(**_kwargs):
            raise RuntimeError("contract broken")

        def fine(result):
            result["token_healing"] = {"available": True}

        with (
            mock.patch.object(cli_module, "_run_perturbation_probe", boom),
            mock.patch.object(cli_module, "_run_token_healing_probe", fine),
        ):
            cli_module._dispatch_probes(pool)
        self.assertEqual(
            result["perturbation"],
            {"available": False, "detail": "perturbation_unavailable"},
        )
        self.assertEqual(result["token_healing"], {"available": True})

    def test_raising_helper_preserves_written_section(self) -> None:
        import argparse
        import threading

        args = argparse.Namespace(
            **{spec.dest: False for spec in cli_module._PROBE_TABLE if spec.dest}
        )
        args.perturb = True
        result: dict = {"decision": "no_candidate"}
        pool = {"args": args, "result": result, "cancel": threading.Event(), "backend": None}

        def writes_then_raises(result):
            result["perturbation"] = {"available": True}
            raise RuntimeError("late failure")

        with mock.patch.object(cli_module, "_run_perturbation_probe", writes_then_raises):
            cli_module._dispatch_probes(pool)
        self.assertEqual(result["perturbation"], {"available": True})

    def test_raising_helper_under_cancel_reads_cancelled(self) -> None:
        import argparse
        import threading

        args = argparse.Namespace(
            **{spec.dest: False for spec in cli_module._PROBE_TABLE if spec.dest}
        )
        args.perturb = True
        result: dict = {"decision": "no_candidate"}
        cancel = threading.Event()
        cancel.set()
        pool = {"args": args, "result": result, "cancel": cancel, "backend": None}

        def boom(**_kwargs):
            raise RuntimeError("cancelled mid-probe")

        with mock.patch.object(cli_module, "_run_perturbation_probe", boom):
            cli_module._dispatch_probes(pool)
        self.assertEqual(result["perturbation"], {"available": False, "detail": "cancelled"})


if __name__ == "__main__":
    unittest.main()
