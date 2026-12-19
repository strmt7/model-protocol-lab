"""Cycle 253: report robustness and dispatcher vocabulary (BH17-17..20).

Wave-17 findings closed here:

- BH17-17: the nesting-depth guard was calibrated to the JSON parser
  (~5000 levels) rather than to the recursive consumers behind it
  (``_recomputed_equal`` blew up near depth 499; ``save_report``
  raised a raw RecursionError). A shared depth budget
  (``MAX_REPORT_DEPTH``) now gates ingress and admission, and the
  recompute comparison is iterative.
- BH17-18: ``save_report`` admission wrote pairs its own reader
  refused (``decision=5``, ``search={"a": 1}``) and silently coerced
  nested non-string keys with data loss. Admission now mirrors the
  reader's core-shape contract and refuses non-string keys and
  over-deep payloads anywhere in the tree.
- BH17-19: the diff/exec dispatchers escaped their documented
  exit-code vocabulary on wrong-typed arguments (raw TypeError /
  AttributeError, float truncation, ``gate="false"`` enabling the
  gate, NUL junit paths escaping before output). Entry validation
  now maps every wrong-typed input to the documented code, and a
  junit path that would overwrite an input is refused.
- BH17-20 is closed in test_cycle195_choiceaudit.py (harness
  restructure) and test_cycle22_reporting_verify.py (family tuple).

Leads closed here: the exec-backends ``--results`` loader now reads
through ``parse_results_bytes`` (duplicate-key / nonfinite / depth
discipline), and token-id fields gain the 2**31 bound.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from model_protocol_lab import diffreports, reporting
from model_protocol_lab.diffreports import load_results, parse_results_bytes
from model_protocol_lab.reporting import save_report
from model_protocol_lab.servingbackends import StackRequest, run_exec_backends


def _nested(depth: int) -> dict:
    value: dict = {"leaf": 1}
    for _ in range(depth):
        value = {"n": value}
    return value


def _valid_payload() -> dict:
    return {"decision": "no_candidate", "search": []}


def _bound_payload() -> dict:
    """Producer-consistent report whose self-diff is identical."""
    return {
        "decision": "compatible_on_fixture_set",
        "selected_candidate": "alpha",
        "search": [
            {
                "format": {"name": "alpha"},
                "summary": {
                    "planned": 2,
                    "attempted": 2,
                    "exact_and_boundary_passes": 2,
                    "aggregate_eligible": True,
                    "rate": 1.0,
                },
                "observations": [
                    {"fixture": "f0", "exact_match": True, "boundary_found": True},
                    {"fixture": "f1", "exact_match": True, "boundary_found": True},
                ],
            }
        ],
        "held_out": {
            "summary": {
                "planned": 1,
                "attempted": 1,
                "exact_and_boundary_passes": 1,
                "aggregate_eligible": True,
                "rate": 1.0,
            },
            "observations": [{"fixture": "h0", "exact_match": True, "boundary_found": True}],
        },
    }


class DepthTests(unittest.TestCase):
    """BH17-17: depth budget calibrated to consumers, not the parser."""

    def test_exceeds_depth(self) -> None:
        from model_protocol_lab.report_schema import MAX_REPORT_DEPTH, exceeds_depth

        self.assertFalse(exceeds_depth(_nested(10), MAX_REPORT_DEPTH))
        self.assertTrue(exceeds_depth(_nested(MAX_REPORT_DEPTH + 5), MAX_REPORT_DEPTH))
        self.assertFalse(exceeds_depth({"a": [1, {"b": 2}]}, MAX_REPORT_DEPTH))
        self.assertTrue(exceeds_depth([[[[[1]]]]], 3))

    def test_parse_results_bytes_rejects_deep_nesting(self) -> None:
        doc = {"decision": "no_candidate", "search": [], "deep": _nested(500)}
        with self.assertRaises(ValueError) as ctx:
            parse_results_bytes(json.dumps(doc).encode("utf-8"))
        self.assertEqual(str(ctx.exception), "results_nesting_too_deep")

    def test_parse_results_bytes_accepts_shallow_nesting(self) -> None:
        doc = {"decision": "no_candidate", "search": [], "deep": _nested(20)}
        loaded = parse_results_bytes(json.dumps(doc).encode("utf-8"))
        self.assertEqual(loaded["decision"], "no_candidate")

    def test_recomputed_equal_deep(self) -> None:
        from model_protocol_lab.report_schema import _recomputed_equal

        self.assertTrue(_recomputed_equal(_nested(2000), _nested(2000)))
        self.assertFalse(_recomputed_equal(_nested(2000), _nested(2001)))
        self.assertFalse(_recomputed_equal({"a": [1, 2]}, {"a": [1, 3]}))
        self.assertTrue(_recomputed_equal([1, [2, {"x": True}]], [1, [2, {"x": True}]]))

    def test_diff_of_deep_in_memory_reports_completes(self) -> None:
        old = {"decision": "no_candidate", "search": [], "budget": _nested(600)}
        new = {"decision": "no_candidate", "search": [], "budget": _nested(600)}
        diff = diffreports.diff_reports(old, new)
        self.assertIsInstance(diff, dict)


class AdmissionTests(unittest.TestCase):
    """BH17-18: save_report writes only pairs its reader accepts."""

    def _save(self, payload: dict) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_report(payload, Path(tmp) / "out")

    def test_non_string_decision_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._save({"decision": 5, "search": []})

    def test_missing_decision_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._save({"search": []})

    def test_search_not_list_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._save({"decision": "no_candidate", "search": {"a": 1}})

    def test_missing_search_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._save({"decision": "no_candidate"})

    def test_selected_candidate_wrong_type_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._save({"decision": "no_candidate", "search": [], "selected_candidate": 7})

    def test_held_out_wrong_type_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._save({"decision": "no_candidate", "search": [], "held_out": [1, 2]})

    def test_nested_non_string_keys_refused(self) -> None:
        payload = {
            "decision": "no_candidate",
            "search": [],
            "budget": {"x": {1: "a", 2: "b"}},
        }
        with self.assertRaises(ValueError):
            self._save(payload)

    def test_deep_payload_refused(self) -> None:
        payload = {"decision": "no_candidate", "search": [], "budget": _nested(3000)}
        with self.assertRaises(ValueError):
            self._save(payload)

    def test_admission_refuses_deep_payload_directly(self) -> None:
        # Admission itself (not only _public_view downstream)
        # enforces the depth budget.
        payload = {"decision": "no_candidate", "search": [], "budget": _nested(300)}
        with self.assertRaises(ValueError):
            reporting._check_report_admission(payload)

    def test_saved_pair_round_trips_through_reader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path, _html = save_report(_valid_payload(), Path(tmp) / "out")
            loaded = load_results(json_path)
            self.assertEqual(loaded["decision"], "no_candidate")

    def test_directory_wrong_type_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            save_report(_valid_payload(), 123)  # type: ignore[arg-type]

    def test_include_evidence_wrong_type_is_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            save_report(_valid_payload(), Path(tmp) / "out", include_evidence="yes")  # type: ignore[arg-type]

    def test_load_results_wrong_path_type_is_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            load_results(123)  # type: ignore[arg-type]
        self.assertEqual(str(ctx.exception), "results_unreadable")


def _diff_args(tmp: Path, **overrides: object) -> argparse.Namespace:
    old = tmp / "old.json"
    new = tmp / "new.json"
    text = json.dumps(_bound_payload())
    old.write_text(text, encoding="utf-8")
    new.write_text(text, encoding="utf-8")
    values: dict[str, object] = {
        "old_results": str(old),
        "new_results": str(new),
        "all": False,
        "gate": False,
        "max_regressions": None,
        "junit": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _run_diff(args: argparse.Namespace) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = diffreports.run_diff_reports(args, None)  # type: ignore[arg-type]
    return code, out.getvalue(), err.getvalue()


class DiffDispatcherVocabularyTests(unittest.TestCase):
    """BH17-19: run_diff_reports stays inside its exit-code vocabulary."""

    def test_well_formed_invocation_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _err = _run_diff(_diff_args(Path(tmp)))
            self.assertEqual(code, 0)
            self.assertIn('"identical": true', out)

    def test_gate_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _out, _err = _run_diff(_diff_args(Path(tmp), gate="false"))
            self.assertEqual(code, 2)

    def test_all_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _out, _err = _run_diff(_diff_args(Path(tmp), all="yes"))
            self.assertEqual(code, 2)

    def test_max_regressions_float_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                _run_diff(_diff_args(Path(tmp), gate=True, max_regressions=1.5))
            self.assertEqual(ctx.exception.code, 2)

    def test_max_regressions_bool_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as ctx:
                _run_diff(_diff_args(Path(tmp), gate=True, max_regressions=True))
            self.assertEqual(ctx.exception.code, 2)

    def test_missing_old_results_is_exit_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = _diff_args(Path(tmp))
            del args.old_results
            code, _out, err = _run_diff(args)
            self.assertEqual(code, 1)
            self.assertIn("results_path_missing", err)

    def test_wrong_type_old_results_is_exit_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, _out, err = _run_diff(_diff_args(Path(tmp), old_results=123))
            self.assertEqual(code, 1)
            self.assertIn("results_unreadable", err)

    def test_junit_nul_path_prints_outputs_then_exit_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = _run_diff(_diff_args(Path(tmp), junit="bad\x00path.xml"))
            self.assertEqual(code, 1)
            self.assertIn('"identical": true', out)
            self.assertIn("junit_unwritable", err)

    def test_junit_wrong_type_prints_outputs_then_exit_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = _run_diff(_diff_args(Path(tmp), junit=123))
            self.assertEqual(code, 1)
            self.assertIn('"identical": true', out)
            self.assertIn("junit_unwritable", err)

    def test_junit_overwriting_input_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = _diff_args(Path(tmp))
            before = Path(args.old_results).read_text(encoding="utf-8")
            args.junit = args.old_results
            code, out, err = _run_diff(args)
            self.assertEqual(code, 1)
            self.assertIn('"identical": true', out)
            self.assertIn("junit_overwrites_input", err)
            self.assertEqual(Path(args.old_results).read_text(encoding="utf-8"), before)

    def test_gate_wrong_type_with_parser_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parser = argparse.ArgumentParser()
            parser.exit_on_error = False
            with self.assertRaises(SystemExit) as ctx:
                diffreports.run_diff_reports(_diff_args(Path(tmp), gate="false"), parser)
            self.assertEqual(ctx.exception.code, 2)

    def test_all_wrong_type_with_parser_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parser = argparse.ArgumentParser()
            parser.exit_on_error = False
            with self.assertRaises(SystemExit) as ctx:
                diffreports.run_diff_reports(_diff_args(Path(tmp), all="yes"), parser)
            self.assertEqual(ctx.exception.code, 2)

    def test_junit_overwriting_directory_input_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_dir = root / "report"
            report_dir.mkdir()
            text = json.dumps(_bound_payload())
            (report_dir / "results.json").write_text(text, encoding="utf-8")
            other = root / "other.json"
            other.write_text(text, encoding="utf-8")
            args = argparse.Namespace(
                old_results=str(report_dir),
                new_results=str(other),
                all=False,
                gate=False,
                max_regressions=None,
                junit=str(report_dir / "results.json"),
            )
            code, _out, err = _run_diff(args)
            self.assertEqual(code, 1)
            self.assertIn("junit_overwrites_input", err)
            self.assertEqual((report_dir / "results.json").read_text(encoding="utf-8"), text)

    def test_junit_writes_xml_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "out.xml"
            code, _out, _err = _run_diff(_diff_args(Path(tmp), junit=str(junit)))
            self.assertEqual(code, 0)
            self.assertIn("<testsuites", junit.read_text(encoding="utf-8"))


def _exec_args(tmp: Path, **overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "out": str(tmp / "artifact.json"),
        "stack": "llamacpp",
        "gguf": str(tmp / "model.gguf"),
        "base_url": "http://127.0.0.1:9",
        "api_key": "test-key",
        "timeout": None,
        "kv_cache_mib": None,
        "max_model_len": None,
        "hardware_class": "cpu",
        "stops": None,
        "seed": 7,
        "prompt_ids": None,
        "max_new_tokens": 8,
        "min_tokens": 0,
        "eos_id": None,
        "results": None,
        "cache_cold_ids": None,
        "cache_shared_ids": None,
        "cache_divergent_ids": None,
        "model": str(tmp / "model"),
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.exit_on_error = False
    return parser


class ExecDispatcherVocabularyTests(unittest.TestCase):
    """BH17-19: run_exec_backends validates types before expensive setup."""

    def _expect_usage(self, args: argparse.Namespace) -> None:
        with self.assertRaises(SystemExit) as ctx:
            run_exec_backends(args, _parser())
        self.assertEqual(ctx.exception.code, 2)

    def test_out_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), out=123))

    def test_max_new_tokens_float_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), max_new_tokens=2.5))

    def test_min_tokens_bool_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), min_tokens=True))

    def test_eos_id_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), eos_id="5"))

    def test_stops_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), stops=5))

    def test_stack_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), stack=5))

    def test_kv_cache_mib_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(
                _exec_args(
                    Path(tmp),
                    stack="vllm",
                    gguf=None,
                    base_url=None,
                    api_key=None,
                    kv_cache_mib="lots",
                )
            )

    def test_cache_ids_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(
                _exec_args(
                    Path(tmp),
                    cache_cold_ids=5,
                    cache_shared_ids="1,2",
                    cache_divergent_ids="3,4",
                )
            )

    def test_model_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), model=123))

    def test_results_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), results=123))

    def test_base_url_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), base_url=123))

    def test_api_key_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), api_key=123))

    def test_gguf_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), gguf=123))

    def test_hardware_class_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(_exec_args(Path(tmp), hardware_class=123))

    def test_vllm_hardware_class_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(
                _exec_args(
                    Path(tmp),
                    stack="vllm",
                    gguf=None,
                    base_url=None,
                    api_key=None,
                    kv_cache_mib=64,
                    hardware_class=123,
                )
            )

    def test_max_model_len_wrong_type_is_usage_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._expect_usage(
                _exec_args(
                    Path(tmp),
                    stack="vllm",
                    gguf=None,
                    base_url=None,
                    api_key=None,
                    kv_cache_mib=64,
                    max_model_len="lots",
                )
            )

    def test_results_loader_rejects_duplicate_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp) / "results.json"
            results.write_text(
                '{"decision": "no_candidate", "decision": "ambiguous", "search": []}',
                encoding="utf-8",
            )
            args = _exec_args(Path(tmp), stops="STOP", results=str(results))
            with mock.patch(
                "model_protocol_lab.doctor._build_primary_tokenizer",
                side_effect=AssertionError,
            ):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = run_exec_backends(args, _parser())
            self.assertEqual(code, 2)
            self.assertIn("cannot read the results file", err.getvalue())


class StackRequestBoundTests(unittest.TestCase):
    """Lead: token-id fields are bounded to the 2**31 id space."""

    def test_eos_id_huge_refused(self) -> None:
        with self.assertRaises(ValueError):
            StackRequest(prompt_ids=(1,), seed=1, eos_id=10**30)

    def test_prompt_id_huge_refused(self) -> None:
        with self.assertRaises(ValueError):
            StackRequest(prompt_ids=(2**31,), seed=1)

    def test_boundary_ids_accepted(self) -> None:
        request = StackRequest(prompt_ids=(2**31 - 1,), seed=1, eos_id=2**31 - 1)
        self.assertEqual(request.eos_id, 2**31 - 1)


class PublicViewVocabularyTests(unittest.TestCase):
    """BH17-17/18: _public_view failures stay in the ValueError vocabulary."""

    def test_nonfinite_value_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            reporting._public_view({"seed": float("nan")}, False)

    def test_deep_value_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            reporting._public_view({"budget": _nested(3000)}, False)

    def test_serializer_recursion_is_value_error(self) -> None:
        with (
            mock.patch("model_protocol_lab.reporting_core.json.dumps", side_effect=RecursionError),
            self.assertRaises(ValueError) as ctx,
        ):
            reporting._public_view({"decision": "x"}, False)
        self.assertEqual(str(ctx.exception), "report payload nesting too deep")


if __name__ == "__main__":
    unittest.main()
