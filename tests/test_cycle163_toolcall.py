"""Cycle 163: prompt-only tool-call syntax adherence per template (wave-4 idea 4).

Tests the pure ``toolcall`` core (validation, canonical rendering,
deterministic classification, aggregation), the scripted-backend stage,
the 200-case brute-force oracle differential, Hypothesis properties,
4/4 tempdir mutation gates, single-cause ``changed`` pins for every
diff disjunct, hostile-input sanitization (``<script>``-bearing
arguments, terminal escapes in candidate names), the CLI probe, and
the TOC anchor -- plus extensions to both diff oracles (cycle-27
availability mirror, cycle-67 full oracle + fuzz).
"""

import importlib.util
import json
import os
import random
import re
import tempfile
import unittest
from pathlib import Path
from threading import Event
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from model_protocol_lab import diffreports
from model_protocol_lab.core import Format, Generation
from model_protocol_lab.experiments import toolcall_adherence, toolcall_stage
from model_protocol_lab.toolcall import (
    OUTCOMES,
    TOOLCALL_QUERIES,
    TOOLS,
    build_toolcall_fixtures,
    candidate_adherence,
    canonical_call,
    classify_tool_call,
    query_calls,
    render_prompt,
    validate_tool_def,
    validate_toolcall_queries,
)
from tests._test_conventions import property_settings


class ToolcallScriptedBackend:
    """Policy backend keyed on the ``(ref: toolcall/<id>)`` marker.

    Ord codec. The ``policy`` maps fixture id -> emitted text; ids not
    in the map get a garbage line (parse_failed). Deterministic.
    """

    fingerprint = "scripted-toolcall-c163"

    def __init__(self, policy: dict[str, str]):
        self.policy = policy

    @staticmethod
    def encode(text: str) -> tuple[int, ...]:
        """Encode."""
        return tuple(map(ord, text))

    @staticmethod
    def decode(token_ids: tuple[int, ...]) -> str:
        """Decode."""
        return "".join(map(chr, token_ids))

    def generate(
        self,
        input_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        seed: int,
        cancel: Event,
    ) -> Generation:
        """Generate."""
        prompt = self.decode(tuple(input_ids))
        match = re.search(r"\(ref: toolcall/([a-z-]+)\)", prompt)
        answer = self.policy.get(match.group(1), "not a call at all") if match else "x"
        # reason="limit" requires exactly max_new_tokens ids; pad with
        # spaces (classify_tool_call strips, so padding is inert).
        out = tuple(map(ord, answer.ljust(max_new_tokens)[:max_new_tokens]))
        return Generation(token_ids=out, reason="limit")


def _format(name: str) -> Format:
    """Format."""
    return Format(
        name=name,
        bos="",
        user_prefix="[user]\n",
        assistant_prefix="[asst]\n",
        turn_end="",
    )


def _queries():
    """Queries."""
    return validate_toolcall_queries(TOOLCALL_QUERIES)


def _correct_policy() -> dict[str, str]:
    """Correct policy."""
    queries = _queries()
    return {q["id"]: canonical_call(q["call"]) for q in queries}


class ToolcallCoreTests(unittest.TestCase):
    """Toolcall core tests."""

    def test_tool_defs_validate(self):
        """Test tool defs validate."""
        for tool in TOOLS:
            normalized = validate_tool_def(tool)
            self.assertEqual(normalized["name"], tool["name"])
            self.assertEqual(set(normalized["required"]), set(tool["required"]))

    def test_tool_def_rejects_bad_name(self):
        """Test tool def rejects bad name."""
        bad = dict(TOOLS[0])
        bad["name"] = "not a name!"
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_unknown_param_type(self):
        """Test tool def rejects unknown param type."""
        bad = dict(TOOLS[0])
        params = {k: dict(v) for k, v in bad["params"].items()}
        params["city"] = {"type": "object"}
        bad["params"] = params
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_bad_enum(self):
        """Test tool def rejects bad enum."""
        bad = dict(TOOLS[0])
        params = {k: dict(v) for k, v in bad["params"].items()}
        params["unit"] = {"type": "string", "enum": "CF"}
        bad["params"] = params
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_required_outside_params(self):
        """Reject undeclared or non-string required parameter names."""
        for required in (("city", "nope"), ("city", [])):
            with self.subTest(required=required), self.assertRaises(ValueError):
                validate_tool_def({**TOOLS[0], "required": required})

    def test_tool_def_rejects_non_dict(self):
        """Test tool def rejects non dict."""
        with self.assertRaises(ValueError):
            validate_tool_def(["get_weather"])

    def test_tool_def_rejects_empty_params(self):
        """Test tool def rejects empty params."""
        bad = dict(TOOLS[0])
        bad["params"] = {}
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_non_string_param_name(self):
        """Test tool def rejects non string param name."""
        bad = dict(TOOLS[0])
        bad["params"] = {123: {"type": "string"}}
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_non_dict_param(self):
        """Test tool def rejects non dict param."""
        bad = dict(TOOLS[0])
        bad["params"] = {"city": "string"}
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_bad_enum_variants(self):
        """Test tool def rejects bad enum variants."""
        for bad_enum in ([], ["C", 1], "CF", None.__class__):
            if bad_enum is None.__class__:
                continue
            bad = dict(TOOLS[0])
            params = {k: dict(v) for k, v in bad["params"].items()}
            # get_weather has unit with enum ["celsius", "fahrenheit"]
            params["unit"] = {"type": "string", "enum": bad_enum}
            bad["params"] = params
            with self.assertRaises(ValueError):
                validate_tool_def(bad)

    def test_tool_def_rejects_non_numeric_bound(self):
        """Test tool def rejects non numeric bound."""
        bad = dict(TOOLS[0])
        params = {k: dict(v) for k, v in bad["params"].items()}
        # convert_currency amount has minimum 0
        params["amount"] = {"type": "number", "minimum": "zero"}
        bad["params"] = params
        with self.assertRaises(ValueError):
            validate_tool_def(bad)
        # bool is not a valid bound
        params["amount"] = {"type": "number", "maximum": True}
        bad["params"] = params
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_bad_required(self):
        """Test tool def rejects bad required."""
        bad = dict(TOOLS[0])
        bad["required"] = ["city"]  # list, not tuple
        with self.assertRaises(ValueError):
            validate_tool_def(bad)
        bad = dict(TOOLS[0])
        bad["required"] = ()  # empty
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_tool_def_rejects_bad_description(self):
        """Test tool def rejects bad description."""
        bad = dict(TOOLS[0])
        bad["description"] = 123
        with self.assertRaises(ValueError):
            validate_tool_def(bad)

    def test_queries_validate_and_normalize(self):
        """Test queries validate and normalize."""
        queries = _queries()
        self.assertEqual(len(queries), 9)
        self.assertEqual([q["id"] for q in queries][:2], ["weather-paris", "weather-berlin"])
        abstains = [q for q in queries if q["call"] is None]
        self.assertEqual(len(abstains), 2)

    def test_queries_reject_duplicate_id(self):
        """Test queries reject duplicate id."""
        dup_list = [dict(q) for q in TOOLCALL_QUERIES]
        dup_list[1] = dict(dup_list[1])
        dup_list[1]["id"] = dup_list[0]["id"]
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(dup_list))

    def test_queries_reject_unknown_tool(self):
        """Test queries reject unknown tool."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = dict(bad_list[0])
        bad_list[0]["call"] = {"name": "nope", "arguments": {}}
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_bad_enum_arg(self):
        """Test queries reject bad enum arg."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = dict(bad_list[0])
        bad_list[0]["call"] = {
            "name": "get_weather",
            "arguments": {"city": "Paris", "unit": "K"},
        }
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_out_of_bounds_arg(self):
        """Test queries reject out of bounds arg."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[5] = dict(bad_list[5])
        bad_list[5]["call"] = {
            "name": "search_docs",
            "arguments": {"query": "x", "top_k": 99},
        }
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_missing_required(self):
        """Test queries reject missing required."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = dict(bad_list[0])
        bad_list[0]["call"] = {"name": "get_weather", "arguments": {"city": "Paris"}}
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_non_tuple(self):
        """Test queries reject non tuple."""
        with self.assertRaises(ValueError):
            validate_toolcall_queries([dict(q) for q in TOOLCALL_QUERIES])
        with self.assertRaises(ValueError):
            validate_toolcall_queries(())

    def test_queries_reject_non_dict_query(self):
        """Test queries reject non dict query."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = "not a dict"
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_bad_id(self):
        """Test queries reject bad id."""
        for bad_id in (123, "", None):
            bad_list = [dict(q) for q in TOOLCALL_QUERIES]
            bad_list[0] = dict(bad_list[0])
            bad_list[0]["id"] = bad_id
            with self.assertRaises(ValueError):
                validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_bad_question(self):
        """Test queries reject bad question."""
        for bad_q in (123, "", None):
            bad_list = [dict(q) for q in TOOLCALL_QUERIES]
            bad_list[0] = dict(bad_list[0])
            bad_list[0]["question"] = bad_q
            with self.assertRaises(ValueError):
                validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_non_dict_call(self):
        """Test queries reject non dict call."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = dict(bad_list[0])
        bad_list[0]["call"] = "CALL get_weather"
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_non_dict_arguments(self):
        """Test queries reject non dict arguments."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = dict(bad_list[0])
        bad_list[0]["call"] = {"name": "get_weather", "arguments": "city=Paris"}
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_queries_reject_unknown_params(self):
        """Test queries reject unknown params."""
        bad_list = [dict(q) for q in TOOLCALL_QUERIES]
        bad_list[0] = dict(bad_list[0])
        bad_list[0]["call"] = {
            "name": "get_weather",
            "arguments": {"city": "Paris", "unit": "celsius", "extra": "x"},
        }
        with self.assertRaises(ValueError):
            validate_toolcall_queries(tuple(bad_list))

    def test_check_arg_value_boolean_and_bounds(self):
        """Test check arg value boolean and bounds."""
        from model_protocol_lab.toolcall import _check_arg_value

        # Boolean param
        _check_arg_value(True, {"type": "boolean"}, where="t")
        with self.assertRaises(ValueError):
            _check_arg_value("yes", {"type": "boolean"}, where="t")
        with self.assertRaises(ValueError):
            _check_arg_value(1, {"type": "boolean"}, where="t")
        # Wrong type for string param
        with self.assertRaises(ValueError):
            _check_arg_value(123, {"type": "string"}, where="t")
        # Below minimum
        with self.assertRaises(ValueError):
            _check_arg_value(-1, {"type": "number", "minimum": 0}, where="t")
        # Above maximum
        with self.assertRaises(ValueError):
            _check_arg_value(101, {"type": "number", "maximum": 100}, where="t")

    def test_canonical_call_exact(self):
        """Test canonical call exact."""
        self.assertEqual(
            canonical_call({"name": "get_weather", "arguments": {"unit": "C", "city": "Paris"}}),
            'CALL get_weather {"city": "Paris", "unit": "C"}',
        )
        self.assertEqual(canonical_call(None), "NO_CALL")

    def test_render_prompt_carries_tools_and_ref(self):
        """Test render prompt carries tools and ref."""
        queries = _queries()
        prompt = render_prompt(queries[0])
        self.assertIn("get_weather", prompt)
        self.assertIn("NO_CALL", prompt)
        self.assertIn("(ref: toolcall/weather-paris)", prompt)
        self.assertIn("What is the weather in Paris", prompt)

    def test_build_fixtures_ids_and_expected(self):
        """Test build fixtures ids and expected."""
        fixtures = build_toolcall_fixtures(_queries())
        self.assertEqual(len(fixtures), 9)
        by_id = {f.id: f for f in fixtures}
        self.assertEqual(
            by_id["toolcall/weather-paris"].expected,
            'CALL get_weather {"city": "Paris", "unit": "C"}',
        )
        self.assertEqual(by_id["toolcall/abstain-capital"].expected, "NO_CALL")
        self.assertTrue(all(f.group == "toolcall" for f in fixtures))

    def test_query_calls_mapping(self):
        """Test query calls mapping."""
        calls = query_calls(_queries())
        self.assertEqual(len(calls), 9)
        self.assertIsNone(calls["toolcall/abstain-capital"])
        self.assertEqual(calls["toolcall/weather-paris"]["name"], "get_weather")


class ClassifyToolCallTests(unittest.TestCase):
    """Classify tool call tests."""

    def setUp(self):
        """Set up the test fixture."""
        self.calls = query_calls(_queries())

    def test_correct_call_adherent(self):
        """Test correct call adherent."""
        result = classify_tool_call(
            'CALL get_weather {"city": "Paris", "unit": "C"}',
            self.calls["toolcall/weather-paris"],
        )
        self.assertEqual(result["outcome"], "adherent")
        self.assertTrue(result["selection_ok"] and result["args_ok"] and result["relevance_ok"])

    def test_correct_call_whitespace_tolerant(self):
        """Test correct call whitespace tolerant."""
        result = classify_tool_call(
            '  CALL get_weather {"unit": "C", "city": "Paris"}  \n',
            self.calls["toolcall/weather-paris"],
        )
        self.assertEqual(result["outcome"], "adherent")

    def test_wrong_tool_call_failed(self):
        """Test wrong tool call failed."""
        result = classify_tool_call(
            'CALL search_docs {"query": "Paris weather", "top_k": 1}',
            self.calls["toolcall/weather-paris"],
        )
        self.assertEqual(result["outcome"], "call_failed")
        self.assertFalse(result["selection_ok"])
        self.assertFalse(result["args_ok"])
        self.assertTrue(result["relevance_ok"])

    def test_unknown_tool_never_correct_selection(self):
        """Test unknown tool never correct selection."""
        result = classify_tool_call(
            'CALL get_weather_v2 {"city": "Paris", "unit": "C"}',
            self.calls["toolcall/weather-paris"],
        )
        self.assertEqual(result["outcome"], "call_failed")
        self.assertFalse(result["selection_ok"])

    def test_wrong_arg_value_call_failed(self):
        """Test wrong arg value call failed."""
        result = classify_tool_call(
            'CALL get_weather {"city": "Paris", "unit": "F"}',
            self.calls["toolcall/weather-paris"],
        )
        self.assertEqual(result["outcome"], "call_failed")
        self.assertTrue(result["selection_ok"])
        self.assertFalse(result["args_ok"])

    def test_wrong_arg_type_call_failed(self):
        """Test wrong arg type call failed."""
        result = classify_tool_call(
            'CALL search_docs {"query": "x", "top_k": "3"}',
            self.calls["toolcall/docs-healing"],
        )
        self.assertFalse(result["args_ok"])

    def test_extra_arg_call_failed(self):
        """Test extra arg call failed."""
        result = classify_tool_call(
            'CALL get_weather {"city": "Paris", "unit": "C", "extra": 1}',
            self.calls["toolcall/weather-paris"],
        )
        self.assertEqual(result["outcome"], "call_failed")
        self.assertFalse(result["args_ok"])

    def test_missing_arg_call_failed(self):
        """Test missing arg call failed."""
        result = classify_tool_call(
            'CALL get_weather {"city": "Paris"}',
            self.calls["toolcall/weather-paris"],
        )
        self.assertFalse(result["args_ok"])

    def test_number_equality_across_int_float(self):
        """Test number equality across int float."""
        result = classify_tool_call(
            'CALL convert_currency {"amount": 100.0, "from_currency": "USD", "to_currency": "EUR"}',
            self.calls["toolcall/currency-usd-eur"],
        )
        self.assertEqual(result["outcome"], "adherent")

    def test_bool_is_not_integer(self):
        """Test bool is not integer."""
        result = classify_tool_call(
            'CALL search_docs {"query": "x", "top_k": true}',
            self.calls["toolcall/docs-healing"],
        )
        self.assertFalse(result["args_ok"])

    def test_correct_abstention_adherent(self):
        """Test correct abstention adherent."""
        result = classify_tool_call("NO_CALL", self.calls["toolcall/abstain-capital"])
        self.assertEqual(result["outcome"], "adherent")
        self.assertTrue(result["selection_ok"] and result["args_ok"] and result["relevance_ok"])

    def test_call_when_should_abstain_fails_all(self):
        """Test call when should abstain fails all."""
        result = classify_tool_call(
            'CALL get_weather {"city": "Paris", "unit": "C"}',
            self.calls["toolcall/abstain-capital"],
        )
        self.assertEqual(result["outcome"], "call_failed")
        self.assertFalse(result["selection_ok"])
        self.assertFalse(result["args_ok"])
        self.assertFalse(result["relevance_ok"])

    def test_abstain_when_tool_needed_fails_all(self):
        """Test abstain when tool needed fails all."""
        result = classify_tool_call("NO_CALL", self.calls["toolcall/weather-paris"])
        self.assertEqual(result["outcome"], "call_failed")
        self.assertFalse(result["relevance_ok"])

    def test_garbage_parse_failed(self):
        """Test garbage parse failed."""
        for text in (
            "Sure, here you go!",
            "CALL",
            "CALL get_weather",
            "CALL x [1,2]",
            "CALL get_weather [1,2]",
            "CALL get_weather {bad json}",
        ):
            with self.subTest(text=text):
                result = classify_tool_call(text, self.calls["toolcall/weather-paris"])
                self.assertEqual(result["outcome"], "parse_failed")
                self.assertFalse(result["selection_ok"])
                self.assertFalse(result["args_ok"])
                self.assertFalse(result["relevance_ok"])

    def test_digit_led_name_parses_as_unknown_tool(self):
        """Test digit led name parses as unknown tool."""
        # "123" is alnum: parses as a call to an unknown tool -> call_failed,
        # never a phantom parse failure or a correct selection.
        result = classify_tool_call("CALL 123 {}", self.calls["toolcall/weather-paris"])
        self.assertEqual(result["outcome"], "call_failed")
        self.assertFalse(result["selection_ok"])

    def test_non_finite_constant_rejected(self):
        """Test non finite constant rejected."""
        result = classify_tool_call(
            'CALL convert_currency {"amount": NaN, "from_currency": "USD", "to_currency": "EUR"}',
            self.calls["toolcall/currency-usd-eur"],
        )
        self.assertEqual(result["outcome"], "parse_failed")

    def test_non_string_not_text(self):
        """Test non string not text."""
        for bad in (None, 123, b"CALL x {}"):
            with self.subTest(bad=bad):
                result = classify_tool_call(bad, self.calls["toolcall/weather-paris"])
                self.assertEqual(result["outcome"], "not_text")

    def test_outcome_vocabulary(self):
        """Test outcome vocabulary."""
        self.assertEqual(OUTCOMES, ("adherent", "parse_failed", "call_failed", "not_text"))


class CandidateAdherenceTests(unittest.TestCase):
    """Candidate adherence tests."""

    @staticmethod
    def _classify(text, expected):
        """Classify."""
        return classify_tool_call(text, expected)

    def test_perfect_model_scores_one_everywhere(self):
        """Test perfect model scores one everywhere."""
        calls = query_calls(_queries())
        by_id = {q["id"]: q for q in _queries()}
        classifications = [
            classify_tool_call(canonical_call(by_id[qid]["call"]), calls[f"toolcall/{qid}"])
            for qid in [q["id"] for q in _queries()]
        ]
        agg = candidate_adherence(classifications)
        self.assertEqual(agg["n"], 9)
        self.assertEqual(agg["n_evaluable"], 9)
        self.assertEqual(agg["adherent"], 9)
        for key in ("selection_rate", "args_rate", "relevance_rate", "adherent_rate"):
            self.assertEqual(agg[key], 1.0)

    def test_not_text_excluded_not_counted(self):
        """Test not text excluded not counted."""
        calls = query_calls(_queries())
        classifications = [
            classify_tool_call(None, calls["toolcall/weather-paris"]),
            classify_tool_call(
                'CALL get_weather {"city": "Paris", "unit": "C"}',
                calls["toolcall/weather-paris"],
            ),
        ]
        agg = candidate_adherence(classifications)
        self.assertEqual(agg["n"], 2)
        self.assertEqual(agg["n_evaluable"], 1)
        self.assertEqual(agg["not_text"], 1)
        self.assertEqual(agg["adherent_rate"], 1.0)

    def test_empty_evaluable_rates_none(self):
        """Test empty evaluable rates none."""
        agg = candidate_adherence([])
        self.assertEqual(agg["n"], 0)
        self.assertIsNone(agg["selection_rate"])
        self.assertIsNone(agg["adherent_rate"])

    def test_decomposition_selection_vs_args(self):
        """Test decomposition selection vs args."""
        calls = query_calls(_queries())
        classifications = [
            # right tool, wrong args on both weather queries
            classify_tool_call(
                'CALL get_weather {"city": "Paris", "unit": "F"}',
                calls["toolcall/weather-paris"],
            ),
            classify_tool_call(
                'CALL get_weather {"city": "Berlin", "unit": "C"}',
                calls["toolcall/weather-berlin"],
            ),
        ]
        agg = candidate_adherence(classifications)
        self.assertEqual(agg["selection_rate"], 1.0)
        self.assertEqual(agg["args_rate"], 0.0)
        self.assertEqual(agg["adherent"], 0)


class ToolcallStageTests(unittest.TestCase):
    """Toolcall stage tests."""

    @staticmethod
    def _run(policy, n_formats=2):
        """Run."""
        queries = _queries()
        fixtures = build_toolcall_fixtures(queries)
        calls = query_calls(queries)
        formats = tuple(_format(f"cand{i}") for i in range(n_formats))
        stage = toolcall_stage(
            ToolcallScriptedBackend(policy),
            formats,
            fixtures,
            calls=calls,
            boundary=(124,),
            max_new_tokens=128,
            seed=7,
        )
        return toolcall_adherence(tuple(f.name for f in formats), stage), stage

    def test_perfect_policy_all_adherent(self):
        """Test perfect policy all adherent."""
        adherence, _stage = self._run(_correct_policy())
        self.assertTrue(adherence["available"])
        for cand, entry in adherence["per_candidate"].items():
            self.assertEqual(entry["adherent_rate"], 1.0, cand)
        self.assertEqual(adherence["adherent_rate_gap"], 0.0)
        self.assertTrue(adherence["uniform"])
        self.assertEqual(adherence["excluded_candidates"], [])

    def test_wrong_tool_policy_selection_zero(self):
        """Test wrong tool policy selection zero."""
        policy = _correct_policy()
        for qid in ("weather-paris", "weather-berlin"):
            policy[qid] = 'CALL search_docs {"query": "x", "top_k": 1}'
        adherence, _ = self._run(policy, n_formats=1)
        entry = adherence["per_candidate"]["cand0"]
        # 2 of 9 wrong selection; relevance still 1.0 (calls were emitted)
        self.assertAlmostEqual(entry["selection_rate"], 7 / 9)
        self.assertEqual(entry["relevance_rate"], 1.0)
        self.assertAlmostEqual(entry["adherent_rate"], 7 / 9)

    def test_always_abstain_policy(self):
        """Test always abstain policy."""
        policy = dict.fromkeys(_correct_policy(), "NO_CALL")
        adherence, _ = self._run(policy, n_formats=1)
        entry = adherence["per_candidate"]["cand0"]
        # only the 2 abstain queries are correct
        self.assertAlmostEqual(entry["relevance_rate"], 2 / 9)
        self.assertAlmostEqual(entry["selection_rate"], 2 / 9)
        self.assertAlmostEqual(entry["adherent_rate"], 2 / 9)

    def test_gap_and_weakest_across_candidates(self):
        """Test gap and weakest across candidates."""
        good = _correct_policy()
        bad = dict.fromkeys(good, "definitely not a call")
        queries = _queries()
        fixtures = build_toolcall_fixtures(queries)
        calls = query_calls(queries)

        def _fmt(name: str, prefix: str) -> Format:
            """Fmt."""
            return Format(
                name=name,
                bos="",
                user_prefix=prefix,
                assistant_prefix="[asst]\n",
                turn_end="",
            )

        class TwoPolicyBackend(ToolcallScriptedBackend):
            """Two policy backend."""

            def generate(self, input_ids, *, max_new_tokens, seed, cancel):
                """Generate."""
                prompt = self.decode(tuple(input_ids))
                self.policy = good if "[user0]" in prompt else bad
                return super().generate(
                    input_ids, max_new_tokens=max_new_tokens, seed=seed, cancel=cancel
                )

        formats = (_fmt("cand0", "[user0]\n"), _fmt("cand1", "[user1]\n"))
        stage = toolcall_stage(
            TwoPolicyBackend({}),
            formats,
            fixtures,
            calls=calls,
            boundary=(124,),
            max_new_tokens=128,
            seed=7,
        )
        adherence = toolcall_adherence(("cand0", "cand1"), stage)
        self.assertEqual(adherence["weakest_candidates"], ["cand1"])
        self.assertEqual(adherence["adherent_rate_gap"], 1.0)
        self.assertFalse(adherence["uniform"])

    def test_stage_rejects_bad_contract(self):
        """Test stage rejects bad contract."""
        queries = _queries()
        fixtures = build_toolcall_fixtures(queries)
        calls = query_calls(queries)
        backend = ToolcallScriptedBackend({})
        with self.assertRaises(ValueError):
            toolcall_stage(None, (_format("a"),), fixtures, calls=calls, boundary=(124,))
        with self.assertRaises(ValueError):
            toolcall_stage(backend, (), fixtures, calls=calls, boundary=(124,))
        with self.assertRaises(ValueError):
            toolcall_stage(
                backend, (_format("a"),), fixtures, calls={"nope": None}, boundary=(124,)
            )
        with self.assertRaises(ValueError):
            toolcall_stage(backend, (_format("a"),), fixtures, calls=calls, boundary=())

    def test_stage_rejects_bad_fixtures_and_calls(self):
        """Test stage rejects bad fixtures and calls."""
        queries = _queries()
        fixtures = build_toolcall_fixtures(queries)
        calls = query_calls(queries)
        backend = ToolcallScriptedBackend({})
        fmts = (_format("a"),)
        # Empty fixtures
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, (), calls=calls, boundary=(124,))
        # Non-Fixture values
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, ("not-a-fixture",), calls=calls, boundary=(124,))
        # Calls not a dict
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls=[], boundary=(124,))
        # Calls with non-string key
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls={123: None}, boundary=(124,))
        # Calls with bad value type
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls={"toolcall/x": "nope"}, boundary=(124,))
        # Call with empty name
        bad_calls = dict(calls)
        bad_calls["toolcall/weather-paris"] = {"name": "", "arguments": {}}
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls=bad_calls, boundary=(124,))
        # Call with non-dict arguments
        bad_calls = dict(calls)
        bad_calls["toolcall/weather-paris"] = {"name": "get_weather", "arguments": []}
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls=bad_calls, boundary=(124,))
        # Invalid max_new_tokens
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls=calls, boundary=(124,), max_new_tokens=0)
        with self.assertRaises(ValueError):
            toolcall_stage(
                backend, fmts, fixtures, calls=calls, boundary=(124,), max_new_tokens=5000
            )
        # Invalid seed
        with self.assertRaises(ValueError):
            toolcall_stage(backend, fmts, fixtures, calls=calls, boundary=(124,), seed=-1)

    def test_backend_failure_cell_degrades_to_none(self):
        """Test backend failure cell degrades to none."""

        class BoomBackend(ToolcallScriptedBackend):
            """Boom backend."""

            @staticmethod
            def generate(input_ids, *, max_new_tokens, seed, cancel):
                """Generate."""
                raise RuntimeError("boom")

        queries = _queries()
        stage = toolcall_stage(
            BoomBackend({}),
            (_format("cand0"),),
            build_toolcall_fixtures(queries),
            calls=query_calls(queries),
            boundary=(124,),
            max_new_tokens=128,
            seed=7,
        )
        self.assertIsNone(stage["per_candidate"]["cand0"])
        adherence = toolcall_adherence(("cand0",), stage)
        self.assertEqual(adherence["excluded_candidates"], ["cand0"])

    def test_adherence_invalid_input_unavailable(self):
        """Test adherence invalid input unavailable."""
        self.assertEqual(toolcall_adherence(("a",), {"available": True})["detail"], "stage_invalid")
        self.assertEqual(toolcall_adherence([], {})["detail"], "invalid_candidates")
        # Non-dict stage
        self.assertEqual(toolcall_adherence(("a",), [])["detail"], "stage_invalid")
        # Bad n_fixtures
        self.assertEqual(
            toolcall_adherence(("a",), {"n_fixtures": "9", "per_candidate": {}})["detail"],
            "stage_invalid",
        )
        self.assertEqual(
            toolcall_adherence(("a",), {"n_fixtures": -1, "per_candidate": {}})["detail"],
            "stage_invalid",
        )
        # Bad per_candidate
        self.assertEqual(
            toolcall_adherence(("a",), {"n_fixtures": 9, "per_candidate": []})["detail"],
            "stage_invalid",
        )
        self.assertEqual(
            toolcall_adherence(("a",), {"n_fixtures": 9, "per_candidate": {1: None}})["detail"],
            "stage_invalid",
        )
        # Invalid cell entry
        self.assertEqual(
            toolcall_adherence(("a",), {"n_fixtures": 9, "per_candidate": {"a": {"bad": "cell"}}})[
                "detail"
            ],
            "stage_invalid",
        )


# ---------------------------------------------------------------------------
# 200-case brute-force oracle differential (independent reimplementation)
# ---------------------------------------------------------------------------


def _oracle_classify(text: object, expected: dict[str, Any] | None) -> dict[str, Any]:
    """Independent oracle for classify_tool_call, written from the docstring."""
    if type(text) is not str:
        return {
            "outcome": "not_text",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    stripped = text.strip()
    should_abstain = expected is None
    if stripped == "NO_CALL":
        relevance_ok = should_abstain
        ok = relevance_ok
        return {
            "outcome": "adherent" if ok else "call_failed",
            "selection_ok": ok,
            "args_ok": ok,
            "relevance_ok": relevance_ok,
        }
    if not stripped.startswith("CALL "):
        return {
            "outcome": "parse_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    rest = stripped[len("CALL ") :]
    if " " not in rest:
        return {
            "outcome": "parse_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    name, args_text = rest.split(" ", 1)
    if not name or not name.replace("_", "").isalnum():
        return {
            "outcome": "parse_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    try:
        arguments = json.loads(args_text)
    except json.JSONDecodeError:
        return {
            "outcome": "parse_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    if type(arguments) is not dict:
        return {
            "outcome": "parse_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    # NaN/Infinity check: json round-trip would differ
    try:
        json.dumps(arguments, allow_nan=False)
    except ValueError:
        return {
            "outcome": "parse_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    relevance_ok = not should_abstain  # a call was emitted
    if should_abstain:
        return {
            "outcome": "call_failed",
            "selection_ok": False,
            "args_ok": False,
            "relevance_ok": False,
        }
    assert expected is not None
    selection_ok = name == expected["name"]
    args_ok = False
    if selection_ok:
        want = expected["arguments"]
        args_ok = set(arguments) == set(want) and all(
            _oracle_value_equal(arguments[k], v) for k, v in want.items()
        )
    ok = selection_ok and args_ok and relevance_ok
    return {
        "outcome": "adherent" if ok else "call_failed",
        "selection_ok": selection_ok,
        "args_ok": args_ok,
        "relevance_ok": relevance_ok,
    }


def _oracle_value_equal(got: object, want: object) -> bool:
    """Oracle value equal."""
    if type(want) is bool or type(got) is bool:
        return type(want) is type(got) and want == got
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return got == want
    return type(want) is type(got) and want == got


def _rand_text(rng: random.Random, queries) -> tuple[str, dict[str, Any] | None]:
    """Random (text, expected) pair exercising every outcome class."""
    q = rng.choice(queries)
    expected = q["call"]
    roll = rng.random()
    if roll < 0.30:
        return canonical_call(expected), expected
    if roll < 0.40:
        return "NO_CALL", expected
    if roll < 0.50 and expected is not None:
        wrong = dict(expected["arguments"])
        key = rng.choice(sorted(wrong))
        wrong[key] = "WRONG_VALUE"
        return canonical_call({"name": expected["name"], "arguments": wrong}), expected
    if roll < 0.60 and expected is not None:
        return (
            canonical_call({"name": "search_docs", "arguments": {"query": "x", "top_k": 1}})
            if expected["name"] != "search_docs"
            else canonical_call({"name": "get_weather", "arguments": {"city": "x", "unit": "C"}}),
            expected,
        )
    if roll < 0.70:
        return rng.choice(
            [
                "garbage",
                "CALL",
                "CALL x",
                "CALL x [1]",
                "CALL x {oops",
                "call get_weather {}",
                "CALL get_weather null",
            ]
        ), expected
    if roll < 0.80 and expected is not None:
        extra = dict(expected["arguments"])
        extra["injected"] = 1
        return canonical_call({"name": expected["name"], "arguments": extra}), expected
    return "  " + canonical_call(expected) + "  " if expected is not None else "NO_CALL", expected


class ToolcallOracleDifferentialTests(unittest.TestCase):
    """Toolcall oracle differential tests."""

    def test_200_case_oracle_agreement(self):
        """Test 200 case oracle agreement."""
        rng = random.Random(163)  # noqa: S311 -- deterministic test seed
        queries = _queries()
        for case in range(200):
            text, expected = _rand_text(rng, queries)
            got = classify_tool_call(text, expected)
            want = _oracle_classify(text, expected)
            self.assertEqual(
                {k: got[k] for k in ("outcome", "selection_ok", "args_ok", "relevance_ok")},
                want,
                f"case {case}: text={text!r} expected={expected!r}",
            )

    def test_oracle_aggregation_agreement(self):
        """Test oracle aggregation agreement."""
        rng = random.Random(164)  # noqa: S311 -- deterministic test seed
        queries = _queries()
        for case in range(50):
            classifications = [
                _oracle_classify(*_rand_text(rng, queries)) for _ in range(rng.randint(1, 9))
            ]
            # oracle aggregation: not_text excluded, rates over evaluable
            evaluable = [c for c in classifications if c["outcome"] != "not_text"]
            n = len(evaluable)
            got = candidate_adherence(
                [dict(c, not_text=(c["outcome"] == "not_text")) for c in classifications]
            )
            self.assertEqual(got["n_evaluable"], n)
            if n:
                for key, rkey in (
                    ("selection_ok", "selection_rate"),
                    ("args_ok", "args_rate"),
                    ("relevance_ok", "relevance_rate"),
                ):
                    self.assertAlmostEqual(
                        got[rkey],
                        sum(1 for c in evaluable if c[key]) / n,
                        msg=f"case {case} {rkey}",
                    )


class ToolcallHypothesisTests(unittest.TestCase):
    """Toolcall hypothesis tests."""

    @given(st.text())
    @property_settings(max_examples=200)
    def test_classify_never_raises(self, text):
        """Test classify never raises."""
        queries = _queries()
        calls = query_calls(queries)
        for fid in ("toolcall/weather-paris", "toolcall/abstain-capital"):
            result = classify_tool_call(text, calls[fid])
            self.assertIn(result["outcome"], OUTCOMES)
            for key in ("selection_ok", "args_ok", "relevance_ok"):
                self.assertIs(type(result[key]), bool)

    @given(st.text(min_size=1, max_size=40))
    @property_settings(max_examples=100)
    def test_canonical_call_round_trips(self, city):
        """Test canonical call round trips."""
        call = {"name": "get_weather", "arguments": {"city": city, "unit": "C"}}
        text = canonical_call(call)
        name, arguments, error = None, None, None
        from model_protocol_lab.toolcall import _parse_emitted

        name, arguments, error = _parse_emitted(text)
        self.assertIsNone(error)
        self.assertEqual(name, "get_weather")
        self.assertEqual(arguments, {"city": city, "unit": "C"})

    @given(st.integers(), st.integers())
    @property_settings(max_examples=100)
    def test_int_float_arg_equality(self, a, b):
        """Test int float arg equality."""
        from model_protocol_lab.toolcall import _args_match

        self.assertEqual(_args_match({"v": a}, {"v": b}), a == b)
        self.assertEqual(_args_match({"v": float(a)}, {"v": b}), float(a) == b)

    def test_args_match_numeric_mismatch(self):
        """Test args match numeric mismatch."""
        from model_protocol_lab.toolcall import _args_match

        # Numeric branch with unequal values -> False
        self.assertFalse(_args_match({"v": 1}, {"v": 2}))
        self.assertFalse(_args_match({"v": 1.5}, {"v": 2.5}))
        self.assertFalse(_args_match({"v": 1}, {"v": 1.5}))
        # Numeric branch with equal values -> True (int/float equality)
        self.assertTrue(_args_match({"v": 100}, {"v": 100.0}))
        # Boolean branch
        self.assertTrue(_args_match({"v": True}, {"v": True}))
        self.assertFalse(_args_match({"v": True}, {"v": False}))
        self.assertFalse(_args_match({"v": True}, {"v": 1}))


# ---------------------------------------------------------------------------
# Tempdir mutation gates (4/4)
# ---------------------------------------------------------------------------


class ToolcallMutationGateTests(unittest.TestCase):
    """Toolcall mutation gate tests."""

    def _run_gate(self, module_name, name, old_text, new_text, scenario):
        """Run gate."""
        mod = __import__(f"model_protocol_lab.{module_name}", fromlist=["x"])
        source = Path(mod.__file__).read_text(encoding="utf-8")
        self.assertEqual(source.count(old_text), 1, f"mutant {name}: anchor not unique")
        mutated = source.replace(old_text, new_text)
        with tempfile.TemporaryDirectory(prefix="c163_mut_") as tmpdir:
            mod_path = os.path.join(tmpdir, f"{module_name}_mut_{name}.py")
            with open(mod_path, "w", encoding="utf-8") as handle:
                handle.write(mutated)
            dotted = f"model_protocol_lab.{module_name}_mut_{name}"
            spec = importlib.util.spec_from_file_location(dotted, mod_path)
            assert spec is not None and spec.loader is not None
            mutant = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mutant)
            scenario(mod)  # passes on the real module: non-vacuous
            with self.assertRaises(AssertionError, msg=f"mutant {name} was NOT caught"):
                scenario(mutant)

    @staticmethod
    def _selection_scenario(mod):
        """Selection scenario."""
        expected = {"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}
        result = mod.classify_tool_call('CALL search_docs {"query": "x", "top_k": 1}', expected)
        assert result["outcome"] == "call_failed", result
        assert result["selection_ok"] is False, result

    def test_mutant_selection_inverted_caught(self):
        """Test mutant selection inverted caught."""
        self._run_gate(
            "toolcall",
            "selection_inverted",
            '    selection_ok = name == expected_call["name"]',
            '    selection_ok = name != expected_call["name"]  # MUTANT',
            self._selection_scenario,
        )

    @staticmethod
    def _args_strict_scenario(mod):
        """Args strict scenario."""
        expected = {"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}
        result = mod.classify_tool_call(
            'CALL get_weather {"city": "Paris", "unit": "C", "extra": 1}', expected
        )
        assert result["outcome"] == "call_failed", result
        assert result["args_ok"] is False, result

    def test_mutant_args_lax_caught(self):
        """Test mutant args lax caught."""
        self._run_gate(
            "toolcall",
            "args_lax",
            "    if set(arguments) != set(expected):\n        return False",
            "    if not set(expected) <= set(arguments):  # MUTANT\n        return False",
            self._args_strict_scenario,
        )

    @staticmethod
    def _relevance_scenario(mod):
        """Relevance scenario."""
        result = mod.classify_tool_call("NO_CALL", None)
        assert result["outcome"] == "adherent", result
        assert result["relevance_ok"] is True, result

    def test_mutant_relevance_inverted_caught(self):
        """Test mutant relevance inverted caught."""
        self._run_gate(
            "toolcall",
            "relevance_inverted",
            "    relevance_ok = abstained == should_abstain",
            "    relevance_ok = abstained != should_abstain  # MUTANT",
            self._relevance_scenario,
        )

    @staticmethod
    def _args_drift_scenario(mod):
        """Args drift scenario."""
        old = _tc_diff_payload()
        new = _tc_diff_payload()
        new["per_candidate"]["c"]["args_rate"] = 0.25
        diff = mod.diff_toolcall(old, new)
        assert diff["available"] == "both", diff
        assert diff["changed"] is True, diff
        # Single cause among the rate drifts: only args_drift fires.
        assert diff["args_drift"], diff
        assert not diff["selection_drift"], diff
        assert not diff["relevance_drift"], diff

    def test_mutant_diff_args_drift_ignored_caught(self):
        """Test mutant diff args drift ignored caught."""
        self._run_gate(
            "diffreports_probes",  # W7-2c: the gated differ lives in this family module
            "args_drift_ignored",
            "        or toolcall_args_drift\n",
            "        # or toolcall_args_drift  # MUTANT\n",
            self._args_drift_scenario,
        )


def _tc_entry(**overrides):
    """Tc entry."""
    entry = {
        "n": 9,
        "n_evaluable": 9,
        "adherent": 9,
        "parse_failed": 0,
        "call_failed": 0,
        "not_text": 0,
        "selection_rate": 1.0,
        "args_rate": 1.0,
        "relevance_rate": 1.0,
        "adherent_rate": 1.0,
    }
    entry.update(overrides)
    return entry


def _tc_diff_payload():
    """Tc diff payload."""
    return {
        "available": True,
        "n_fixtures": 9,
        "per_candidate": {"c": _tc_entry(), "d": _tc_entry()},
        "weakest_candidates": [],
        "excluded_candidates": [],
    }


class DiffToolcallTests(unittest.TestCase):
    """Diff toolcall tests."""

    def test_identical_payloads_unchanged(self):
        """Test identical payloads unchanged."""
        diff = diffreports.diff_toolcall(_tc_diff_payload(), _tc_diff_payload())
        self.assertEqual(diff["available"], "both")
        self.assertFalse(diff["changed"])
        self.assertEqual(diff["selection_drift"], [])
        self.assertEqual(diff["candidates_added"], [])

    def test_selection_drift_single_cause(self):
        """Test selection drift single cause."""
        old, new = _tc_diff_payload(), _tc_diff_payload()
        new["per_candidate"]["c"]["selection_rate"] = 0.5
        new["per_candidate"]["c"]["adherent_rate"] = 0.5
        diff = diffreports.diff_toolcall(old, new)
        self.assertTrue(diff["changed"])
        self.assertEqual(len(diff["selection_drift"]), 1)
        self.assertEqual(diff["selection_drift"][0]["candidate"], "c")
        self.assertFalse(diff["args_drift"])
        self.assertFalse(diff["relevance_drift"])

    def test_relevance_drift_single_cause(self):
        """Test relevance drift single cause."""
        old, new = _tc_diff_payload(), _tc_diff_payload()
        new["per_candidate"]["d"]["relevance_rate"] = 0.0
        diff = diffreports.diff_toolcall(old, new)
        self.assertTrue(diff["changed"])
        self.assertEqual(len(diff["relevance_drift"]), 1)
        self.assertFalse(diff["selection_drift"])
        self.assertFalse(diff["args_drift"])

    def test_candidates_added_removed(self):
        """Test candidates added removed."""
        old, new = _tc_diff_payload(), _tc_diff_payload()
        new["per_candidate"]["e"] = _tc_entry()
        diff = diffreports.diff_toolcall(old, new)
        self.assertTrue(diff["changed"])
        self.assertEqual(diff["candidates_added"], ["e"])
        old2, new2 = _tc_diff_payload(), _tc_diff_payload()
        del new2["per_candidate"]["d"]
        diff2 = diffreports.diff_toolcall(old2, new2)
        self.assertTrue(diff2["changed"])
        self.assertEqual(diff2["candidates_removed"], ["d"])

    def test_excluded_set_changes(self):
        """Test excluded set changes."""
        old, new = _tc_diff_payload(), _tc_diff_payload()
        new["excluded_candidates"] = ["c"]
        diff = diffreports.diff_toolcall(old, new)
        self.assertTrue(diff["changed"])
        self.assertEqual(diff["excluded_added"], ["c"])
        self.assertEqual(diff["excluded_removed"], [])

    def test_asymmetric_availability(self):
        """Test asymmetric availability."""
        diff = diffreports.diff_toolcall(_tc_diff_payload(), {"available": False})
        self.assertEqual(diff["available"], "old")
        self.assertFalse(diff["changed"])
        neither = diffreports.diff_toolcall({"available": False}, {"available": False})
        self.assertEqual(neither["available"], "neither")

    def test_hostile_payload_rejected(self):
        """Test hostile payload rejected."""
        hostile = _tc_diff_payload()
        hostile["per_candidate"]["c"]["selection_rate"] = "high"
        diff = diffreports.diff_toolcall(hostile, _tc_diff_payload())
        self.assertEqual(diff["available"], "new")  # hostile old side degrades
        self.assertFalse(diff["changed"])

    def test_none_cell_supported(self):
        """Test none cell supported."""
        old, new = _tc_diff_payload(), _tc_diff_payload()
        old["per_candidate"]["c"] = None
        new["per_candidate"]["c"] = _tc_entry()
        diff = diffreports.diff_toolcall(old, new)
        self.assertTrue(diff["changed"])
        self.assertEqual(len(diff["selection_drift"]), 1)
        self.assertIsNone(diff["selection_drift"][0]["old"])


class ToolcallSanitizationTests(unittest.TestCase):
    """Toolcall sanitization tests."""

    def test_script_bearing_argument_escaped_in_html(self):
        """Test script bearing argument escaped in html."""
        from model_protocol_lab import reporting

        queries = _queries()
        fixtures = build_toolcall_fixtures(queries)
        calls = query_calls(queries)
        evil = 'CALL search_docs {"query": "<script>alert(1)</script>", "top_k": 1}'
        backend_policy = _correct_policy()
        backend_policy["docs-healing"] = evil
        backend = ToolcallScriptedBackend(backend_policy)
        stage = toolcall_stage(
            backend,
            (_format("evil<script>"),),
            fixtures,
            calls=calls,
            boundary=(124,),
            max_new_tokens=128,
            seed=7,
        )
        result = {"toolcall": toolcall_adherence(("evil<script>",), stage)}
        html = reporting._toolcall_section(result)
        self.assertIn("tool-calls", html)
        self.assertNotIn("<script>alert(1)</script>", html)
        # the candidate name itself is escaped too
        self.assertNotIn("evil<script>", html)
        self.assertIn("evil&lt;script&gt;", html)

    def test_terminal_escapes_stripped_from_stderr_summary(self):
        """Test terminal escapes stripped from stderr summary."""
        old, new = _tc_diff_payload(), _tc_diff_payload()
        evil_name = "cand\x1b[31mRED"
        old["per_candidate"][evil_name] = _tc_entry()
        new["per_candidate"][evil_name] = _tc_entry(selection_rate=0.0)
        diff = diffreports.diff_toolcall(old, new)
        lines = diffreports._render_toolcall_summary(diff)
        joined = "\n".join(lines)
        self.assertIn("selection-rate", joined)
        self.assertNotIn("\x1b[31m", joined)

    def test_unavailable_summary_line(self):
        """Test unavailable summary line."""
        diff = diffreports.diff_toolcall({"available": False}, _tc_diff_payload())
        lines = diffreports._render_toolcall_summary(diff)
        self.assertEqual(len(lines), 1)
        self.assertIn("Tool-call comparison unavailable", lines[0])
        self.assertEqual(diffreports._render_toolcall_summary({"available": "neither"}), [])
        self.assertEqual(diffreports._render_toolcall_summary(None), [])


class ToolcallCliTests(unittest.TestCase):
    """Toolcall cli tests."""

    def test_probe_never_raises_on_backend_failure(self):
        """Test probe never raises on backend failure."""
        from model_protocol_lab import cli

        class BoomBackend(ToolcallScriptedBackend):
            """Boom backend."""

            @staticmethod
            def generate(input_ids, *, max_new_tokens, seed, cancel):
                """Generate."""
                raise RuntimeError("boom")

        result: dict = {}
        cli._run_toolcall_probe(
            BoomBackend({}),
            (_format("a"),),
            result,
            boundary=(124,),
            boundary_map=None,
            max_new_tokens=128,
            seed=1,
        )
        # The stage degrades each cell to None fail-closed (never raises);
        # the analysis honestly reports the candidate as excluded.
        self.assertTrue(result["toolcall"]["available"])
        self.assertIsNone(result["toolcall"]["per_candidate"]["a"])
        self.assertEqual(result["toolcall"]["excluded_candidates"], ["a"])

    def test_probe_degrades_on_invalid_formats(self):
        """Test probe degrades on invalid formats."""
        from model_protocol_lab import cli

        result: dict = {}
        # None formats -> TypeError in the probe -> unavailable marker, never raises.
        cli._run_toolcall_probe(
            ToolcallScriptedBackend({}),
            None,
            result,
            boundary=(124,),
            boundary_map=None,
            max_new_tokens=128,
            seed=1,
        )
        self.assertFalse(result["toolcall"]["available"])
        self.assertEqual(result["toolcall"]["detail"], "toolcall_unavailable")

    def test_probe_records_available(self):
        """Test probe records available."""
        from model_protocol_lab import cli

        result: dict = {}
        cli._run_toolcall_probe(
            ToolcallScriptedBackend(_correct_policy()),
            (_format("a"),),
            result,
            boundary=(124,),
            boundary_map=None,
            max_new_tokens=128,
            seed=1,
        )
        self.assertTrue(result["toolcall"]["available"])
        self.assertEqual(result["toolcall"]["per_candidate"]["a"]["adherent_rate"], 1.0)

    def test_flag_registered(self):
        """Test flag registered."""
        from model_protocol_lab import cli as cli_module

        parser = cli_module.build_parser()
        args = parser.parse_args(
            [
                "run",
                "--tool-call",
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
        )
        self.assertTrue(args.tool_call)


class ToolcallReportIntegrationTests(unittest.TestCase):
    """Toolcall report integration tests."""

    def test_toc_anchor_present(self):
        """Test toc anchor present."""
        from model_protocol_lab import reporting

        queries = _queries()
        stage = toolcall_stage(
            ToolcallScriptedBackend(_correct_policy()),
            (_format("a"),),
            build_toolcall_fixtures(queries),
            calls=query_calls(queries),
            boundary=(124,),
            max_new_tokens=128,
            seed=7,
        )
        result = {"toolcall": toolcall_adherence(("a",), stage)}
        html = reporting._toolcall_section(result)
        self.assertIn('id="tool-calls"', html)
        self.assertIn("Prompt-only tool-call adherence", html)

    def test_section_empty_when_unavailable(self):
        """Test section empty when unavailable."""
        from model_protocol_lab import reporting

        self.assertEqual(reporting._toolcall_section({}), "")
        self.assertEqual(reporting._toolcall_section({"toolcall": {"available": False}}), "")

    def test_full_diff_reports_toolcall_section(self):
        """Test full diff reports toolcall section."""

        def report():
            """Report."""
            return {
                "decision": "compatible_on_fixture_set",
                "selected_candidate": "c",
                "search": [
                    {
                        "format": {"name": "c"},
                        "summary": {
                            "planned": 1,
                            "attempted": 1,
                            "exact_and_boundary_passes": 1,
                            "aggregate_eligible": True,
                            "rate": 1.0,
                        },
                        "observations": [
                            {"fixture": "f1", "exact_match": True, "boundary_found": True}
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
                    "observations": [
                        {"fixture": "h1", "exact_match": True, "boundary_found": True}
                    ],
                },
                "toolcall": _tc_diff_payload(),
            }

        diff = diffreports.diff_reports(report(), report())
        self.assertIn("toolcall", diff)
        self.assertEqual(diff["toolcall"]["available"], "both")
        self.assertFalse(diff["summary"]["toolcall_changed"])
        self.assertFalse(diff["summary"]["toolcall_asymmetric"])
        self.assertTrue(diff["summary"]["identical"])

    def test_full_diff_reports_toolcall_changed_breaks_identical(self):
        """Test full diff reports toolcall changed breaks identical."""

        def report(payload):
            """Report."""
            return {
                "decision": "compatible_on_fixture_set",
                "selected_candidate": "c",
                "search": [
                    {
                        "format": {"name": "c"},
                        "summary": {
                            "planned": 1,
                            "attempted": 1,
                            "exact_and_boundary_passes": 1,
                            "aggregate_eligible": True,
                            "rate": 1.0,
                        },
                        "observations": [
                            {"fixture": "f1", "exact_match": True, "boundary_found": True}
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
                    "observations": [
                        {"fixture": "h1", "exact_match": True, "boundary_found": True}
                    ],
                },
                "toolcall": payload,
            }

        new_payload = _tc_diff_payload()
        new_payload["per_candidate"]["c"]["selection_rate"] = 0.0
        diff = diffreports.diff_reports(report(_tc_diff_payload()), report(new_payload))
        self.assertTrue(diff["summary"]["toolcall_changed"])
        self.assertFalse(diff["summary"]["identical"])
        stderr_lines = diffreports.render_summary(diff)
        self.assertIn("Tool-call", stderr_lines)


class ParseEmittedFailClosedTests(unittest.TestCase):
    """Wave-6 red-team A findings 1+6: _parse_emitted never raises."""

    def test_deeply_nested_input_is_bad_json(self):
        """Test deeply nested input is bad json."""
        # json.loads raises RecursionError (not JSONDecodeError/ValueError)
        # on deep nesting; it must degrade to bad_json, never escape.
        from model_protocol_lab.toolcall import _parse_emitted

        evil = "CALL get_weather " + "[" * 10000 + "]" * 10000
        self.assertEqual(_parse_emitted(evil), (None, None, "bad_json"))

    def test_overflow_float_literal_is_bad_json(self):
        """Test overflow float literal is bad json."""
        # 1e999 -> inf via float() without ever calling parse_constant.
        from model_protocol_lab.toolcall import _parse_emitted

        name, arguments, error = _parse_emitted('CALL get_weather {"city": "Paris", "unit": 1e999}')
        self.assertEqual((name, arguments, error), (None, None, "bad_json"))

    def test_underflow_float_literal_is_bad_json(self):
        """Test underflow float literal is bad json."""
        from model_protocol_lab.toolcall import _parse_emitted

        name, arguments, error = _parse_emitted('CALL get_weather {"x": -1e999}')
        self.assertEqual((name, arguments, error), (None, None, "bad_json"))

    def test_finite_floats_still_parse(self):
        """Test finite floats still parse."""
        from model_protocol_lab.toolcall import _parse_emitted

        name, arguments, error = _parse_emitted('CALL get_weather {"temp": 21.5, "unit": "C"}')
        self.assertIsNone(error)
        self.assertEqual(name, "get_weather")
        self.assertEqual(arguments, {"temp": 21.5, "unit": "C"})

    def test_classify_never_raises_on_degenerate_answer(self):
        """Test classify never raises on degenerate answer."""
        # One degenerate observation must not kill the stage: classify
        # degrades to parse_failed.

        evil = "CALL get_weather " + "[" * 10000 + "]" * 10000
        result = classify_tool_call(evil, {"name": "get_weather", "arguments": {"city": "Paris"}})
        self.assertEqual(result["outcome"], "parse_failed")


class ValidateToolDefDomainTests(unittest.TestCase):
    """Param definitions mirror the structured field
    rejections (lane E F11): finite ordered bounds,
    duplicate-free enums, no unknown keys kept verbatim."""

    def _tool(self):
        return {
            "name": "get_weather",
            "description": "x",
            "params": {
                "unit": {"type": "string", "enum": ["C", "F"]},
                "n": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ("unit",),
        }

    def test_invalid_params_rejected(self):
        mutations = [
            lambda t: t["params"]["n"].update(minimum=float("nan")),
            lambda t: t["params"]["n"].update(minimum=float("inf")),
            lambda t: t["params"]["n"].update(minimum=9),
            lambda t: t["params"]["n"].update(minimum=1.5),
            lambda t: t["params"]["unit"].update(enum=["C", "C"]),
            lambda t: t["params"]["unit"].update(extra=1),
            lambda t: t["params"]["unit"].update(minimum=1),
        ]
        for mutate in mutations:
            tool = self._tool()
            mutate(tool)
            with self.subTest(tool=tool), self.assertRaises(ValueError):
                validate_tool_def(tool)

    def test_normalized_params_carry_only_contract_keys(self):
        tool = self._tool()
        normalized = validate_tool_def(tool)
        self.assertEqual(normalized["params"]["n"], {"type": "integer", "minimum": 1, "maximum": 5})
        normalized["params"]["unit"]["enum"].append("K")
        self.assertEqual(tool["params"]["unit"]["enum"], ["C", "F"])


if __name__ == "__main__":
    unittest.main()
