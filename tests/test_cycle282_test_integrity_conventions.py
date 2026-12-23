"""Cycle 282: shared hypothesis profile + glob non-empty convention.

Spec: the Dec 16 test-integrity audit, recommendation 9 — retire the
flake-scan residuals with shared mechanisms: one hypothesis settings
profile (``derandomize`` + ``deadline=None``) and a non-empty
assertion convention for glob/corpus loops, so a glob matching
nothing fails loudly instead of passing every per-file assertion
vacuously. These tests pin both conventions over the whole suite by
AST census, with synthetic plants proving the census can fire.
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from hypothesis import HealthCheck

from tests._test_conventions import nonempty_glob, nonempty_rglob, property_settings

TESTS_DIR = Path(__file__).resolve().parent

# Direct .glob/.rglob calls that legitimately expect possibly-empty
# results, each with its reason. Every other census collection in the
# suite goes through nonempty_glob/nonempty_rglob.
_DIRECT_GLOB_EXCEPTIONS = {
    ("test_cycle161_crawl4ai_tool.py", ".install-*"): "leftover-cache assertion expects empty",
    ("test_cycle36_debug_repl_verify.py", "*"): "temp-home leftover listing, compared exactly",
    ("test_cycle60_concurrency_robustness.py", None): "PID-staged file, length asserted in-method",
    ("test_w5_census_gate.py", "*"): "temp output listing expects empty after refusal",
}


def _hypothesis_violations(source: str) -> list[str]:
    """Return convention violations in one module's source."""
    violations = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decorators = {
            decorator.func.id
            for decorator in node.decorator_list
            if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name)
        } | {decorator.id for decorator in node.decorator_list if isinstance(decorator, ast.Name)}
        if "settings" in decorators:
            violations.append(f"{node.name}: bare @settings decorator")
        if "given" in decorators and not decorators & {
            "property_settings",
            "FUZZ",
            "FILE_FUZZ",
        }:
            violations.append(f"{node.name}: @given without the shared profile")
    return violations


def _direct_globs(source: str) -> list[str | None]:
    """Return the patterns of direct .glob/.rglob calls in one module."""
    patterns: list[str | None] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"glob", "rglob"}
        ):
            first = node.args[0] if node.args else None
            patterns.append(
                first.value
                if isinstance(first, ast.Constant) and isinstance(first.value, str)
                else None
            )
    return patterns


class HypothesisProfileTests(unittest.TestCase):
    """The shared profile is derandomized and deadline-free."""

    def test_profile_is_derandomized_and_deadline_free(self) -> None:
        profile = property_settings(max_examples=7, suppress_health_check=[HealthCheck.too_slow])
        self.assertTrue(profile.derandomize)
        self.assertIsNone(profile.deadline)
        self.assertEqual(profile.max_examples, 7)
        self.assertEqual(profile.suppress_health_check, (HealthCheck.too_slow,))

    def test_every_given_uses_the_shared_profile(self) -> None:
        given = 0
        violations = []
        for path in nonempty_glob(TESTS_DIR, "test_*.py"):
            source = path.read_text(encoding="utf-8")
            given += sum(
                1
                for node in ast.walk(ast.parse(source))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and any(
                    isinstance(d, ast.Call)
                    and isinstance(d.func, ast.Name)
                    and d.func.id == "given"
                    for d in node.decorator_list
                )
            )
            violations.extend(f"{path.name}: {v}" for v in _hypothesis_violations(source))
        self.assertEqual(violations, [])
        # Denominator stated: the census must actually cover the suite.
        self.assertEqual(given, 89)

    def test_census_detects_bare_settings_plant(self) -> None:
        plant = (
            "from hypothesis import given, settings\n"
            "@given(x=st.integers())\n"
            "@settings(max_examples=5)\n"
            "def test_plant(x):\n    pass\n"
            "@given(x=st.integers())\n"
            "def test_unprofiled(x):\n    pass\n"
        )
        self.assertEqual(
            _hypothesis_violations(plant),
            [
                "test_plant: bare @settings decorator",
                "test_plant: @given without the shared profile",
                "test_unprofiled: @given without the shared profile",
            ],
        )


class GlobConventionTests(unittest.TestCase):
    """Census globs fail loudly on empty; exceptions are enumerated."""

    def test_nonempty_glob_raises_on_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(AssertionError, "matched nothing"):
                nonempty_glob(root, "*.py")
            with self.assertRaisesRegex(AssertionError, "matched nothing"):
                nonempty_rglob(root, "*.py")

    def test_nonempty_glob_unions_patterns_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b.yml").write_text("", encoding="utf-8")
            (root / "a.yaml").write_text("", encoding="utf-8")
            self.assertEqual(
                [path.name for path in nonempty_glob(root, "*.yml", "*.yaml")],
                ["a.yaml", "b.yml"],
            )

    def test_direct_globs_are_only_the_enumerated_exceptions(self) -> None:
        found = {}
        for path in nonempty_glob(TESTS_DIR, "test_*.py"):
            for pattern in _direct_globs(path.read_text(encoding="utf-8")):
                found[(path.name, pattern)] = found.get((path.name, pattern), 0) + 1
        self.assertEqual(set(found), set(_DIRECT_GLOB_EXCEPTIONS))
        self.assertEqual(sum(found.values()), 5)

    def test_census_detects_direct_glob_plant(self) -> None:
        plant = "for path in ROOT.glob('*.yml'):\n    assert path\n"
        self.assertEqual(_direct_globs(plant), ["*.yml"])


if __name__ == "__main__":
    unittest.main()
