"""Cycle 4: first-run UX polish regressions.

- The `run` command's stdout now names the written report files (the
  first-run walk showed the bare decision JSON left new users guessing
  where the report went).
- The README's stated test count is pinned to the discovered suite size so
  the Cycle 3 drift (README said 491 while the suite was 505) cannot recur.
"""

import importlib.util
import io
import json
import re
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from model_protocol_lab.cli import main

HAS_HF = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "transformers", "safetensors", "tokenizers")
)

REPO_ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(HAS_HF, "the 'hf' extra is not installed")
class RunStdoutReportPathsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_adapter_integration import build_tiny_gpt2

        cls._tmp = TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.model_dir = Path(cls._tmp.name) / "tiny"
        cls.model_dir.mkdir()
        build_tiny_gpt2(cls.model_dir)
        cls.dataset = REPO_ROOT / "examples" / "fixtures.json"

    def test_run_stdout_names_existing_report_files(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        output = Path(tmp.name) / "report"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(
                [
                    "run",
                    "--model",
                    str(self.model_dir),
                    "--dataset",
                    str(self.dataset),
                    "--family",
                    "chatml",
                    "--boundary-ids",
                    "62",
                    "--max-new-tokens",
                    "8",
                    "--max-context",
                    "64",
                    "--device",
                    "cpu",
                    "--output",
                    str(output),
                ]
            )
        self.assertEqual(code, 2)  # random weights: honest abstention
        payload = json.loads(stdout.getvalue())
        self.assertIn(payload["decision"], ("no_candidate", "ambiguous", "held_out_failed"))
        for key, filename in (("results", "results.json"), ("report", "report.html")):
            self.assertIn(key, payload)
            path = Path(payload[key])
            self.assertTrue(path.is_file(), f"{key} path does not exist: {path}")
            self.assertEqual(path.name, filename)
            self.assertEqual(path.parent, output)


class ReadmeConsistencyTests(unittest.TestCase):
    def test_validation_collection_count_matches_discovered_suite(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("](VALIDATION.md)", readme)
        text = (REPO_ROOT / "VALIDATION.md").read_text(encoding="utf-8")
        match = re.search(
            r"pytest --collect-only[^\n]*` collected\s+\*\*([\d,]+) tests\*\*",
            text,
        )
        self.assertIsNotNone(match, "VALIDATION.md needs a current pytest collection count")
        documented_count = int(match.group(1).replace(",", ""))
        # This is a collection claim. Pytest also counts any test functions
        # that unittest discovery cannot find.
        # The collection subprocess is shared with
        # test_ci_portability_guard via tests/_collect_cache.py (one
        # ~30-60s spawn per session instead of two).
        from tests._collect_cache import pytest_collect_counts

        try:
            _, collected = pytest_collect_counts(REPO_ROOT)
        except RuntimeError as exc:
            self.fail(str(exc))
        self.assertEqual(
            documented_count,
            collected,
            f"VALIDATION.md records {documented_count} tests but pytest collected {collected}",
        )


class MutationFoundTests(unittest.TestCase):
    def test_error_reason_detected_by_equality_not_identity(self):
        # Cosmic-ray survivor (Cycle 4, core.py `evaluate`): mutating
        # `result.reason == "error"` to `is "error"` survived because every
        # scripted backend used the interned literal. A backend may hand
        # back an equal-but-not-identical string, so the error branch must
        # use equality, never identity.
        from model_protocol_lab.core import Generation
        from tests.test_core import FakeBackend, case, ids, run_case

        reason = "".join(["err", "or"])
        self.assertEqual(reason, "error")
        backend = FakeBackend(Generation(ids("ok|"), reason, None))
        report = run_case(backend, cases=(case("first"),))
        observation = report.observations[0]
        self.assertEqual(
            (report.status, report.planned_count, report.attempted_count), ("failed", 1, 1)
        )
        self.assertEqual(observation.error, "backend_reported_error")
        self.assertEqual(observation.raw_reason, reason)
        self.assertFalse(report.aggregate_eligible)

    def test_evaluate_default_seed_is_zero(self):
        # Cosmic-ray survivor (Cycle 4, core.py `evaluate`): the
        # `seed: int = 0` default mutated to 1 survived because every test
        # passed `seed` explicitly. The default is a reproducibility
        # contract: omitting it must derive exactly the request seeds that
        # seed=0 derives.
        from model_protocol_lab.core import evaluate
        from tests.test_core import BASE, RAW, FakeBackend, case, ids

        def derived_seeds(**kwargs):
            backend = FakeBackend()
            evaluate(
                backend,
                BASE,
                (case("first"),),
                boundary=ids("|"),
                max_new_tokens=len(RAW),
                **kwargs,
            )
            return [record[2] for record in backend.generated]

        self.assertEqual(derived_seeds(), derived_seeds(seed=0))
        # Guard against a vacuous pass: seed=1 must actually differ, proving
        # the backend received a derived seed at all.
        self.assertNotEqual(derived_seeds(), derived_seeds(seed=1))


if __name__ == "__main__":
    unittest.main()
