"""Wave-30 wiring regressions (BH30-15/19/20/21/22/23/24).

BH30-15: a package ``.pyi`` stub (which mypy prefers over the
sibling ``.py``) and a ``.pyw`` file evaded every wiring layer and
both marker censuses, which scanned ``*.py`` only. Both shapes now
refuse in the raw layer at any depth, and both marker censuses
count them, so a future reviewed stub would still be bound.

BH30-19/23: the wiring loaders were not total -- a >4300-digit int
scalar raised raw ``ValueError`` out of ``_load_docs`` and the raw
layer, deep nesting raised ``RecursionError`` in the raw layer, and
non-UTF-8 lock/pyproject/pylock bytes raised ``UnicodeDecodeError``.
Each is now a named violation; siblings are never dropped.

BH30-20: mixed-type mapping keys (``1:`` beside ``static:``)
crashed ``layer_a_violations`` in ``sorted(set(...))`` and in
``json.dumps(sort_keys=True)``. Key sets now render by ``repr``.

BH30-21: the strict duplicate-key pass compared resolved
``(tag, value)`` ids, so Python-equal keys (``on:`` + ``1:``,
``true`` + ``1``, ``false`` + ``0``) collapsed silently in the
constructed dict. Duplicate identity is now the constructed Python
key itself, exactly the equality the document construction uses.

BH30-22: anchor/alias problems were recorded but ``safe_load``
still expanded the aliases (billion laughs). Any strict problem now
returns before construction, alias-shared nodes are walked once,
and oversize YAML text refuses by name before any parse pass.

BH30-24: nested ``.github/`` trees and Windows ADS spellings
(``ruff.toml:evil``) evaded the census that catches nested
``.gitea/workflows`` and plain config names. Both now refuse raw,
and the config census names them for Layer B.

Named mutants these plants kill: drop the ``.pyi``/``.pyw`` raw
refusal or either marker-census pattern, restore the raising
int/deep/non-UTF-8 reads, restore bare ``sorted(set(...))`` key
rendering or the unguarded ``json.dumps``, restore ``(tag, value)``
duplicate identity, construct the document despite strict problems
(or drop the shared-node walk bound / size cap), and drop the
nested-``.github`` or ADS census rules. Green controls pin the
denominator: the clean tree, valid workflows, distinct keys, and
the minimal/snapshot roots stay clean.
"""

from __future__ import annotations

import pathlib
import tempfile
import time
import unittest
from unittest import mock

import tests.test_w7_marker_census as marker_census
from tests.test_wave21_wiring_pins import (
    ROOT,
    _config_files,
    _load_docs,
    _strict_yaml,
    layer_a_raw_violations,
    layer_a_violations,
    layer_b_violations,
    snapshot,
)
from tests.test_wave24_wiring import _minimal_root
from tests.test_wave27_wiring import _snapshot_root

_MARKER_LINE = "x = 1  # no" + "qa: F401\n"


def _plant(root: pathlib.Path, rel: str, content: bytes = b"x = 1\n") -> list[str]:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return layer_a_raw_violations(root)


class StubAndWindowedTests(unittest.TestCase):
    """BH30-15: .pyi/.pyw refuse raw and enter both marker censuses."""

    def test_stub_and_pyw_plants_refused_raw(self) -> None:
        for rel in (
            "model_protocol_lab/core.pyi",
            "model_protocol_lab/evil_probe.pyw",
            "model_protocol_lab/nested/deep.pyi",
            "examples/helper.pyi",
            "tests/helper.pyw",
            "model_protocol_lab/CORE.PYI",
            "model_protocol_lab/core.pyi.",
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                violations = _plant(root, rel)
                self.assertTrue(
                    any("stub plant" in v or "pyw plant" in v for v in violations),
                    violations,
                )

    def test_stub_markers_enter_snapshot_census(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _snapshot_root(pathlib.Path(tmp))
            golden = snapshot(root)
            self.assertEqual(layer_b_violations(root, golden), [], "green control")
            (root / "model_protocol_lab/core.pyi").write_text(_MARKER_LINE, encoding="utf-8")
            (root / "tools/helper.pyw").write_text(_MARKER_LINE, encoding="utf-8")
            current = snapshot(root)
            self.assertIn("model_protocol_lab/core.pyi", current["markers"])
            self.assertIn("tools/helper.pyw", current["markers"])
            self.assertTrue(layer_b_violations(root, golden))

    def test_stub_markers_enter_w7_census(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pkg = root / "model_protocol_lab"
            pkg.mkdir()
            (pkg / "x.py").write_text("x = 1\n", encoding="utf-8")
            (pkg / "core.pyi").write_text(_MARKER_LINE, encoding="utf-8")
            (pkg / "helper.pyw").write_text(_MARKER_LINE, encoding="utf-8")
            with mock.patch.object(marker_census, "ROOT", root):
                totals, per_file = marker_census._count_tree("model_protocol_lab")
            self.assertEqual(totals["noqa"], 2)
            self.assertIn("model_protocol_lab/core.pyi", per_file)
            self.assertIn("model_protocol_lab/helper.pyw", per_file)


class LoaderTotalityTests(unittest.TestCase):
    """BH30-19/23: huge ints, deep nesting, non-UTF-8 are named."""

    def test_huge_int_named_everywhere(self) -> None:
        huge = "9" * 5000
        for text in (
            f"name: {huge}\n",
            f"name: -{huge}\n",
            f"jobs: {{a: {{timeout-minutes: {huge}}}}}\n",
            f"x: [{huge}]\n",
        ):
            with self.subTest(text=text[:24]):
                doc, problems = _strict_yaml(text)
                self.assertIsNone(doc)
                self.assertTrue(any("ValueError" in p for p in problems), problems)
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / ".github/workflows/ci.yml").write_text(
                f"name: {huge}\non:\n  push:\njobs: {{}}\n", encoding="utf-8"
            )
            docs = _load_docs(root)
            self.assertTrue(
                any("malformed workflow" in v for v in layer_a_violations(docs)),
                docs,
            )
            self.assertTrue(
                any("ValueError" in v for v in layer_a_raw_violations(root)),
            )

    def test_deep_nesting_named_in_raw_and_loader(self) -> None:
        deep = "a: " + "[" * 2000 + "]" * 2000 + "\n"
        doc, problems = _strict_yaml(deep)
        self.assertIsNone(doc)
        self.assertTrue(
            any("RecursionError" in p or "nesting-too-deep" in p for p in problems),
            problems,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / ".github/workflows/ci.yml").write_text(
                "name: CI\non:\n  push:\njobs: " + "[" * 2000 + "]" * 2000 + "\n",
                encoding="utf-8",
            )
            violations = layer_a_raw_violations(root)  # must not raise
            self.assertTrue(
                any("RecursionError" in v or "nesting-too-deep" in v for v in violations),
                violations,
            )
            docs = _load_docs(root)
            self.assertTrue(any("malformed workflow" in v for v in layer_a_violations(docs)))

    def test_non_utf8_lock_and_toml_named_in_raw(self) -> None:
        cases = (
            ("tools/requirements/dev.txt", b"ruff==0.17.8 \xff\n"),
            ("requirements-docs.txt", b"mkdocs==1.6.1 \xff\n"),
            ("pyproject.toml", b"[project]\nname = '\xff'\n"),
            ("pylock.toml", b"packages = ['\xff']\n"),
        )
        for rel, content in cases:
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                violations = _plant(root, rel, content)
                self.assertTrue(
                    any("UnicodeDecodeError" in v for v in violations),
                    violations,
                )


class MixedKeyTests(unittest.TestCase):
    """BH30-20: mixed-type keys render, never raise."""

    def test_mixed_job_jobkey_stepkey_withkey(self) -> None:
        docs = _load_docs(ROOT)
        ci = docs["ci.yml"]
        ci["jobs"][1] = {"name": "x", "runs-on": "y", "steps": []}
        ci["jobs"]["static"][2] = "x"
        step = ci["jobs"]["static"]["steps"][0]
        step[3] = "x"
        violations = layer_a_violations(docs)  # must not raise
        self.assertTrue(any("job set" in v for v in violations), violations)
        self.assertTrue(any("job keys" in v for v in violations), violations)
        self.assertTrue(any("step keys" in v for v in violations), violations)

    def test_mixed_with_keys_and_value(self) -> None:
        docs = _load_docs(ROOT)
        for job in docs["ci.yml"]["jobs"].values():
            for step in job["steps"]:
                if str(step.get("uses", "")).startswith("actions/checkout@"):
                    step["with"] = {1: "a", "fetch-depth": {2: "b", "x": "c"}}
                    violations = layer_a_violations(docs)  # must not raise
                    self.assertTrue(any("with" in v for v in violations), violations)
                    return
        self.fail("no checkout step in ci.yml (denominator)")

    def test_mixed_keys_through_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            workflows = root / ".github/workflows"
            workflows.mkdir(parents=True)
            (workflows / "ci.yml").write_text(
                "name: CI\non:\n  push:\npermissions: {}\nconcurrency: x\n"
                "jobs:\n  static: {name: s, runs-on: r, steps: []}\n  1: x\n",
                encoding="utf-8",
            )
            docs = _load_docs(root)
            violations = layer_a_violations(docs)  # must not raise
            self.assertTrue(any("job set" in v for v in violations), violations)


class PythonEqualKeyTests(unittest.TestCase):
    """BH30-21: duplicate identity is Python key equality."""

    def test_python_equal_keys_are_duplicates(self) -> None:
        for text in (
            "on: a\n1: b\n",
            "1: b\non: a\n",
            "x: {true: a, 1: b}\n",
            "x: {false: a, 0: b}\n",
            "x: {1.0: a, 1: b}\n",
            "x: {~: a, null: b}\n",
            "x: {01: a, 1: b}\n",
        ):
            with self.subTest(text=text):
                _doc, problems = _strict_yaml(text)
                self.assertTrue(
                    any(p.startswith("duplicate-key:") for p in problems),
                    problems,
                )

    def test_distinct_keys_stay_clean(self) -> None:
        for text in (
            "x: {'1': a, 1: b}\n",
            "x: {a: 1, b: 2}\n",
            "on:\n  push:\nname: CI\n",
        ):
            with self.subTest(text=text):
                _doc, problems = _strict_yaml(text)
                self.assertFalse(
                    any(p.startswith("duplicate-key:") for p in problems),
                    problems,
                )
        doc, problems = _strict_yaml("name: CI\non:\n  push:\njobs: {}\n")
        self.assertEqual(problems, [])
        self.assertEqual(doc["name"], "CI")


class AnchorExpansionTests(unittest.TestCase):
    """BH30-22: refusal precedes expansion; oversize refuses."""

    def test_billion_laughs_refused_without_expansion(self) -> None:
        lines = ['a: &a ["x", "x", "x", "x", "x", "x", "x", "x", "x"]']
        prev = "a"
        for index in range(1, 8):
            name = chr(ord("a") + index)
            lines.append(f"{name}: &{name} [" + ", ".join([f"*{prev}"] * 9) + "]")
            prev = name
        text = "\n".join(lines) + "\n"
        start = time.monotonic()
        doc, problems = _strict_yaml(text)
        elapsed = time.monotonic() - start
        self.assertIsNone(doc)
        self.assertTrue(any(p.startswith("anchor:") for p in problems), problems)
        self.assertTrue(any(p.startswith("alias:") for p in problems), problems)
        # Pre-fix this shape did not finish in 60 s; the bound is
        # structural (no construction), the clock only witnesses it.
        self.assertLess(elapsed, 5.0)

    def test_oversize_yaml_refused_before_parse(self) -> None:
        text = "# " + "x" * 300_000 + "\nname: CI\n"
        doc, problems = _strict_yaml(text)
        self.assertIsNone(doc)
        self.assertTrue(any(p.startswith("oversize:") for p in problems), problems)
        # A large-but-reviewed-size document still parses.
        doc, problems = _strict_yaml("# " + "x" * 100_000 + "\nname: CI\n")
        self.assertEqual(problems, [])
        self.assertEqual(doc, {"name": "CI"})

    def test_anchor_problem_returns_no_document(self) -> None:
        doc, problems = _strict_yaml("name: &a x\nother: *a\n")
        self.assertIsNone(doc)
        self.assertIn("anchor:a", problems)
        self.assertIn("alias:a", problems)


class NestedGithubAndAdsTests(unittest.TestCase):
    """BH30-24: nested .github and ADS spellings refuse."""

    def test_nested_github_refused_raw_and_censused(self) -> None:
        for rel in (
            "examples/.github/workflows/evil.yml",
            "model_protocol_lab/.github/workflows/evil.yml",
            "examples/.github/dependabot.yml",
            "docs/nested/.github/workflows/evil.yaml",
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                violations = _plant(root, rel, b"name: evil\n")
                self.assertTrue(any(rel in v for v in violations), violations)
                self.assertIn(rel, _config_files(root))

    def test_ads_spellings_refused_raw_and_censused(self) -> None:
        for rel in (
            "model_protocol_lab/ruff.toml:evil",
            "model_protocol_lab/pyproject.toml:evil",
            "examples/.gitignore:evil",
            "model_protocol_lab/evil.py:payload",
            "tools/notes.txt:stream",
        ):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                violations = _plant(root, rel)
                self.assertTrue(any("ads plant" in v for v in violations), violations)
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            _plant(root, "model_protocol_lab/ruff.toml:evil")
            self.assertIn("model_protocol_lab/ruff.toml:evil", _config_files(root))

    def test_root_github_stays_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [])
            self.assertNotIn(".github/workflows/ci.yml", _config_files(root))


if __name__ == "__main__":
    unittest.main()
