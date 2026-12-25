"""Cycle 282: shared hypothesis profile + glob non-empty convention.

Spec: the Dec 16 test-integrity audit, recommendation 9 — retire the
flake-scan residuals with shared mechanisms: one hypothesis settings
profile (``derandomize`` + ``deadline=None``) and a non-empty
assertion convention for glob/corpus loops, so a glob matching
nothing fails loudly instead of passing every per-file assertion
vacuously. These tests pin both conventions over the whole suite by
AST census, with synthetic plants proving the census can fire.

BH19-15: the census resolves decorator and sink identity by binding,
not spelling — aliases, ``hypothesis.given`` attribute form, a
redefined ``FUZZ`` constant, or a shadow ``property_settings`` /
``nonempty_glob`` definition are all seen for what they are. An
imported ``FUZZ``/``FILE_FUZZ`` counts as the shared profile only
when its home module defines it sanctioned (module-level
``FUZZ = property_settings(...)`` with the resolved binding, never
rebound); an unresolvable home fails closed.

BH19-34: the collection census covers every direct directory
collection — ``.glob``/``.rglob``/``.iterdir``, ``os.listdir`` /
``os.scandir`` / ``os.walk``, and the ``glob`` module's
``glob``/``iglob`` — each site either routed through
``nonempty_glob``/``nonempty_rglob`` or enumerated below with its
reason (exact-listing and empty-expectation assertions are
non-vacuous by construction; the two ``os.listdir`` family listings
assert their denominator in-method). The census scans ``test_*.py``
only: ``tests/_mutation_gate.py``'s direct glob stays outside it —
pyc cleanup there is possibly-empty by design.
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from hypothesis import HealthCheck

from tests._test_conventions import nonempty_glob, nonempty_rglob, property_settings

TESTS_DIR = Path(__file__).resolve().parent

# Direct collection calls that legitimately expect possibly-empty
# results, each with its reason, keyed (file, kind, enclosing
# qualname, pattern) — the qualname is line-stable, so a rename
# forces re-audit. Pattern is None where the call takes none
# (iterdir/listdir/scandir/walk) or the pattern is not a literal.
# Every other census collection in the suite goes through
# nonempty_glob/nonempty_rglob.
_DIRECT_COLLECTION_EXCEPTIONS = {
    (
        "test_adapter_integration.py",
        "iterdir",
        "TinyGPT2AdapterTests.test_pickle_weights_are_not_used",
        None,
    ): "assertIn model.safetensors pins the denominator",
    (
        "test_cycle132_security_findings.py",
        "iterdir",
        "TestSymlinkReportDir.test_symlinked_leaf_rejected_with_allow_empty",
        None,
    ): "exact empty listing after refusal",
    (
        "test_cycle161_crawl4ai_tool.py",
        "glob",
        "CrawlerContracts.test_install_repairs_incomplete_browser_cache",
        ".install-*",
    ): "leftover-cache assertion expects empty",
    (
        "test_cycle16_stop_matrix_verify.py",
        "os.listdir",
        "StopMatrixSensitivityTests._mutated",
        None,
    ): "fam_paths denominator asserted in-method (BH19-34)",
    (
        "test_cycle17_sensitivity_sweep_verify.py",
        "os.listdir",
        "SweepSensitivityTests._mutated",
        None,
    ): "fam_paths denominator asserted in-method (BH19-34)",
    (
        "test_cycle36_debug_repl_verify.py",
        "rglob",
        "TestRunDebug.test_cli_debug_script_end_to_end",
        "*",
    ): "temp-home leftover listing, compared exactly",
    (
        "test_cycle60_concurrency_robustness.py",
        "glob",
        "TestMutantRootsPidScoped.test_cycle20_staged_file_is_pid_scoped",
        None,
    ): "PID-staged file, length asserted in-method",
    (
        "test_cycle97_hostile_environment.py",
        "iterdir",
        "SaveReportAdversarialTests.test_write_permission_denied_no_partial_files",
        None,
    ): "exact empty listing after denied write",
    (
        "test_cycle97_hostile_environment.py",
        "iterdir",
        "SaveReportAdversarialTests.test_second_file_failure_removes_first",
        None,
    ): "exact empty listing, no half-built pair",
    (
        "test_hardening.py",
        "iterdir",
        "RoundThreeFixTests.test_prepare_report_dir_never_chmods_through_symlink",
        None,
    ): "exact empty listing of the symlink target",
    (
        "test_local_ci.py",
        "iterdir",
        "SourceAndVerdictTests.test_receipt_write_preserves_full_newline_terminated_json",
        None,
    ): "exact one-entry listing compared to [path]",
    (
        "test_w3_windows_workflow.py",
        "iterdir",
        "TestNativePrecisionReceipt.test_actual_nonzero_child_retains_log_and_numeric_status",
        None,
    ): "exact one-entry listing compared to [log]",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "SavePairTests.test_save_stamps_pair_and_cleans_staging",
        None,
    ): "exact two-entry listing compared by name",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "SavePairTests.test_failed_second_rename_leaves_no_pair",
        None,
    ): "exact empty listing after failed rename",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "CrashLeftoverResumeTests._assert_valid_pair",
        None,
    ): "exact three-entry listing compared by name",
    (
        "test_w4_report_pair.py",
        "iterdir",
        "PairCoverageTests.test_staged_fdopen_failure_cleans_up",
        None,
    ): "exact empty listing after staging failure",
    (
        "test_w5_artifact_smoke.py",
        "iterdir",
        "ArtifactSmokeEndToEndTests.test_repeated_smoke_owns_fresh_scratch_and_receipt_binds_the_copy",
        None,
    ): "exact one-entry listing compared to [sentinel]",
    (
        "test_w5_census_gate.py",
        "glob",
        "TestReleaseBuildWiring.test_stray_in_package_tree_refuses_build",
        "*",
    ): "temp output listing expects empty after refusal",
    (
        "test_w5_census_gate.py",
        "glob",
        "TestReleaseBuildWiring.test_fifo_in_package_tree_refuses_build_by_name",
        "*",
    ): "temp output listing expects empty after refusal",
    (
        "test_w5_rebuild_check.py",
        "iterdir",
        "RebuildCheckTests.test_byte_identical_rebuild_passes",
        None,
    ): "exact one-entry listing compared to [sentinel]",
}

_CONVENTIONS = ("property_settings", "nonempty_glob", "nonempty_rglob")
_TRACKED = frozenset({"given", "settings", "FUZZ", "FILE_FUZZ", *_CONVENTIONS})
# A def/class with one of these names anywhere shadows the convention
# (given/settings are excluded: local variables and methods with
# those names are common and harmless — module-level rebinding of
# given/settings is still flagged below).
_SHADOW_DEFS = frozenset({"FUZZ", "FILE_FUZZ", *_CONVENTIONS})


def _module_bindings(tree: ast.Module) -> dict[str, str]:
    """Map each module-level imported name to its resolved origin.

    Origins: ``hypothesis.given``/``hypothesis.settings``,
    ``conventions.<name>``, ``module.hypothesis``,
    ``module.conventions``, ``module.tests``, and
    ``imported_fuzz:<home-module>.<name>`` for a ``FUZZ``/``FILE_FUZZ``
    imported from another test module (sanctioned only via the
    cross-module registry). Anything else is unbound here and, if it
    spells a tracked name, reads as a shadow at the use site.
    """
    bindings: dict[str, str] = {}
    # Imports at any level bind (a function-level
    # ``from tests._test_conventions import nonempty_glob`` is the
    # same binding); rebinding/shadow checks stay module-level.
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if module == "hypothesis" and alias.name in ("given", "settings"):
                    bindings[local] = f"hypothesis.{alias.name}"
                elif module in ("tests._test_conventions", "_test_conventions") and (
                    alias.name in _CONVENTIONS
                ):
                    bindings[local] = f"conventions.{alias.name}"
                elif module == "tests" and alias.name == "_test_conventions":
                    bindings[local] = "module.conventions"
                elif alias.name in ("FUZZ", "FILE_FUZZ"):
                    home = module.rsplit(".", 1)[-1]
                    bindings[local] = f"imported_fuzz:{home}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "hypothesis":
                    bindings[alias.asname or "hypothesis"] = "module.hypothesis"
                elif alias.name in ("tests._test_conventions", "_test_conventions"):
                    # Without ``as``, ``import tests._test_conventions``
                    # binds ``tests``; the attribute chain resolves.
                    bindings[alias.asname or alias.name.split(".")[0]] = (
                        "module.conventions" if alias.asname else "module.tests"
                    )
                elif alias.name == "tests":
                    bindings[alias.asname or "tests"] = "module.tests"
    return bindings


def _resolve(node: ast.expr, bindings: dict[str, str]) -> str | None:
    """Resolve a decorator/call target expression to its origin."""
    if isinstance(node, ast.Call):
        return _resolve(node.func, bindings)
    if isinstance(node, ast.Name):
        if node.id in bindings:
            return bindings[node.id]
        return f"unbound:{node.id}" if node.id in _TRACKED else None
    if isinstance(node, ast.Attribute):
        parts: list[str] = []
        current: ast.expr = node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if not isinstance(current, ast.Name):
            return None
        parts.append(current.id)
        parts.reverse()
        base_origin = bindings.get(current.id)
        if base_origin == "module.hypothesis" and parts[-1] in ("given", "settings"):
            return f"hypothesis.{parts[-1]}"
        if base_origin == "module.conventions" and parts[-1] in _CONVENTIONS:
            return f"conventions.{parts[-1]}"
        if (
            base_origin == "module.tests"
            and parts[1:-1] == ["_test_conventions"]
            and parts[-1] in _CONVENTIONS
        ):
            return f"conventions.{parts[-1]}"
        return f"unbound:{parts[-1]}" if parts[-1] in _TRACKED else None
    return None


def _sanctioned_fuzz_definitions(
    sources: dict[str, str],
) -> frozenset[tuple[str, str]]:
    """(module file, name) pairs whose FUZZ definition is sanctioned.

    Sanctioned means exactly one module-level assignment to the name,
    of the form ``FUZZ = property_settings(...)`` with the resolved
    conventions binding, and no shadow definition of the name. The
    substring prefilter is sound: a sanctioned definition's source
    necessarily contains the name it defines.
    """
    sanctioned: set[tuple[str, str]] = set()
    for filename, source in sources.items():
        if "FUZZ" not in source:
            continue
        tree = ast.parse(source)
        bindings = _module_bindings(tree)
        shadowed = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in ("FUZZ", "FILE_FUZZ")
        }
        assignments: dict[str, list[ast.expr]] = {"FUZZ": [], "FILE_FUZZ": []}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in assignments:
                        assignments[target.id].append(node.value)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id in assignments
            ):
                assignments[node.target.id].append(node.value or ast.Constant(None))
        for name, values in assignments.items():
            if (
                name not in shadowed
                and len(values) == 1
                and isinstance(values[0], ast.Call)
                and _resolve(values[0].func, bindings) == "conventions.property_settings"
            ):
                sanctioned.add((filename, name))
    return frozenset(sanctioned)


def _hypothesis_census(
    tree: ast.Module,
    sanctioned_fuzz: frozenset[tuple[str, str]] = frozenset(),
) -> tuple[list[str], int]:
    """(violations, resolved @given count) for one parsed module."""
    bindings = _module_bindings(tree)
    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name in _SHADOW_DEFS
        ):
            violations.append(f"{node.name}: shadow definition")
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (
            node.name in ("given", "settings")
        ):
            violations.append(f"{node.name}: shadow definition")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if not (isinstance(target, ast.Name) and target.id in _TRACKED):
                    continue
                if target.id in ("FUZZ", "FILE_FUZZ"):
                    if isinstance(node.value, ast.Call) and (
                        _resolve(node.value.func, bindings) == "conventions.property_settings"
                    ):
                        bindings[target.id] = "sanctioned.fuzz"
                    else:
                        violations.append(f"{target.id}: redefined not via property_settings")
                        bindings.pop(target.id, None)
                else:
                    violations.append(f"{target.id}: rebound at module level")
                    bindings.pop(target.id, None)
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in _TRACKED
        ):
            violations.append(f"{node.target.id}: rebound at module level")
            bindings.pop(node.target.id, None)
    # A conventions name called through any other binding is a shadow
    # use, decorator or not (e.g. ``from elsewhere import
    # nonempty_glob``). Resolved conventions calls are sanctioned.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        origin = _resolve(node.func, bindings)
        if origin is not None and origin.startswith("unbound:"):
            name = origin.removeprefix("unbound:")
            if name in _CONVENTIONS:
                violations.append(f"{name}: called through an unresolved binding")
    given = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        origins = [_resolve(decorator, bindings) for decorator in node.decorator_list]
        if "hypothesis.settings" in origins:
            violations.append(f"{node.name}: bare @settings decorator")
        if "hypothesis.given" not in origins:
            continue
        given += 1
        profiled = "conventions.property_settings" in origins or "sanctioned.fuzz" in origins
        if not profiled:
            for origin in origins:
                if origin is not None and origin.startswith("imported_fuzz:"):
                    home, _, name = origin.removeprefix("imported_fuzz:").rpartition(".")
                    if (f"{home}.py", name) in sanctioned_fuzz:
                        profiled = True
        if not profiled:
            violations.append(f"{node.name}: @given without the shared profile")
    return violations, given


def _hypothesis_violations(
    source: str,
    sanctioned_fuzz: frozenset[tuple[str, str]] = frozenset(),
) -> list[str]:
    """Return convention violations in one module's source."""
    return _hypothesis_census(ast.parse(source), sanctioned_fuzz)[0]


def _direct_collections(source: str) -> list[tuple[str, str, str | None]]:
    """(kind, enclosing qualname, pattern) per direct collection call.

    Kinds: ``glob``/``rglob``/``iterdir`` (pathlib attribute form),
    ``os.listdir``/``os.scandir``/``os.walk``, and
    ``glob.glob``/``glob.iglob`` (the stdlib glob module, resolved by
    import binding so a pathlib ``.glob`` is never confused with it,
    and ``ast.walk`` is never an ``os.walk``). Bare names imported
    from ``os``/``glob`` count under their module kind.
    """
    tree = ast.parse(source)
    module_aliases: dict[str, str] = {}  # local name -> "os" | "glob"
    function_kinds: dict[str, str] = {}  # local name -> kind
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("os", "glob"):
                    module_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in ("os", "glob"):
            names = ("listdir", "scandir", "walk") if node.module == "os" else ("glob", "iglob")
            for alias in node.names:
                if alias.name in names:
                    function_kinds[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    found: list[tuple[str, str, str | None]] = []

    def pattern_of(node: ast.Call) -> str | None:
        first = node.args[0] if node.args else None
        return (
            first.value
            if isinstance(first, ast.Constant) and isinstance(first.value, str)
            else None
        )

    def visit(node: ast.AST, qualname: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            child_qualname = qualname
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                child_qualname = [*qualname, child.name]
            if isinstance(child, ast.Call):
                func = child.func
                kind: str | None = None
                pattern: str | None = None
                if isinstance(func, ast.Name) and func.id in function_kinds:
                    kind = function_kinds[func.id]
                    pattern = pattern_of(child) if kind.startswith("glob.") else None
                elif isinstance(func, ast.Attribute):
                    base = func.value.id if isinstance(func.value, ast.Name) else None
                    module = module_aliases.get(base) if base else None
                    if module == "glob" and func.attr in ("glob", "iglob"):
                        kind, pattern = f"glob.{func.attr}", pattern_of(child)
                    elif (module == "os" or base == "os") and func.attr in (
                        "listdir",
                        "scandir",
                        "walk",
                    ):
                        kind = f"os.{func.attr}"
                    elif func.attr in ("glob", "rglob"):
                        kind, pattern = func.attr, pattern_of(child)
                    elif func.attr == "iterdir":
                        kind = "iterdir"
                if kind is not None:
                    found.append((kind, ".".join(child_qualname) or "<module>", pattern))
            visit(child, child_qualname)

    visit(tree, [])
    return found


class HypothesisProfileTests(unittest.TestCase):
    """The shared profile is derandomized and deadline-free."""

    def test_profile_is_derandomized_and_deadline_free(self) -> None:
        profile = property_settings(max_examples=7, suppress_health_check=[HealthCheck.too_slow])
        self.assertTrue(profile.derandomize)
        self.assertIsNone(profile.deadline)
        self.assertEqual(profile.max_examples, 7)
        self.assertEqual(profile.suppress_health_check, (HealthCheck.too_slow,))

    def test_every_given_uses_the_shared_profile(self) -> None:
        sources = {
            path.name: path.read_text(encoding="utf-8")
            for path in nonempty_glob(TESTS_DIR, "test_*.py")
        }
        sanctioned = _sanctioned_fuzz_definitions(sources)
        given = 0
        violations = []
        for filename, source in sorted(sources.items()):
            module_violations, module_given = _hypothesis_census(ast.parse(source), sanctioned)
            given += module_given
            violations.extend(f"{filename}: {v}" for v in module_violations)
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

    def test_census_is_binding_aware(self) -> None:
        # BH19-15 plants: every spelling evasion is flagged, every
        # resolved control is clean.
        plants = {
            "FUZZ redefined": (
                "from hypothesis import given, settings\n"
                "from tests._test_conventions import property_settings\n"
                "FUZZ = settings(derandomize=False)\n"
                "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
            ),
            "property_settings shadow": (
                "from hypothesis import given\n"
                "def property_settings(**k): pass\n"
                "@given(x=1)\n@property_settings()\ndef test_a(x): pass\n"
            ),
            "attribute given unprofiled": (
                "import hypothesis\n@hypothesis.given(x=1)\ndef test_a(x): pass\n"
            ),
            "attribute settings": (
                "import hypothesis\n"
                "from tests._test_conventions import property_settings\n"
                "@hypothesis.given(x=1)\n@hypothesis.settings(max_examples=5)\n"
                "@property_settings(max_examples=5)\ndef test_a(x): pass\n"
            ),
            "nonempty_glob shadow": "def nonempty_glob(r, *p): return []\n",
            "nonempty_glob foreign import": (
                "from elsewhere import nonempty_glob\nnonempty_glob(ROOT, '*.py')\n"
            ),
            "given rebound": "given = lambda **k: (lambda f: f)\n",
            "imported FUZZ unsanctioned home": (
                "from hypothesis import given\n"
                "from tests.test_nowhere import FUZZ\n"
                "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
            ),
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(_hypothesis_violations(plant), [], label)
        controls = {
            "attribute given profiled": (
                "import hypothesis\n"
                "from tests._test_conventions import property_settings\n"
                "@hypothesis.given(x=1)\n@property_settings(max_examples=5)\n"
                "def test_a(x): pass\n"
            ),
            "alias given and profile": (
                "from hypothesis import given as g\n"
                "from tests._test_conventions import property_settings as ps\n"
                "@g(x=1)\n@ps(max_examples=5)\ndef test_a(x): pass\n"
            ),
            "module attribute profile": (
                "from hypothesis import given\n"
                "import tests._test_conventions as conv\n"
                "@given(x=1)\n@conv.property_settings(max_examples=5)\n"
                "def test_a(x): pass\n"
            ),
            "sanctioned FUZZ": (
                "from hypothesis import given\n"
                "from tests._test_conventions import property_settings\n"
                "FUZZ = property_settings(max_examples=5)\n"
                "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
            ),
            "local settings variable": (
                "def helper():\n    settings = {}\n    given = settings\n    return given\n"
            ),
        }
        for label, plant in controls.items():
            with self.subTest(control=label):
                self.assertEqual(_hypothesis_violations(plant), [], label)
        # Cross-module registry: imported FUZZ counts only when its
        # home definition is sanctioned, and a rebound home poisons it.
        home = (
            "from tests._test_conventions import property_settings\n"
            "FUZZ = property_settings(max_examples=5)\n"
        )
        user = (
            "from hypothesis import given\n"
            "from tests.test_home import FUZZ\n"
            "@given(x=1)\n@FUZZ\ndef test_a(x): pass\n"
        )
        registry = _sanctioned_fuzz_definitions({"test_home.py": home})
        self.assertEqual(registry, frozenset({("test_home.py", "FUZZ")}))
        self.assertEqual(_hypothesis_violations(user, registry), [])
        poisoned = _sanctioned_fuzz_definitions(
            {"test_home.py": home + "FUZZ = property_settings(max_examples=1)\n"}
        )
        self.assertEqual(poisoned, frozenset())
        self.assertNotEqual(_hypothesis_violations(user, poisoned), [])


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

    def test_direct_collections_are_only_the_enumerated_exceptions(self) -> None:
        found = {}
        for path in nonempty_glob(TESTS_DIR, "test_*.py"):
            for kind, qualname, pattern in _direct_collections(path.read_text(encoding="utf-8")):
                key = (path.name, kind, qualname, pattern)
                found[key] = found.get(key, 0) + 1
        self.assertEqual(set(found), set(_DIRECT_COLLECTION_EXCEPTIONS))
        # Denominator stated: 5 glob/rglob + 13 iterdir + 2 listdir.
        self.assertEqual(sum(found.values()), 20)

    def test_census_detects_direct_collection_plants(self) -> None:
        plants = {
            "for path in ROOT.glob('*.yml'):\n    assert path\n": [("glob", "<module>", "*.yml")],
            "import os\nos.listdir(ROOT)\n": [("os.listdir", "<module>", None)],
            "import os as o\no.scandir(ROOT)\n": [("os.scandir", "<module>", None)],
            "import os\nlist(os.walk(ROOT))\n": [("os.walk", "<module>", None)],
            "import glob\nglob.glob('*.py')\n": [("glob.glob", "<module>", "*.py")],
            "from glob import iglob\nlist(iglob('*.py'))\n": [("glob.iglob", "<module>", "*.py")],
            "from os import listdir\nlistdir(ROOT)\n": [("os.listdir", "<module>", None)],
            "class T:\n    def test_a(self):\n        list(ROOT.iterdir())\n": [
                ("iterdir", "T.test_a", None)
            ],
        }
        for plant, expected in plants.items():
            with self.subTest(plant=plant.splitlines()[-1]):
                self.assertEqual(_direct_collections(plant), expected)
        # Controls: the sanctioned helpers and ast.walk are not
        # direct collections.
        control = (
            "import ast\n"
            "from tests._test_conventions import nonempty_glob as ng\n"
            "ng(ROOT, '*.py')\n"
            "list(ast.walk(tree))\n"
        )
        self.assertEqual(_direct_collections(control), [])


if __name__ == "__main__":
    unittest.main()
