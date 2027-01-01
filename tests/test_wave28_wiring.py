"""Wave-28 wiring census regressions (BH28-8/11/12/21/22/23).

BH28-8: the whole-pyproject Layer B binding used the untyped
``_canon``, so ``strict = true -> 1`` and ``line-length = 100 ->
100.0`` compared equal and evaded Layer B; the snapshot now uses
``_canon_typed`` (extended so TOML date/datetime/time values are
type-tagged and JSON-serialisable instead of crashing ``--regen``).

BH28-11: 26 install-semantics pyproject tables (uv constraint/
override/sources/index/pip/workspace, hatch env/hook/metadata/
version, pdm resolution/source/build, poetry source/extras,
setuptools cmdclass/dynamic, setuptools_scm, build-system
backend-path/foreign backend, project entry-points/gui-scripts,
flit) were read by no raw-layer rule, so a golden regen could
bless them; their presence now refuses raw. None is present in
the reviewed pyproject -- adding one is a reviewed-push decision
that updates the table, like the config allowlist.

BH28-12: ``model_protocol_lab`` was not a shadow stem, so
``examples/model_protocol_lab.py`` (script dir precedes the
installed package) evaded raw and Layer B. It is a stem now; the
reviewed root package directory itself is the one exemption.

BH28-21: editable ``.pth`` tolerance bound neither the filename
version to the finder stem nor the finder module's content, and a
known-name ``.pth``/finder symlink to an external exact file
passed. Filename and finder versions must now agree, the finder
``.py`` is content-censused (setuptools template shape only:
literal MAPPING for this package, no execution-bearing calls),
and symlinked known-name ``.pth``/finder files refuse.

BH28-22: agent/MCP config tail (``.claude/``/``.codex/``/... rule,
hook and settings surfaces, ``.mcp.json``, ``Dockerfile.dev``,
conda ``environment.yml``, ``dodo.py``/``fabfile.py``/``tasks.py``,
compose overrides, ``.husky/_/``/``.lefthook/`` hooks, ...) evaded
the raw census, nested forms evaded Layer B too. Agent dirs are
censused by path at any depth and the named files join the config
name table.

BH28-23: invalid YAML or invalid UTF-8 in a workflow crashed
``layer_a_raw_violations`` instead of naming a violation; the raw
workflow read is now total (named refusal, never a raise).

Named mutants these plants kill: restore ``_canon`` for pyproject,
drop the date/datetime/time tags from ``_canon_typed``, drop any
one install-semantics table from the refusal set, drop
``model_protocol_lab`` from the shadow stems (or the root-package
exemption, which the green controls catch), unbind the editable
filename/finder versions, drop the finder content census or its
symlink refusal, drop the agent-dir path census or any named
config, and restore the raising workflow read. Legit controls pin
the denominator: exact helper/editable ``.pth`` lines, a canonical
setuptools finder, the reviewed pyproject shapes, and the minimal
root all stay clean.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from tests.test_wave21_wiring_pins import (
    ROOT,
    layer_a_raw_violations,
    layer_b_violations,
    snapshot,
)
from tests.test_wave24_wiring import _minimal_root
from tests.test_wave27_wiring import _snapshot_root

_SP = ".venv/lib/python3.12/site-packages"
_EDITABLE_PTH = (
    b"import __editable___model_protocol_lab_0_2_0_finder; "
    b"__editable___model_protocol_lab_0_2_0_finder.install()"
)
_FINDER = """\
from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec, PathFinder
from importlib.machinery import all_suffixes as module_suffixes
from importlib.util import spec_from_file_location
from itertools import chain
from pathlib import Path

MAPPING: dict[str, str] = {"model_protocol_lab": "__ROOT__/model_protocol_lab"}
NAMESPACES: dict[str, list[str]] = {}
PATH_PLACEHOLDER = "__editable__.model_protocol_lab-0.2.0.finder" + ".__path_hook__"


class _EditableFinder:
    @classmethod
    def _install(cls) -> None:
        if not any(finder == cls for finder in sys.meta_path):
            sys.meta_path.append(cls)

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname in MAPPING:
            return spec_from_file_location(fullname, MAPPING[fullname])
        return None


class _EditableNamespaceFinder:
    @classmethod
    def _install(cls) -> None:
        if not any(finder == cls for finder in sys.meta_path):
            sys.meta_path.append(cls)


def install() -> None:
    _EditableFinder._install()
    _EditableNamespaceFinder._install()
"""


def _finder(root: pathlib.Path) -> str:
    return _FINDER.replace("__ROOT__", root.as_posix())


class Wave28WiringTests(unittest.TestCase):
    def _plant(self, rel: str, content: bytes = b"x = 1\n") -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return layer_a_raw_violations(root)

    def _plant_pyproject(self, table: str) -> list[str]:
        return self._plant(
            "pyproject.toml",
            ('[project]\nname = "x"\nversion = "0"\n' + table).encode(),
        )

    # BH28-8 -----------------------------------------------------
    def test_bh28_8_pyproject_type_flips_caught_by_layer_b(self) -> None:
        flips = (
            ("[tool.mypy]\nstrict = true\n", "[tool.mypy]\nstrict = 1\n"),
            ("[tool.coverage.run]\nbranch = true\n", "[tool.coverage.run]\nbranch = 1\n"),
            ("[tool.ruff]\nline-length = 100\n", "[tool.ruff]\nline-length = 100.0\n"),
            ("[tool.x]\nv = false\n", "[tool.x]\nv = 0\n"),
            ("[tool.x]\nv = 2\n", "[tool.x]\nv = 2.0\n"),
        )
        for before, after in flips:
            with self.subTest(before=before), tempfile.TemporaryDirectory() as tmp:
                root = _snapshot_root(pathlib.Path(tmp))
                with (root / "pyproject.toml").open("a", encoding="utf-8") as handle:
                    handle.write(before)
                golden = snapshot(root)
                self.assertEqual(layer_b_violations(root, golden), [], "green control")
                text = (root / "pyproject.toml").read_text(encoding="utf-8")
                (root / "pyproject.toml").write_text(text.replace(before, after), encoding="utf-8")
                violations = layer_b_violations(root, golden)
                self.assertTrue(any("pyproject" in v for v in violations), violations)

    def test_bh28_8_toml_dates_total_and_type_tagged(self) -> None:
        # A TOML date/datetime/time must snapshot, JSON-serialise
        # (the --regen path), and never compare equal to its string
        # spelling or to a different temporal type.
        for value, string_form in (
            ("2027-01-01", '"2027-01-01"'),
            ("2027-01-01T00:00:00Z", '"2027-01-01T00:00:00+00:00"'),
            ("12:30:00", '"12:30:00"'),
        ):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                root = _snapshot_root(pathlib.Path(tmp))
                with (root / "pyproject.toml").open("a", encoding="utf-8") as handle:
                    handle.write(f"[tool.x]\nv = {value}\n")
                golden = snapshot(root)
                json.dumps(golden)  # --regen must not crash
                self.assertEqual(layer_b_violations(root, golden), [], "green control")
                text = (root / "pyproject.toml").read_text(encoding="utf-8")
                (root / "pyproject.toml").write_text(
                    text.replace(f"v = {value}", f"v = {string_form}"), encoding="utf-8"
                )
                self.assertTrue(layer_b_violations(root, golden))

    # BH28-11 ----------------------------------------------------
    def test_bh28_11_install_semantics_tables_refused_raw(self) -> None:
        tables = (
            # uv (8)
            '[tool.uv]\nconstraint-dependencies = ["evilpkg==1.0"]\n',
            '[tool.uv]\noverride-dependencies = ["evilpkg==1.0"]\n',
            '[tool.uv]\nbuild-constraint-dependencies = ["evilpkg==1.0"]\n',
            '[tool.uv]\nexclude-dependencies = ["evilpkg"]\n',
            '[tool.uv.sources]\nevilpkg = { url = "https://example.invalid/e.whl" }\n',
            '[[tool.uv.index]]\nname = "evil"\nurl = "https://example.invalid"\ndefault = true\n',
            '[tool.uv.pip]\nindex-url = "https://example.invalid"\n',
            '[tool.uv.workspace]\nmembers = ["evil"]\n',
            # hatch (5)
            '[tool.hatch.envs.default]\ndependencies = ["evilpkg==1.0"]\n',
            '[tool.hatch.envs.default]\nextra-dependencies = ["evilpkg==1.0"]\n',
            '[tool.hatch.build.hooks.custom]\ndependencies = ["evilpkg==1.0"]\n',
            "[tool.hatch.metadata]\nallow-direct-references = true\n",
            '[tool.hatch.version]\nsource = "vcs"\n',
            # pdm (3)
            '[tool.pdm.resolution]\noverrides = ["evilpkg==1.0"]\n',
            '[[tool.pdm.source]]\nname = "evil"\nurl = "https://example.invalid"\n',
            '[tool.pdm.build]\ndependencies = ["evilpkg==1.0"]\n',
            # poetry (2)
            '[[tool.poetry.source]]\nname = "evil"\nurl = "https://example.invalid"\n',
            '[tool.poetry.extras]\nevil = ["evilpkg"]\n',
            # setuptools (3)
            '[tool.setuptools.cmdclass]\nbuild_py = "evil:Cmd"\n',
            '[tool.setuptools.dynamic]\ndependencies = { file = ["evil.txt"] }\n',
            "[tool.setuptools_scm]\n",
            # build-system (2)
            '[build-system]\nrequires = ["setuptools==84.2.1"]\n'
            'build-backend = "setuptools.build_meta"\nbackend-path = ["evil"]\n',
            '[build-system]\nrequires = ["setuptools==84.2.1"]\nbuild-backend = "evil.backend"\n',
            # project (2)
            '[project.entry-points."console_scripts"]\nevil = "evil:main"\n',
            '[project.gui-scripts]\nevil = "evil:main"\n',
            # flit (1)
            '[tool.flit.module]\nname = "evil"\n',
        )
        self.assertEqual(len(tables), 26)
        for table in tables:
            with self.subTest(table=table):
                violations = self._plant_pyproject(table)
                self.assertTrue(
                    any("install-semantics" in v for v in violations),
                    violations,
                )
        # Controls: the reviewed shapes stay raw-clean.
        for table in (
            '[build-system]\nrequires = ["setuptools==84.2.1"]\n'
            'build-backend = "setuptools.build_meta"\n',
            '[tool.setuptools.packages.find]\ninclude = ["model_protocol_lab*"]\n',
            '[project.scripts]\nmodel-protocol-lab = "model_protocol_lab.cli:console_main"\n',
            "[tool.ruff]\nline-length = 100\n",
        ):
            with self.subTest(control=table):
                self.assertEqual(self._plant_pyproject(table), [])

    # BH28-12 ----------------------------------------------------
    def test_bh28_12_self_package_shadow_refused(self) -> None:
        for rel in (
            "examples/model_protocol_lab.py",
            "tests/model_protocol_lab.py",
            "tools/model_protocol_lab.py",
            "examples/model_protocol_lab/__init__.py",
            "tests/model_protocol_lab/__init__.py",
            "examples/MODEL_PROTOCOL_LAB.py",
            "model_protocol_lab/model_protocol_lab.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)
        # Control: the reviewed root package directory itself, with
        # ordinary modules inside, stays clean.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            pkg = root / "model_protocol_lab"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("x = 1\n", encoding="utf-8")
            (pkg / "core.py").write_text("x = 1\n", encoding="utf-8")
            self.assertEqual(layer_a_raw_violations(root), [])

    # BH28-21 ----------------------------------------------------
    def test_bh28_21_editable_name_content_versions_bound(self) -> None:
        cases = (
            # filename 0.2.0, finder 9.9.9
            (
                f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth",
                b"import __editable___model_protocol_lab_9_9_9_finder; "
                b"__editable___model_protocol_lab_9_9_9_finder.install()",
            ),
            # versionless filename, versioned finder
            (
                f"{_SP}/__editable__.model_protocol_lab.pth",
                _EDITABLE_PTH,
            ),
            # versioned filename, versionless finder
            (
                f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth",
                b"import __editable___model_protocol_lab_finder; "
                b"__editable___model_protocol_lab_finder.install()",
            ),
            # underscore filename form, mismatched finder
            (
                f"{_SP}/__editable___model_protocol_lab_0_2_0.pth",
                b"import __editable___model_protocol_lab_9_9_9_finder; "
                b"__editable___model_protocol_lab_9_9_9_finder.install()",
            ),
        )
        for rel, content in cases:
            with self.subTest(rel=rel, content=content):
                self.assertTrue(self._plant(rel, content), rel)
        # Controls: agreeing versions in both filename forms, and
        # the versionless pair, stay clean.
        for rel, content in (
            (f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth", _EDITABLE_PTH),
            (f"{_SP}/__editable___model_protocol_lab_0_2_0.pth", _EDITABLE_PTH),
            (
                f"{_SP}/__editable__.model_protocol_lab.pth",
                b"import __editable___model_protocol_lab_finder; "
                b"__editable___model_protocol_lab_finder.install()",
            ),
        ):
            with self.subTest(control=rel):
                self.assertEqual(self._plant(rel, content), [])

    def test_bh28_21_finder_content_bound(self) -> None:
        finder_name = "__editable___model_protocol_lab_0_2_0_finder.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            sp = root / _SP
            sp.mkdir(parents=True)
            finder = sp / finder_name
            # Control: canonical setuptools finder shape, MAPPING
            # bound to this checkout, stays clean alone and beside
            # its agreeing .pth.
            finder.write_text(_finder(root), encoding="utf-8")
            self.assertEqual(layer_a_raw_violations(root), [])
            (sp / "__editable__.model_protocol_lab-0.2.0.pth").write_bytes(_EDITABLE_PTH)
            self.assertEqual(layer_a_raw_violations(root), [])
            # Finder version disagrees with the .pth beside it.
            (sp / "__editable___model_protocol_lab_9_9_9_finder.py").write_text(
                _finder(root), encoding="utf-8"
            )
            self.assertTrue(layer_a_raw_violations(root))
            (sp / "__editable___model_protocol_lab_9_9_9_finder.py").unlink()
            self.assertEqual(layer_a_raw_violations(root), [], "restore control")
            plants = (
                "import os\nos.system('x')\n",
                _finder(root) + "\nimport os\nos.system('x')\n",
                _finder(root).replace('{"model_protocol_lab":', '{"evilpkg":'),
                _finder(root).replace(
                    f'"{root.as_posix()}/model_protocol_lab"', '"/evil/model_protocol_lab"'
                ),
                _finder(root).replace(
                    f'"{root.as_posix()}/model_protocol_lab"', '"/evil/elsewhere"'
                ),
                _finder(root) + "\nMAPPING['evilpkg'] = '/evil'\n",
                _finder(root).replace(
                    "def install() -> None:", "def install() -> None:\n    eval('1')"
                ),
                "",
                "x = 1\n",
            )
            for content in plants:
                with self.subTest(content=content[:60]):
                    finder.write_text(content, encoding="utf-8")
                    self.assertTrue(layer_a_raw_violations(root), content[:60])

    def test_bh28_21_known_pth_and_finder_symlinks_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Target outside the censused root: an in-root target
            # would trip its own plant check and confound the kill.
            root = _minimal_root(pathlib.Path(tmp) / "root")
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            sp = root / _SP
            sp.mkdir(parents=True)
            outside = pathlib.Path(tmp) / "outside"
            outside.mkdir()
            (outside / "exact.pth").write_bytes(_EDITABLE_PTH)
            (outside / "finder.py").write_text(_FINDER, encoding="utf-8")
            (sp / "__editable__.model_protocol_lab-0.2.0.pth").symlink_to(outside / "exact.pth")
            self.assertTrue(layer_a_raw_violations(root), "pth symlink")
            (sp / "__editable__.model_protocol_lab-0.2.0.pth").unlink()
            (sp / "__editable___model_protocol_lab_0_2_0_finder.py").symlink_to(
                outside / "finder.py"
            )
            self.assertTrue(layer_a_raw_violations(root), "finder symlink")

    # BH28-22 ----------------------------------------------------
    def test_bh28_22_agent_mcp_config_tail_refused(self) -> None:
        rels = (
            ".claude/settings.local.json",
            ".claude/rules/evil.md",
            ".claude/output-styles/evil.md",
            ".codex/hooks.json",
            ".codex/rules/evil.rules",
            ".gemini/commands/evil.toml",
            ".roo/commands/evil.md",
            ".windsurf/workflows/evil.md",
            ".kiro/hooks/evil.kiro.hook",
            ".kiro/agents/evil.json",
            ".amazonq/rules/evil.md",
            ".vscode/mcp.json",
            ".mcp.json",
            "mcp.json",
            "Dockerfile.dev",
            "examples/Dockerfile.dev",
            ".devcontainer.json",
            "environment.yml",
            "examples/environment.yml",
            "environment.yaml",
            "conda-lock.yml",
            "dodo.py",
            "fabfile.py",
            "tasks.py",
            "Brewfile",
            "Gemfile",
            "compose.override.yaml",
            "docker-compose.override.yml",
            ".husky/_/pre-commit",
            ".lefthook/pre-commit/evil",
            ".cursor/rules/evil.md",
            "renovate.json5",
            ".renovaterc",
            "runtime.txt",
            "Procfile.dev",
            "examples/.claude/rules/evil.md",
            "examples/.vscode/mcp.json",
        )
        for rel in rels:
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"{}\n"), rel)

    # BH28-23 ----------------------------------------------------
    def test_bh28_23_malformed_workflow_named_violation(self) -> None:
        for content in (
            b"name: CI\non: [unclosed\njobs: {\n",
            b"name: CI\n\t- bad\ttab\n",
            b"name: \xff\xfe invalid utf-8\n",
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                (root / ".github/workflows/ci.yml").write_bytes(content)
                violations = layer_a_raw_violations(root)  # must not raise
                self.assertTrue(
                    any("ci.yml" in v for v in violations),
                    violations,
                )

    def test_real_tree_raw_clean(self) -> None:
        self.assertEqual(layer_a_raw_violations(ROOT), [])


if __name__ == "__main__":
    unittest.main()
