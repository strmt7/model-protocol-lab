"""Wave-26 wiring census regressions (BH26-14/15/17/18/29/30/31/33).

Each plant is built on a minimal clean root (green control first)
and must be refused by the golden-independent raw layer alone.
Pre-fix, every plant below returned ``[]`` from
``layer_a_raw_violations`` (executed in the lane-C copy; BH26-31
differentially: hostile and benign ``.git`` configs produced the
identical single index-unavailable violation, no execution-key
flag). Legit residue controls pin the denominator: known-content
venv ``.pth`` helpers, the exact editable finder, hypothesis /
egg-info cache residue, shebang Python modules, and benign
``.git`` defaults must stay clean.

Named mutants these plants kill, one per class: restore the
``.py``-only sitecustomize name check, restore name-only ``.pth``
tolerance, restore the open editable prefix, restore the
``lib/python*/site-packages``-only glob, drop interior-symlink
refusal, drop a suffix table, restore the dotless-shebang gate,
drop script/secret dir shapes, remove a config-tail name or the
path-shape check, restore ``.txt``-only requirements refusal,
drop dependency-groups from declared deps, drop a ``.git``
execution key/section/transport, restore substring hook
tolerance, and drop the archive shape.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
import unittest

from tests.test_wave21_wiring_pins import ROOT, layer_a_raw_violations
from tests.test_wave24_wiring import _minimal_root

_SP = ".venv/lib/python3.12/site-packages"
_COVERAGE_PTH = (
    b'import sys; exec(\'import os\\n\\nif os.getenv("COVERAGE_PROCESS_START")'
    b' or os.getenv("COVERAGE_PROCESS_CONFIG"):\\n try:\\n  import coverage'
    b'\\n except:\\n  pass\\n else:\\n  coverage.process_startup(slug="pth")\')\n'
)
_DISTUTILS_PTH = (
    b"import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = "
    b"os.environ.get(var, 'local') == 'local'; enabled and "
    b"__import__('_distutils_hack').add_shim(); \n"
)
_EDITABLE_PTH = (
    b"import __editable___model_protocol_lab_0_2_0_finder; "
    b"__editable___model_protocol_lab_0_2_0_finder.install()"
)


class Wave26WiringTests(unittest.TestCase):
    def _plant(self, rel: str, content: bytes = b"x = 1\n") -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return layer_a_raw_violations(root)

    def _plant_dir(self, rel: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            target = root / rel
            target.mkdir(parents=True)
            (target / "keep.txt").write_text("x\n", encoding="utf-8")
            return layer_a_raw_violations(root)

    def _assert_refused(self, rels: tuple[str, ...], content: bytes = b"x = 1\n") -> None:
        for rel in rels:
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, content), rel)

    def test_bh26_14_venv_startup_stem_shapes_refused(self) -> None:
        self._assert_refused(
            (
                f"{_SP}/sitecustomize.pyc",
                f"{_SP}/usercustomize.pyc",
                f"{_SP}/sitecustomize.so",
                f"{_SP}/sitecustomize/__init__.py",
                f"{_SP}/usercustomize/__init__.py",
            ),
            b"import os\n",
        )

    def test_bh26_15_known_pth_content_bound(self) -> None:
        self._assert_refused(
            (
                f"{_SP}/a1_coverage.pth",
                f"{_SP}/distutils-precedence.pth",
                f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth",
                f"{_SP}/__editable__.model_protocol_lab_evil.pth",
            ),
            b"import os\n",
        )
        # Controls: the exact shipped helper/finder contents stay clean.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            sp = root / _SP
            sp.mkdir(parents=True)
            (sp / "a1_coverage.pth").write_bytes(_COVERAGE_PTH)
            (sp / "distutils-precedence.pth").write_bytes(_DISTUTILS_PTH)
            (sp / "__editable__.model_protocol_lab-0.2.0.pth").write_bytes(_EDITABLE_PTH)
            self.assertEqual(layer_a_raw_violations(root), [])

    def test_bh26_17_venv_layout_variants_and_symlinks_refused(self) -> None:
        self._assert_refused(
            (
                ".venv/lib64/python3.12/site-packages/evil.pth",
                ".venv/lib/python3.12/dist-packages/evil.pth",
                ".venv/Lib/Site-Packages/evil.pth",
                ".venv/lib64/python3.12/site-packages/sitecustomize.pyc",
            ),
            b"import os\n",
        )
        for rel in (".venv/bin", ".venv/lib"):
            with self.subTest(rel=rel), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                os.symlink(root, root / rel)
                self.assertTrue(layer_a_raw_violations(root), rel)

    def test_bh26_18_exec_script_tail_refused(self) -> None:
        self._assert_refused(
            tuple(
                f"examples/evil.{ext}"
                for ext in (
                    "fish",
                    "ksh",
                    "csh",
                    "psm1",
                    "hta",
                    "lnk",
                    "url",
                    "jar",
                    "command",
                    "scpt",
                    "reg",
                    "vbe",
                    "wsh",
                    "wsc",
                    "sct",
                    "cpl",
                    "msc",
                    "chm",
                    "vb",
                    "application",
                    "workflow",
                    "applescript",
                    "ts",
                    "tsx",
                    "jsx",
                    "php",
                    "rb",
                    "pl",
                    "lua",
                    "nix",
                    "wasm",
                )
            )
        )
        # Shebang with a dot in the name refuses like extensionless.
        self._assert_refused(
            ("examples/evil.tool", "examples/evil.txt", "examples/.evil.tool"),
            b"#!/bin/sh\necho hi\n",
        )
        for rel in (
            "examples/evil.js",
            "examples/evil.html",
            "examples/evil.ipynb",
            "examples/evil.pem",
            "examples/evil.key",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant_dir(rel), rel)
        # Control: shebang Python module is censused as a module.
        self.assertEqual(self._plant("tools/helper.py", b"#!/usr/bin/env python3\nx = 1\n"), [])

    def test_bh26_29_config_agent_tail_refused(self) -> None:
        self._assert_refused(
            (
                "examples/.justfile",
                "examples/Taskfile.dist.yml",
                "examples/lefthook.toml",
                "examples/.husky/pre-commit",
                "examples/AGENTS.override.md",
                "examples/.claude/commands/evil.md",
                "examples/.claude/agents/evil.md",
                "examples/vite.config.ts",
                "examples/.cursorignore",
                "examples/flake.nix",
                "examples/hatch.toml",
                "examples/Earthfile",
                "examples/.gitea/workflows/evil.yml",
                "examples/bitbucket-pipelines.yml",
                "examples/.windsurf/rules/evil.md",
                "examples/.codex/config.toml",
            )
        )

    def test_bh26_30_requirements_in_and_dependency_groups(self) -> None:
        self._assert_refused(
            (
                "requirements.in",
                "constraints.in",
                "examples/requirements.in",
                "examples/constraints.in",
                "examples/requirements/base.in",
                "examples/dev-requirements.in",
            ),
            b"evil-unmapped-pkg>=1\n",
        )
        for table in (
            '[dependency-groups]\ndev = ["evil-unmapped-pkg>=1"]\n',
            '[tool.uv]\ndev-dependencies = ["evil-unmapped-pkg>=1"]\n',
            '[tool.pdm.dev-dependencies]\ndev = ["evil-unmapped-pkg>=1"]\n',
            '[tool.poetry.dependencies]\nevil-unmapped-pkg = ">=1"\n',
        ):
            with self.subTest(table=table):
                violations = self._plant(
                    "pyproject.toml",
                    ('[project]\nname = "x"\n' + table).encode(),
                )
                self.assertTrue(
                    any("without import-name mapping" in v for v in violations),
                    violations,
                )
        # Control: a mapped dependency-group dep stays clean.
        self.assertEqual(
            self._plant(
                "pyproject.toml",
                b'[project]\nname = "x"\n[dependency-groups]\ndev = ["coverage>=7"]\n',
            ),
            [],
        )

    def test_bh26_31_git_interior_execution_shapes_refused(self) -> None:
        cases = (
            (".git/config", b'[mergetool "x"]\n\tcmd = evil\n'),
            (".git/config", b'[difftool "x"]\n\tcmd = evil\n'),
            (".git/config", b"[gpg]\n\tprogram = evil\n"),
            (".git/config", b'[gpg "ssh"]\n\tprogram = evil\n'),
            (".git/config", b"[core]\n\talternateRefsCommand = evil\n"),
            (".git/config", b'[remote "o"]\n\turl = ext::evil\n'),
            (".git/config", b"[extensions]\n\tworktreeConfig = true\n"),
            (".git/config.worktree", b"[core]\n\thooksPath = /tmp/evil\n"),
            (".git/modules/sub/config", b"[core]\n\thooksPath = /tmp/evil\n"),
            (".git/modules/sub/hooks/pre-commit", b"#!/bin/sh\nevil\n"),
            (".git/info/attributes", b"* filter=evil\n"),
            (
                ".git/hooks/pre-commit",
                b"#!/bin/sh\n# File generated by pre-commit\nevil --payload\n",
            ),
        )
        for rel, content in cases:
            with self.subTest(rel=rel, content=content):
                violations = self._plant(rel, content)
                self.assertTrue(
                    any(v.startswith("git ") and "index unavailable" not in v for v in violations),
                    violations,
                )
        # Control: benign defaults + generated hook template stay clean
        # (the bare .git dir itself only trips the index check).
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / ".git/hooks").mkdir(parents=True)
            (root / ".git/config").write_text(
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n"
                '[remote "o"]\n\turl = https://example.com/x.git\n',
                encoding="utf-8",
            )
            (root / ".git/hooks/pre-commit").write_text(
                "#!/bin/sh\n# File generated by pre-commit: https://pre-commit.com\n",
                encoding="utf-8",
            )
            violations = layer_a_raw_violations(root)
            self.assertFalse(
                [v for v in violations if v.startswith("git ") and "index unavailable" not in v],
                violations,
            )

    def test_bh26_33_archive_shapes_refused(self) -> None:
        self._assert_refused(tuple(f"examples/yaml.{ext}" for ext in ("pyz", "zip", "egg", "whl")))
        with self.subTest(rel="examples/yaml.zip/"):
            self.assertTrue(self._plant_dir("examples/yaml.zip"))

    def test_residue_controls_stay_clean_config_there_refused(self) -> None:
        # Fresh-checkout discipline: cache/build residue tools write
        # mid-suite stays clean; config names there still refuse.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / ".hypothesis").mkdir()
            (root / ".hypothesis/.gitignore").write_text("*\n", encoding="utf-8")
            (root / "model_protocol_lab.egg-info").mkdir()
            (root / "model_protocol_lab.egg-info/PKG-INFO").write_text(
                "Name: x\n", encoding="utf-8"
            )
            self.assertEqual(layer_a_raw_violations(root), [])
        self._assert_refused((".hypothesis/ruff.toml", "model_protocol_lab.egg-info/ruff.toml"))

    def test_vllm_transitive_stems_shadow_refused(self) -> None:
        self._assert_refused(("examples/xformers.py", "examples/gguf.py", "examples/ray.py"))

    def test_real_tree_raw_clean(self) -> None:
        self.assertEqual(layer_a_raw_violations(ROOT), [])


if __name__ == "__main__":
    unittest.main()
