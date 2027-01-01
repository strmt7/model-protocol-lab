"""Wave-25 wiring census regressions (BH25-11/12/13/32/33/34/35).

Each plant is built on a minimal clean root (green control first)
and must be refused by the golden-independent raw layer alone.
Pre-fix, every plant below returned ``[]`` from
``layer_a_raw_violations`` (executed against the base tree in an
isolated copy, wave-25 lane E + repair probe: 61 plants EVADE,
lock-spelling plants already caught by the unparsed-line rule).
Legit residue controls pin the denominator: hypothesis/cache
``.gitignore``, matching egg-info ``entry_points.txt``, npm
package residue, generated site/htmlcov output, known venv
``.pth`` helpers, the pre-commit-generated hook template, and
benign ``.git`` defaults must stay clean (cycle-326 lesson).

Named mutants these plants kill, one per class: drop the
lowercasing in ``_shadow_stems`` (cProfile), union only locked
stems (vllm/git), remove ``SKILL.md`` from ``_CONFIG_NAMES``,
drop the exec-shape check, restore the ``.venv`` symlink
exemption, restore case-sensitive ``.env``, skip skip-name files
in ``_entry_census``, compare dir names unnormalised (yaml.),
and gate the unparsed-lock-line check on ``packaging`` again.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
import unittest

from tests.test_wave21_wiring_pins import ROOT, _entry_census, layer_a_raw_violations
from tests.test_wave24_wiring import _minimal_root


class Wave25WiringTests(unittest.TestCase):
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

    def test_bh25_11_shadow_stem_holes_refused(self) -> None:
        for rel in (
            "examples/cProfile.py",  # mixed-case stdlib stem
            "examples/cprofile.py",
            "examples/vllm.py",  # extra-only, in no lock
            "examples/a1_coverage.py",  # coverage .pth helper
            "examples/_hypothesis_ftz_detector.py",
            "examples/distutils.py",  # setuptools reachability
            "examples/git.py",  # venv-only distributions
            "examples/pre_commit.py",
            "examples/uv.py",
            "examples/sqlalchemy.py",
            "examples/textual.py",
            "examples/toml.py",
            "examples/libcst.py",
            "examples/virtualenv.py",
            "examples/win32.py",  # pywin32 wheel trees
            "examples/caffe2.py",  # torch legacy namespace
            "examples/annotationlib.py",  # future stdlib
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)
        self.assertTrue(self._plant_dir("examples/win32comext"))

    def test_bh25_12_skill_and_executable_shapes_refused(self) -> None:
        for rel in (
            ".agents/skills/evil/SKILL.md",
            "examples/SKILL.md",
            "examples/AGENT.md",
            "examples/CLAUDE.local.md",
            ".cursor/rules/evil.mdc",
            "examples/.aider.conf.yml",
            "examples/evil.sh",
            "docs/evil.bat",
            "docs/evil.ps1",
            "examples/evil.js",
            "docs/evil.html",
            "examples/evil.ipynb",
            "tools/requirements/evil.sh",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)
        if os.name != "nt":
            with tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                target = root / "tools/sub/evil"
                target.parent.mkdir(parents=True)
                target.write_bytes(b"#!/bin/sh\nevil\n")
                target.chmod(0o755)
                self.assertTrue(layer_a_raw_violations(root))

    def test_bh25_13_residue_shapes_refused(self) -> None:
        for rel in (
            "node_modules/.bin/evil",
            "node_modules/evil/index.js",  # no package.json: not residue
            ".ruff_cache/evil.sh",
            ".pytest_cache/evil.sh",
            ".mypy_cache/evil.sh",
            ".hypothesis/evil.sh",
            "pkg.egg-info/evil.sh",
            "__pycache__/evil.sh",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)
        # Planted console script in generated egg-info.
        self.assertTrue(
            self._plant(
                "pkg.egg-info/entry_points.txt",
                b"[console_scripts]\nevil = os:system\n",
            )
        )
        if os.name != "nt":
            with tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                (root / ".venv").symlink_to(pathlib.Path(tmp) / "elsewhere")
                violations = layer_a_raw_violations(root)
                self.assertTrue(any("symlink plant: .venv" in v for v in violations), violations)
        # .venv startup-executing interior shapes.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            site = root / ".venv/lib/python3.12/site-packages"
            site.mkdir(parents=True)
            (root / ".venv/pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
            (site / "evil.pth").write_text("import os\n", encoding="utf-8")
            (site / "sitecustomize.py").write_text("x = 1\n", encoding="utf-8")
            violations = layer_a_raw_violations(root)
            self.assertTrue(any("venv pth plant" in v for v in violations), violations)
            self.assertTrue(any("venv startup plant" in v for v in violations), violations)

    def test_bh25_13_git_interior_dangerous_content_refused(self) -> None:
        # A bare .git dir also trips the git-index check, so assert
        # the specific content violations, not mere non-emptiness.
        cases = (
            (".git/config", b"[core]\n\tfsmonitor = evil\n", "git config execution key"),
            (".git/config", b"[core]\n\thooksPath = evil\n", "git config execution key"),
            (".git/hooks/pre-commit", b"#!/bin/sh\nevil\n", "git hook plant"),
            (".git/info/exclude", b".venv/\n", "git info/exclude active pattern"),
        )
        for rel, content, needle in cases:
            with self.subTest(rel=rel, needle=needle):
                violations = self._plant(rel, content)
                self.assertTrue(any(needle in v for v in violations), violations)

    def test_bh25_32_env_case_and_config_names_refused(self) -> None:
        for rel in (
            "examples/.ENV",
            "examples/.Env.local",
            "examples/.flaskenv",
            "examples/Dockerfile",
            "examples/.fdignore",
            "examples/.npmignore",
            "examples/.lfsconfig",
            "examples/Cargo.toml",
            "examples/tsconfig.json",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh25_33_gitignored_and_skip_name_shapes_refused(self) -> None:
        for rel in (
            "secrets_evil.sh",
            "credentials_evil.sh",
            "evil.pem",
            "evil.key",
            "dist/evil.sh",
            "out/evil.sh",
            "htmlcov/evil.html",  # no index.html: not generated output
            "models/evil.py",
            "checkpoints/evil.py",
            "node_modules",  # skip-name regular files
            ".hypothesis",
            "__pycache__",
            ".pytest_cache",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)
        # Entry census keeps gitignored dangerous root shapes and
        # skip-name files (Layer B denominator).
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            (root / ".gitignore").write_text("secrets*\n.venv/\n", encoding="utf-8")
            (root / "secrets_evil.sh").write_text("evil\n", encoding="utf-8")
            (root / "node_modules").write_text("x\n", encoding="utf-8")
            census = _entry_census(root, "")
            self.assertIn("secrets_evil.sh", census)
            self.assertIn("node_modules", census)

    def test_bh25_34_dir_spelling_forms_refused(self) -> None:
        for rel in (
            "examples/yaml.",
            "examples/yaml ",
            "examples/.yaml",
            "examples/yaml.py",
            "examples/ruff.toml",
            "examples/.gitignore",
            "examples/conftest.py",
            "examples/evil.pth",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant_dir(rel), rel)

    def test_bh25_35_declared_deps_and_lock_locations_fail_closed(self) -> None:
        for rel in ("examples/requirements-evil.txt", "evil-requirements.txt"):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"evilpkg==1.0\n"), rel)
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / "pyproject.toml").write_text(
                '[project]\nname = "x"\nversion = "0"\n'
                '[project.optional-dependencies]\nserve = ["evilpkg==1.0"]\n',
                encoding="utf-8",
            )
            violations = layer_a_raw_violations(root)
            self.assertTrue(
                any("declared dependency without import-name mapping" in v for v in violations),
                violations,
            )
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / "pylock.toml").write_text(
                'lock-version = "1.0"\n[[packages]]\nname = "evilpkg"\nversion = "1.0"\n',
                encoding="utf-8",
            )
            violations = layer_a_raw_violations(root)
            self.assertTrue(any("evilpkg (pylock.toml)" in v for v in violations), violations)
        # Non-== lock spellings stay refused (unparsed-line rule).
        for line in ("evilpkg>=1\n", "evilpkg @ https://example.invalid/x.whl\n"):
            with tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                with (root / "tools/requirements/dev.txt").open("a", encoding="utf-8") as fh:
                    fh.write(line)
                self.assertTrue(layer_a_raw_violations(root), line)

    def test_legit_residue_stays_clean(self) -> None:
        """Cycle-326 denominator: generated residue is not refused."""
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            (root / "pyproject.toml").write_text(
                '[project]\nname = "x"\nversion = "0"\n[project.scripts]\nx = "x.cli:main"\n',
                encoding="utf-8",
            )
            for rel, content in (
                (".hypothesis/.gitignore", "*\n"),
                (".ruff_cache/.gitignore", "*\n"),
                ("pkg.egg-info/entry_points.txt", "[console_scripts]\nx = x.cli:main\n"),
                ("node_modules/pkg/package.json", "{}\n"),
                ("node_modules/pkg/index.js", "module.exports = 1;\n"),
                ("site/index.html", "<html></html>\n"),
                ("site/assets/app.js", "var x = 1;\n"),
                ("htmlcov/index.html", "<html></html>\n"),
                ("htmlcov/module.html", "<html></html>\n"),
                ("out/report.html", "<html></html>\n"),
                (".venv/pyvenv.cfg", "home = /usr\n"),
                (
                    # BH27 lead 1: exact shipped lines only; the
                    # former synthetic marker shapes now refuse.
                    ".venv/lib/python3.12/site-packages/a1_coverage.pth",
                    "import sys; exec('import os\\n\\n"
                    'if os.getenv("COVERAGE_PROCESS_START") '
                    'or os.getenv("COVERAGE_PROCESS_CONFIG"):\\n'
                    " try:\\n  import coverage\\n except:\\n  pass\\n"
                    ' else:\\n  coverage.process_startup(slug="pth")\')\n',
                ),
                (
                    ".venv/lib/python3.12/site-packages/distutils-precedence.pth",
                    "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = "
                    "os.environ.get(var, 'local') == 'local'; enabled and "
                    "__import__('_distutils_hack').add_shim(); \n",
                ),
            ):
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            self.assertEqual(layer_a_raw_violations(root), [])
        # Benign .git defaults: no content violations (the bare
        # .git dir still trips the git-index check by design).
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            (root / ".git/hooks").mkdir(parents=True)
            (root / ".git/info").mkdir(parents=True)
            (root / ".git/config").write_text(
                "[core]\n\trepositoryformatversion = 0\n\tbare = false\n"
                '[remote "origin"]\n\turl = https://example.invalid/x.git\n',
                encoding="utf-8",
            )
            (root / ".git/hooks/pre-commit.sample").write_text("# sample\n", encoding="utf-8")
            (root / ".git/hooks/pre-commit").write_text(
                "#!/bin/sh\n# File generated by pre-commit: https://pre-commit.com\n",
                encoding="utf-8",
            )
            (root / ".git/info/exclude").write_text("# comments only\n", encoding="utf-8")
            violations = layer_a_raw_violations(root)
            self.assertFalse(
                [v for v in violations if v.startswith(("git config", "git hook", "git info"))],
                violations,
            )

    def test_current_tree_raw_clean(self) -> None:
        self.assertEqual(layer_a_raw_violations(ROOT), [])


if __name__ == "__main__":
    unittest.main()
