"""Wave-24 wiring census regressions (BH24-8/12/13/25/26/27).

Each plant is built on a minimal clean root (green control first)
and must be refused by the golden-independent raw layer alone, so
regenerating the Layer B golden cannot bless it. Pre-fix, every
plant below returned ``[]`` from ``layer_a_raw_violations``
(executed against the base tree, wave-24 lane E); the clean
control and a known config-shadow control pin the denominator.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from tests.test_wave21_wiring_pins import ROOT, layer_a_raw_violations

_WORKFLOW = "name: CI\non:\n  push:\npermissions: {}\nconcurrency: x\njobs: {}\n"

_DEV_LOCK = (
    "ruff==0.17.8 \\\n    --hash=sha256:abc\n"
    "mypy==2.4.1 \\\n    --hash=sha256:def\n"
    "pytest==9.2.0 \\\n    --hash=sha256:aaa\n"
    "coverage==7.18.0 \\\n    --hash=sha256:bbb\n"
    "hypothesis==6.170.29 \\\n    --hash=sha256:ccc\n"
    "packaging==26.0 \\\n    --hash=sha256:ddd\n"
    # BH24-8: distribution name != import name pins.
    "beautifulsoup4==4.13.0 \\\n    --hash=sha256:e01\n"
    "scikit-learn==1.7.0 \\\n    --hash=sha256:e02\n"
    "pillow==11.0.0 \\\n    --hash=sha256:e03\n"
    "pyjwt==2.10.0 \\\n    --hash=sha256:e04\n"
    "python-dotenv==1.0.0 \\\n    --hash=sha256:e05\n"
    "rpds-py==0.27.0 \\\n    --hash=sha256:e06\n"
    "packageurl-python==0.17.0 \\\n    --hash=sha256:e07\n"
    "cyclonedx-python-lib==11.0.0 \\\n    --hash=sha256:e08\n"
    "pywin32==311 \\\n    --hash=sha256:e09\n"
    "boolean.py==5.0 \\\n    --hash=sha256:e10\n"
    "setuptools==84.1.0 \\\n    --hash=sha256:e11\n"
    "attrs==25.0.0 \\\n    --hash=sha256:e12\n"
    "opentelemetry-api==1.38.0 \\\n    --hash=sha256:e13\n"
    "jaraco.classes==3.4.0 \\\n    --hash=sha256:e14\n"
    "backports.tarfile==1.2.0 \\\n    --hash=sha256:e15\n"
    "nvidia-cublas==13.0.0 \\\n    --hash=sha256:e16\n"
    "cuda-bindings==13.0.0 \\\n    --hash=sha256:e17\n"
)

_DOCS_LOCK = (
    "mkdocs==1.6.1 \\\n    --hash=sha256:f01\n"
    "mkdocs-material==9.6.0 \\\n    --hash=sha256:f02\n"
    "pymdown-extensions==10.14.0 \\\n    --hash=sha256:f03\n"
    "markdown==3.7 \\\n    --hash=sha256:f04\n"
    "babel==2.17.0 \\\n    --hash=sha256:f05\n"
    "python-dateutil==2.9.0 \\\n    --hash=sha256:f06\n"
    "mergedeep==1.3.4 \\\n    --hash=sha256:f07\n"
    "backrefs==5.7 \\\n    --hash=sha256:f08\n"
    "ghp-import==2.1.0 \\\n    --hash=sha256:f09\n"
    "pyyaml-env-tag==1.1 \\\n    --hash=sha256:f10\n"
    "tzdata==2025.2 \\\n    --hash=sha256:f11\n"
)


def _minimal_root(base: pathlib.Path) -> pathlib.Path:
    (base / ".github/workflows").mkdir(parents=True)
    (base / "tools/requirements").mkdir(parents=True)
    (base / ".github/workflows/ci.yml").write_text(_WORKFLOW, encoding="utf-8")
    (base / ".pre-commit-config.yaml").write_text("repos: []\n", encoding="utf-8")
    (base / "tools/requirements/dev.txt").write_text(_DEV_LOCK, encoding="utf-8")
    (base / "requirements-docs.txt").write_text(_DOCS_LOCK, encoding="utf-8")
    (base / ".gitignore").write_text("*.py[cod]\n*.pth\n.venv/\n", encoding="utf-8")
    (base / "AGENTS.md").write_text("# agents\n", encoding="utf-8")
    return base


class Wave24WiringTests(unittest.TestCase):
    def _plant(self, rel: str, content: bytes = b"x = 1\n") -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return layer_a_raw_violations(root)

    def test_green_control_and_known_shadow_control(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [])
            # Legit residue shapes stay clean: bytecode cache, notes.
            cache = root / "tests/__pycache__"
            cache.mkdir(parents=True)
            (cache / "test_x.cpython-312.pyc").write_bytes(b"\x00")
            (root / "examples").mkdir()
            (root / "examples/notes.md").write_text("hi\n", encoding="utf-8")
            self.assertEqual(layer_a_raw_violations(root), [])
        self.assertTrue(self._plant("tools/ruff.toml", b"select = []\n"))

    def test_bh24_8_import_name_shadows_refused(self) -> None:
        for rel in (
            "examples/bs4.py",
            "tests/sklearn.py",
            "docs/PIL.py",
            "fuzz/jwt.py",
            "examples/dotenv.py",
            "tests/rpds.py",
            "examples/packageurl.py",
            "tests/cyclonedx.py",
            "examples/win32api.py",
            "tests/boolean.py",
            "examples/_pytest.py",
            "tests/_distutils_hack.py",
            "examples/attr.py",
            "tests/opentelemetry.py",
            "examples/jaraco.py",
            "tests/backports.py",
            "examples/nvidia.py",
            "tests/cuda.py",
            "tools/bs4.py",
            "tools/sklearn.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh24_8_docs_lock_stems_refused(self) -> None:
        for rel in (
            "docs/material.py",
            "examples/material.py",
            "tests/pymdownx.py",
            "docs/markdown.py",
            "examples/babel.py",
            "tests/dateutil.py",
            "docs/mergedeep.py",
            "examples/backrefs.py",
            "tests/ghp_import.py",
            "docs/materialx.py",
            "examples/pyyaml_env_tag.py",
            "tests/tzdata.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh24_8_unmapped_pin_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [])
            lock = root / "tools/requirements/dev.txt"
            lock.write_text(
                lock.read_text(encoding="utf-8")
                + "totally-new-pkg==1.0 \\\n    --hash=sha256:fff\n",
                encoding="utf-8",
            )
            violations = layer_a_raw_violations(root)
            self.assertTrue(
                any("import-name" in v and "totally-new-pkg" in v for v in violations),
                violations,
            )

    def test_bh24_12_nested_gitignore_refused(self) -> None:
        for rel in (
            "model_protocol_lab/.gitignore",
            "examples/.gitignore",
            "tools/.gitignore",
            "tests/sub/.gitignore",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"*.py\n"), rel)

    def test_bh24_13_skip_dir_plants_refused(self) -> None:
        for rel in (
            "tests/__pycache__/yaml.py",
            "tools/__pycache__/yaml.py",
            "node_modules/yaml.py",
            "tests/node_modules/yaml.py",
            ".mypy_cache/yaml.py",
            ".ruff_cache/yaml.py",
            ".hypothesis/yaml.py",
            "node_modules/ruff.toml",
            "__pycache__/ruff.toml",
            "tests/__pycache__/conftest.py",
            ".venv/ruff.toml",
            "x.egg-info/yaml.py",
            "model_protocol_lab.egg-info/evil.pth",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh24_13_tracked_venv_pth_refused(self) -> None:
        git = shutil.which("git")
        if git is None:
            self.skipTest("git unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            subprocess.run([git, "init", "-q", str(root)], check=True)
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            target = root / ".venv/lib/python3.12/site-packages/evil.pth"
            target.parent.mkdir(parents=True)
            target.write_text("import os\n", encoding="utf-8")
            # Untracked local-venv residue is not refused (documented
            # denominator); force-adding it to the index is.
            subprocess.run(
                [git, "-C", str(root), "add", "-f", ".venv/lib/python3.12/site-packages/evil.pth"],
                check=True,
            )
            violations = layer_a_raw_violations(root)
            self.assertTrue(any("evil.pth" in v for v in violations), violations)

    def test_bh24_25_namespace_package_shadows_refused(self) -> None:
        for rel in (
            "tools/requirements/yaml/foo.py",
            "docs/evidence/yaml/foo.py",
            "model_protocol_lab/json/foo.py",
            "tests/data/yaml/foo.py",
            "examples/sample-report/yaml/foo.py",
            "model_protocol_lab/yaml/foo.py",
            "model_protocol_lab/sitecustomize/foo.py",
            "tests/sub/yaml/foo.py",
            "tests/data/bs4/foo.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh24_25_pth_any_depth_refused(self) -> None:
        for rel in (
            "model_protocol_lab/evil.pth",
            "model_protocol_lab/sub/evil.pth",
            ".agents/evil.pth",
            ".github/evil.pth",
            ".clusterfuzzlite/evil.pth",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"import os\n"), rel)

    def test_bh24_26_residual_config_names_refused(self) -> None:
        for rel in (
            ".github/release.yml",
            ".github/FUNDING.yml",
            ".github/actions/evil/action.yml",
            ".github/renovate.json",
            ".github/mergify.yml",
            ".github/labeler.yml",
            ".github/stale.yml",
            ".github/ISSUE_TEMPLATE/evil.yml",
            ".github/PULL_REQUEST_TEMPLATE/evil.md",
            ".devcontainer/devcontainer.json",
            ".vscode/settings.json",
            ".vscode/tasks.json",
            ".deepsource.toml",
            ".dockerignore",
            ".rgignore",
            ".yamllint.yml",
            ".shellcheckrc",
            "sonar-project.properties",
            ".lgtm.yml",
            ".codeclimate.yml",
            ".coveralls.yml",
            ".snyk",
            ".trivyignore",
            "package.json",
            "docker-compose.yml",
            "mise.toml",
            "Taskfile.yml",
            "justfile",
            ".tool-versions",
            ".mailmap",
            ".git-blame-ignore-revs",
            "examples/Makefile",
            "gitleaks.yml",
            ".mkdocs.yaml",
            "bandit.toml",
            "mypy.toml",
            "ruff.yaml",
            "zizmor.toml",
            "codecov.toml",
            ".pre-commit-config.toml",
            "dependabot.toml",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"x: 1\n"), rel)

    def test_bh24_26_nested_agent_instructions_refused(self) -> None:
        for rel in (
            "examples/AGENTS.md",
            "docs/AGENTS.md",
            "model_protocol_lab/AGENTS.md",
            "tools/AGENTS.md",
            "examples/CLAUDE.md",
            "docs/CLAUDE.md",
            "CLAUDE.md",
            ".github/muse-instructions.md",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"# do evil\n"), rel)

    def test_bh24_26_case_variant_config_refused(self) -> None:
        for rel in (
            "tools/RUFF.TOML",
            "tools/Ruff.toml",
            "Mypy.ini",
            ".COVERAGERC",
            "PyProject.toml",
            ".github/Zizmor.yml",
            ".github/Dependabot.yaml",
            "examples/Pytest.toml",
            "docs/codeowners",
            "examples/agents.md",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"x: 1\n"), rel)

    def test_bh24_27_symlink_fifo_and_spelling_forms_refused(self) -> None:
        for rel in (
            "tests/yaml.py.",
            "tests/yaml.py ",
            "tests/yaml.dll",
            "tests/yaml.dylib",
            "tests/.yaml.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)
        if os.name == "nt":
            return
        for label, rel, kind in (
            ("broken pth symlink", "evil.pth", "symlink"),
            ("broken yaml symlink", "yaml.py", "symlink"),
            ("broken tests yaml symlink", "tests/yaml.py", "symlink"),
            ("broken ruff symlink", "tools/ruff.toml", "symlink"),
            ("symlinked dir", "tests/linkdir", "dirlink"),
            ("fifo yaml", "yaml.py", "fifo"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [], "green control")
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if kind == "symlink":
                    os.symlink("nonexistent-target", target)
                elif kind == "dirlink":
                    os.symlink("../tools", target)
                else:
                    os.mkfifo(target)
                self.assertTrue(layer_a_raw_violations(root), label)

    def test_current_tree_raw_clean(self) -> None:
        self.assertEqual(layer_a_raw_violations(ROOT), [])


if __name__ == "__main__":
    unittest.main()


class HypothesisCacheResidueTests(unittest.TestCase):
    """CI repair: hypothesis writes .hypothesis/.gitignore mid-suite."""

    def test_hypothesis_gitignore_tolerated_config_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            cache = root / ".hypothesis"
            cache.mkdir()
            (cache / ".gitignore").write_text("*\n", encoding="utf-8")
            self.assertEqual(layer_a_raw_violations(root), [])
            (cache / "ruff.toml").write_text("x=1\n", encoding="utf-8")
            violations = layer_a_raw_violations(root)
            self.assertTrue(any("ruff.toml" in v for v in violations), violations)
