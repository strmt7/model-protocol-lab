"""Wave-23 wiring census regressions (BH23-2/9/10/11/17/27).

Each plant is built on a minimal clean root (green control first)
and must be refused by the golden-independent raw layer alone, so
regenerating the Layer B golden cannot bless it. Pre-fix, every
plant below returned ``[]`` from ``layer_a_raw_violations``
(executed against the base tree); the clean control and a known
config-shadow control pin the denominator.
"""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from tests.test_wave21_wiring_pins import (
    ROOT,
    _config_files,
    _entry_census,
    _lock_pins,
    layer_a_raw_violations,
)

_WORKFLOW = "name: CI\non:\n  push:\npermissions: {}\nconcurrency: x\njobs: {}\n"


def _minimal_root(base: pathlib.Path) -> pathlib.Path:
    (base / ".github/workflows").mkdir(parents=True)
    (base / "tools/requirements").mkdir(parents=True)
    (base / ".github/workflows/ci.yml").write_text(_WORKFLOW, encoding="utf-8")
    (base / ".pre-commit-config.yaml").write_text("repos: []\n", encoding="utf-8")
    (base / "tools/requirements/dev.txt").write_text(
        "ruff==0.17.8 \\\n    --hash=sha256:abc\n"
        "mypy==2.4.1 \\\n    --hash=sha256:def\n"
        "pytest==9.2.0 \\\n    --hash=sha256:aaa\n"
        "coverage==7.18.0 \\\n    --hash=sha256:bbb\n"
        "hypothesis==6.170.29 \\\n    --hash=sha256:ccc\n"
        "packaging==26.0 \\\n    --hash=sha256:ddd\n",
        encoding="utf-8",
    )
    # The pinned patterns that used to punch the holes (BH23-2).
    (base / ".gitignore").write_text(
        "*.py[cod]\nsecrets*\ncredentials*\nbuild/\n*.pth\nreports/\n",
        encoding="utf-8",
    )
    return base


class Wave23WiringTests(unittest.TestCase):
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
        self.assertTrue(self._plant("tools/ruff.toml", b"select = []\n"))

    def test_bh23_2_gitignore_excluded_shadows_refused(self) -> None:
        for rel in (
            "yaml.pyc",
            "yaml.pyo",
            "tools/yaml.pyc",
            "secrets.py",
            "credentials.py",
            "build/__init__.py",
            "build/__main__.py",
            "reports/yaml.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh23_2_entry_census_keeps_importable_gitignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            (root / "yaml.pyc").write_bytes(b"x")
            (root / "secrets.py").write_text("x = 1\n", encoding="utf-8")
            (root / "notes.log").write_text("x\n", encoding="utf-8")
            (root / ".gitignore").write_text("*.pyc\nsecrets*\n*.log\n", encoding="utf-8")
            census = _entry_census(root, "")
            self.assertIn("yaml.pyc", census)
            self.assertIn("secrets.py", census)
            self.assertNotIn("notes.log", census)

    def test_bh23_9_subdirectory_and_form_shadows_refused(self) -> None:
        for rel in (
            "fuzz/yaml.py",
            "fuzz/atheris.py",
            "examples/yaml.py",
            "tests/yaml.py",
            "tests/json.py",
            "docs/yaml.py",
            "model_protocol_lab/yaml.py",
            "tools/requirements/yaml.py",
            "tests/yaml/__init__.py",
            "fuzz/yaml/__main__.py",
            "yaml.pyi",
            "tools/yaml.pyi",
            "tests/conftest.pyi",
            "setup.pyi",
            "yaml.so",
            "yaml.cpython-312-x86_64-linux-gnu.so",
            "tools/sitecustomize.so",
            "tools/YAML.py",
            "tools/Yaml.pyi",
            "evil.pth",
            "tools/evil.pth",
            "tests/evil.pth",
            "fuzz/evil.pth",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel), rel)

    def test_bh23_10_yaml_workflow_and_strict_shapes_refused(self) -> None:
        self.assertTrue(self._plant(".github/workflows/evil.yaml", _WORKFLOW.encode()))
        self.assertTrue(self._plant(".github/workflows/evil.YML", _WORKFLOW.encode()))
        self.assertTrue(self._plant(".github/workflows/sub/evil.yml", _WORKFLOW.encode()))
        for label, text in (
            ("merge in on", _WORKFLOW.replace("  push:\n", "  <<: {push: null}\n")),
            (
                "merge in job",
                _WORKFLOW.replace("jobs: {}\n", "jobs:\n  a:\n    <<: {runs-on: x}\n"),
            ),
            ("anchor on trigger", _WORKFLOW.replace("on:\n", "on: &trig\n")),
            ("anchor on key", _WORKFLOW.replace("on:\n", "&trig on:\n")),
            (
                "alias",
                _WORKFLOW.replace("concurrency: x\n", "concurrency: &c x\nname2: *c\n"),
            ),
            ("duplicate key", _WORKFLOW + "name: again\n"),
        ):
            with self.subTest(label=label):
                self.assertTrue(self._plant(".github/workflows/ci.yml", text.encode()), label)
        crlf = _WORKFLOW.replace("\n", "\r\n").encode()
        violations = self._plant(".github/workflows/ci.yml", crlf)
        self.assertTrue(any("crlf" in v for v in violations), violations)

    def test_bh23_11_config_discovery_names_refused(self) -> None:
        for rel in (
            "pytest.toml",
            ".pytest.toml",
            "zizmor.yaml",
            ".zizmor.yaml",
            ".github/zizmor.yml",
            ".github/zizmor.yaml",
            ".github/codecov.yml",
            ".github/.codecov.yml",
            ".github/dependabot.yaml",
            ".github/codeql/codeql-config.yml",
            ".github/dependency-review-config.yml",
            ".github/actionlint.yaml",
            ".config/mypy/config",
            ".env",
            "requirements.txt",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"x: 1\n"), rel)
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            (root / ".github/dependabot.yml").write_text("version: 2\n", encoding="utf-8")
            (root / ".github/CODEOWNERS").write_text("* @x\n", encoding="utf-8")
            self.assertEqual(layer_a_raw_violations(root), [])
            self.assertIn(".github/dependabot.yml", _config_files(root))

    def test_bh23_27_inert_residue_censused(self) -> None:
        for rel in (
            "codecov.json",
            "pyright.toml",
            ".pyrightconfig.json",
            ".pre-commit-hooks.yaml",
            "pre-commit-config.yaml",
            "uv.toml",
            ".pypirc",
            ".envrc",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self._plant(rel, b"{}\n"), rel)

    def test_bh23_17_lock_marker_usage_cells(self) -> None:
        for marker in ('sys_platform == "win32"', 'python_version == "3.11"'):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = _minimal_root(pathlib.Path(tmp))
                self.assertEqual(layer_a_raw_violations(root), [])
                lock = root / "tools/requirements/dev.txt"
                lock.write_text(
                    lock.read_text(encoding="utf-8").replace(
                        "ruff==0.17.8 \\", f"ruff==0.17.8 ; {marker} \\"
                    ),
                    encoding="utf-8",
                )
                violations = layer_a_raw_violations(root)
                self.assertTrue(
                    any("required tool ruff gated" in v for v in violations),
                    violations,
                )
        # Conditional transitive pins may miss every usage cell.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            lock = root / "tools/requirements/dev.txt"
            lock.write_text(
                lock.read_text(encoding="utf-8") + 'colorama==0.4.6 ; sys_platform == "win32" \\\n'
                "    --hash=sha256:eee\n",
                encoding="utf-8",
            )
            self.assertEqual(layer_a_raw_violations(root), [])

    def test_bh23_17_indented_spaced_pins_parsed(self) -> None:
        cases = (
            "  ruff == 0.17.8 \\\n    --hash=sha256:abc\n",
            "\truff[ x ]==0.17.8 \\\n",
            "ruff \\\n    ==0.17.8 \\\n",
            "\ufeffruff==0.17.8 \\\n",
            'ruff == 0.17.8 ; sys_platform == "win32" \\\n',
        )
        for text in cases:
            with self.subTest(text=text):
                pins = _lock_pins(text)
                self.assertEqual(len(pins), 1, text)
                self.assertEqual(pins[0][0], "ruff")
                self.assertEqual(pins[0][2], "0.17.8")
        gated = _lock_pins('  ruff == 0.17.8 ; sys_platform == "win32" \\\n')
        self.assertEqual(gated[0][3], 'sys_platform == "win32"')
        # Indented+gated required tool is refused end-to-end, and
        # pip-visible non-pin lines cannot hide beside the census.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            lock = root / "tools/requirements/dev.txt"
            lock.write_text(
                lock.read_text(encoding="utf-8").replace(
                    "ruff==0.17.8 \\", '  ruff == 0.17.8 ; sys_platform == "win32" \\'
                ),
                encoding="utf-8",
            )
            self.assertTrue(layer_a_raw_violations(root))
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            lock = root / "tools/requirements/dev.txt"
            lock.write_text(
                lock.read_text(encoding="utf-8") + "--extra-index-url https://x.invalid\n",
                encoding="utf-8",
            )
            violations = layer_a_raw_violations(root)
            self.assertTrue(any("unparsed lock line" in v for v in violations), violations)

    def test_current_tree_raw_clean(self) -> None:
        self.assertEqual(layer_a_raw_violations(ROOT), [])


if __name__ == "__main__":
    unittest.main()
