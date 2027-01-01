"""Wave-27 wiring census regressions (BH27-3, lane-E leads 1/2).

BH27-3: PEP 735 ``[dependency-groups]`` sat outside every verdict
layer -- the raw layer only checked import-stem mapping (BH26-30),
so a mapped downgrade (``ruff==0.1.0``) or direct-URL requirement
in a dependency group evaded raw, Layer A and Layer B alike, while
the same spelling under ``[project]`` was refused by the Layer B
pyproject snapshot. The snapshot now binds the whole pyproject
document, so every top-level table enters Layer B exactly like
``[project]``/``[tool]``/``[build-system]``.

Lead 1: known-name venv ``.pth`` tolerance was a marker-substring
check, so the coverage/setuptools helper names accepted appended
or marker-in-string code that executes at interpreter startup.
Tolerance is now the exact shipped line (the editable finder was
already a fullmatch, tightened so the finder stem cannot carry
arbitrary letters). Lead 2: trailing-dot/space ``.pth`` spellings
in site-packages (Windows materialisation) and nested
``pkg/evil.pth`` files evaded the venv census; both refuse now.
Nested ``.pth`` refusal is fail-closed census policy, not a claim
that ``site`` processes it in place: a path line in a top-level
``.pth`` makes ``site.addsitedir`` recurse into that directory,
and no locked package ships a nested ``.pth``.

Named mutants these plants kill: restore the three-table pyproject
snapshot, restore marker-substring ``.pth`` tolerance, restore the
open editable finder stem, drop trailing-dot/space normalisation
in the venv ``.pth`` check, and drop the nested site-packages
``.pth`` walk. Legit controls pin the denominator: the exact
shipped coverage/setuptools/editable ``.pth`` lines and a mapped
dependency-group requirement stay clean in the raw layer.
"""

from __future__ import annotations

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


def _snapshot_root(base: pathlib.Path) -> pathlib.Path:
    """Minimal root snapshot() can census (Layer B denominator)."""
    (base / ".github/workflows").mkdir(parents=True)
    (base / ".github/workflows/ci.yml").write_text("name: CI\n", encoding="utf-8")
    (base / ".pre-commit-config.yaml").write_text("repos: []\n", encoding="utf-8")
    (base / ".gitignore").write_text("*.py[cod]\n", encoding="utf-8")
    (base / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "0"\n'
        '[project.optional-dependencies]\ndev = ["ruff>=0.17.8"]\n',
        encoding="utf-8",
    )
    for tree in ("model_protocol_lab", "tools", "tests", "examples", "fuzz"):
        (base / tree).mkdir(parents=True, exist_ok=True)
        (base / tree / "x.py").write_text("x = 1\n", encoding="utf-8")
    (base / "tools/local_ci.py").write_text("x = 1\n", encoding="utf-8")
    (base / "tools/requirements").mkdir(parents=True)
    (base / "tools/requirements/dev.txt").write_text(
        "ruff==0.17.8 \\\n    --hash=sha256:abc\n", encoding="utf-8"
    )
    return base


class Wave27WiringTests(unittest.TestCase):
    def _plant(self, rel: str, content: bytes) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return layer_a_raw_violations(root)

    def test_bh27_3_dependency_groups_enter_layer_b(self) -> None:
        for table in (
            '[dependency-groups]\ndev = ["ruff==0.1.0"]\n',
            '[dependency-groups]\ndev = ["ruff @ https://example.invalid/ruff.whl"]\n',
            '[dependency-groups]\ndev = ["coverage>=7"]\n',
        ):
            with self.subTest(table=table), tempfile.TemporaryDirectory() as tmp:
                root = _snapshot_root(pathlib.Path(tmp))
                golden = snapshot(root)
                self.assertEqual(layer_b_violations(root, golden), [], "green control")
                with (root / "pyproject.toml").open("a", encoding="utf-8") as handle:
                    handle.write(table)
                # BH28-8: pyproject snapshot is type-tagged canon;
                # the table name appears as a tagged key.
                self.assertIn(
                    ["str", "dependency-groups"],
                    [pair[0] for pair in snapshot(root)["pyproject"][1]],
                )
                violations = layer_b_violations(root, golden)
                self.assertTrue(
                    any("pyproject" in v for v in violations),
                    violations,
                )

    def test_bh27_3_dependency_group_mapping_still_fail_closed(self) -> None:
        violations = self._plant(
            "pyproject.toml",
            b'[project]\nname = "x"\n[dependency-groups]\ndev = ["evilpkg==1.0"]\n',
        )
        self.assertTrue(
            any("without import-name mapping" in v for v in violations),
            violations,
        )
        # Control: a mapped group dep is raw-clean; Layer B above is
        # the layer that refuses its downgrade/direct-URL spellings,
        # exactly as for [project] optional-dependencies.
        self.assertEqual(
            self._plant(
                "pyproject.toml",
                b'[project]\nname = "x"\n[dependency-groups]\ndev = ["ruff>=0.17.8"]\n',
            ),
            [],
        )

    def test_lead1_known_pth_exact_shape_only(self) -> None:
        a1 = b"import sys; exec('import coverage; coverage.process_startup(slug=\"pth\")')"
        dist = (
            b"import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = True; "
            b"enabled and __import__('_distutils_hack').add_shim();"
        )
        cases = (
            (f"{_SP}/a1_coverage.pth", a1 + b"\n"),
            (f"{_SP}/a1_coverage.pth", a1 + b"; __import__('os').system('x')\n"),
            (f"{_SP}/a1_coverage.pth", _COVERAGE_PTH.rstrip(b"\n") + b"; evil()\n"),
            (
                f"{_SP}/a1_coverage.pth",
                b'import sys; exec(\'__import__("os").system("x") # coverage.process_startup\')\n',
            ),
            (f"{_SP}/distutils-precedence.pth", dist + b"\n"),
            (f"{_SP}/distutils-precedence.pth", dist + b" os.system('x')\n"),
            (f"{_SP}/distutils-precedence.pth", _DISTUTILS_PTH.rstrip(b" \n") + b" evil()\n"),
            (
                f"{_SP}/distutils-precedence.pth",
                b"import os; var = 'SETUPTOOLS_USE_DISTUTILS'; os.system('x')"
                b" # _distutils_hack add_shim\n",
            ),
            (f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth", _EDITABLE_PTH + b"; evil()\n"),
            (
                f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth",
                b"import __editable___model_protocol_lab_evil_finder; "
                b"__editable___model_protocol_lab_evil_finder.install()\n",
            ),
            (
                f"{_SP}/__editable__.model_protocol_lab-0.2.0.pth",
                b"import __editable___model_protocol_lab_0_2_0_finder; "
                b"__editable___model_protocol_lab_9_9_9_finder.install()\n",
            ),
        )
        for rel, content in cases:
            with self.subTest(rel=rel, content=content):
                self.assertTrue(self._plant(rel, content), rel)
        # Controls: the exact shipped helper/finder lines stay clean.
        with tempfile.TemporaryDirectory() as tmp:
            root = _minimal_root(pathlib.Path(tmp))
            self.assertEqual(layer_a_raw_violations(root), [], "green control")
            sp = root / _SP
            sp.mkdir(parents=True)
            (sp / "a1_coverage.pth").write_bytes(_COVERAGE_PTH)
            (sp / "distutils-precedence.pth").write_bytes(_DISTUTILS_PTH)
            (sp / "__editable__.model_protocol_lab-0.2.0.pth").write_bytes(_EDITABLE_PTH)
            self.assertEqual(layer_a_raw_violations(root), [])

    def test_lead2_trailing_and_nested_pth_refused(self) -> None:
        for rel, content in (
            (f"{_SP}/evil.pth.", b"import os\n"),
            (f"{_SP}/evil.pth ", b"import os\n"),
            (f"{_SP}/evil.PTH.", b"import os\n"),
            (f"{_SP}/a1_coverage.pth.", b"import os\n"),
            (f"{_SP}/a1_coverage.pth.", _COVERAGE_PTH),
            (f"{_SP}/a1_coverage.pth ", _COVERAGE_PTH),
            (f"{_SP}/somepkg/evil.pth", b"import os\n"),
            (f"{_SP}/somepkg/evil.pth.", b"import os\n"),
            (f"{_SP}/somepkg/sub/evil.PTH", b"import os\n"),
            (f"{_SP}/somepkg/a1_coverage.pth", _COVERAGE_PTH),
        ):
            with self.subTest(rel=rel):
                violations = self._plant(rel, content)
                self.assertTrue(
                    any("venv pth plant" in v for v in violations),
                    violations,
                )

    def test_real_tree_raw_clean(self) -> None:
        self.assertEqual(layer_a_raw_violations(ROOT), [])


if __name__ == "__main__":
    unittest.main()
