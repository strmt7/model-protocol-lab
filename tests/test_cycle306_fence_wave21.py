"""Wave-21 fence plants (BH21-8/17/18/19, B21-5..B21-9).

Positive METADATA binding, injective marker canonicalization,
sdist-scope member set binding, single SBOM property reader.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.test_w5_census_gate import (
    _fake_source,
    _sdist_members,
    _wheel_members,
    _write_sdist,
    _write_wheel,
)
from tools import artifact_census, artifact_manifest, sdist_scope


class MetadataBindingTests(unittest.TestCase):
    def _findings(self, extra_header: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _fake_source(root / "src")
            project = artifact_census._project_table(source)
            text = (
                "Metadata-Version: 2.4\nName: model-protocol-lab\n"
                "Version: 0.2.0\nLicense-File: LICENSE\n"
                "Dynamic: license-file\n" + extra_header
            )
            return artifact_census._metadata_findings("wheel", "METADATA", text, source, project)

    def test_genuine_metadata_clean(self) -> None:
        self.assertEqual(self._findings(""), [])

    def test_undeclared_headers_named(self) -> None:
        for header in (
            "Author: Evil\n",
            "Home-page: https://evil.example\n",
            "Provides-Dist: vllm-cpu\n",
            "Download-URL: https://evil.example/x\n",
        ):
            with self.subTest(header=header):
                findings = self._findings(header)
                self.assertTrue(findings, header)


class MarkerInjectivityTests(unittest.TestCase):
    def test_literal_collisions_distinct(self) -> None:
        pairs = [
            ("python_version < '3.12'", 'python_version < "3.12"'),
        ]
        for left, right in pairs:
            self.assertEqual(
                artifact_census._canonical_marker(left),
                artifact_census._canonical_marker(right),
            )
        # Distinct literals must not canonicalize together.
        self.assertNotEqual(
            artifact_census._canonical_marker("os_name == 'a b'"),
            artifact_census._canonical_marker("os_name == 'a'"),
        )


class SbomPropertyReaderTests(unittest.TestCase):
    def test_duplicate_closure_refused(self) -> None:
        component = {
            "properties": [
                {"name": "mpl:closure", "value": "hf"},
                {"name": "mpl:closure", "value": "dev"},
            ]
        }
        self.assertIsNone(artifact_manifest._component_properties(component))

    def test_genuine_properties_read(self) -> None:
        component = {
            "properties": [
                {"name": "mpl:closure", "value": "hf"},
                {"name": "mpl:license-source", "value": "pypi"},
            ]
        }
        self.assertEqual(
            artifact_manifest._component_properties(component),
            {"mpl:closure": "hf", "mpl:license-source": "pypi"},
        )


class ScopeSetBindingTests(unittest.TestCase):
    def test_extra_package_member_refused_by_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _fake_source(root / "src")
            extracted = root / "x"
            extracted.mkdir()
            # Minimal extracted tree: only the evil member matters,
            # the set binding names it among the offenders.
            package = extracted / "model_protocol_lab"
            package.mkdir()
            (package / "evil.py").write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(sdist_scope.ScopeFailure):
                sdist_scope._bind_execution_tree(extracted, source)


class CensusControlTests(unittest.TestCase):
    def test_genuine_artifacts_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _fake_source(root / "src")
            wheel = root / "model_protocol_lab-0.2.0-py3-none-any.whl"
            sdist = root / "model_protocol_lab-0.2.0.tar.gz"
            _write_wheel(wheel, _wheel_members(source), source)
            _write_sdist(sdist, _sdist_members(source), source)
            self.assertEqual(artifact_census.check_artifacts(source, wheel, sdist), [])


if __name__ == "__main__":
    unittest.main()
