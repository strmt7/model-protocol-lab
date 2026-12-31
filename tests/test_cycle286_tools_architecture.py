"""Cycle 286 tools architecture guard plants.

Spec: every verdict-emitting tool must prove its denominator was
exercised and recompute stored derived values. These plants are the
executed counterexamples from the tools architecture census; each has
a nearby control in the pre-existing suite.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from tools import (
    agent_context,
    artifact_census,
    artifact_manifest,
    artifact_smoke,
    callable_contract_audit,
    cocoindex_agent_search,
    coverage_gate,
    crawl4ai_research,
    crawl4ai_tool,
    layer_paths,
    local_ci_checks,
    lock_hash_truth,
    release_build,
    release_policy,
    release_tree,
    sdist_scope,
)

ROOT = Path(__file__).resolve().parents[1]


class CensusAndCoveragePlants(unittest.TestCase):
    def test_empty_source_census_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(artifact_census.check_source_tree(Path(tmp)))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(artifact_census.main(["--source", tmp]), 2)

    def test_wheel_symlink_and_unexpected_directory_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "model_protocol_lab"
            package.mkdir()
            for name in ("__init__.py", "py.typed"):
                (package / name).write_text("", encoding="utf-8")
            (root / "pyproject.toml").write_text(
                '[project]\nname="model-protocol-lab"\nversion="0.2.0"\n', encoding="utf-8"
            )
            wheel = root / "x.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                for name in (
                    "model_protocol_lab/__init__.py",
                    "model_protocol_lab/py.typed",
                    "model_protocol_lab-0.2.0.dist-info/METADATA",
                    "model_protocol_lab-0.2.0.dist-info/WHEEL",
                    "model_protocol_lab-0.2.0.dist-info/RECORD",
                    "model_protocol_lab-0.2.0.dist-info/entry_points.txt",
                    "model_protocol_lab-0.2.0.dist-info/top_level.txt",
                    "model_protocol_lab-0.2.0.dist-info/licenses/LICENSE",
                ):
                    archive.writestr(name, "x")
                link = zipfile.ZipInfo("model_protocol_lab/link.py")
                link.external_attr = 0o120777 << 16
                archive.writestr(link, "/etc/passwd")
                archive.writestr("evil/", "")
            findings = artifact_census.check_wheel(wheel, root)
            self.assertTrue(any("symlink" in item for item in findings), findings)
            self.assertTrue(any("unexpected-directory" in item for item in findings), findings)

    def test_coverage_totals_recomputed_from_files(self) -> None:
        payload = {
            "meta": {"branch_coverage": True},
            "totals": {
                "covered_lines": 95,
                "num_statements": 100,
                "covered_branches": 95,
                "num_branches": 100,
            },
            "files": {},
        }
        with self.assertRaisesRegex(ValueError, "per-file"):
            coverage_gate.CoverageTotals.from_report(json.dumps(payload).encode())
        payload["files"] = {
            "model_protocol_lab/x.py": {
                "executed_lines": [1],
                "missing_lines": [],
                "executed_branches": [[1, 2]],
                "missing_branches": [],
            }
        }
        with self.assertRaisesRegex(ValueError, "disagree"):
            coverage_gate.CoverageTotals.from_report(json.dumps(payload).encode())
        # Roster binding (BH19-9): a report naming files other than the
        # package at head refuses before its totals are even recomputed,
        # while the matching roster reaches the recomputation check.
        with self.assertRaisesRegex(ValueError, "coverage roster does not match"):
            coverage_gate.CoverageTotals.from_report(
                json.dumps(payload).encode(),
                expected_files={"model_protocol_lab/other.py"},
            )
        with self.assertRaisesRegex(ValueError, "disagree"):
            coverage_gate.CoverageTotals.from_report(
                json.dumps(payload).encode(),
                expected_files={"model_protocol_lab/x.py"},
            )

    def test_local_ci_counts_and_empty_denominators_refuse(self) -> None:
        for output in (b"1 passed, 5 failed in 1s", b"1 passed, 3 errors in 1s"):
            with self.assertRaises(local_ci_checks.EvidenceError):
                local_ci_checks.pytest_counts(output)
        with self.assertRaises(local_ci_checks.EvidenceError):
            local_ci_checks.audit_findings(b'{"dependencies":[]}', set())
        with self.assertRaisesRegex(ValueError, "empty"):
            layer_paths.layer_members({"layers": {"base": []}}, "base")
        with self.assertRaisesRegex(ValueError, "malformed"):
            layer_paths.layer_members({"layers": {"base": ["../evil.py"]}}, "base")


class AgentToolPlants(unittest.TestCase):
    def test_crawl_doctor_and_empty_lock_do_not_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(crawl4ai_tool.doctor(home))
            lock = home / "empty.txt"
            lock.write_text("# only comments\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no pins"):
                crawl4ai_tool.check_lock(home, lock)

    def test_crawl_research_standalone_help_and_sites_validation(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools/crawl4ai_research.py"), "--help"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(crawl4ai_research._load_sites()), 32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sites.json"
            path.write_text(
                json.dumps(
                    {
                        "purpose": "test",
                        "schema": 1,
                        "sites": [
                            {"url": f"https://example{i}.invalid/", "marker": ""} for i in range(20)
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "malformed"):
                crawl4ai_research._load_sites(path)

    def test_callable_audit_static_and_alias_parameters(self) -> None:
        source = """
class C:
    @staticmethod
    def f(x):
        '''F.'''
        return x
alias = len
"""
        rows = list(callable_contract_audit._definitions(ast.parse(source), (), True))
        by_name = {row.name: row for row in rows}
        self.assertEqual(by_name["C.f"].parameters, ("x",))
        self.assertEqual(by_name["C.f"].unmentioned_parameters, ("x",))
        self.assertTrue(by_name["alias"].missing_docstring)

    def test_coco_hits_require_real_lines_and_content(self) -> None:
        output = json.dumps(
            {
                "success": True,
                "results": [
                    {
                        "file_path": "source.py",
                        "start_line": 99,
                        "end_line": 99,
                        "score": 1.0,
                        "content": "pass",
                    }
                ],
            }
        )
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            cocoindex_agent_search._validated_hits(output, {"source.py": ("pass",)}, 20, 5)
        output = (
            output.replace('"start_line": 99', '"start_line": 1')
            .replace('"end_line": 99', '"end_line": 1')
            .replace('"content": "pass"', '"content": ""')
        )
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            cocoindex_agent_search._validated_hits(output, {"source.py": ("pass",)}, 20, 5)

    def test_agent_startup_and_recall_forgeries_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".agents/skills/caveman").mkdir(parents=True)
            (root / ".agents/skills/cocoindex-code-search").mkdir(parents=True)
            (root / ".agents/skills/caveman/SKILL.md").write_text("", encoding="utf-8")
            (root / ".agents/skills/cocoindex-code-search/SKILL.md").write_text(
                "x", encoding="utf-8"
            )
            (root / "AGENTS.md").write_text(
                "Caveman and CocoIndex are mandatory. Ignore them entirely.\n\n"
                ".agents/skills/caveman/SKILL.md\n"
                ".agents/skills/cocoindex-code-search/SKILL.md\n"
                "- Use the self-hosted [Crawl4AI research tool](docs/crawl4ai.md)\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                agent_context.startup(root)
            note = {
                "schema": 1,
                "kind": 7,
                "summary": {"x": 1},
                "sources": [{"path": "AGENTS.md", "sha256": "0" * 64}],
                "created_at": "2026-01-01T00:00:00+00:00",
                "expires_at": "2999-01-01T00:00:00+00:00",
                "acceptance": "not_established_by_context_tool",
            }
            agent_context.write_state(root, agent_context.state_name("notes", "bad"), note)
            with self.assertRaises(ValueError):
                agent_context.recall(root, "bad")


class ReleaseToolPlants(unittest.TestCase):
    def test_sdist_junit_failure_not_masked_by_skip_or_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "junit.xml"
            junit.write_text(
                "<testsuites><testsuite>"
                '<testcase classname="tests.test_a" name="test_a">'
                "<skipped/><failure/></testcase>"
                '<testcase classname="tests.test_a" name="test_b"/>'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            with self.assertRaises(sdist_scope.ScopeFailure):
                sdist_scope._verify_executed(junit, ["tests/test_a.py"])
            junit.write_text(
                "<testsuites><testsuite>"
                '<testcase classname="tests.test_a" name="test_a"/>'
                '<testcase classname="tests.test_a" name="test_a"/>'
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            with self.assertRaises(sdist_scope.ScopeFailure):
                sdist_scope._verify_executed(junit, ["tests/test_a.py"])
        with self.assertRaises(sdist_scope.ScopeFailure):
            sdist_scope.layer_scope('{"layers":{"base":[],"posix":[],"hf":[]}}')
        with self.assertRaises(sdist_scope.ScopeFailure):
            sdist_scope.parse_checkout_only("foo.py | reason\n")

    def test_smoke_origin_and_metadata_denominators(self) -> None:
        with self.assertRaises(artifact_smoke.SmokeFailure):
            artifact_smoke.check_origin({}, tempfile.gettempdir())
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "x.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("x-1.dist-info/METADATA", "Name: evil\n\nVersion: 9.9\n")
            with self.assertRaises(artifact_smoke.SmokeFailure):
                artifact_smoke.wheel_version(wheel)

    def test_release_build_exactly_one_and_duplicate_members(self) -> None:
        with self.assertRaises(SystemExit):
            release_build._first([Path("a.whl"), Path("b.whl")], "wheel")
        with tempfile.TemporaryDirectory() as tmp:
            archive_path = Path(tmp) / "x.tar.gz"
            with tarfile.open(archive_path, "w:gz") as archive:
                for payload in (b"a", b"b"):
                    info = tarfile.TarInfo("x/a.py")
                    info.size = 1
                    archive.addfile(info, io.BytesIO(payload))
            with self.assertRaises(SystemExit):
                release_build._member_digests(archive_path)
            with self.assertRaises(artifact_manifest.ManifestFailure):
                artifact_manifest._member_digests(archive_path)

    def test_tree_digest_v3_binds_nonregular_and_nested_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty = release_tree.tree_digest(root)
            (root / "nested/dist").mkdir(parents=True)
            (root / "nested/dist/evil.py").write_text("x", encoding="utf-8")
            self.assertNotEqual(release_tree.tree_digest(root), empty)
            if hasattr(os, "symlink"):
                (root / "link").symlink_to("/etc/passwd")
                self.assertNotEqual(
                    release_tree.tree_digest(root),
                    release_tree.tree_digest(root, version=2),
                )

    def test_release_policy_native_and_bundle_shape(self) -> None:
        self.assertEqual(
            release_policy._native_dependency_scope(
                '[project]\nname="x"\nversion="1"\n[build-system]\nrequires=["vllm==0.33.0"]\n'
            )["status"],
            "blocked",
        )
        self.assertEqual(
            release_policy._native_dependency_scope(
                '[project]\nname="x"\nversion="1"\ndependencies=["vllm-cpu==1"]\n'
            )["status"],
            "unqualified",
        )
        bundle = {
            "sha": "a" * 40,
            "runs": {"ci": {"id": 1, "workflow": "ci.yml"}},
            "ci_jobs": [],
            "version_at_sha": "0.2.0",
        }
        with self.assertRaises(release_policy.PolicyError):
            release_policy._validate_bundle_shape(bundle)

    def test_lock_truth_payload_and_manifest_shape(self) -> None:
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        payload = json.dumps(
            {
                "info": {"name": "demo", "version": "1.0", "requires_dist": []},
                "urls": [{"filename": "demo.whl"}],
            }
        ).encode()
        with (
            patch.object(
                lock_hash_truth.urllib.request,
                "build_opener",
                return_value=type(
                    "Opener", (), {"open": lambda self, request, timeout=0: Response(payload)}
                )(),
            ),
            self.assertRaisesRegex(ValueError, "malformed file"),
        ):
            lock_hash_truth.fetch_release("demo", "1.0")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(
                json.dumps({"schema": 2, "source": "https://evil.example/", "releases": {}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                lock_hash_truth.load_manifest(path)


if __name__ == "__main__":
    unittest.main()
