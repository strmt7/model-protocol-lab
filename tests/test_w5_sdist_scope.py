"""W5 push 3 (RR-12) — the sdist scope is declared, and the declaration is pinned.

The finding: the sdist shipped the full test suite while part of it
audits the checkout itself, so a recipient running the tarball's
tests met unexplained collection errors and failures. The fix is a
declared scope: ``tests/CHECKOUT_ONLY`` names every module that
needs checkout content, with the reason per module, and
``tools/sdist_scope.py`` executes the remaining declared scope from
the sdist alone.

These tests pin the contract from the checkout side (the runner
itself is the artifact-side execution, wired into the release
workflow):

* the manifest parses under the runner's own parser, is sorted, and
  every entry names a real test-layer module (a module that is both
  heavy and checkout-bound appears in both declarations);
* every base/posix module that imports the checkout's ``tools``
  package at module or class level — the collection-blocking class —
  is listed (a module that gains such an import without joining the
  manifest fails here, before the runner ever runs);
* every listed module's source carries at least one checkout-content
  reference, so a listing cannot be fabricated for a module that
  does not touch the checkout;
* the parser refuses reasonless, duplicated, or malformed entries;
* MANIFEST.in actually ships the two scope contracts, and the
  release workflow runs the runner against the built sdist.
"""

from __future__ import annotations

import ast
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import sdist_scope as scope  # noqa: E402

TESTS_DIR = REPO_ROOT / "tests"

# Substrings that evidence a checkout-content reference in a module's
# source. Deliberately broad: this is an anti-fabrication tripwire
# for manifest entries, not the derivation itself (the derivation is
# the executed sdist-only run recorded for RR-12).
_CHECKOUT_TOKENS = (
    "examples/",
    "docs/",
    ".github/",
    "tools/",
    "from tools",
    "DEVELOPMENT_PLAN",
    "CITATION.cff",
    "VALIDATION.md",
    "mkdocs.yml",
    "pylock.toml",
    "_collect_cache",
    "test_layers",
    "installed distribution",
    "make_sample_report",
    "sample-report",
    "fixtures.json",
    "fixtures.csv",
    "workflows/",
    "USAGE.md",
    "marker_census.json",
    ".gitleaks.toml",
)


def _manifest_entries() -> list[tuple[str, str]]:
    """Parse the shipped manifest with the runner's own parser."""
    return scope.parse_checkout_only((TESTS_DIR / "CHECKOUT_ONLY").read_text(encoding="utf-8"))


def _layers() -> tuple[list[str], list[str]]:
    """(in-scope, hf) module lists from the layer manifest."""
    return scope.layer_scope((TESTS_DIR / "test_layers.json").read_text(encoding="utf-8"))


def _top_level_tools_imports(path: Path) -> list[str]:
    """tools.* imports at module or class level (the layer semantics:
    what an import of the module itself would execute).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []

    def visit(body: list[ast.stmt]) -> None:
        """Visit."""
        for node in body:
            if isinstance(node, ast.Import):
                found.extend(a.name for a in node.names if a.name.split(".")[0] == "tools")
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] == "tools":
                    found.append(node.module or "")
            elif isinstance(node, ast.ClassDef):
                visit(node.body)

    visit(tree.body)
    return found


class ManifestShapeTests(unittest.TestCase):
    """The manifest is a contract: sorted, reasoned, in-scope."""

    def test_manifest_parses_sorted_and_nonempty(self) -> None:
        """Test manifest parses sorted and nonempty."""
        entries = _manifest_entries()
        modules = [module for module, _reason in entries]
        self.assertEqual(modules, sorted(modules))
        self.assertGreater(len(modules), 0)

    def test_every_entry_is_a_shipped_layer_module(self) -> None:
        """Test every entry is a shipped layer module."""
        in_scope, hf = _layers()
        for module, _reason in _manifest_entries():
            self.assertTrue((TESTS_DIR / module).is_file(), module)
            self.assertTrue(module in in_scope or module in hf, module)

    def test_every_top_level_tools_importer_is_listed(self) -> None:
        """Test every top level tools importer is listed."""
        in_scope, _hf = _layers()
        listed = {module for module, _reason in _manifest_entries()}
        missing = []
        for module in in_scope:
            if module in listed:
                continue
            if _top_level_tools_imports(TESTS_DIR / module):
                missing.append(module)
        self.assertEqual(missing, [])

    def test_no_shipped_module_globs_a_checkout_only_tree(self) -> None:
        """Cycle 288: a shipped module that census-globs docs/,
        examples/, .github/ or tools/ via nonempty_glob fails loudly
        from the sdist alone (cycle133 did, once cycle 282 made the
        empty glob fail); such modules must be declared here."""
        listed = {module for module, _reason in _manifest_entries()}
        in_scope, _hf = _layers()
        offenders = []
        for module in in_scope:
            if module in listed:
                continue
            tree = ast.parse((TESTS_DIR / module).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.id if isinstance(func, ast.Name) else None
                if name not in ("nonempty_glob", "nonempty_rglob") or not node.args:
                    continue
                literals = [
                    sub.value
                    for sub in ast.walk(node.args[0])
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                ]
                if any(
                    part in ("docs", "examples", ".github", "tools")
                    for literal in literals
                    for part in literal.split("/")
                ):
                    offenders.append(module)
                    break
        self.assertEqual(offenders, [])

    def test_every_entry_references_checkout_content(self) -> None:
        """Test every entry references checkout content."""
        for module, _reason in _manifest_entries():
            source = (TESTS_DIR / module).read_text(encoding="utf-8")
            self.assertTrue(
                any(token in source for token in _CHECKOUT_TOKENS),
                f"{module} is listed but references no checkout content",
            )


class ParserTests(unittest.TestCase):
    """The runner's manifest parser fails closed."""

    def test_reasonless_line_rejected(self) -> None:
        """Test reasonless line rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("test_x.py\n")

    def test_duplicate_rejected(self) -> None:
        """Test duplicate rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("test_x.py | one\ntest_x.py | two\n")

    def test_non_module_name_rejected(self) -> None:
        """Test non module name rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("notes.txt | not a module\n")

    def test_empty_manifest_rejected(self) -> None:
        """Test empty manifest rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("# only comments\n")

    def test_layer_scope_rejects_malformed_json(self) -> None:
        """Test layer scope rejects malformed json."""
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope("{not json")

    def test_layer_scope_refuses_overlapping_layers(self) -> None:
        layers = {"base": ["test_example.py"], "hf": ["test_example.py"], "posix": []}
        with self.assertRaisesRegex(scope.ScopeFailure, "more than once"):
            scope.layer_scope(json.dumps({"layers": layers}))

    def test_backslash_module_rejected(self) -> None:
        """BH13-9: a backslash path is not a module name."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("..\\test_a.py | windows path, not a module\n")

    def test_space_module_rejected(self) -> None:
        """BH13-9: a space-containing name is not a module name."""
        with self.assertRaises(scope.ScopeFailure):
            scope.parse_checkout_only("test a.py | not a module name\n")

    def test_layer_scope_rejects_dict_layer(self) -> None:
        """BH13-9: a layer given as an object is malformed, not a key list."""
        text = json.dumps({"layers": {"base": {"test_a.py": 1}, "posix": [], "hf": []}})
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope(text)

    def test_layer_scope_rejects_string_layer(self) -> None:
        """BH13-9: a layer given as a string is not a list of modules."""
        text = json.dumps({"layers": {"base": "test_a.py", "posix": [], "hf": []}})
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope(text)

    def test_layer_scope_rejects_int_elements(self) -> None:
        """BH13-9: layer elements must be module-name strings."""
        text = json.dumps({"layers": {"base": [1, 2], "posix": [], "hf": []}})
        with self.assertRaises(scope.ScopeFailure):
            scope.layer_scope(text)

    def test_layer_scope_accepts_genuine_shape(self) -> None:
        """Test layer scope accepts genuine shape."""
        text = json.dumps(
            {
                "layers": {
                    "base": ["test_b.py", "test_a.py"],
                    "posix": ["test_c.py"],
                    "hf": ["test_h.py"],
                }
            }
        )
        in_scope, hf = scope.layer_scope(text)
        self.assertEqual(in_scope, ["test_a.py", "test_b.py", "test_c.py"])
        self.assertEqual(hf, ["test_h.py"])


class RunnerGateTests(unittest.TestCase):
    """The runner refuses artifacts that do not carry the contract."""

    def test_missing_declared_test_refused_before_install(self) -> None:
        files = {
            "CHECKOUT_ONLY": "test_skip.py | needs checkout\n",
            "test_layers.json": json.dumps(
                {
                    "layers": {
                        "base": ["test_ok.py", "test_missing.py", "test_skip.py"],
                        "hf": [],
                        "posix": [],
                    }
                }
            ),
            "test_ok.py": "def test_ok(): pass\n",
            "test_skip.py": "# excluded\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "fake.tar.gz"
            work = root / "work"

            source = root / "source"

            def write_archive(content):
                # BH19-6: the sdist denominator binds to the source
                # tree, so the fixture source mirrors the archive's
                # declarations and shipped test modules exactly.
                tests_dir = source / "tests"
                if tests_dir.exists():
                    shutil.rmtree(tests_dir)
                tests_dir.mkdir(parents=True)
                for name, text in content.items():
                    (tests_dir / name).write_text(text, encoding="utf-8")
                requirements = source / "tools" / "requirements"
                requirements.mkdir(parents=True, exist_ok=True)
                for name in ("pip.txt", "pip-setuptools.txt", "build.txt", "dev-hf.txt"):
                    shutil.copyfile(
                        REPO_ROOT / "tools" / "requirements" / name, requirements / name
                    )
                with tarfile.open(artifact, mode="w:gz") as archive:
                    for name, text in content.items():
                        payload = text.encode("utf-8")
                        entry = tarfile.TarInfo(f"model_protocol_lab-0.2.0/tests/{name}")
                        entry.size = len(payload)
                        archive.addfile(entry, io.BytesIO(payload))

            def simulate_toolchain(args, *, cwd, label, **_kwargs):
                stdout = b""
                if label == "install the sdist":
                    snapshot = Path(args[-1])
                    self.assertNotEqual(snapshot, artifact)
                    self.assertEqual(snapshot.read_bytes(), artifact.read_bytes())
                elif label == "package origin probe":
                    self.assertEqual(args[1:3], ["-I", "-c"])
                    self.assertTrue(cwd.parent.samefile(work))
                    stdout = b"model_protocol_lab/__init__.py"
                elif label == "sdist-only run":
                    # The runner verifies executed counts from the
                    # junit record (movement review 2026-12-16).
                    junit = next(a.split("=", 1)[1] for a in args if a.startswith("--junitxml="))
                    Path(junit).write_text(
                        '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="0">'
                        '<testcase classname="tests.test_ok" name="test_ok"/>'
                        '<testcase classname="tests.test_missing" name="test_missing"/>'
                        "</testsuite></testsuites>",
                        encoding="utf-8",
                    )
                return subprocess.CompletedProcess(args, 0, stdout, b"")

            write_archive({**files, "test_missing.py": "def test_missing(): pass\n"})
            with patch.object(scope, "_run", side_effect=simulate_toolchain):
                report = scope.run_scope(artifact, source, work, "run")
                self.assertIn("run: green", report)
                self.assertIn(
                    "origin: model_protocol_lab/__init__.py in the isolated venv site-packages",
                    report,
                )

            def unexpected_origin(args, *, cwd, label, **kwargs):
                if label == "package origin probe":
                    return subprocess.CompletedProcess(args, 0, b"unexpected.py", b"")
                return simulate_toolchain(args, cwd=cwd, label=label, **kwargs)

            with (
                patch.object(scope, "_run", side_effect=unexpected_origin) as child,
                self.assertRaisesRegex(scope.ScopeFailure, "installed package origin") as caught,
            ):
                scope.run_scope(artifact, source, work, "collect")
            self.assertEqual(caught.exception.stage, "package origin probe")
            self.assertTrue(all("pytest" not in call.args[0] for call in child.call_args_list))

            write_archive(files)
            with (
                patch.object(scope, "_run") as child,
                self.assertRaisesRegex(
                    scope.ScopeFailure, "Missing modules test_missing.py"
                ) as caught,
            ):
                scope.run_scope(artifact, source, work, "run")
            child.assert_not_called()
            self.assertEqual(
                scope.failure_details(
                    {"stage": caught.exception.stage, "reason": caught.exception.reason}
                ),
                ("select sdist test modules", "invalid input"),
            )

    def test_all_skipped_module_fails_the_run_by_name(self) -> None:
        """Exit 0 is skip-blind; the junit record must show execution.

        Movement review 2026-12-16: "run: green" appended on any
        pytest exit 0, and an all-skipped run exits 0. A selected
        module whose tests all skipped now fails by name.
        """
        with tempfile.TemporaryDirectory() as tmp:
            junit = Path(tmp) / "junit.xml"
            junit.write_text(
                '<testsuites><testsuite tests="2" failures="0" errors="0" skipped="1">'
                '<testcase classname="tests.test_ok" name="test_ok"/>'
                '<testcase classname="tests.test_guarded" name="test_x">'
                "<skipped/></testcase>"
                "</testsuite></testsuites>",
                encoding="utf-8",
            )
            executed, skipped = scope._verify_executed(junit, ["tests/test_ok.py"])
            self.assertEqual((executed, skipped), (1, 1))
            with self.assertRaisesRegex(scope.ScopeFailure, "test_guarded"):
                scope._verify_executed(junit, ["tests/test_ok.py", "tests/test_guarded.py"])

    def test_missing_sdist_rejected(self) -> None:
        """Test missing sdist rejected."""
        with self.assertRaises(scope.ScopeFailure):
            scope.run_scope(
                REPO_ROOT / "dist" / "absent.tar.gz",
                REPO_ROOT,
                TESTS_DIR / "_w5_nowhere",
                "collect",
            )

    def test_sdist_without_checkout_only_rejected(self) -> None:
        """Test sdist without checkout only rejected."""
        import tempfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("model_protocol_lab-0.2.0/tests/test_dummy.py")
            payload = b"# dummy\n"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(buffer.getvalue())
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("CHECKOUT_ONLY", str(caught.exception))

    def test_traversal_sdist_is_a_scope_failure(self) -> None:
        """BH13-8: a traversal member fails as ScopeFailure, not a traceback.

        The data filter refuses the member; run_scope wraps tarfile's
        refusal the way artifact_manifest.rebuild_check does, so the
        CLI reports a named failure instead of a raw traceback.
        """
        import tempfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("../evil.py")
            payload = b"# evil\n"
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(buffer.getvalue())
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("extraction refused", str(caught.exception))

    def test_non_gzip_sdist_is_a_scope_failure(self) -> None:
        """BH13-8: non-gzip input fails as ScopeFailure, not a traceback."""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(b"this is not a gzip stream")
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("extraction refused", str(caught.exception))

    def test_escaping_symlink_sdist_is_a_scope_failure(self) -> None:
        """BH13-8: an escaping symlink member fails as ScopeFailure."""
        import tempfile

        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            info = tarfile.TarInfo("model_protocol_lab-0.2.0/link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            archive.addfile(info)
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake.tar.gz"
            fake.write_bytes(buffer.getvalue())
            with self.assertRaises(scope.ScopeFailure) as caught:
                scope.run_scope(fake, REPO_ROOT, Path(tmp) / "work", "collect")
        self.assertIn("extraction refused", str(caught.exception))


class WiringTests(unittest.TestCase):
    """The scope contracts ship, and the release workflow runs the runner."""

    def test_manifest_in_ships_both_scope_contracts(self) -> None:
        """Test manifest in ships both scope contracts."""
        manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("include tests/CHECKOUT_ONLY", manifest)
        self.assertIn("include tests/test_layers.json", manifest)

    def test_release_workflow_runs_the_scope_runner(self) -> None:
        """Test release workflow runs the scope runner."""
        workflow = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
        self.assertIn("tools/sdist_scope.py --sdist dist/*.tar.gz", workflow)

    def test_clean_env_drops_pythonpath_and_sets_tmpdir(self) -> None:
        """Test clean env drops pythonpath and sets tmpdir."""
        import os

        with patch.dict(
            os.environ,
            {
                "PYTHONPATH": "/checkout",
                "https_proxy": "http://proxy.invalid:3128",
                "PIP_CACHE_DIR": "/package-cache",
            },
        ):
            env = scope._clean_env(Path("/work/tmp"))
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PYTHONHOME", env)
        # TMPDIR carries the directory's own path string — platform
        # spelling, not a POSIX literal (RR-18 follow-up).
        self.assertEqual(env["TMPDIR"], str(Path("/work/tmp")))
        # The host's egress configuration is not checkout state: it
        # passes through, or the hashed installs cannot reach an index.
        self.assertEqual(env["https_proxy"], "http://proxy.invalid:3128")
        self.assertEqual(env["PIP_CACHE_DIR"], "/package-cache")

    def test_scoped_failure_receipt_preserves_stage_without_raw_output(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "fixture.tar.gz"
            archive.write_bytes(b"fixture")
            receipt = root / "scope.json"
            scratch_dirs = []

            def failing_scope(_archive, _source, scratch, _phase, *, expected_archive):
                self.assertEqual(expected_archive, scope._archive_identity(archive))
                scratch_dirs.append(scratch)
                self.assertTrue(scratch.is_dir())
                return scope._run(["pip"], cwd=root, env={}, label="install dev-hf lock")

            result = subprocess.CompletedProcess(
                [], 1, b"", b"[Errno 28] No space left on device: private output path"
            )
            with (
                patch.object(scope, "run_scope", failing_scope),
                patch.object(scope.subprocess, "run", return_value=result),
                redirect_stderr(io.StringIO()),
            ):
                code = scope.main(["--sdist", str(archive), "--result-json", str(receipt)])
            self.assertEqual(code, 1)
            self.assertEqual(len(scratch_dirs), 1)
            self.assertFalse(scratch_dirs[0].exists())
            raw = receipt.read_bytes()
            self.assertNotIn(b"private output path", raw)
            record = json.loads(raw)
            self.assertEqual(record["result"], "failed")
            self.assertEqual(record["artifact"]["name"], archive.name)
            self.assertEqual(
                record["failure"],
                {
                    "stage": "install dev-hf lock",
                    "reason": "subprocess reported insufficient disk space",
                },
            )
            self.assertIsNone(
                scope.failure_details(
                    {"stage": "install dev-hf lock", "reason": "private output path"}
                )
            )

    def test_failed_scope_retains_bounded_local_test_output(self) -> None:
        """Keep pytest failures available inside an explicitly retained workspace."""
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            log = root / "sdist-run-failure.log"
            marker = b"private local fixture detail"
            result = subprocess.CompletedProcess(
                [], 1, b"discard earlier" + b"x" * 65536 + marker, b""
            )
            with (
                patch.object(scope.subprocess, "run", return_value=result),
                self.assertRaises(scope.ScopeFailure) as caught,
            ):
                scope._run(["pytest"], cwd=root, env={}, label="sdist-only run", failure_output=log)
            self.assertEqual(caught.exception.reason, "subprocess failed")
            self.assertNotIn(marker.decode(), str(caught.exception))
            raw = log.read_bytes()
            self.assertIn(marker, raw)
            self.assertNotIn(b"discard earlier", raw)
            self.assertLess(len(raw), 66 * 1024)

    def test_scope_receipt_refuses_archive_removed_or_changed_during_run(self) -> None:
        for remove in (False, True):
            with self.subTest(remove=remove), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                archive = root / "fixture.tar.gz"
                archive.write_bytes(b"original")
                original = scope._archive_identity(archive)
                receipt = root / "scope.json"

                def changed_scope(path, *_args, remove=remove, original=original, expected_archive):
                    self.assertEqual(expected_archive, original)
                    if remove:
                        path.unlink()
                    else:
                        path.write_bytes(b"replacement")
                    return ["run: green"]

                with (
                    patch.object(scope, "run_scope", changed_scope),
                    redirect_stderr(io.StringIO()),
                ):
                    code = scope.main(
                        ["--sdist", str(archive), "--work", work, "--result-json", str(receipt)]
                    )
                self.assertEqual(code, 1)
                record = json.loads(receipt.read_bytes())
                self.assertEqual(record["result"], "failed")
                self.assertEqual(record["artifact"], original)
                self.assertEqual(record["failure"]["stage"], "read source archive")


if __name__ == "__main__":
    unittest.main()
