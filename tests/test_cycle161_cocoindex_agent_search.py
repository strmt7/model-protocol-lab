"""External index mirror and freshness contracts, with no package or network.

Adapted from strmt7/FlitzZip tools/test_cocoindex_agent_search.py (MIT).
"""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.cocoindex_agent_search import (
    CONFIG_DIGEST,
    PROJECT_SETTINGS,
    ROOT,
    SETTINGS,
    _runtime_identity,
    _validated_hits,
    _venv_python,
    ccc_path,
    home,
    index,
    install,
    paths,
    prepare_mirror,
    search,
    source_digest,
    tracked_files,
)


def _fake_installation(base: Path, repo: Path) -> Path:
    """Create the executable and receipt expected by a mocked tool runtime."""
    venv = paths(base, repo)[0]
    command = ccc_path(venv)
    command.parent.mkdir(parents=True, exist_ok=True)
    command.write_text("fake executable", encoding="utf-8")
    _venv_python(venv).write_text("fake interpreter", encoding="utf-8")
    (venv / "install-receipt.json").write_text(json.dumps(_runtime_identity()), encoding="utf-8")
    return venv


class CocoIndexAgentSearchTests(unittest.TestCase):
    """Coco index agent search tests."""

    def test_successful_search_records_real_use_without_query_text(self):
        """Purpose: Prove routing receipt semantics.
        Inputs: fresh source/real wrapper/mock package.
        Outputs: deduplicated use record.
        """
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source.py"
            source.write_text("pass\n", encoding="utf-8")
            entries = [("source.py", source)]
            digest = source_digest(entries)
            _fake_installation(base, base)
            mirror = paths(base, base)[1]
            marker = base / "active" / (mirror.name + ".json")
            marker.parent.mkdir()
            marker.write_text(
                json.dumps(
                    {
                        "source_digest": digest,
                        "config_digest": CONFIG_DIGEST,
                        "cocoindex_code": "0.2.44",
                        "schema": 3,
                        "runtime": _runtime_identity(),
                        "files": 1,
                    }
                ),
                encoding="utf-8",
            )
            hit = {
                "file_path": "source.py",
                "start_line": 1,
                "end_line": 1,
                "score": 0.9,
                "content": "pass",
            }
            result = subprocess.CompletedProcess(
                [], 0, stdout=json.dumps({"success": True, "results": [hit, hit]})
            )
            query = "private conceptual question"
            with (
                patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                patch("tools.cocoindex_agent_search._run", return_value=result),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                search(base, query, 5, repo=base)
            self.assertIn("results=1", output.getvalue())
            receipt = marker.with_name(mirror.name + ".usage.json").read_text()
            self.assertNotIn(query, receipt)
            self.assertEqual(json.loads(receipt)["source_digest"], digest)
            self.assertEqual(json.loads(receipt)["hit_count"], 1)
            self.assertEqual(json.loads(receipt)["runtime"], _runtime_identity())
            source.write_text("changed\n", encoding="utf-8")
            original = receipt
            with (
                patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                self.assertRaisesRegex(RuntimeError, "index is stale"),
            ):
                search(base, query, 5, repo=base)
            self.assertEqual(marker.with_name(mirror.name + ".usage.json").read_text(), original)

    def test_source_changed_during_search_cannot_record_current_use(self):
        """Purpose: Close the search freshness race.
        Inputs: source mutation during the package call.
        Outputs: explicit failure without a new receipt.
        """
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source.py"
            source.write_text("pass\n", encoding="utf-8")
            entries = [("source.py", source)]
            _fake_installation(base, base)
            mirror = paths(base, base)[1]
            marker = base / "active" / (mirror.name + ".json")
            marker.parent.mkdir()
            marker.write_text(
                json.dumps(
                    {
                        "source_digest": source_digest(entries),
                        "config_digest": CONFIG_DIGEST,
                        "cocoindex_code": "0.2.44",
                        "schema": 3,
                        "runtime": _runtime_identity(),
                        "files": 1,
                    }
                ),
                encoding="utf-8",
            )

            def mutate_source(*args, **kwargs):
                """Purpose: Inject source drift
                Inputs: package argv
                Outputs: successful stale search data.
                """
                source.write_text("changed\n", encoding="utf-8")
                return subprocess.CompletedProcess(
                    [], 0, stdout=json.dumps({"success": True, "results": []})
                )

            with (
                patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                patch("tools.cocoindex_agent_search._run", side_effect=mutate_source),
                self.assertRaisesRegex(RuntimeError, "source changed during semantic search"),
            ):
                search(base, "conceptual question", 5, repo=base)
            self.assertFalse(marker.with_name(mirror.name + ".usage.json").exists())

    def test_home_requires_absolute_override(self):
        """Test home requires absolute override."""
        with (
            patch.dict("os.environ", {"AGENT_CODE_HOME": "relative"}),
            self.assertRaisesRegex(ValueError, "absolute"),
        ):
            home()

    def test_home_rejects_checkout_state(self):
        """Test home rejects checkout state."""
        with (
            patch.dict("os.environ", {"AGENT_CODE_HOME": str(ROOT / "index-state")}),
            self.assertRaisesRegex(ValueError, "outside the checkout"),
        ):
            home()

    def test_mirror_copies_exact_bytes_and_prunes_stale_generated_file(self):
        """Test mirror copies exact bytes and prunes stale generated file."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.py"
            source.write_bytes(b"print('safe')\n")
            mirror = root / "index-mirror"
            mirror.mkdir()
            stale = mirror / "stale.py"
            stale.write_text("old", encoding="utf-8")
            entries = [("nested/source.py", source)]
            prepare_mirror(mirror, entries)
            self.assertEqual((mirror / "nested/source.py").read_bytes(), source.read_bytes())
            self.assertFalse(stale.exists())
            first = source_digest(entries)
            source.write_bytes(b"print('changed')\n")
            self.assertNotEqual(first, source_digest(entries))
            prepare_mirror(mirror, entries)
            self.assertEqual((mirror / "nested/source.py").read_bytes(), source.read_bytes())

    def test_search_rejects_missing_index_without_starting_package(self):
        """Test search rejects missing index without starting package."""
        with (
            tempfile.TemporaryDirectory() as temp,
            self.assertRaisesRegex(RuntimeError, "no active index"),
        ):
            search(Path(temp), "training labels", 5, repo=Path(temp))

    def test_search_rejects_unreliable_wildcard_filter(self):
        """Test search rejects unreliable wildcard filter."""
        with (
            tempfile.TemporaryDirectory() as temp,
            self.assertRaisesRegex(ValueError, "wildcard path filters"),
        ):
            search(Path(temp), "training labels", 5, repo=Path(temp), path="model_protocol_lab/*")

    def test_search_rejects_stale_source_before_package_call(self):
        """Test search rejects stale source before package call."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source.py"
            source.write_text("pass\n", encoding="utf-8")
            mirror = paths(base, base)[1]
            marker = base / "active" / (mirror.name + ".json")
            marker.parent.mkdir()
            marker.write_text(
                json.dumps({"source_digest": "incorrect", "cocoindex_code": "0.2.44"}),
                encoding="utf-8",
            )
            with (
                patch(
                    "tools.cocoindex_agent_search.tracked_files",
                    return_value=[("source.py", source)],
                ),
                self.assertRaisesRegex(RuntimeError, "index is stale"),
            ):
                search(base, "training labels", 5, repo=base)

    def test_mirror_paths_are_per_repository(self):
        """Test mirror paths are per repository."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            self.assertNotEqual(paths(base, base / "a")[1], paths(base, base / "b")[1])

    def test_tracked_files_rejects_escape_and_real_env(self):
        """Test tracked files rejects escape and real env."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for unsafe in (b"../outside\0", b".env\0", b"secrets/key.txt\0", b"tls/private.pem\0"):
                with (
                    self.subTest(unsafe=unsafe),
                    patch("tools.cocoindex_agent_search.subprocess.run") as run,
                    self.assertRaises(ValueError),
                ):
                    run.return_value.stdout = unsafe
                    tracked_files(root)


class CocoIndexIndexSettingsTests(unittest.TestCase):
    """First-run bootstrap contracts for index() settings handling.

    Census section 5 adjudication: the project-settings guard refused
    the absent case (previous is None) as if the file had changed, so
    the documented install -> index flow was unreachable from a fresh
    state. These tests pin the resolved semantics: absent bootstraps
    from the pinned constants, identical indexes, changed refuses.
    """

    def _fresh_state(self, temp: str) -> tuple[Path, Path, Path, Path]:
        """Build a fresh base/repo pair with a fake installed ccc.

        Returns (base, global_settings, project_settings, marker).
        """
        base = Path(temp)
        source = base / "source.py"
        source.write_text("pass\n", encoding="utf-8")
        venv, mirror, config, _runtime = paths(base, base)
        self.assertEqual(_fake_installation(base, base), venv)
        global_settings = config / "global_settings.yml"
        project_settings = mirror / ".cocoindex_code" / "settings.yml"
        marker = base / "active" / (mirror.name + ".json")
        return base, global_settings, project_settings, marker

    def _index_with_mocks(self, base: Path, run) -> None:
        source = base / "source.py"
        entries = [("source.py", source)]
        with (
            patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
            patch("tools.cocoindex_agent_search._run", run),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            index(base, repo=base)

    @staticmethod
    def _ok_run(calls: list) -> object:
        def run(args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(
                args,
                0,
                stdout="Index stats:\n  Files:  1\nIndexing: 1 files listed | 1 added, "
                "0 deleted, 0 reprocessed, 0 unchanged, error: 0",
            )

        return run

    def test_index_bootstraps_absent_settings_and_indexes(self):
        """Purpose: Pin the first-run fix (census section 5.2 case 1).
        Inputs: fresh state, neither settings file present.
        Outputs: both files written from the pinned constants, ccc
        index invoked once, marker bound to CONFIG_DIGEST.
        Mutant killer: reverting the guard to `previous !=
        PROJECT_SETTINGS` makes index() raise here.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, global_settings, project_settings, marker = self._fresh_state(temp)
            calls: list = []
            self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(project_settings.read_text(encoding="utf-8"), PROJECT_SETTINGS)
            self.assertEqual(global_settings.read_text(encoding="utf-8"), SETTINGS)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1], "index")
            self.assertEqual(json.loads(marker.read_text())["config_digest"], CONFIG_DIGEST)
            self.assertEqual(json.loads(marker.read_text())["runtime"], _runtime_identity())
            self.assertEqual(json.loads(marker.read_text())["schema"], 3)

    def test_index_accepts_identical_project_settings(self):
        """Purpose: Regression-pin the pre-fix working path (case 2).
        Inputs: project settings pre-written byte-identical.
        Outputs: index succeeds; file content unchanged.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, _global, project_settings, marker = self._fresh_state(temp)
            project_settings.parent.mkdir(parents=True)
            project_settings.write_text(PROJECT_SETTINGS, encoding="utf-8")
            calls: list = []
            self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(project_settings.read_text(encoding="utf-8"), PROJECT_SETTINGS)
            self.assertEqual(len(calls), 1)
            self.assertTrue(marker.exists())

    def test_index_refuses_changed_project_settings(self):
        """Purpose: Pin the drift refusal the guard exists for (case 3).
        Inputs: project settings present with one extra byte.
        Outputs: RuntimeError, ccc never invoked, bytes unmodified,
        no marker written.
        Mutant killer: dropping the refusal makes index() proceed.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, _global, project_settings, marker = self._fresh_state(temp)
            project_settings.parent.mkdir(parents=True)
            drifted = PROJECT_SETTINGS + "x"
            project_settings.write_text(drifted, encoding="utf-8")
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "project settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])
            self.assertEqual(project_settings.read_text(encoding="utf-8"), drifted)
            self.assertFalse(marker.exists())

    def test_index_refuses_changed_global_settings(self):
        """Purpose: Pin the sibling global guard's refusal (case 4).
        Inputs: global settings present with one extra byte.
        Outputs: RuntimeError, ccc never invoked.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, global_settings, _project, _marker = self._fresh_state(temp)
            global_settings.parent.mkdir(parents=True)
            global_settings.write_text(SETTINGS + "x", encoding="utf-8")
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "CocoIndex settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])

    def test_index_refuses_non_utf8_project_settings(self):
        """Purpose: Pin the corrupt-state refusal (wave-15 BH15-5).
        Inputs: project settings present but not valid UTF-8
        (an interrupted write's residue).
        Outputs: the guard's fixed RuntimeError refusal, ccc never
        invoked, the corrupt bytes unmodified, no marker written —
        never a raw UnicodeDecodeError.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, _global, project_settings, marker = self._fresh_state(temp)
            project_settings.parent.mkdir(parents=True)
            corrupt = b"\xff\xfe\x00bad utf8 \xc3\x28"
            project_settings.write_bytes(corrupt)
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "project settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])
            self.assertEqual(project_settings.read_bytes(), corrupt)
            self.assertFalse(marker.exists())

    def test_index_refuses_non_utf8_global_settings(self):
        """Purpose: Pin the sibling guard's corrupt-state refusal.
        Inputs: global settings present but not valid UTF-8.
        Outputs: the fixed RuntimeError refusal, ccc never invoked.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, global_settings, _project, _marker = self._fresh_state(temp)
            global_settings.parent.mkdir(parents=True)
            corrupt = b"\xff\xfe\x00bad utf8 \xc3\x28"
            global_settings.write_bytes(corrupt)
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "CocoIndex settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])
            self.assertEqual(global_settings.read_bytes(), corrupt)

    def test_index_refuses_project_settings_directory(self):
        """Purpose: Pin the directory-in-place refusal (BH15-5).
        Inputs: the project settings path is a directory.
        Outputs: the fixed RuntimeError refusal, never a raw
        IsADirectoryError; the directory is left in place.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, _global, project_settings, _marker = self._fresh_state(temp)
            project_settings.mkdir(parents=True)
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "project settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])
            self.assertTrue(project_settings.is_dir())

    def test_index_refuses_global_settings_directory(self):
        """Purpose: Pin the sibling guard's directory refusal.
        Inputs: the global settings path is a directory.
        Outputs: the fixed RuntimeError refusal, ccc never invoked.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, global_settings, _project, _marker = self._fresh_state(temp)
            global_settings.mkdir(parents=True)
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "CocoIndex settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])
            self.assertTrue(global_settings.is_dir())

    def test_index_refuses_truncated_multibyte_project_settings(self):
        """Purpose: Pin the truncated-write refusal (BH15-5).
        Inputs: project settings are the pinned text plus a
        multibyte character cut in half — valid prefix, invalid
        UTF-8 tail.
        Outputs: the fixed RuntimeError refusal, bytes unmodified.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, _global, project_settings, _marker = self._fresh_state(temp)
            project_settings.parent.mkdir(parents=True)
            truncated = (PROJECT_SETTINGS + "é").encode("utf-8")[:-1]
            project_settings.write_bytes(truncated)
            calls: list = []
            with self.assertRaisesRegex(RuntimeError, "project settings changed"):
                self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(calls, [])
            self.assertEqual(project_settings.read_bytes(), truncated)

    def test_index_bootstrapped_state_is_a_fixed_point(self):
        """Purpose: Pin idempotence of the bootstrapped state (case 5).
        Inputs: fresh state.
        Outputs: two consecutive index() runs both succeed.
        """
        with tempfile.TemporaryDirectory() as temp:
            base, _global, _project, marker = self._fresh_state(temp)
            calls: list = []
            self._index_with_mocks(base, self._ok_run(calls))
            self._index_with_mocks(base, self._ok_run(calls))
            self.assertEqual(len(calls), 2)
            self.assertTrue(marker.exists())


if __name__ == "__main__":
    unittest.main()


class CocoIndexRuntimeIdentityTests(unittest.TestCase):
    """Bind installations, indexes and receipts to the complete native lock."""

    def test_runtime_paths_follow_lock_and_abi(self):
        """Canonical newlines reuse paths; a lock or ABI change isolates all state."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            lock = base / "lock.txt"
            lock.write_bytes(b"sample==1\n")
            with patch("tools.cocoindex_agent_search.LOCK", lock):
                identity = _runtime_identity()
                first = paths(base, base)
                lock.write_bytes(b"sample==1\r\n")
                self.assertEqual(paths(base, base), first)
                lock.write_bytes(b"sample==2\n")
                self.assertTrue(all(a != b for a, b in zip(first, paths(base, base), strict=True)))
                with patch(
                    "tools.cocoindex_agent_search._runtime_identity",
                    return_value={**identity, "python_abi": "different-abi"},
                ):
                    self.assertTrue(
                        all(a != b for a, b in zip(first, paths(base, base), strict=True))
                    )

    def test_install_requires_hash_install_before_reuse(self):
        """A command without a receipt is not an installed locked environment."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            venv = _fake_installation(base, ROOT)
            receipt = venv / "install-receipt.json"
            receipt.unlink()
            calls = []

            def run(args, **_kwargs):
                calls.append(args)
                return subprocess.CompletedProcess(
                    args, 0, stdout="0.2.44" if args[-1] == "version" else ""
                )

            with (
                patch("tools.cocoindex_agent_search.shutil.which", return_value=None),
                patch("tools.cocoindex_agent_search._run", side_effect=run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                install(base)
                self.assertEqual(json.loads(receipt.read_text()), _runtime_identity())
                self.assertEqual(sum("--require-hashes" in args for args in calls), 1)
                self.assertTrue(any(args[-2:] == ["pip", "check"] for args in calls))
                calls.clear()
                install(base)
                self.assertEqual(len(calls), 2)
                self.assertFalse(any("--require-hashes" in args for args in calls))

    def test_install_refuses_changed_receipt(self):
        """A mismatched receipt does not authorize reuse or repair."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            venv = _fake_installation(base, ROOT)
            receipt = venv / "install-receipt.json"
            receipt.write_text("{}", encoding="utf-8")
            with (
                patch("tools.cocoindex_agent_search._run") as run,
                self.assertRaisesRegex(RuntimeError, "install receipt changed"),
            ):
                install(base)
            run.assert_not_called()
            self.assertEqual(receipt.read_text(), "{}")

    def test_index_rejects_lock_change_during_execution(self):
        """A changed lock cannot receive a fresh marker from an old index run."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            lock, source = base / "lock.txt", base / "source.py"
            lock.write_text("sample==1\n", encoding="utf-8")
            source.write_text("pass\n", encoding="utf-8")
            entries = [("source.py", source)]
            with patch("tools.cocoindex_agent_search.LOCK", lock):
                _fake_installation(base, base)
                old_marker = base / "active" / (paths(base, base)[1].name + ".json")

                def run(args, **_kwargs):
                    lock.write_text("sample==2\n", encoding="utf-8")
                    return subprocess.CompletedProcess(
                        args,
                        0,
                        stdout="Index stats:\n  Files:  1\nIndexing: 1 files listed | 1 added, "
                        "0 deleted, 0 reprocessed, 0 unchanged, error: 0",
                    )

                with (
                    patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                    patch("tools.cocoindex_agent_search._run", side_effect=run),
                    self.assertRaisesRegex(RuntimeError, "runtime changed during indexing"),
                ):
                    index(base, repo=base)
                self.assertFalse(old_marker.exists())
                self.assertFalse((base / "active" / (paths(base, base)[1].name + ".json")).exists())

    def test_search_rejects_lock_change_during_execution(self):
        """Old-runtime results cannot establish successful new-lock routing."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            lock, source = base / "lock.txt", base / "source.py"
            lock.write_text("sample==1\n", encoding="utf-8")
            source.write_text("pass\n", encoding="utf-8")
            entries = [("source.py", source)]
            with patch("tools.cocoindex_agent_search.LOCK", lock):
                _fake_installation(base, base)
                mirror = paths(base, base)[1]
                marker = base / "active" / (mirror.name + ".json")
                marker.parent.mkdir()
                marker.write_text(
                    json.dumps(
                        {
                            "schema": 3,
                            "source_digest": source_digest(entries),
                            "config_digest": CONFIG_DIGEST,
                            "cocoindex_code": "0.2.44",
                            "runtime": _runtime_identity(),
                            "files": 1,
                        }
                    ),
                    encoding="utf-8",
                )

                def run(args, **_kwargs):
                    lock.write_text("sample==2\n", encoding="utf-8")
                    return subprocess.CompletedProcess(
                        args, 0, stdout='{"success":true,"results":[]}'
                    )

                with (
                    patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                    patch("tools.cocoindex_agent_search._run", side_effect=run),
                    self.assertRaisesRegex(
                        RuntimeError, "installation changed during semantic search"
                    ),
                ):
                    search(base, "ordinary question", 5, repo=base)
                self.assertFalse(marker.with_name(mirror.name + ".usage.json").exists())

    def test_install_rejects_lock_change_before_receipt(self):
        """An install started under a changed lock cannot claim either identity."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            lock = base / "lock.txt"
            lock.write_text("sample==1\n", encoding="utf-8")
            with patch("tools.cocoindex_agent_search.LOCK", lock):
                venv = _fake_installation(base, ROOT)
                receipt = venv / "install-receipt.json"
                receipt.unlink()

                def run(args, **_kwargs):
                    if "--require-hashes" in args:
                        lock.write_text("sample==2\n", encoding="utf-8")
                    return subprocess.CompletedProcess(
                        args, 0, stdout="0.2.44" if args[-1] == "version" else ""
                    )

                with (
                    patch("tools.cocoindex_agent_search.shutil.which", return_value=None),
                    patch("tools.cocoindex_agent_search._run", side_effect=run),
                    self.assertRaisesRegex(RuntimeError, "lock changed during installation"),
                ):
                    install(base)
                self.assertFalse(receipt.exists())
                self.assertFalse((paths(base)[0] / "install-receipt.json").exists())

    def test_search_refuses_source_only_marker(self):
        """A legacy source-only receipt cannot admit a runtime-bound search."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source.py"
            source.write_text("pass\n", encoding="utf-8")
            entries = [("source.py", source)]
            _fake_installation(base, base)
            mirror = paths(base, base)[1]
            marker = base / "active" / (mirror.name + ".json")
            marker.parent.mkdir()
            marker.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "source_digest": source_digest(entries),
                        "config_digest": CONFIG_DIGEST,
                        "cocoindex_code": "0.2.44",
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                patch("tools.cocoindex_agent_search._run") as run,
                self.assertRaisesRegex(RuntimeError, "index is stale"),
            ):
                search(base, "ordinary question", 5, repo=base)
            run.assert_not_called()


class CocoIndexSearchResultTests(unittest.TestCase):
    """Reject malformed local-tool replies before recording a search receipt."""

    @staticmethod
    def _hit(**changes):
        return {
            "file_path": "source.py",
            "start_line": 1,
            "end_line": 2,
            "score": 0.75,
            "content": "ordinary source text",
            **changes,
        }

    def test_bounded_result_schema(self):
        """Only finite, canonical, indexed-file results can become routing hints."""
        hit = self._hit()
        invalid = [
            "not json",
            "[]",
            json.dumps({"success": 1, "results": [hit]}),
            json.dumps({"success": True}),
            json.dumps({"success": True, "results": [hit] * 21}),
        ]
        for changes in (
            {"file_path": "not-indexed.py"},
            {"start_line": True},
            {"start_line": 3, "end_line": 2},
            {"score": float("nan")},
            {"score": 10**400},
            {"content": 1},
        ):
            invalid.append(json.dumps({"success": True, "results": [self._hit(**changes)]}))
        for output in invalid:
            with self.subTest(output_kind=type(output).__name__), self.assertRaises(RuntimeError):
                _validated_hits(
                    output, {"source.py": ("ordinary source text", "second line")}, 20, 5
                )

    def test_distinct_results_and_safe_operator_preview(self):
        """Preserve ranking and exact paths while bounding the displayed excerpt."""
        long_line = "ordinary " + "x" * 300
        hit = self._hit(content=long_line + "\nsecond line")
        output = json.dumps({"success": True, "results": [hit, hit]})
        rows = _validated_hits(output, {"source.py": (long_line, "second line")}, 20, 5)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:4], ("source.py", 1, 2, 0.75))
        self.assertEqual(len(rows[0][4]), 160)
        self.assertTrue(rows[0][4].startswith("ordinary x"))
        self.assertNotIn("\x00", rows[0][4])
        self.assertNotIn("\n", rows[0][4])

    def test_invalid_response_creates_no_usage_receipt(self):
        """A tool response outside the indexed source set is not successful routing."""
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source.py"
            source.write_text("pass\n", encoding="utf-8")
            entries = [("source.py", source)]
            _fake_installation(base, base)
            mirror = paths(base, base)[1]
            marker = base / "active" / (mirror.name + ".json")
            marker.parent.mkdir()
            marker.write_text(
                json.dumps(
                    {
                        "schema": 3,
                        "source_digest": source_digest(entries),
                        "config_digest": CONFIG_DIGEST,
                        "cocoindex_code": "0.2.44",
                        "runtime": _runtime_identity(),
                        "files": 1,
                    }
                ),
                encoding="utf-8",
            )
            response = subprocess.CompletedProcess(
                [],
                0,
                stdout=json.dumps(
                    {"success": True, "results": [self._hit(file_path="not-indexed.py")]}
                ),
            )
            with (
                patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                patch("tools.cocoindex_agent_search._run", return_value=response),
                self.assertRaisesRegex(RuntimeError, "invalid CocoIndex search result"),
            ):
                search(base, "ordinary question", 5, repo=base)
            self.assertFalse(marker.with_name(mirror.name + ".usage.json").exists())
            with (
                patch("tools.cocoindex_agent_search.tracked_files", return_value=entries),
                patch("tools.cocoindex_agent_search._run") as run,
                self.assertRaisesRegex(ValueError, "not an indexed repository source"),
            ):
                search(base, "ordinary question", 5, repo=base, path="missing.py")
            run.assert_not_called()
