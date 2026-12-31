"""Wave-25 egress repairs (BH25-14/15/16/20/28/29/30/31/36).

One credential/opt-out discipline across every child-env builder:
ambient credentials (including case variants and generic
``*_TOKEN``/``*_API_KEY``/``*_SECRET`` names) and ambient redirect
variables (hub endpoint/cache/token-path, Playwright download host,
ccc daemon-supervision) never reach a child; the eight proven
opt-outs are forced, never inherited. Foreign-code children (sdist
tests, foreign sdist rebuild, smoke/catalog) get an allowlist with
an isolated HOME so no token file is reachable. The vLLM pins are
applied before transformers/hub import, and a hub already imported
online fails closed. The ccc daemon is bound to the wrapper env by
a fingerprint; the model snapshot check covers the full file set
via ``refs/main``; the crawl receipt binds platform + all three
revisions and requires non-empty browser dirs.

No network: env-shape, filesystem-shape and fake-module pins only.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model_protocol_lab import render_worker, servingbackends  # noqa: E402
from tools import (  # noqa: E402  # noqa: E402
    artifact_manifest,
    artifact_smoke,
    coverage_gate,
    local_ci,
    release_build,
    sdist_scope,  # noqa: E402
)
from tools import cocoindex_agent_search as cocoindex  # noqa: E402
from tools import crawl4ai_tool as crawl4ai  # noqa: E402

OPT_OUTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag
    "DO_NOT_TRACK": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
}

CREDENTIALS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HF_OIDC_RESOURCE",
    "HF_OIDC_ID_TOKEN",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "DEEPSOURCE_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "COHERE_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_URL",
    "SOME_VENDOR_TOKEN",
    "SOME_VENDOR_API_KEY",
    "SOME_VENDOR_SECRET",
    "hf_token",
    "Hf_Token",
)

REDIRECTS = (
    "HF_ENDPOINT",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_ASSETS_CACHE",
    "HUGGINGFACE_CO_STAGING",
    "HF_TOKEN_PATH",
    "TRANSFORMERS_CACHE",
    "PLAYWRIGHT_DOWNLOAD_HOST",
    "COCOINDEX_CODE_DAEMON_SUPERVISED",
)

HOSTILE = {
    **dict.fromkeys(CREDENTIALS + REDIRECTS, "sentinel"),
    **dict.fromkeys(OPT_OUTS, "0"),
    "LITELLM_LOCAL_MODEL_COST_MAP": "1",
    "LITELLM_TELEMETRY": "True",
    "hf_hub_offline": "0",
    "HOME": "/sentinel-home",
    "MPL_EGRESS_SENTINEL": "keep-me",
}


def assert_hardened(case: unittest.TestCase, env: dict[str, str], *, offline: bool = True) -> None:
    """The shared discipline, as one discriminating checker."""
    for name in CREDENTIALS + REDIRECTS:
        case.assertNotIn(name, env, name)
    case.assertNotIn("hf_hub_offline", env)
    for name, value in OPT_OUTS.items():
        if not offline and name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            case.assertNotIn(name, env, name)
        else:
            case.assertEqual(env.get(name), value, name)


class BuilderDisciplineTests(unittest.TestCase):
    """BH25-14/20/30/36: every builder, one discipline."""

    def test_all_builders_scrub_and_force(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, HOSTILE):
                envs = {
                    "crawl": crawl4ai.tool_environment(root),
                    "local_ci": local_ci._environment(root / "src", root / "work"),
                    "render": render_worker._worker_environment(),
                    "coverage_git": coverage_gate.git_env(),
                    "ccc_uncached": cocoindex._environment(root, root / "c", root / "r"),
                }
            for name, env in envs.items():
                with self.subTest(builder=name):
                    assert_hardened(self, env, offline=name != "ccc_uncached")

    def test_ccc_cached_forces_both_offline_spellings(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _seed_snapshot(root)
            with patch.dict(os.environ, HOSTILE):
                env = cocoindex._environment(root, root / "c", root / "r")
            assert_hardened(self, env)
            self.assertEqual(env["HF_HOME"], str(root / "hf-cache"))

    def test_sdist_and_smoke_allowlist_isolated_home(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, HOSTILE):
                sdist_env = sdist_scope._clean_env(root)
                smoke_env = artifact_smoke.smoke_env()
            for env in (sdist_env, smoke_env):
                assert_hardened(self, env)
                self.assertNotEqual(env.get("HOME"), "/sentinel-home")
                self.assertNotIn("MPL_EGRESS_SENTINEL", env)

    def test_build_children_allowlisted(self) -> None:
        """BH25-16: foreign sdist build code gets no ambient env."""
        captured: dict[str, dict[str, str]] = {}

        def fake_run(args: object, **kwargs: object) -> object:
            captured["env"] = kwargs["env"]  # type: ignore[assignment]
            return types.SimpleNamespace(returncode=0)

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                patch.dict(os.environ, HOSTILE),
                patch.object(artifact_manifest.subprocess, "run", side_effect=fake_run),
                self.assertRaises(artifact_manifest.ManifestFailure),
            ):
                artifact_manifest._build_wheel(root, root, 0)
            assert_hardened(self, captured["env"])
            self.assertNotEqual(captured["env"].get("HOME"), "/sentinel-home")
            self.assertEqual(captured["env"]["SOURCE_DATE_EPOCH"], "0")
            env = release_build._build_env(root, 0)
            assert_hardened(self, env)
            self.assertNotEqual(env.get("HOME"), "/sentinel-home")

    def test_ccc_git_children_get_scrubbed_env(self) -> None:
        """BH25-36: the two INHERIT sites now pass an explicit env."""
        seen: list[dict[str, str] | None] = []

        def spy(*args: object, **kwargs: object) -> object:
            seen.append(kwargs.get("env"))  # type: ignore[arg-type]
            return types.SimpleNamespace(stdout=b"")

        with patch.dict(os.environ, HOSTILE), patch.object(cocoindex.subprocess, "run", spy):
            cocoindex.tracked_files(REPO_ROOT)
        self.assertTrue(seen)
        for env in seen:
            self.assertIsInstance(env, dict)
            assert_hardened(self, env)  # type: ignore[arg-type]

    def test_mutant_retained_token_is_rejected_by_checker(self) -> None:
        """Named mutant: a builder retaining HF_TOKEN must fail."""
        mutant = {**OPT_OUTS, "HF_TOKEN": "sentinel"}  # nosec B105 -- test sentinel
        with self.assertRaises(AssertionError):
            assert_hardened(self, mutant)

    def test_mutant_disabling_optout_is_rejected_by_checker(self) -> None:
        """Named mutant: inheriting HF_HUB_OFFLINE=0 must fail."""
        mutant = {**OPT_OUTS, "HF_HUB_OFFLINE": "0"}
        with self.assertRaises(AssertionError):
            assert_hardened(self, mutant)


SNAPSHOT_FILES = (
    "config.json",
    "modules.json",
    "model.safetensors",
    "tokenizer.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "tokenizer_config.json",
    "vocab.txt",
    "special_tokens_map.json",
    "README.md",
    "1_Pooling/config.json",
)


def _seed_snapshot(
    base: Path, *, files: tuple[str, ...] = SNAPSHOT_FILES, ref: str | None = "abc"
) -> Path:
    hub = base / "hf-cache" / "hub" / f"models--{cocoindex.MODEL.replace('/', '--')}"
    snapshot = hub / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    for name in files:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        # BH26-28: content is validated, so seed loadable shapes:
        # parseable JSON and a safetensors header with in-file offsets.
        if name.endswith(".json"):
            target.write_text("{}", encoding="utf-8")
        elif name == "model.safetensors":
            header = json.dumps(
                {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
            ).encode("utf-8")
            target.write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0\0\0")
        else:
            target.write_text("x", encoding="utf-8")
    if ref is not None:
        (hub / "refs").mkdir(parents=True, exist_ok=True)
        (hub / "refs" / "main").write_text(ref, encoding="utf-8")
    return snapshot


class SnapshotTests(unittest.TestCase):
    """BH25-29: completeness is the full set, via refs/main, non-empty."""

    def test_complete_snapshot_via_refs_main_is_cached(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _seed_snapshot(root)
            self.assertTrue(cocoindex._model_snapshot_cached(root))

    def test_partial_empty_or_unreferenced_snapshot_is_not_cached(self) -> None:
        cases = [
            {"files": SNAPSHOT_FILES[:4]},
            {"ref": None},
            {"ref": "other"},
        ]
        for kwargs in cases:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                _seed_snapshot(root, **kwargs)  # type: ignore[arg-type]
                self.assertFalse(cocoindex._model_snapshot_cached(root), kwargs)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = _seed_snapshot(root)
            (snapshot / "model.safetensors").write_text("", encoding="utf-8")
            self.assertFalse(cocoindex._model_snapshot_cached(root))


class DaemonFingerprintTests(unittest.TestCase):
    """BH25-28: a pre-existing daemon socket without a matching
    wrapper-env fingerprint refuses; a wrapper-born daemon binds."""

    def test_foreign_daemon_socket_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)
            sock = socket.socket(socket.AF_UNIX)
            try:
                sock.bind(str(runtime / "daemon.sock"))
                env = {"HF_HUB_OFFLINE": "1"}
                with self.assertRaises(RuntimeError):
                    cocoindex._guard_daemon_env(runtime, env)
            finally:
                sock.close()

    def test_wrapper_born_daemon_binds_and_reuses(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = Path(temp)
            env = {"HF_HUB_OFFLINE": "1"}
            cocoindex._guard_daemon_env(runtime, env)  # no daemon: writes fp
            sock = socket.socket(socket.AF_UNIX)
            try:
                sock.bind(str(runtime / "daemon.sock"))
                cocoindex._record_daemon_env(runtime, env)
                cocoindex._guard_daemon_env(runtime, env)  # same env: reuse ok
                with self.assertRaises(RuntimeError):
                    cocoindex._guard_daemon_env(runtime, {"HF_HUB_OFFLINE": "0"})
            finally:
                sock.close()


class VllmPinTests(unittest.TestCase):
    """BH25-15: pins before hub import; token stripped; online hub refuses."""

    def test_pins_include_transformers_and_implicit_token(self) -> None:
        self.assertEqual(servingbackends._VLLM_ENV_PINS["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(servingbackends._VLLM_ENV_PINS["DO_NOT_TRACK"], "1")
        self.assertEqual(servingbackends._VLLM_ENV_PINS["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")

    def test_tokenizer_load_pins_before_transformers_import(self) -> None:
        seen: dict[str, str | None] = {}
        fake = types.ModuleType("transformers")

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, *args: object, **kwargs: object) -> object:
                seen.update({k: os.environ.get(k) for k in (*OPT_OUTS, "HF_TOKEN", "HF_ENDPOINT")})
                return object()

        fake.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, HOSTILE),
            patch.dict(sys.modules, {"transformers": fake}),
        ):
            sys.modules.pop("huggingface_hub.constants", None)
            servingbackends._load_hf_tokenizer(Path(temp))
        self.assertEqual(seen["HF_HUB_OFFLINE"], "1")
        self.assertEqual(seen["TRANSFORMERS_OFFLINE"], "1")
        self.assertIsNone(seen["HF_TOKEN"])
        self.assertIsNone(seen["HF_ENDPOINT"])

    def test_hub_already_imported_online_fails_closed(self) -> None:
        constants = types.ModuleType("huggingface_hub.constants")
        constants.HF_HUB_OFFLINE = False  # type: ignore[attr-defined]
        constants.HF_HUB_DISABLE_TELEMETRY = False  # type: ignore[attr-defined]
        constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = False  # type: ignore[attr-defined]
        constants.ENDPOINT = "https://endpoint.invalid"  # type: ignore[attr-defined]
        with (
            patch.dict(os.environ, HOSTILE),
            patch.dict(sys.modules, {"huggingface_hub.constants": constants}),
            self.assertRaises(servingbackends.StackUnavailableError),
        ):
            servingbackends._pin_vllm_environment()


class CrawlReceiptTests(unittest.TestCase):
    """BH25-31: empty dirs, platform, duplicates, overrides."""

    def _browsers(self, root: Path, *, fill: bool = True) -> dict[str, str]:
        for name in ("chromium-1200", "chromium_headless_shell-1201", "ffmpeg-1011"):
            directory = root / name
            directory.mkdir(parents=True)
            if fill:
                # BH26-28: payload floor is 512 KiB, not 1 byte.
                (directory / "binary").write_bytes(b"\0" * (600 * 1024))
        return {"PLAYWRIGHT_BROWSERS_PATH": str(root)}

    def test_empty_browser_dirs_do_not_count_as_present(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            env = self._browsers(Path(temp), fill=False)
            self.assertFalse(crawl4ai._browser_revisions_present(env, "1200", "1201", "1011"))
            env = self._browsers(Path(temp) / "full")
            self.assertTrue(crawl4ai._browser_revisions_present(env, "1200", "1201", "1011"))

    def test_receipt_platform_and_revisions_are_bound(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            python = root / "python"
            python.write_text("", encoding="utf-8")
            receipt = root / "install-receipt.json"
            env = self._browsers(root / "browsers")
            base = {
                "schema": 1,
                "version": crawl4ai.VERSION,
                "lock_sha256": "x",
                "platform": platform.system(),
                "chromium_revision": "1200",
                "chromium_headless_shell_revision": "1201",
                "ffmpeg_revision": "1011",
            }
            with (
                patch.object(crawl4ai, "verify_versions"),
                patch.object(
                    crawl4ai, "_pinned_chromium_revisions", return_value=("1200", "1201", "1011")
                ),
            ):
                receipt.write_text(json.dumps(base), encoding="utf-8")
                self.assertTrue(crawl4ai._can_reuse_install(receipt, python, "x", env))
                for broken in (
                    {**base, "platform": "Plan9"},
                    {k: v for k, v in base.items() if k != "ffmpeg_revision"},
                    {k: v for k, v in base.items() if k != "platform"},
                ):
                    receipt.write_text(json.dumps(broken), encoding="utf-8")
                    self.assertFalse(crawl4ai._can_reuse_install(receipt, python, "x", env))

    def test_revision_parsing_rejects_duplicates_and_leading_zeros(self) -> None:
        dup = json.dumps(
            {
                "browsers": [
                    {"name": "ffmpeg", "revision": "999"},
                    {"name": "ffmpeg", "revision": "1011"},
                ]
            }
        )
        with self.assertRaises(RuntimeError):
            crawl4ai._chromium_revision(dup, "ffmpeg")
        leading = json.dumps({"browsers": [{"name": "ffmpeg", "revision": "01011"}]})
        with self.assertRaises(RuntimeError):
            crawl4ai._chromium_revision(leading, "ffmpeg")
        with self.assertRaises(RuntimeError):
            crawl4ai._chromium_revision("warning: {}\n{}", "ffmpeg")

    def test_revision_override_for_platform_wins(self) -> None:
        doc = json.dumps(
            {
                "browsers": [
                    {
                        "name": "ffmpeg",
                        "revision": "1011",
                        "revisionOverrides": {"mac12": "1010", "mac12-arm64": "1010"},
                    }
                ]
            }
        )
        self.assertEqual(crawl4ai._chromium_revision(doc, "ffmpeg", platform_key="mac12"), "1010")
        self.assertEqual(crawl4ai._chromium_revision(doc, "ffmpeg", platform_key="linux"), "1011")


if __name__ == "__main__":
    unittest.main()
