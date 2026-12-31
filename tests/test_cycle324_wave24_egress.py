"""Wave-24 egress repairs (BH24-23, BH24-24, D24-3 leads).

BH24-23: the ccc embedding load HEAD-checks huggingface.co on every
cold daemon (idle timeout 1 minute), not only on first index;
``HF_HUB_OFFLINE=1`` proved 0 socket calls from cache. The wrapper
must force offline once a complete pinned-model snapshot is cached,
leave the first download possible before that, and disclose the
recurrence honestly.

BH24-24: ``local_ci._environment`` stripped GitHub/DeepSource tokens
but passed HF tokens and disabling opt-out values into dev-hf test
children; the render worker Popen had no ``env=`` at all. Both must
strip HF tokens and force the proven opt-out spellings. The same
credential strip closes the D24-3 residual-inheritance lead for the
cocoindex/crawl children, and the crawl reuse check must cover the
Playwright ffmpeg component it implicitly relies on.

No network, no litellm/hub import: env-shape and text pins only.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model_protocol_lab import render_worker  # noqa: E402
from tools import cocoindex_agent_search as cocoindex  # noqa: E402
from tools import crawl4ai_tool as crawl4ai  # noqa: E402
from tools import local_ci  # noqa: E402

HOSTILE = {
    "HF_TOKEN": "ambient-secret",
    "HUGGING_FACE_HUB_TOKEN": "ambient-secret-2",
    "GITHUB_TOKEN": "ambient-secret-3",
    "GH_TOKEN": "ambient-secret-4",
    "DEEPSOURCE_TOKEN": "ambient-secret-5",
    "OPENAI_API_KEY": "ambient-secret-6",
    "HF_HUB_OFFLINE": "0",
    "TRANSFORMERS_OFFLINE": "0",
    "HF_HUB_DISABLE_TELEMETRY": "0",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0",
    "DO_NOT_TRACK": "0",
    "LITELLM_LOCAL_MODEL_COST_MAP": "1",
    "LITELLM_OFFLINE_MODE": "0",
    "LITELLM_TELEMETRY": "True",
    "MPL_EGRESS_SENTINEL": "keep-me",
}

FORCED = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
}

TOKENS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def _seed_snapshot(base: Path, *, complete: bool = True) -> None:
    snapshot = (
        base
        / "hf-cache"
        / "hub"
        / f"models--{cocoindex.MODEL.replace('/', '--')}"
        / "snapshots"
        / "deadbeef"
    )
    snapshot.mkdir(parents=True)
    # BH25-29: completeness is the full 11-file set resolved via
    # refs/main; a partial snapshot counts as absent.
    refs = snapshot.parent.parent / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("deadbeef\n", encoding="utf-8")
    for name in cocoindex._MODEL_SNAPSHOT_FILES:
        if not complete and name == "model.safetensors":
            continue
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "model.safetensors":
            # BH26-28: snapshot completeness binds parseable
            # content, not mere presence.
            header = json.dumps(
                {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
            ).encode("utf-8")
            target.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 4)
        else:
            target.write_text("{}", encoding="utf-8")


class CocoindexOfflineTests(unittest.TestCase):
    """BH24-23: offline once cached, downloadable before, disclosed."""

    def test_cached_snapshot_forces_hub_offline(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            _seed_snapshot(base)
            with patch.dict(os.environ, HOSTILE):
                env = cocoindex._environment(base, base / "cfg", base / "rt")
            self.assertEqual(env.get("HF_HUB_OFFLINE"), "1")
            for token in TOKENS:
                self.assertNotIn(token, env)

    def test_absent_or_partial_snapshot_leaves_first_download_possible(self) -> None:
        for complete in (None, False):
            with tempfile.TemporaryDirectory() as temp:
                base = Path(temp)
                if complete is not None:
                    _seed_snapshot(base, complete=complete)
                ambient = {**HOSTILE, "HF_HUB_OFFLINE": "1"}
                with patch.dict(os.environ, ambient):
                    env = cocoindex._environment(base, base / "cfg", base / "rt")
                # Neither ambient value may decide: unset until cached.
                self.assertNotIn("HF_HUB_OFFLINE", env)

    def test_disclosure_states_cold_daemon_recurrence(self) -> None:
        skill = (REPO_ROOT / ".agents" / "skills" / "cocoindex-code-search" / "SKILL.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("cold daemon", skill)
        self.assertIn("HF_HUB_OFFLINE=1", skill)
        self.assertIn("huggingface.co", skill)


class LocalCiAndWorkerEnvTests(unittest.TestCase):
    """BH24-24: no HF token or disabling value reaches test/worker children."""

    def test_local_ci_environment_strips_tokens_and_forces_opt_outs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, HOSTILE):
                env = local_ci._environment(root / "src", root / "work")
            for token in (*TOKENS, "GITHUB_TOKEN", "GH_TOKEN", "DEEPSOURCE_TOKEN"):
                self.assertNotIn(token, env, token)
            for name, value in FORCED.items():
                self.assertEqual(env.get(name), value, name)
            self.assertEqual(env.get("MPL_EGRESS_SENTINEL"), "keep-me")

    def test_render_worker_popen_gets_hardened_env(self) -> None:
        captured: dict[str, object] = {}

        def fake_popen(*args: object, **kwargs: object) -> object:
            captured.update(kwargs)
            raise OSError("stop after capture")

        session = render_worker.RenderSession("unused.json", "t", None)
        with (
            patch.dict(os.environ, HOSTILE),
            patch.object(render_worker.subprocess, "Popen", side_effect=fake_popen),
            self.assertRaises(render_worker.WorkerUnavailable),
        ):
            session._spawn_and_init()
        env = captured.get("env")
        self.assertIsInstance(env, dict)
        assert isinstance(env, dict)
        for token in TOKENS:
            self.assertNotIn(token, env, token)
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
            self.assertEqual(env.get(name), "1", name)
        self.assertEqual(env.get("MPL_EGRESS_SENTINEL"), "keep-me")


class LeadDispositionTests(unittest.TestCase):
    """D24-3: fork suppressor pinned; residual credentials stripped; ffmpeg."""

    def test_tool_children_do_not_inherit_unrelated_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            with patch.dict(os.environ, HOSTILE):
                coco_env = cocoindex._environment(base, base / "cfg", base / "rt")
                crawl_env = crawl4ai.tool_environment(base)
            for env in (coco_env, crawl_env):
                for token in (
                    *TOKENS,
                    "GITHUB_TOKEN",
                    "GH_TOKEN",
                    "DEEPSOURCE_TOKEN",
                    "OPENAI_API_KEY",
                ):
                    self.assertNotIn(token, env, token)
            # The unclecode-litellm fork honours only this exact var;
            # LITELLM_OFFLINE_MODE alone proved insufficient (D24-3).
            self.assertEqual(crawl_env["LITELLM_LOCAL_MODEL_COST_MAP"], "True")
            self.assertEqual(crawl_env.get("HF_HUB_OFFLINE"), "1")

    def test_ffmpeg_revision_is_part_of_browser_presence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            browsers = Path(temp)
            for name in ("chromium-1200", "chromium_headless_shell-1201"):
                (browsers / name).mkdir()
                # BH25-31: an empty revision dir is not presence.
                (browsers / name / "payload").write_bytes(
                    b"x" * (512 * 1024)
                )  # BH26-28 payload floor
            env = {"PLAYWRIGHT_BROWSERS_PATH": str(browsers)}
            self.assertFalse(crawl4ai._browser_revisions_present(env, "1200", "1201", "1011"))
            (browsers / "ffmpeg-1011").mkdir()
            (browsers / "ffmpeg-1011" / "payload").write_bytes(b"x" * (512 * 1024))
            self.assertTrue(crawl4ai._browser_revisions_present(env, "1200", "1201", "1011"))


if __name__ == "__main__":
    unittest.main()
