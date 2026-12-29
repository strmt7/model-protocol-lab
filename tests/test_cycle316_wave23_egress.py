"""Wave-23 dependency-egress repairs (BH23-3, BH23-4, ambient-token lead).

Lane D proved by execution against the pinned closures that neither
``LITELLM_TELEMETRY=False`` nor ``DO_NOT_TRACK=1`` stops litellm
1.114.2's import-time model-cost-map fetch from
raw.githubusercontent.com; only ``LITELLM_LOCAL_MODEL_COST_MAP=True``
(exact ``true``, case-insensitive; ``=1`` does not work) or
``LITELLM_OFFLINE_MODE=true`` suppress it. It also proved that
huggingface-hub 2.8.0 fetches its agent-harness registry on
``hf_hub_download`` unless telemetry is disabled
(``HF_HUB_DISABLE_TELEMETRY=1`` among the proven suppressors), and
that ``get_token()`` reads ambient ``HF_TOKEN`` /
``HUGGING_FACE_HUB_TOKEN`` even under
``HF_HUB_DISABLE_IMPLICIT_TOKEN=1``.

These tests pin the child environments both development tools hand
to their isolated venvs: the proven opt-outs are forced (a hostile
or merely stale ambient value cannot re-enable the egress), ambient
Hugging Face tokens never reach the child, and unrelated ambient
settings (proxy variables included) pass through untouched. They
run no network and import neither litellm nor huggingface_hub.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tools import cocoindex_agent_search as cocoindex  # noqa: E402
from tools import crawl4ai_tool as crawl4ai  # noqa: E402

# Ambient values chosen to defeat a merely-defaulting implementation:
# tokens present, every opt-out pre-set to a value the pinned
# dependencies do not honour (``=1`` for the cost map is the exact
# spelling lane D proved ineffective).
HOSTILE_AMBIENT = {
    "HF_TOKEN": "ambient-secret",
    "HUGGING_FACE_HUB_TOKEN": "ambient-secret-2",
    "LITELLM_LOCAL_MODEL_COST_MAP": "1",
    "LITELLM_OFFLINE_MODE": "0",
    "LITELLM_TELEMETRY": "True",
    "HF_HUB_DISABLE_TELEMETRY": "0",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0",
    "DO_NOT_TRACK": "0",
    "COCOINDEX_DISABLE_USAGE_TRACKING": "0",
    "no_proxy": "localhost,127.0.0.1",
    "MPL_EGRESS_SENTINEL": "keep-me",
}

# The exact spellings lane D proved suppress the two egress surfaces.
PROVEN_OPT_OUTS = {
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
}


def _assert_hardened(case: unittest.TestCase, env: dict[str, str]) -> None:
    for name, value in PROVEN_OPT_OUTS.items():
        case.assertEqual(env.get(name), value, name)
    case.assertNotIn("HF_TOKEN", env)
    case.assertNotIn("HUGGING_FACE_HUB_TOKEN", env)
    # Unrelated ambient settings pass through byte-identical,
    # proxy configuration included.
    case.assertEqual(env.get("no_proxy"), "localhost,127.0.0.1")
    case.assertEqual(env.get("MPL_EGRESS_SENTINEL"), "keep-me")


class ToolEnvironmentEgressTests(unittest.TestCase):
    """Both tool child environments carry the proven opt-outs."""

    def test_cocoindex_environment_forces_opt_outs_and_drops_tokens(self) -> None:
        """BH23-3/BH23-4: ccc children cannot inherit the egress."""
        with patch.dict(os.environ, HOSTILE_AMBIENT):
            before = dict(os.environ)
            env = cocoindex._environment(
                Path.home() / "mpl-base", Path.home() / "mpl-config", Path.home() / "mpl-runtime"
            )
            self.assertEqual(dict(os.environ), before)
        _assert_hardened(self, env)
        self.assertEqual(env["COCOINDEX_DISABLE_USAGE_TRACKING"], "1")
        self.assertEqual(env["HF_HOME"], str(Path.home() / "mpl-base" / "hf-cache"))

    def test_crawl4ai_environment_forces_opt_outs_and_drops_tokens(self) -> None:
        """BH23-3: LITELLM_TELEMETRY alone never stopped the fetch."""
        with patch.dict(os.environ, HOSTILE_AMBIENT):
            before = dict(os.environ)
            env = crawl4ai.tool_environment(Path.home() / "mpl-crawl-home")
            self.assertEqual(dict(os.environ), before)
        _assert_hardened(self, env)

    def test_cocoindex_install_children_get_hardened_environment(self) -> None:
        """The install-time ``ccc version`` probe is a ccc child too.

        Before the repair it ran with the ambient environment, so an
        import of litellm by ccc would egress during install even
        with index/search hardened (ccc-to-litellm lead).
        """
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            venv = cocoindex.paths(base)[0]
            venv.mkdir(parents=True)
            (venv / "install-receipt.json").write_text("{}", encoding="utf-8")
            calls: list[tuple[list[str], dict[str, str] | None]] = []

            def run(
                args: list[str], *, env: dict[str, str] | None = None, **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                calls.append((args, env))
                return subprocess.CompletedProcess(
                    args, 0, stdout=cocoindex.VERSION if args[-1] == "version" else ""
                )

            with (
                patch.dict(os.environ, HOSTILE_AMBIENT),
                patch.object(cocoindex, "_installation_matches", return_value=True),
                patch.object(cocoindex, "_run", side_effect=run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                cocoindex.install(base)
            self.assertEqual(len(calls), 2)
            for _args, env in calls:
                self.assertIsNotNone(env)
                assert env is not None
                _assert_hardened(self, env)


if __name__ == "__main__":
    unittest.main()
