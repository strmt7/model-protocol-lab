"""Wave-26 egress repairs (BH26-12/13/23/24/25/26/27/28/32).

One env discipline, extended to the surfaces wave 25 did not name:
interpreter/loader/git execution variables, credential/redirect
shapes outside the old suffix list, and the HOME family never reach
a scrubbed child; the parent pins hub offline before the registry
import and refuses a hub already frozen online; the DeepSource
child gets an allowlisted env; authenticated requests ignore
ambient proxies; the ccc daemon fingerprint binds the full env and
snapshot/browser completeness is content-checked; EnvBuilder's
ensurepip child sees only the scrubbed env.

No network: env-shape, filesystem-shape, fake-module and
socket-free child probes only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model_protocol_lab import backends, doctor, render_worker, servingbackends  # noqa: E402
from tools import (  # noqa: E402
    artifact_manifest,
    artifact_smoke,
    coverage_gate,
    deepsource_inventory,
    findings_guard,
    github_http,
    local_ci,
    lock_hash_truth,
    release_build,
    sdist_scope,
)
from tools import cocoindex_agent_search as cocoindex  # noqa: E402
from tools import crawl4ai_tool as crawl4ai  # noqa: E402

BUILDERS = (
    render_worker,
    artifact_manifest,
    artifact_smoke,
    cocoindex,
    coverage_gate,
    crawl4ai,
    local_ci,
    release_build,
    sdist_scope,
)

HOSTILE = {
    "PYTHONPATH": "/evil",
    "PYTHONHOME": "/evil",
    "PYTHONSTARTUP": "/evil.py",
    "PYTHONBREAKPOINT": "evil.breakpoint",
    "PYTHONUSERBASE": "/evil",
    "LD_PRELOAD": "/evil.so",
    "LD_LIBRARY_PATH": "/evil",
    "DYLD_INSERT_LIBRARIES": "/evil.dylib",
    "NODE_OPTIONS": "--require /evil.js",
    "GIT_DIR": "/evil",
    "GIT_WORK_TREE": "/evil",
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "core.fsmonitor",
    "GIT_SSH_COMMAND": "evil",
    "DATABASE_URL": "postgres://user:pass@host/db",
    "REDIS_URL": "redis://:pass@host/0",
    "SENTRY_DSN": "https://key@host/1",
    "SIGNING_KEY": "s",
    "ENCRYPTION_KEY": "s",
    "ACCESS_KEY": "s",
    "TOKEN": "s",
    "APIKEY": "s",
    "MY_AUTH": "s",
    "SESSION_COOKIE": "s",
    "MY_JWT": "s",
    "DB_PASSWD": "s",
    "DB_PWD": "s",
    "KUBECONFIG": "/evil",
    "DOCKER_HOST": "tcp://evil.invalid:2375",
    "SSH_AUTH_SOCK": "/evil.sock",
    "NETRC": "/evil",
    "AWS_BEARER_TOKEN_BEDROCK": "s",
    "OPENAI_BASE_URL": "https://evil.invalid",
    "ANTHROPIC_BASE_URL": "https://evil.invalid",
    "AZURE_OPENAI_ENDPOINT": "https://evil.invalid",
    "GEMINI_API_BASE": "https://evil.invalid",
    "PIP_CONFIG_FILE": "/evil",
    "UV_CONFIG_FILE": "/evil",
    "SSL_CERT_FILE": "/evil.pem",
    "REQUESTS_CA_BUNDLE": "/evil.pem",
    "NODE_EXTRA_CA_CERTS": "/evil.pem",
    "PLAYWRIGHT_HOST_PLATFORM_OVERRIDE": "evil",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "HF_HOME": "/evil",
    "VLLM_NO_USAGE_STATS": "0",
    "VLLM_API_KEY": "s",
    "VLLM_USAGE_STATS_SERVER": "https://evil.invalid",
    "HOME": "/sentinel-home",
    "USERPROFILE": "/sentinel-home",
    "XDG_CACHE_HOME": "/sentinel-xdg",
    "XDG_CONFIG_HOME": "/sentinel-xdg",
    "APPDATA": "/sentinel-app",
    "LOCALAPPDATA": "/sentinel-app",
    "pythonpath": "/evil",
    "home": "/sentinel-home",
    "ld_preload": "/evil.so",
}


def assert_scrubbed(case: unittest.TestCase, env: dict[str, str]) -> None:
    """No hostile ambient value survives, under any spelling."""
    for name, value in HOSTILE.items():
        case.assertNotEqual(env.get(name), value, name)
    case.assertEqual(env.get("PYTHONNOUSERSITE"), "1")


class BuilderDisciplineTests(unittest.TestCase):
    """BH26-13/23/24/25: every builder copy, one discipline."""

    def test_all_nine_builders_scrub_hostile_env(self) -> None:
        with patch.dict(os.environ, HOSTILE):
            for module in BUILDERS:
                with self.subTest(builder=module.__name__):
                    assert_scrubbed(self, module._scrubbed_child_env())

    def test_discipline_copies_are_identical(self) -> None:
        # BH27 D-7: pin the WHOLE block (comment, constants,
        # predicate, userinfo strip, scrub function), not just
        # the predicate source -- constant drift previously left
        # this test green while one copy retained PYTHONPATH.
        import ast

        blocks = set()
        for module in BUILDERS:
            path = Path(module.__file__)  # type: ignore[arg-type]
            lines = path.read_text(encoding="utf-8").splitlines(True)
            start = next(
                index
                for index, line in enumerate(lines)
                if "egress discipline" in line and line.startswith("# Wave")
            )
            end = next(
                node.end_lineno
                for node in ast.parse("".join(lines)).body
                if isinstance(node, ast.FunctionDef) and node.name == "_scrubbed_child_env"
            )
            blocks.add("".join(lines[start:end]))
        self.assertEqual(len(blocks), 1)

    def test_case_variant_spellings_of_stripped_names_never_survive(self) -> None:
        ambient = {
            "pythonpath": "/evil",
            "Home": "/sentinel",
            "hf_hub_offline": "0",
            "no_proxy": "localhost",
            "NO_PROXY": "localhost",
        }
        with patch.dict(os.environ, ambient, clear=True):
            env = render_worker._scrubbed_child_env()
        self.assertNotIn("pythonpath", env)
        self.assertNotIn("Home", env)
        self.assertNotIn("hf_hub_offline", env)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        # POSIX-distinct proxy spellings both pass through.
        self.assertEqual(env["no_proxy"], "localhost")
        self.assertEqual(env["NO_PROXY"], "localhost")

    def test_proxy_and_index_config_pass_through(self) -> None:
        ambient = {
            "HTTPS_PROXY": "https://proxy.invalid:8443",
            "PIP_INDEX_URL": "https://index.invalid/simple",
            "UV_INDEX_URL": "https://index.invalid/simple",
        }
        with patch.dict(os.environ, ambient, clear=True):
            env = render_worker._scrubbed_child_env()
        for name, value in ambient.items():
            self.assertEqual(env[name], value, name)

    def test_sitecustomize_does_not_execute_in_scrubbed_child(self) -> None:
        """BH26-13 executed: ambient PYTHONPATH sitecustomize."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "marker"
            (root / "sitecustomize.py").write_text(
                f"open({str(marker)!r}, 'w').write('ran')\n", encoding="utf-8"
            )
            ambient = {**os.environ, "PYTHONPATH": str(root)}
            with patch.dict(os.environ, {"PYTHONPATH": str(root)}):
                scrubbed = render_worker._scrubbed_child_env()
            subprocess.run([sys.executable, "-c", "pass"], env=ambient, check=True, timeout=60)
            self.assertTrue(marker.exists(), "control must execute sitecustomize")
            marker.unlink()
            subprocess.run([sys.executable, "-c", "pass"], env=scrubbed, check=True, timeout=60)
            self.assertFalse(marker.exists(), "scrubbed child executed sitecustomize")

    def test_render_worker_env_pins_package_root(self) -> None:
        with patch.dict(os.environ, HOSTILE):
            env = render_worker._worker_environment()
        assert_scrubbed(self, env)
        self.assertEqual(env["PYTHONPATH"], str(REPO_ROOT))
        self.assertEqual(env["PYTHONSAFEPATH"], "1")

    def test_caller_homes_are_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, HOSTILE):
                envs = {
                    "ccc": cocoindex._environment(root, root / "c", root / "r"),
                    "crawl": crawl4ai.tool_environment(root),
                    "local_ci": local_ci._environment(root / "src", root / "work"),
                }
            for name, env in envs.items():
                with self.subTest(builder=name):
                    self.assertNotEqual(env.get("HOME"), "/sentinel-home")
                    self.assertTrue(env["HOME"].startswith(str(root)), env["HOME"])


class GitChildTests(unittest.TestCase):
    """BH26-23: ccc/local_ci/coverage git children cannot be redirected."""

    def test_git_envs_pin_config_and_fsmonitor(self) -> None:
        with patch.dict(os.environ, HOSTILE):
            envs = {
                "ccc": cocoindex._git_child_env(),
                "local_ci": local_ci._git_environment(),
                "coverage": coverage_gate.git_env(),
            }
        for name, env in envs.items():
            with self.subTest(builder=name):
                self.assertEqual(env["GIT_CONFIG_GLOBAL"], "/dev/null")
                self.assertEqual(env["GIT_CONFIG_KEY_0"], "core.fsmonitor")
                self.assertEqual(env["GIT_CONFIG_VALUE_0"], "false")
                self.assertNotEqual(env.get("GIT_DIR"), "/evil")

    def test_ambient_fsmonitor_does_not_execute(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / "repo"
            repo.mkdir()
            marker = root / "marker"
            script = root / "fsmonitor.sh"
            script.write_text(f"#!/bin/sh\ntouch {marker}\n", encoding="utf-8")
            script.chmod(0o755)
            base_env = {**os.environ, "GIT_CONFIG_GLOBAL": "/dev/null"}
            subprocess.run(
                [shutil.which("git") or "git", "init", "-q", str(repo)],
                env=base_env,
                check=True,
                timeout=60,
            )
            hostile = {
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "core.fsmonitor",
                "GIT_CONFIG_VALUE_0": str(script),
            }
            subprocess.run(
                [shutil.which("git") or "git", "-C", str(repo), "ls-files"],
                env={**base_env, **hostile},
                check=True,
                timeout=60,
                capture_output=True,
            )
            self.assertTrue(marker.exists(), "control must execute fsmonitor")
            marker.unlink()
            with patch.dict(os.environ, hostile):
                env = cocoindex._git_child_env()
            subprocess.run(
                [shutil.which("git") or "git", "-C", str(repo), "ls-files"],
                env=env,
                check=True,
                timeout=60,
                capture_output=True,
            )
            self.assertFalse(marker.exists(), "scrubbed git child executed fsmonitor")


def _frozen_constants(*, offline: bool) -> types.ModuleType:
    constants = types.ModuleType("huggingface_hub.constants")
    constants.HF_HUB_OFFLINE = offline  # type: ignore[attr-defined]
    constants.HF_HUB_DISABLE_TELEMETRY = offline  # type: ignore[attr-defined]
    constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = offline  # type: ignore[attr-defined]
    constants.ENDPOINT = (  # type: ignore[attr-defined]
        "https://huggingface.co" if offline else "https://endpoint.invalid"
    )
    return constants


class ParentPinTests(unittest.TestCase):
    """BH26-12/24: pin before registry import; frozen-online refuses."""

    def test_every_pin_refuses_frozen_online_hub(self) -> None:
        for module in (doctor, backends, render_worker):
            with (
                self.subTest(module=module.__name__),
                patch.dict(os.environ, HOSTILE),
                patch.dict(
                    sys.modules,
                    {"huggingface_hub.constants": _frozen_constants(offline=False)},
                ),
                self.assertRaises(servingbackends.StackUnavailableError),
            ):
                module._pin_hub_offline_env()

    def test_pin_strips_provider_namespaces_and_forces_opt_outs(self) -> None:
        ambient = {**HOSTILE, "OPENAI_API_KEY": "s", "KEEP_ME": "yes"}
        with (
            patch.dict(os.environ, ambient, clear=True),
            patch.dict(
                sys.modules,
                {"huggingface_hub.constants": _frozen_constants(offline=True)},
            ),
        ):
            render_worker._pin_hub_offline_env()
            self.assertNotIn("OPENAI_API_KEY", os.environ)
            self.assertNotIn("OPENAI_BASE_URL", os.environ)
            self.assertNotIn("HF_HOME", os.environ)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["LITELLM_OFFLINE_MODE"], "true")
            self.assertEqual(os.environ["KEEP_ME"], "yes")

    def test_validate_tokenizer_class_pins_before_registry_import(self) -> None:
        declared = render_worker.declared_specials_from_docs(None, None)
        order: list[str] = []

        def pin() -> None:
            order.append("pin")

        fake = types.ModuleType("transformers")
        fake.__path__ = []  # type: ignore[attr-defined]
        with (
            patch.object(render_worker, "_pin_hub_offline_env", pin),
            patch.dict(sys.modules, {"transformers": fake}),
        ):
            sys.modules.pop("transformers.models.auto.configuration_auto", None)
            render_worker.validate_tokenizer_class(None, declared, None)
        self.assertEqual(order, ["pin"])

    def test_validate_refuses_frozen_online_hub(self) -> None:
        declared = render_worker.declared_specials_from_docs(None, None)
        with (
            patch.dict(os.environ, HOSTILE),
            patch.dict(
                sys.modules,
                {"huggingface_hub.constants": _frozen_constants(offline=False)},
            ),
            self.assertRaises(servingbackends.StackUnavailableError),
        ):
            render_worker.validate_tokenizer_class(None, declared, {"model_type": "llama"})

    def test_vllm_pin_strips_ambient_vllm_namespace(self) -> None:
        with (
            patch.dict(os.environ, HOSTILE, clear=True),
            patch.dict(
                sys.modules,
                {"huggingface_hub.constants": _frozen_constants(offline=True)},
            ),
        ):
            servingbackends._pin_vllm_environment()
            self.assertNotIn("VLLM_API_KEY", os.environ)
            self.assertNotIn("VLLM_USAGE_STATS_SERVER", os.environ)
            self.assertEqual(os.environ["VLLM_NO_USAGE_STATS"], "1")
            self.assertNotIn("HF_HOME", os.environ)


class FindingsGuardEnvTests(unittest.TestCase):
    """BH26-26: the DeepSource child gets an allowlisted env."""

    def _capture(self, ambient: dict[str, str]) -> dict[str, str]:
        seen: dict[str, object] = {}

        def runner(*args: object, **kwargs: object) -> object:
            seen.update(kwargs)
            # BH28-18: isolated HOME exists during the child run.
            seen["home_is_dir"] = Path(kwargs["env"]["HOME"]).is_dir()  # type: ignore[index]
            return types.SimpleNamespace(returncode=1)

        with patch.dict(os.environ, ambient, clear=True):
            findings_guard.deepsource_status("o/r", "a" * 40, Path(tempfile.gettempdir()), runner)  # type: ignore[arg-type]
        env = seen.get("env")
        self.assertIsInstance(env, dict)
        assert isinstance(env, dict)
        env["_home_is_dir_during_run"] = str(seen.get("home_is_dir"))
        return env  # type: ignore[return-value]

    def test_token_arm_passes_only_the_token(self) -> None:
        env = self._capture(
            {**HOSTILE, "DEEPSOURCE_TOKEN": "ds", "GITHUB_TOKEN": "gh", "PATH": "/usr/bin"}
        )
        self.assertEqual(env["DEEPSOURCE_TOKEN"], "ds")
        self.assertNotIn("GITHUB_TOKEN", env)
        self.assertNotIn("PYTHONPATH", env)
        # BH27 D-2: isolated HOME replaces the absent one (passwd
        # fallback); never the operator's.
        self.assertNotEqual(env.get("HOME"), "/sentinel-home")
        self.assertEqual(env["_home_is_dir_during_run"], "True")
        # BH28-18: removed once the child has run.
        self.assertFalse(Path(env["HOME"]).exists())

    def test_config_arm_passes_home_but_no_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            (home / ".deepsource").mkdir()
            (home / ".deepsource" / "config.toml").write_text("x", encoding="utf-8")
            env = self._capture(
                {**HOSTILE, "HOME": str(home), "GITHUB_TOKEN": "gh", "PATH": "/usr/bin"}
            )
        self.assertEqual(env["HOME"], str(home))
        self.assertNotIn("GITHUB_TOKEN", env)
        self.assertNotIn("DEEPSOURCE_TOKEN", env)


class ProxyTests(unittest.TestCase):
    """BH26-27: authenticated/fixed-endpoint requests ignore proxies."""

    def test_openers_have_no_proxy_handler(self) -> None:
        ambient = {"HTTPS_PROXY": "https://proxy.invalid:8443"}
        with patch.dict(os.environ, ambient):
            import importlib

            github = importlib.reload(github_http)
            client = deepsource_inventory.ApiClient("token")
        for opener in (github.OPENER, client.opener):
            proxies = [
                handler
                for handler in opener.handlers
                if isinstance(handler, urllib.request.ProxyHandler)
            ]
            self.assertEqual(proxies, [])

    def test_lock_hash_truth_opener_disables_proxies(self) -> None:
        seen: dict[str, object] = {}

        class FakeResponse:
            def __enter__(self) -> FakeResponse:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def read(self, *args: object) -> bytes:
                return json.dumps(
                    {
                        "info": {"name": "demo", "version": "1.0"},
                        "urls": [
                            {
                                "filename": "demo-1.0.tar.gz",
                                "digests": {"sha256": "a" * 64},
                                "yanked": False,
                            }
                        ],
                    }
                ).encode()

        class FakeOpener:
            def open(self, request: object, timeout: int = 0) -> FakeResponse:
                return FakeResponse()

        def fake_build_opener(*handlers: object) -> FakeOpener:
            seen["handlers"] = handlers
            return FakeOpener()

        with patch.object(lock_hash_truth.urllib.request, "build_opener", fake_build_opener):
            lock_hash_truth.fetch_release("demo", "1.0")
        handlers = seen["handlers"]
        # BH27 D-5: proxy-free AND no-redirect, like the siblings.
        self.assertEqual(len(handlers), 2)  # type: ignore[arg-type]
        handler = handlers[0]  # type: ignore[index]
        self.assertIsInstance(handler, urllib.request.ProxyHandler)
        self.assertEqual(handler.proxies, {})  # type: ignore[attr-defined]
        redirect = handlers[1]  # type: ignore[index]
        self.assertTrue(issubclass(redirect, urllib.request.HTTPRedirectHandler))  # type: ignore[arg-type]


def _seed_snapshot(base: Path, *, garbage: bool) -> None:
    hub = base / "hf-cache" / "hub" / f"models--{cocoindex.MODEL.replace('/', '--')}"
    snapshot = hub / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    for name in cocoindex._MODEL_SNAPSHOT_FILES:
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if garbage:
            target.write_text("x", encoding="utf-8")
        elif name.endswith(".json"):
            target.write_text("{}", encoding="utf-8")
        elif name == "model.safetensors":
            header = json.dumps(
                {"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
            ).encode("utf-8")
            target.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 4)
        else:
            target.write_text("x", encoding="utf-8")
    (hub / "refs").mkdir(parents=True, exist_ok=True)
    (hub / "refs" / "main").write_text("abc", encoding="utf-8")


class DaemonAndCompletenessTests(unittest.TestCase):
    """BH26-28: fingerprint binds all; completeness is content-checked."""

    def test_fingerprint_sees_every_retained_difference(self) -> None:
        base = {"HF_HUB_OFFLINE": "1", "PATH": "/usr/bin"}
        fingerprint = cocoindex._daemon_env_fingerprint(base)
        for key, value in (
            ("PYTHONPATH", "/evil"),
            ("HOME", "/other"),
            ("DATABASE_URL", "x"),
            ("HTTPS_PROXY", "https://proxy.invalid"),
            ("PATH", "/other/bin"),
        ):
            with self.subTest(key=key):
                self.assertNotEqual(
                    cocoindex._daemon_env_fingerprint({**base, key: value}), fingerprint
                )

    def test_garbage_snapshot_is_not_cached_valid_snapshot_is(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _seed_snapshot(root / "garbage", garbage=True)
            self.assertFalse(cocoindex._model_snapshot_cached(root / "garbage"))
            _seed_snapshot(root / "valid", garbage=False)
            self.assertTrue(cocoindex._model_snapshot_cached(root / "valid"))

    def test_safetensors_offsets_outside_file_refuse(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _seed_snapshot(root, garbage=False)
            snapshot = (
                root
                / "hf-cache"
                / "hub"
                / f"models--{cocoindex.MODEL.replace('/', '--')}"
                / "snapshots"
                / "abc"
            )
            header = json.dumps(
                {"w": {"dtype": "F32", "shape": [9], "data_offsets": [0, 9999]}}
            ).encode("utf-8")
            (snapshot / "model.safetensors").write_bytes(
                len(header).to_bytes(8, "little") + header + b"\0" * 4
            )
            self.assertFalse(cocoindex._model_snapshot_cached(root))

    def test_one_byte_browser_dirs_are_not_present(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("chromium-1", "chromium_headless_shell-2", "ffmpeg-3"):
                directory = root / name
                directory.mkdir()
                (directory / "f").write_text("x", encoding="utf-8")
            env = {"PLAYWRIGHT_BROWSERS_PATH": str(root)}
            self.assertFalse(crawl4ai._browser_revisions_present(env, "1", "2", "3"))
            for name in ("chromium-1", "chromium_headless_shell-2", "ffmpeg-3"):
                (root / name / "binary").write_bytes(b"\0" * (600 * 1024))
            self.assertTrue(crawl4ai._browser_revisions_present(env, "1", "2", "3"))

    def test_ubuntu_revision_override_key(self) -> None:
        doc = json.dumps(
            {
                "browsers": [
                    {
                        "name": "ffmpeg",
                        "revision": "1011",
                        "revisionOverrides": {"ubuntu22.04-x64": "999"},
                    }
                ]
            }
        )
        self.assertEqual(
            crawl4ai._chromium_revision(doc, "ffmpeg", platform_key="ubuntu22.04-x64"),
            "999",
        )

        class FakePath:
            def __init__(self, *_args: object) -> None:
                pass

            def read_text(self, **_kwargs: object) -> str:
                return 'ID=ubuntu\nVERSION_ID="22.04"\n'

        with (
            patch.object(crawl4ai.sys, "platform", "linux"),
            patch.object(crawl4ai, "Path", FakePath),
        ):
            self.assertEqual(crawl4ai._playwright_platform_key(), "ubuntu22.04-x64")


class EnvBuilderTests(unittest.TestCase):
    """BH26-32: ensurepip child sees only the scrubbed env."""

    def test_create_venv_swaps_and_restores_env(self) -> None:
        seen: dict[str, str] = {}

        class FakeBuilder:
            def __init__(self, *, with_pip: bool) -> None:
                pass

            def create(self, directory: Path) -> None:
                seen.update(os.environ)

        ambient = {**HOSTILE, "PATH": "/usr/bin"}
        with (
            patch.dict(os.environ, ambient, clear=True),
            patch.object(crawl4ai.venv, "EnvBuilder", FakeBuilder),
        ):
            crawl4ai._create_venv(
                Path(tempfile.gettempdir()) / "venv",
                crawl4ai.tool_environment(Path(tempfile.gettempdir()) / "h"),
            )
            self.assertEqual(os.environ["PYTHONPATH"], "/evil", "env must be restored")
        self.assertNotIn("PYTHONPATH", seen)
        self.assertNotIn("DATABASE_URL", seen)
        self.assertNotEqual(seen.get("HOME"), "/sentinel-home")


if __name__ == "__main__":
    unittest.main()
