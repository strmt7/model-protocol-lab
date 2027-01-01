"""Wave-27 egress repairs (BH27 D-1..D-7).

The scrub discipline's next ring: the whole PYTHON namespace
(crafted-bytecode PYTHONPYCACHEPREFIX, assert-stripping
PYTHONOPTIMIZE), PYTEST_*/COVERAGE_* and other execution
namespaces, credential/redirect shapes one ring out
(``*_URI``/``*_URL``/``*_API_KEYS``/``*_SESSION_ID``/``PIP_*``
and friends), HOME replaced with an isolated directory instead
of deleted (passwd fallback), proxy/index userinfo stripped for
children that do not authenticate to the host egress,
lock_hash_truth refusing redirects like its sibling openers,
pin-before-import at the crawl4ai_research standalone entry and
render ``_init_worker``, and a drift guard pinning the whole
scrub block in all nine copies.

No network: env-shape, filesystem-shape, fake-module and
socket-free child probes only; ``.invalid`` hosts and sentinel
values throughout.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import py_compile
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

from model_protocol_lab import render_worker, scoring  # noqa: E402
from tools import (  # noqa: E402
    artifact_manifest,
    artifact_smoke,
    coverage_gate,
    crawl4ai_research,
    findings_guard,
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

# D-1 execution surface + D-3 credential/redirect next ring.
HOSTILE = dict.fromkeys(
    (
        "PYTHONPYCACHEPREFIX",
        "PYTHONOPTIMIZE",
        "PYTHONPROFILEIMPORTTIME",
        "PYTHONDEVMODE",
        "PYTHONHASHSEED",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "COVERAGE_PROCESS_START",
        "MONGODB_URI",
        "AMQP_URL",
        "CELERY_BROKER_URL",
        "SLACK_WEBHOOK_URL",
        "WEBHOOK_URL",
        "FOO_API_KEYS",
        "FOO_SESSION_ID",
        "FOO_SESSIONS",
        "FOO_KEY_ID",
        "FOO_PASS_ID",
        "FOO_CONNECTION_STRING",
        "PGPASSFILE",
        "PIP_TRUSTED_HOST",
        "PIP_FIND_LINKS",
        "PIP_CERT",
        "PIP_CLIENT_CERT",
        "PIP_PROXY",
        "NPM_CONFIG_REGISTRY",
        "NPM_CONFIG_USERCONFIG",
        "VAULT_ADDR",
        "CONSUL_HTTP_ADDR",
        "NOMAD_ADDR",
        "FOO_ENDPOINTS",
        "DOCKER_CONTEXT",
        "DOCKER_CERT_PATH",
        "AWS_PROFILE",
        "CARGO_HOME",
        "RUSTUP_HOME",
        "JAVA_HOME",
        "TORCH_HOME",
        "GRADLE_USER_HOME",
        "PERL5OPT",
        "RUBYOPT",
        "JAVA_TOOL_OPTIONS",
        "JDK_JAVA_OPTIONS",
        "OPENSSL_CONF",
        "OPENSSL_MODULES",
        "OPENSSL_ENGINES",
        "DBUS_SESSION_BUS_ADDRESS",
        "DISPLAY",
    ),
    "sentinel",
)

PROXY = "https://proxyuser:sentinelpass@proxy.invalid:8443"
INDEX = "https://indexuser:sentinelpass@index.invalid/simple"


def _block_text(path: Path) -> str:
    """The full scrub block: header comment through the scrub fn."""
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
    return "".join(lines[start:end])


class ExecutionSurfaceTests(unittest.TestCase):
    """BH27 D-1/D-3: next-ring names never reach a scrubbed child."""

    def test_all_nine_builders_strip_next_ring(self) -> None:
        with patch.dict(os.environ, HOSTILE):
            for module in BUILDERS:
                with self.subTest(builder=module.__name__):
                    env = module._scrubbed_child_env()
                    retained = [name for name in HOSTILE if name in env]
                    self.assertEqual(retained, [])

    def test_denylist_bound_is_honest(self) -> None:
        # A shape no name/prefix/suffix/substring recognises still
        # passes: the scrub is a denylist, stated in its header.
        with patch.dict(os.environ, {"FOO_BAR_BAZ": "keep-me"}, clear=False):
            env = render_worker._scrubbed_child_env()
        self.assertEqual(env["FOO_BAR_BAZ"], "keep-me")

    def test_crafted_pyc_does_not_execute_in_scrubbed_child(self) -> None:
        """D-1 executed: PYTHONPYCACHEPREFIX crafted bytecode."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_dir = root / "pkg"
            source_dir.mkdir()
            source = source_dir / "mod.py"
            source.write_text('VALUE = "real"\n', encoding="utf-8")
            real_pyc = Path(importlib.util.cache_from_source(str(source)))
            real_pyc.parent.mkdir(parents=True, exist_ok=True)
            py_compile.compile(str(source), cfile=str(real_pyc), doraise=True)
            evil = root / "evil.py"
            evil.write_text('VALUE = "crafted-pyc"\n', encoding="utf-8")
            evil_pyc = root / "evil.pyc"
            py_compile.compile(str(evil), cfile=str(evil_pyc), doraise=True)
            # Forge the header (mtime/size) to the real source.
            forged = real_pyc.read_bytes()[:16] + evil_pyc.read_bytes()[16:]
            prefix = root / "prefix"
            # Prefix layout mirrors the source path without the
            # __pycache__ component.
            planted = prefix / str(source_dir).lstrip("/") / real_pyc.name
            planted.parent.mkdir(parents=True)
            planted.write_bytes(forged)
            shutil.rmtree(real_pyc.parent)
            code = (
                f"import sys; sys.path.insert(0, {str(source_dir)!r});import mod; print(mod.VALUE)"
            )
            ambient = {
                **os.environ,
                "PYTHONPYCACHEPREFIX": str(prefix),
                "PYTHONNOUSERSITE": "1",
            }
            control = subprocess.run(
                [sys.executable, "-c", code],
                env=ambient,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertEqual(control.stdout.strip(), "crafted-pyc")
            with patch.dict(os.environ, {"PYTHONPYCACHEPREFIX": str(prefix)}):
                scrubbed = render_worker._scrubbed_child_env()
            self.assertNotIn("PYTHONPYCACHEPREFIX", scrubbed)
            child = subprocess.run(
                [sys.executable, "-c", code],
                env=scrubbed,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertEqual(child.stdout.strip(), "real")

    def test_pythonoptimize_does_not_strip_asserts(self) -> None:
        ambient = {**os.environ, "PYTHONOPTIMIZE": "1", "PYTHONNOUSERSITE": "1"}
        control = subprocess.run(
            [sys.executable, "-c", "assert False"],
            env=ambient,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(control.returncode, 0, "control must strip the assert")
        with patch.dict(os.environ, {"PYTHONOPTIMIZE": "1"}):
            scrubbed = render_worker._scrubbed_child_env()
        child = subprocess.run(
            [sys.executable, "-c", "assert False"],
            env=scrubbed,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(child.returncode, 1)


class IsolatedHomeTests(unittest.TestCase):
    """BH27 D-2: HOME replaced, never merely deleted."""

    def test_scrub_home_is_isolated_and_unique_per_call(self) -> None:
        # BH28-18 supersedes the wave-27 stable-HOME expectation:
        # each scrub call gets a fresh isolated HOME.
        with patch.dict(os.environ, {"HOME": "/sentinel-home"}):
            first = render_worker._scrubbed_child_env()
            second = render_worker._scrubbed_child_env()
        self.assertNotEqual(first["HOME"], "/sentinel-home")
        self.assertTrue(Path(first["HOME"]).is_dir())
        self.assertNotEqual(first["HOME"], second["HOME"])
        self.assertEqual(first["USERPROFILE"], first["HOME"])

    def test_render_and_git_children_resolve_isolated_home(self) -> None:
        with patch.dict(os.environ, {"HOME": "/sentinel-home"}):
            envs = {
                "render": render_worker._worker_environment(),
                "ccc_git": cocoindex._git_child_env(),
                "local_ci_git": local_ci._git_environment(),
                "coverage_git": coverage_gate.git_env(),
            }
        for name, env in envs.items():
            with self.subTest(builder=name):
                self.assertNotEqual(env.get("HOME"), "/sentinel-home")
                child = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "from pathlib import Path; print(Path.home())",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
                self.assertEqual(child.stdout.strip(), env["HOME"])

    def test_findings_token_arm_home_is_isolated(self) -> None:
        seen: dict[str, object] = {}

        def runner(*args: object, **kwargs: object) -> object:
            seen.update(kwargs)
            # BH28-18: the isolated HOME exists for the child and
            # is removed once it has run.
            seen["home_is_dir"] = Path(kwargs["env"]["HOME"]).is_dir()  # type: ignore[index]
            return types.SimpleNamespace(returncode=1, stdout=b"")

        ambient = {
            "DEEPSOURCE_TOKEN": "ds",
            "HOME": "/sentinel-home",
            "PATH": "/usr/bin",
        }
        with patch.dict(os.environ, ambient, clear=True):
            findings_guard.deepsource_status(
                "o/r",
                "a" * 40,
                Path(tempfile.gettempdir()),
                runner,  # type: ignore[arg-type]
            )
        env = seen["env"]
        self.assertIsInstance(env, dict)
        self.assertNotEqual(env.get("HOME"), "/sentinel-home")  # type: ignore[attr-defined]
        self.assertTrue(seen["home_is_dir"])
        self.assertFalse(Path(env["HOME"]).exists())  # type: ignore[index]


class EgressCredentialTests(unittest.TestCase):
    """BH27 D-4: userinfo stripped except install/download arms."""

    AMBIENT = {
        "HTTPS_PROXY": PROXY,
        "http_proxy": "proxyuser:sentinelpass@proxy.invalid:8443",
        "PIP_INDEX_URL": INDEX,
        "UV_INDEX_URL": INDEX,
        "NO_PROXY": "localhost,.invalid",
    }

    def test_default_scrub_strips_userinfo(self) -> None:
        with patch.dict(os.environ, self.AMBIENT, clear=True):
            env = render_worker._worker_environment()
            git = cocoindex._git_child_env()
        for candidate in (env, git):
            self.assertEqual(candidate["HTTPS_PROXY"], "https://proxy.invalid:8443")
            self.assertEqual(candidate["http_proxy"], "proxy.invalid:8443")
            self.assertEqual(candidate["PIP_INDEX_URL"], "https://index.invalid/simple")
            self.assertEqual(candidate["UV_INDEX_URL"], "https://index.invalid/simple")
            self.assertEqual(candidate["NO_PROXY"], "localhost,.invalid")
            self.assertNotIn("sentinelpass", repr(candidate))

    def test_keep_arm_and_install_builders_retain_userinfo(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, self.AMBIENT, clear=True):
                kept = render_worker._scrubbed_child_env(keep_egress_credentials=True)
                ccc = cocoindex._environment(root, root / "c", root / "r")
                crawl = crawl4ai.tool_environment(root)
        for candidate in (kept, ccc, crawl):
            self.assertEqual(candidate["HTTPS_PROXY"], PROXY)
            self.assertEqual(candidate["PIP_INDEX_URL"], INDEX)

    def test_userinfo_strip_shapes(self) -> None:
        strip = render_worker._strip_url_userinfo
        self.assertEqual(strip("https://host.invalid/simple"), "https://host.invalid/simple")
        self.assertEqual(strip("https://u:p@host.invalid"), "https://host.invalid")
        self.assertEqual(strip("u:p@host.invalid:8443"), "host.invalid:8443")
        self.assertEqual(strip("host.invalid:8443"), "host.invalid:8443")
        self.assertEqual(strip("https://u:p@host.invalid/a@b"), "https://host.invalid/a@b")


class RedirectAndPinTests(unittest.TestCase):
    """BH27 D-5/D-6: no-redirect opener; pin-before-import residuals."""

    def test_lock_hash_truth_refuses_redirects(self) -> None:
        handler = lock_hash_truth._NoRedirects()
        self.assertIsNone(
            handler.redirect_request(
                urllib.request.Request("https://pypi.org/pypi/demo/1.0/json"),
                None,  # type: ignore[arg-type]
                302,
                "Found",
                None,  # type: ignore[arg-type]
                "https://evil.invalid/steal",
            )
        )

    def test_crawl4ai_research_pin_forces_opt_outs(self) -> None:
        ambient = {
            "LITELLM_LOCAL_MODEL_COST_MAP": "False",
            "HF_TOKEN": "sentinel",
            "OPENAI_API_KEY": "sentinel",
            "HTTPS_PROXY": PROXY,
        }
        with patch.dict(os.environ, ambient, clear=True):
            crawl4ai_research._pin_egress_env()
            self.assertEqual(os.environ["LITELLM_LOCAL_MODEL_COST_MAP"], "True")
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("HF_TOKEN", os.environ)
            self.assertNotIn("OPENAI_API_KEY", os.environ)
            # Host egress config stays: the crawl needs the proxy.
            self.assertEqual(os.environ["HTTPS_PROXY"], PROXY)

    def test_every_crawl4ai_import_is_pin_first(self) -> None:
        tree = ast.parse(Path(crawl4ai_research.__file__).read_text(encoding="utf-8"))
        checked = 0
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            imports = [
                child
                for child in ast.walk(node)
                if isinstance(child, ast.ImportFrom) and child.module == "crawl4ai"
            ]
            if not imports:
                continue
            pins = [
                child
                for child in ast.walk(node)
                if isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "_pin_egress_env"
            ]
            self.assertTrue(pins, node.name)
            self.assertLess(
                min(pin.lineno for pin in pins),
                min(imp.lineno for imp in imports),
                node.name,
            )
            checked += 1
        self.assertGreaterEqual(checked, 3)

    def test_init_worker_refuses_frozen_online_hub(self) -> None:
        constants = types.ModuleType("huggingface_hub.constants")
        constants.HF_HUB_OFFLINE = False  # type: ignore[attr-defined]
        constants.HF_HUB_DISABLE_TELEMETRY = False  # type: ignore[attr-defined]
        constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = False  # type: ignore[attr-defined]
        constants.ENDPOINT = "https://endpoint.invalid"  # type: ignore[attr-defined]
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(sys.modules, {"huggingface_hub.constants": constants}),
        ):
            tokenizer, reply = render_worker._init_worker({})
        self.assertIsNone(tokenizer)
        self.assertEqual(reply, {"status": "init_error", "code": "stack_config_unpinned"})

    def test_scoring_torch_enumeration(self) -> None:
        # D-6 enumerated arm: no hub/litellm fetch at torch import,
        # stated where the import happens.
        doc = scoring._require_torch.__doc__ or ""
        self.assertIn("BH27 D-6", doc)
        self.assertIn("TORCH_HOME", doc)


class DriftGuardTests(unittest.TestCase):
    """BH27 D-7: the whole block pinned in all nine copies."""

    def test_full_block_byte_identical(self) -> None:
        blocks = {
            _block_text(Path(module.__file__))  # type: ignore[arg-type]
            for module in BUILDERS
        }
        self.assertEqual(len(blocks), 1)

    def test_constants_equal_across_copies(self) -> None:
        for name in (
            "_EGRESS_OPT_OUTS",
            "_EGRESS_KEPT_NAMES",
            "_EGRESS_CREDENTIAL_BEARING_NAMES",
            "_CREDENTIAL_NAMES",
            "_CREDENTIAL_SUFFIXES",
            "_CREDENTIAL_SUBSTRINGS",
            "_CREDENTIAL_PREFIXES",
            "_REDIRECT_NAMES",
        ):
            values = [getattr(module, name) for module in BUILDERS]
            for value in values[1:]:
                self.assertEqual(value, values[0], name)


class MutantKillTests(unittest.TestCase):
    """Named mutants: green control, then the mutant must fail.

    Mutants are in-memory or on temp copies -- no tree source is
    rewritten, so no stale bytecode can survive them.
    """

    def test_mutant_python_prefix_removed_is_killed(self) -> None:
        # Anchor exact: the PYTHON prefix entry exists verbatim.
        block = _block_text(Path(render_worker.__file__))  # type: ignore[arg-type]
        self.assertIn('    "PYTHON",\n', block)
        with patch.dict(os.environ, {"PYTHONPYCACHEPREFIX": "/evil"}):
            control = render_worker._scrubbed_child_env()
            self.assertNotIn("PYTHONPYCACHEPREFIX", control)
            original = render_worker._CREDENTIAL_PREFIXES
            try:
                render_worker._CREDENTIAL_PREFIXES = tuple(  # type: ignore[misc]
                    prefix for prefix in original if prefix != "PYTHON"
                )
                mutant = render_worker._scrubbed_child_env()
            finally:
                render_worker._CREDENTIAL_PREFIXES = original  # type: ignore[misc]
        self.assertEqual(mutant.get("PYTHONPYCACHEPREFIX"), "/evil")

    def test_mutant_userinfo_identity_is_killed(self) -> None:
        with patch.dict(os.environ, {"HTTPS_PROXY": PROXY}, clear=True):
            control = render_worker._scrubbed_child_env()
            self.assertNotIn("sentinelpass", control["HTTPS_PROXY"])
            original = render_worker._strip_url_userinfo
            try:
                render_worker._strip_url_userinfo = lambda value: value  # type: ignore[misc]
                mutant = render_worker._scrubbed_child_env()
            finally:
                render_worker._strip_url_userinfo = original  # type: ignore[misc]
        self.assertIn("sentinelpass", mutant["HTTPS_PROXY"])

    def test_mutant_home_deleted_is_killed(self) -> None:
        with patch.dict(os.environ, {"HOME": "/sentinel-home"}):
            control = render_worker._scrubbed_child_env()
        self.assertTrue(Path(control["HOME"]).is_dir())
        mutant = {
            key: value for key, value in control.items() if key not in ("HOME", "USERPROFILE")
        }
        # The D-2 checker (isolated HOME present) rejects it, and
        # a child under it resolves the passwd home instead.
        self.assertNotIn("HOME", mutant)
        child = subprocess.run(
            [sys.executable, "-c", "from pathlib import Path; print(Path.home())"],
            env=mutant,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        self.assertNotEqual(child.stdout.strip(), control["HOME"])

    def test_mutant_constant_drift_is_killed_by_block_guard(self) -> None:
        # The D-7 executed shape: removing PYTHONPATH from one
        # copy's constants left the old predicate-only guard green.
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "copy.py"
            source = Path(render_worker.__file__).read_text(encoding="utf-8")  # type: ignore[arg-type]
            anchor = '        "PYTHONPATH",\n'
            self.assertIn(anchor, source)
            copy.write_text(source.replace(anchor, "", 1), encoding="utf-8")
            original_block = _block_text(Path(render_worker.__file__))  # type: ignore[arg-type]
            mutant_block = _block_text(copy)
        self.assertNotEqual(original_block, mutant_block)

        # Predicate source alone cannot see the drift:
        def predicate(block: str) -> str:
            start = block.index("def _is_credential_or_redirect")
            return block[start : block.index("\n\n\n", start)]

        self.assertEqual(predicate(original_block), predicate(mutant_block))


if __name__ == "__main__":
    unittest.main()
