"""Wave-28 egress repairs (BH28-7/17/18/19/20/24).

One scrub discipline, next ring: sdist_scope's allowlist builder
strips proxy/index userinfo by default (only its pip-install arm
keeps it), the credential/execution denylist covers the
SSLKEYLOGFILE/GCONV_PATH/KRB5*/compiler/generic-proxy/askpass
ring, isolated HOME is fresh per scrub call (never shared, never
under ambient TMPDIR, cleaned at process exit, TMPDIR isolated
inside it), ``_strip_url_userinfo`` only ever rewrites the
authority (query/fragment/backslash ``@`` never promotes a new
host, sensitive query credentials are dropped), the drift guard
discovers builders by census instead of trusting a hard-coded
tuple and pins wrapper/allowlist builders behaviourally, and
PYTHONSAFEPATH is forced by every builder.

No network: env-shape, filesystem-shape and socket-free child
probes only; ``.invalid`` hosts and sentinel values throughout.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model_protocol_lab import render_worker  # noqa: E402
from tests._test_conventions import nonempty_rglob  # noqa: E402
from tools import (  # noqa: E402
    artifact_manifest,
    artifact_smoke,
    coverage_gate,
    findings_guard,
    local_ci,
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

PROXY = "https://proxyuser:sentinelpass@proxy.invalid:8443"
INDEX = "https://indexuser:sentinelpass@index.invalid/simple"

# BH28-17: the 86/101 retained shapes from lane D, classified.
# Everything here must be absent from a scrubbed child.
STRIP28 = (
    "SSLKEYLOGFILE",
    "GCONV_PATH",
    "NLSPATH",
    "LOCPATH",
    "TZDIR",
    "HOSTALIASES",
    "RES_OPTIONS",
    "LOCALDOMAIN",
    "FONTCONFIG_FILE",
    "GNUTLS_SYSTEM_PRIORITY_FILE",
    "KRB5CCNAME",
    "KRB5_CONFIG",
    "KRB5_KTNAME",
    "GPG_AGENT_INFO",
    "AGE_IDENTITY",
    "SOPS_AGE_KEY_FILE",
    "FOO_PASSPHRASE",
    "FOO_ASKPASS",
    "FOO_ASKPASS_PROGRAM",
    "MY_PASSPHRASE_FILE",
    "FOO_BROWSER",
    "FOO_EDITOR",
    "MANPAGER",
    "LESS",
    "FOO_PROXY",
    "SOCKS_PROXY",
    "RSYNC_PROXY",
    "FOO_HOST",
    "FOO_SERVER",
    "FOO_REGISTRY",
    "FOO_MIRROR",
    "FOO_INDEX",
    "FOO_GATEWAY",
    "CC",
    "CXX",
    "LD",
    "AR",
    "MAKEFLAGS",
    "GOFLAGS",
    "RUSTFLAGS",
    "MAVEN_OPTS",
    "ANT_OPTS",
    "SBT_OPTS",
    "CMAKE_PREFIX_PATH",
    "PKG_CONFIG_PATH",
    "IPYTHONDIR",
    "JUPYTER_CONFIG_DIR",
    "JUPYTER_PATH",
    "MPLCONFIGDIR",
    "WGETRC",
    "VIMINIT",
    "EXINIT",
    "LUA_PATH",
    "LUA_CPATH",
    "LUA_INIT",
    "TCLLIBPATH",
    "AWKPATH",
    "FOO_LOGIN",
    "FOO_OTP",
    "FOO_PIN",
    "FOO_SEED",
    "FOO_MNEMONIC",
    "FOO_CERT",
    "FOO_PEM",
    "FOO_KEYSTORE",
    "FOO_CONNECTION",
    "FOO_CONNECT_STRING",
    "FOO_CLIENT_ID",
    "FOO_TENANT_ID",
    "FOO_SUBSCRIPTION_ID",
    "FOO_ACCOUNT_ID",
    "FOO_REFRESH",
    "FOO_ACCESS",
    "FOO_SIGNATURE",
    "FOO_SALT",
    "FOO_VAULT",
    "SUDO_USER",
    "CUPS_SERVER",
    "PULSE_SERVER",
    "WAYLAND_DISPLAY",
)
# Replaced with isolated/neutral values, never ambient.
REPLACED28 = ("USER", "LOGNAME", "TMPDIR", "TEMP", "TMP")
HOSTILE28 = dict.fromkeys(STRIP28 + REPLACED28, "sentinel-value")
HOSTILE28["FOO_PROXY"] = "https://u:sentinelpass@proxy.invalid:8443"
HOSTILE28["HTTPS_PROXY"] = PROXY
HOSTILE28["PIP_INDEX_URL"] = INDEX
HOSTILE28["HOME"] = "/sentinel-home"
HOSTILE28["PYTHONSAFEPATH"] = "0"


def _block_text(path: Path) -> str:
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


def _assert_common_discipline(
    case: unittest.TestCase, env: dict[str, str], *, keep_credentials: bool = False
) -> None:
    """The one discipline every builder must satisfy (BH28-20)."""
    retained = [name for name in STRIP28 if name in env]
    case.assertEqual(retained, [])
    case.assertEqual(env.get("PYTHONSAFEPATH"), "1")
    case.assertEqual(env.get("PYTHONNOUSERSITE"), "1")
    case.assertNotEqual(env.get("HOME"), "/sentinel-home")
    case.assertTrue(env.get("HOME"))
    for name in ("TMPDIR", "TEMP", "TMP"):
        case.assertNotEqual(env.get(name), "sentinel-value", name)
    if not keep_credentials:
        case.assertNotIn("sentinelpass", repr(env))
    case.assertNotIn("sentinel-value", repr(env))


class CredentialRingTests(unittest.TestCase):
    """BH28-17: next ring stripped by all nine scrub copies."""

    def test_all_nine_builders_strip_ring28(self) -> None:
        with patch.dict(os.environ, HOSTILE28):
            for module in BUILDERS:
                with self.subTest(builder=module.__name__):
                    _assert_common_discipline(self, module._scrubbed_child_env())

    def test_replaced_names_are_neutral_or_isolated(self) -> None:
        with patch.dict(os.environ, HOSTILE28):
            env = render_worker._scrubbed_child_env()
        self.assertNotEqual(env["USER"], "sentinel-value")
        self.assertNotEqual(env["LOGNAME"], "sentinel-value")
        home = Path(env["HOME"])
        for name in ("TMPDIR", "TEMP", "TMP"):
            self.assertEqual(Path(env[name]).parent, home, name)
            self.assertTrue(Path(env[name]).is_dir(), name)

    def test_sslkeylogfile_does_not_reach_child(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            keylog = str(Path(temp) / "keys.log")
            with patch.dict(os.environ, {"SSLKEYLOGFILE": keylog}):
                env = render_worker._scrubbed_child_env()
            self.assertNotIn("SSLKEYLOGFILE", env)
            child = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import ssl; print(ssl.create_default_context().keylog_filename)",
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertEqual(child.stdout.strip(), "None")

    def test_known_egress_names_survive_stripped_of_userinfo(self) -> None:
        ambient = {
            **HOSTILE28,
            "NO_PROXY": "localhost,.invalid",
            "no_proxy": "localhost",
            "FTP_PROXY": "ftp://u:sentinelpass@ftp.invalid:21",
        }
        with patch.dict(os.environ, ambient, clear=True):
            env = render_worker._scrubbed_child_env()
        self.assertEqual(env["HTTPS_PROXY"], "https://proxy.invalid:8443")
        self.assertEqual(env["PIP_INDEX_URL"], "https://index.invalid/simple")
        self.assertEqual(env["FTP_PROXY"], "ftp://ftp.invalid:21")
        # NO_PROXY is host egress config (bypass list), kept by
        # stated decision; it carries no credential.
        self.assertEqual(env["NO_PROXY"], "localhost,.invalid")
        self.assertEqual(env["no_proxy"], "localhost")


class SdistCleanEnvTests(unittest.TestCase):
    """BH28-7: sdist allowlist strips userinfo except install arm."""

    AMBIENT = {
        "PATH": "/usr/bin",
        "HTTPS_PROXY": PROXY,
        "https_proxy": PROXY,
        "PIP_INDEX_URL": INDEX,
        "PIP_EXTRA_INDEX_URL": INDEX,
        "PIP_CACHE_DIR": "/sentinel-cache",
        "NO_PROXY": "localhost",
        "HOME": "/sentinel-home",
        "SSLKEYLOGFILE": "/sentinel-keys",
        "CC": "sentinel-cc",
    }

    def test_default_clean_env_strips_userinfo_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, self.AMBIENT, clear=True):
                env = sdist_scope._clean_env(Path(temp))
            self.assertEqual(env["HTTPS_PROXY"], "https://proxy.invalid:8443")
            self.assertEqual(env["https_proxy"], "https://proxy.invalid:8443")
            self.assertEqual(env["PIP_INDEX_URL"], "https://index.invalid/simple")
            self.assertEqual(env["PIP_EXTRA_INDEX_URL"], "https://index.invalid/simple")
            self.assertNotIn("sentinelpass", repr(env))
            self.assertNotIn("PIP_CACHE_DIR", env)
            self.assertNotIn("SSLKEYLOGFILE", env)
            self.assertNotIn("CC", env)
            self.assertEqual(env["PYTHONSAFEPATH"], "1")
            self.assertEqual(env["TMPDIR"], temp)
            self.assertNotEqual(env["HOME"], "/sentinel-home")

    def test_install_arm_keeps_userinfo_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            with patch.dict(os.environ, self.AMBIENT, clear=True):
                env = sdist_scope._clean_env(Path(temp), keep_egress_credentials=True)
            self.assertEqual(env["HTTPS_PROXY"], PROXY)
            self.assertEqual(env["PIP_INDEX_URL"], INDEX)
            self.assertEqual(env["PIP_CACHE_DIR"], "/sentinel-cache")

    def test_verify_wiring_install_vs_shipped_code(self) -> None:
        # Source pin: pip installs get the keep arm; venv, origin
        # probe and shipped-code pytest get the stripped env.
        source = Path(sdist_scope.__file__).read_text(encoding="utf-8")  # type: ignore[arg-type]
        self.assertIn("install_env = _clean_env(tmp, keep_egress_credentials=True)", source)
        for label in ("install pip lock", "install build stack", "install dev-hf lock"):
            self.assertRegex(source, rf'env=install_env,\s+label="{label}"')
        for label in ("create venv", "install the sdist", "package origin probe"):
            self.assertRegex(source, rf'env=env,\s+label="{label}"')
        self.assertIn('env=env,\n        label="sdist-only collection"', source)
        self.assertIn('env=env,\n            label="sdist-only run"', source)


class IsolatedHomeTests(unittest.TestCase):
    """BH28-18: per-call HOME, no ambient TMPDIR, cleanup."""

    def test_home_unique_per_call_and_plant_not_shared(self) -> None:
        with patch.dict(os.environ, {"HOME": "/sentinel-home"}):
            first = render_worker._scrubbed_child_env()
            token = Path(first["HOME"]) / ".cache" / "huggingface" / "token"
            token.parent.mkdir(parents=True)
            token.write_text("planted-sentinel", encoding="utf-8")
            second = render_worker._scrubbed_child_env()
        self.assertNotEqual(first["HOME"], second["HOME"])
        self.assertFalse((Path(second["HOME"]) / ".cache" / "huggingface" / "token").exists())
        self.assertTrue(Path(second["HOME"]).is_dir())
        if os.name != "nt":
            mode = stat.S_IMODE(Path(second["HOME"]).stat().st_mode)
            self.assertEqual(mode, 0o700)

    def test_home_not_under_ambient_tmpdir(self) -> None:
        with tempfile.TemporaryDirectory() as ambient_tmp:
            with patch.dict(
                os.environ,
                {"TMPDIR": ambient_tmp, "TEMP": ambient_tmp, "TMP": ambient_tmp},
            ):
                env = render_worker._scrubbed_child_env()
            self.assertNotEqual(Path(env["HOME"]).parent, Path(ambient_tmp))
            self.assertNotIn(ambient_tmp, env["HOME"])
            self.assertNotEqual(env["TMPDIR"], ambient_tmp)

    def test_deleted_home_is_not_reused(self) -> None:
        first = render_worker._scrubbed_child_env()
        shutil.rmtree(first["HOME"])
        second = render_worker._scrubbed_child_env()
        self.assertNotEqual(first["HOME"], second["HOME"])
        self.assertTrue(Path(second["HOME"]).is_dir())

    def test_home_cleaned_at_process_exit(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r});"
            "from model_protocol_lab import render_worker;"
            "print(render_worker._scrubbed_child_env()['HOME'])"
        )
        child = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
            env={**os.environ, "PYTHONNOUSERSITE": "1"},
        )
        home = child.stdout.strip()
        self.assertTrue(home)
        self.assertFalse(Path(home).exists(), f"isolated HOME leaked: {home}")


class StripUrlUserinfoTests(unittest.TestCase):
    """BH28-19: authority-only rewriting; query credentials drop."""

    def _strip_url(self, value: str) -> str:
        return render_worker._strip_url_userinfo(value)

    def test_query_fragment_backslash_at_never_promotes_host(self) -> None:
        cases = {
            "https://proxy.invalid:8443?@evil.invalid:8443": (
                "https://proxy.invalid:8443?@evil.invalid:8443"
            ),
            "https://proxy.invalid:8443#@evil.invalid": (
                "https://proxy.invalid:8443#@evil.invalid"
            ),
            r"https://proxy.invalid\@evil.invalid/": r"https://proxy.invalid\@evil.invalid/",
            "https://u:sentinelpass@proxy.invalid:8443?next=@evil.invalid": (
                "https://proxy.invalid:8443?next=@evil.invalid"
            ),
            "https://u:sentinelpass@proxy.invalid/path@evil": ("https://proxy.invalid/path@evil"),
            r"https://u:sentinelpass@proxy.invalid\path": r"https://proxy.invalid\path",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(self._strip_url(value), expected)
                self.assertEqual(self._strip_url(expected), expected)  # idempotent

    def test_backslash_scheme_spelling_strips_credentials(self) -> None:
        self.assertEqual(
            self._strip_url(r"https:/\proxyuser:sentinelpass@proxy.invalid:8443"),
            r"https:/\proxy.invalid:8443",
        )
        self.assertEqual(
            self._strip_url(r"https:\\proxyuser:sentinelpass@proxy.invalid:8443"),
            r"https:\\proxy.invalid:8443",
        )

    def test_sensitive_query_and_fragment_params_dropped(self) -> None:
        self.assertEqual(
            self._strip_url("https://index.invalid/simple?token=sentineltoken&x=1"),
            "https://index.invalid/simple?x=1",
        )
        self.assertEqual(
            self._strip_url("https://u:sentinelpass@index.invalid/simple?api_key=sentineltoken"),
            "https://index.invalid/simple",
        )
        self.assertEqual(
            self._strip_url("https://index.invalid/simple#access_token=sentineltoken&y=2"),
            "https://index.invalid/simple#y=2",
        )
        self.assertEqual(
            self._strip_url("https://index.invalid/simple?next=https://u:sentinelpass@h.invalid/"),
            "https://index.invalid/simple?next=https://h.invalid/",
        )

    def test_normal_shapes_still_strip(self) -> None:
        self.assertEqual(self._strip_url(PROXY), "https://proxy.invalid:8443")
        self.assertEqual(self._strip_url("u:sentinelpass@proxy.invalid:8443"), "proxy.invalid:8443")
        self.assertEqual(self._strip_url("proxy.invalid:8443"), "proxy.invalid:8443")
        self.assertEqual(
            self._strip_url("socks5://u:sentinelpass@proxy.invalid:1080"),
            "socks5://proxy.invalid:1080",
        )
        self.assertEqual(
            self._strip_url("https://user%40name:sentinelpass@proxy.invalid"),
            "https://proxy.invalid",
        )


class SafePathTests(unittest.TestCase):
    """BH28-24: PYTHONSAFEPATH forced, script dir cannot shadow."""

    def test_forced_even_when_ambient_disables(self) -> None:
        with patch.dict(os.environ, {"PYTHONSAFEPATH": "0"}):
            for module in BUILDERS:
                with self.subTest(builder=module.__name__):
                    self.assertEqual(module._scrubbed_child_env()["PYTHONSAFEPATH"], "1")

    def test_script_dir_shadow_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "json.py").write_text('MARKER = "shadow"\n', encoding="utf-8")
            script = root / "probe.py"
            script.write_text(
                "import json; print(getattr(json, 'MARKER', 'real'))\n", encoding="utf-8"
            )
            control_env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
            control_env["PYTHONNOUSERSITE"] = "1"
            control = subprocess.run(
                [sys.executable, str(script)],
                env=control_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertEqual(control.stdout.strip(), "shadow")
            scrubbed = render_worker._scrubbed_child_env()
            child = subprocess.run(
                [sys.executable, str(script)],
                env=scrubbed,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertEqual(child.stdout.strip(), "real")


# --- BH28-20: discovery census + wrapper/allowlist pinning ---

BUILDER_NAME_RE = re.compile(
    r"^(_scrubbed_child_env|_worker_environment|_git_child_env|git_env|"
    r"_git_environment|tool_environment|_environment|smoke_env|_clean_env|"
    r"_build_env|_pin_hub_offline_env|_pin_egress_env|_pin_vllm_environment)$"
)

EXPECTED_BUILDERS = {
    ("model_protocol_lab/backends.py", "_pin_hub_offline_env"),
    ("model_protocol_lab/doctor.py", "_pin_hub_offline_env"),
    ("model_protocol_lab/render_worker.py", "_pin_hub_offline_env"),
    ("model_protocol_lab/render_worker.py", "_scrubbed_child_env"),
    ("model_protocol_lab/render_worker.py", "_worker_environment"),
    ("model_protocol_lab/servingbackends.py", "_pin_vllm_environment"),
    ("tools/artifact_manifest.py", "_scrubbed_child_env"),
    ("tools/artifact_smoke.py", "_scrubbed_child_env"),
    ("tools/artifact_smoke.py", "smoke_env"),
    ("tools/cocoindex_agent_search.py", "_environment"),
    ("tools/cocoindex_agent_search.py", "_git_child_env"),
    ("tools/cocoindex_agent_search.py", "_scrubbed_child_env"),
    ("tools/coverage_gate.py", "_scrubbed_child_env"),
    ("tools/coverage_gate.py", "git_env"),
    ("tools/crawl4ai_research.py", "_pin_egress_env"),
    ("tools/crawl4ai_tool.py", "_scrubbed_child_env"),
    ("tools/crawl4ai_tool.py", "tool_environment"),
    ("tools/local_ci.py", "_environment"),
    ("tools/local_ci.py", "_git_environment"),
    ("tools/local_ci.py", "_scrubbed_child_env"),
    ("tools/release_build.py", "_build_env"),
    ("tools/release_build.py", "_scrubbed_child_env"),
    ("tools/sdist_scope.py", "_clean_env"),
    ("tools/sdist_scope.py", "_scrubbed_child_env"),
}

# Inline allowlist env constructions (env/child_env assigned a
# dict/dictcomp reading os.environ, or an empty dict filled by
# passthrough): (file, enclosing function).
EXPECTED_INLINE = {
    ("tools/artifact_manifest.py", "_expected_catalog_bytes"),
    ("tools/artifact_manifest.py", "_build_wheel"),
    ("tools/artifact_smoke.py", "smoke_env"),
    ("tools/findings_guard.py", "deepsource_status"),
    ("tools/release_build.py", "_build_env"),
    ("tools/sdist_scope.py", "_clean_env"),
}


def _discover_builders(root: Path) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for base in ("model_protocol_lab", "tools"):
        for path in sorted(nonempty_rglob(root / base, "*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and BUILDER_NAME_RE.match(node.name):
                    found.add((path.relative_to(root).as_posix(), node.name))
    return found


def _discover_inline(root: Path) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for base in ("model_protocol_lab", "tools"):
        for path in sorted(nonempty_rglob(root / base, "*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for fn in ast.walk(tree):
                if not isinstance(fn, ast.FunctionDef):
                    continue
                for node in ast.walk(fn):
                    target = None
                    value = None
                    if isinstance(node, ast.Assign) and len(node.targets) == 1:
                        target, value = node.targets[0], node.value
                    elif isinstance(node, ast.AnnAssign):
                        target, value = node.target, node.value
                    if not (
                        isinstance(target, ast.Name)
                        and target.id in ("env", "child_env")
                        and isinstance(value, (ast.Dict, ast.DictComp))
                    ):
                        continue
                    segment = ast.dump(value)
                    if "environ" in segment or (isinstance(value, ast.Dict) and not value.keys):
                        found.add((path.relative_to(root).as_posix(), fn.name))
    return found


class DriftGuardDiscoveryTests(unittest.TestCase):
    """BH28-20: census discovers builders; wrappers pinned."""

    def test_builder_census_matches_registry(self) -> None:
        self.assertEqual(_discover_builders(REPO_ROOT), EXPECTED_BUILDERS)

    def test_inline_allowlist_census_matches_registry(self) -> None:
        self.assertEqual(_discover_inline(REPO_ROOT), EXPECTED_INLINE)

    def test_scrub_copies_discovered_and_byte_identical(self) -> None:
        copies = sorted(
            rel for rel, name in _discover_builders(REPO_ROOT) if name == "_scrubbed_child_env"
        )
        self.assertEqual(len(copies), 9)
        blocks = {_block_text(REPO_ROOT / rel) for rel in copies}
        self.assertEqual(len(blocks), 1)

    def test_pin_hub_copies_byte_identical(self) -> None:
        segments = set()
        for rel, name in sorted(_discover_builders(REPO_ROOT)):
            if name != "_pin_hub_offline_env":
                continue
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for node in ast.parse(source).body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    segments.add(ast.get_source_segment(source, node))
        self.assertEqual(len(segments), 3 - 2)  # one identical segment
        self.assertNotIn(None, segments)

    def test_wrapper_and_allowlist_builders_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, HOSTILE28):
                envs: dict[str, tuple[dict[str, str], bool]] = {
                    "render_worker": (render_worker._worker_environment(), False),
                    "ccc_git": (cocoindex._git_child_env(), False),
                    "ccc_env": (cocoindex._environment(root, root / "c", root / "r"), True),
                    "coverage_git": (coverage_gate.git_env(), False),
                    "crawl_tool": (crawl4ai.tool_environment(root), True),
                    "local_ci_git": (local_ci._git_environment(), False),
                    "local_ci_env": (local_ci._environment(root, root / "w"), False),
                    "smoke": (artifact_smoke.smoke_env(), False),
                    "release_build": (release_build._build_env(root, 0), False),
                    "sdist_clean": (sdist_scope._clean_env(root), False),
                }
            # Fixed-root wrappers stay byte-stable across calls, so
            # daemon fingerprints do not churn with the fresh scrub
            # HOME (BH28-18).
            with patch.dict(os.environ, HOSTILE28):
                self.assertEqual(
                    cocoindex._environment(root, root / "c", root / "r"), envs["ccc_env"][0]
                )
                self.assertEqual(crawl4ai.tool_environment(root), envs["crawl_tool"][0])
                self.assertEqual(local_ci._environment(root, root / "w"), envs["local_ci_env"][0])
            for name, (env, keep) in envs.items():
                with self.subTest(builder=name):
                    _assert_common_discipline(self, env, keep_credentials=keep)
                    if name in ("ccc_env", "crawl_tool", "local_ci_env"):
                        # Fixed isolated roots: TMPDIR under the root,
                        # HOME under the root (daemon fingerprint
                        # stability is preserved by the wrapper).
                        self.assertTrue(env["HOME"].startswith(str(root)), env["HOME"])
                        self.assertTrue(env["TMPDIR"].startswith(str(root)), env["TMPDIR"])

    def test_findings_guard_allowlist_pinned(self) -> None:
        seen: dict[str, object] = {}

        def runner(*args: object, **kwargs: object) -> object:
            seen.update(kwargs)
            return types.SimpleNamespace(returncode=1, stdout="")

        ambient = {
            **HOSTILE28,
            "DEEPSOURCE_TOKEN": "ds-sentinel",
            "PATH": "/usr/bin",
            "TEMP": "/sentinel-temp",
            "TMP": "/sentinel-temp",
            "TMPDIR": "/sentinel-temp",
        }
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, ambient, clear=True),
        ):
            findings_guard.deepsource_status(
                "o/r",
                "a" * 40,
                Path(temp),
                runner,  # type: ignore[arg-type]
            )
        env = seen["env"]
        self.assertIsInstance(env, dict)
        assert isinstance(env, dict)
        self.assertEqual(env["PYTHONSAFEPATH"], "1")
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertNotEqual(env["HOME"], "/sentinel-home")
        for name in ("TMPDIR", "TEMP", "TMP"):
            self.assertEqual(Path(env[name]).parent, Path(env["HOME"]), name)
        self.assertNotIn("sentinelpass", repr(env))
        self.assertNotIn("SSLKEYLOGFILE", env)

    def test_artifact_manifest_inline_builders_pinned(self) -> None:
        captured: list[dict[str, str]] = []

        def fake_run(*args: object, **kwargs: object) -> object:
            captured.append(kwargs["env"])  # type: ignore[arg-type]
            return types.SimpleNamespace(returncode=0, stdout=b"{}")

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with (
                patch.dict(os.environ, HOSTILE28),
                patch.object(artifact_manifest.subprocess, "run", fake_run),
            ):
                artifact_manifest._expected_catalog_bytes(root)
                with self.assertRaises(artifact_manifest.ManifestFailure):
                    artifact_manifest._build_wheel(root, root / "out", 0)
        self.assertEqual(len(captured), 2)
        for env in captured:
            _assert_common_discipline(self, env)


class MutantKillTests(unittest.TestCase):
    """Named mutants, in-memory/temp only; revert byte-exact."""

    def test_mutant_sslkeylogfile_ring_removed_is_killed(self) -> None:
        block = _block_text(Path(render_worker.__file__))  # type: ignore[arg-type]
        self.assertIn('"SSLKEYLOGFILE",', block)
        with patch.dict(os.environ, {"SSLKEYLOGFILE": "/sentinel-keys"}):
            self.assertNotIn("SSLKEYLOGFILE", render_worker._scrubbed_child_env())
            names, substrings = (
                render_worker._CREDENTIAL_NAMES,
                render_worker._CREDENTIAL_SUBSTRINGS,
            )
            try:
                render_worker._CREDENTIAL_NAMES = frozenset(  # type: ignore[misc]
                    n for n in names if n != "SSLKEYLOGFILE"
                )
                render_worker._CREDENTIAL_SUBSTRINGS = tuple(  # type: ignore[misc]
                    s for s in substrings if s != "KEYLOG"
                )
                mutant = render_worker._scrubbed_child_env()
            finally:
                render_worker._CREDENTIAL_NAMES = names  # type: ignore[misc]
                render_worker._CREDENTIAL_SUBSTRINGS = substrings  # type: ignore[misc]
        self.assertEqual(mutant.get("SSLKEYLOGFILE"), "/sentinel-keys")
        self.assertIs(render_worker._CREDENTIAL_NAMES, names)

    def test_mutant_proxy_suffix_removed_is_killed(self) -> None:
        with patch.dict(os.environ, {"FOO_PROXY": PROXY}):
            self.assertNotIn("FOO_PROXY", render_worker._scrubbed_child_env())
            suffixes = render_worker._CREDENTIAL_SUFFIXES
            try:
                render_worker._CREDENTIAL_SUFFIXES = tuple(  # type: ignore[misc]
                    s for s in suffixes if s != "_PROXY"
                )
                mutant = render_worker._scrubbed_child_env()
            finally:
                render_worker._CREDENTIAL_SUFFIXES = suffixes  # type: ignore[misc]
        self.assertIn("sentinelpass", mutant["FOO_PROXY"])

    def test_mutant_old_strip_algorithm_is_killed(self) -> None:
        def old_strip(value: str) -> str:
            scheme, separator, rest = value.partition("://")
            if not separator:
                scheme, rest = "", value
            authority, slash, tail = rest.partition("/")
            if "@" not in authority:
                return value
            rebuilt = authority.rpartition("@")[2] + slash + tail
            return f"{scheme}://{rebuilt}" if separator else rebuilt

        value = "https://proxy.invalid:8443?@evil.invalid:8443"
        self.assertEqual(old_strip(value), "https://evil.invalid:8443")
        self.assertEqual(render_worker._strip_url_userinfo(value), value)

    def test_mutant_sdist_verbatim_is_killed(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, SdistCleanEnvTests.AMBIENT, clear=True),
        ):
            control = sdist_scope._clean_env(Path(temp))
            self.assertNotIn("sentinelpass", repr(control))
            original = sdist_scope._strip_url_userinfo
            try:
                sdist_scope._strip_url_userinfo = lambda v: v  # type: ignore[misc]
                mutant = sdist_scope._clean_env(Path(temp))
            finally:
                sdist_scope._strip_url_userinfo = original  # type: ignore[misc]
        self.assertIn("sentinelpass", repr(mutant))
        self.assertIs(sdist_scope._strip_url_userinfo, original)

    def test_mutant_shared_home_is_killed(self) -> None:
        original = render_worker._fresh_isolated_home
        shared = original()
        try:
            render_worker._fresh_isolated_home = lambda: shared  # type: ignore[misc]
            first = render_worker._scrubbed_child_env()
            second = render_worker._scrubbed_child_env()
        finally:
            render_worker._fresh_isolated_home = original  # type: ignore[misc]
        # The uniqueness checker rejects the shared-HOME mutant.
        self.assertEqual(first["HOME"], second["HOME"])
        with self.assertRaises(AssertionError):
            self.assertNotEqual(first["HOME"], second["HOME"])
        self.assertIs(render_worker._fresh_isolated_home, original)

    def test_mutant_safepath_removed_is_killed(self) -> None:
        env = render_worker._scrubbed_child_env()
        self.assertEqual(env["PYTHONSAFEPATH"], "1")
        mutant = {k: v for k, v in env.items() if k != "PYTHONSAFEPATH"}
        with self.assertRaises(AssertionError):
            _assert_common_discipline(self, mutant)

    def test_mutant_tenth_copy_discovered_by_census(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for base in ("model_protocol_lab", "tools"):
                shutil.copytree(
                    REPO_ROOT / base,
                    root / base,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
            (root / "tools" / "tenth_builder.py").write_text(
                "def _scrubbed_child_env():\n    return {}\n", encoding="utf-8"
            )
            discovered = _discover_builders(root)
        self.assertIn(("tools/tenth_builder.py", "_scrubbed_child_env"), discovered)
        self.assertNotEqual(discovered, EXPECTED_BUILDERS)

    def test_mutant_block_drift_is_killed(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "copy.py"
            source = Path(render_worker.__file__).read_text(encoding="utf-8")  # type: ignore[arg-type]
            anchor = '        "SSLKEYLOGFILE",\n'
            self.assertIn(anchor, source)
            copy.write_text(source.replace(anchor, "", 1), encoding="utf-8")
            self.assertNotEqual(
                _block_text(Path(render_worker.__file__)),  # type: ignore[arg-type]
                _block_text(copy),
            )


class IsolatedHomeBranchTests(unittest.TestCase):
    """BH28-18: cleanup removes planted homes; mkdtemp falls back."""

    def test_cleanup_removes_registered_homes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            planted = Path(temp) / "planted-home"
            planted.mkdir()
            (planted / "token").write_text("sentinel", encoding="utf-8")
            render_worker._ISOLATED_HOMES.append(str(planted))
            try:
                render_worker._cleanup_isolated_homes()
            finally:
                if str(planted) in render_worker._ISOLATED_HOMES:
                    render_worker._ISOLATED_HOMES.remove(str(planted))
            self.assertFalse(planted.exists())

    def test_fresh_home_falls_back_when_base_unusable(self) -> None:
        real_mkdtemp = tempfile.mkdtemp
        calls: list[str | None] = []

        def flaky_mkdtemp(prefix: str = "", dir: str | None = None) -> str:
            calls.append(dir)
            if dir is not None:
                raise OSError("base unusable")
            return real_mkdtemp(prefix=prefix)

        with patch.object(tempfile, "mkdtemp", flaky_mkdtemp):
            home = render_worker._fresh_isolated_home()
        try:
            self.assertTrue(Path(home, "tmp").is_dir())
            self.assertEqual(calls[-1], None)
        finally:
            shutil.rmtree(home, ignore_errors=True)
            if home in render_worker._ISOLATED_HOMES:
                render_worker._ISOLATED_HOMES.remove(home)


if __name__ == "__main__":
    unittest.main()
