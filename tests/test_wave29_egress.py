"""Wave-29 egress repairs (BH29-13..19, lane D reconstruction).

Dispositions, none suppressed:
- BH29-13 drift-guard census: nested/class/async/lambda/alias/
  renamed/inline/example-dir builder shapes are censused, not just
  top-level known-name defs in two directories.
- BH29-14 shared wrapper HOMEs: fixed roots stay byte-stable
  (daemon fingerprints; same operator trust domain is the named
  compensating control for plant persistence) but are created and
  repaired to 0700, never 0755/0770 under a permissive umask.
- BH29-15 TMPDIR fallback: the isolated-HOME fallback never lands
  under ambient TMPDIR/TEMP/TMP, even in a fresh process where
  tempfile has not yet cached a tempdir.
- BH29-16 userinfo: protocol-relative authorities, encoded and
  hyphenated sensitive query keys, matrix parameters, nested and
  percent-encoded nested userinfo, and key=value fragment
  parameters are stripped; a bare path-segment or bare-fragment
  credential remains the stated bound.
- BH29-17 credential ring: the 147/234 retained shapes strip
  except the benign kept set (PATH/TZ/LANG/LC_ALL/LANGUAGE/
  NO_PROXY/no_proxy); NOTIFY_SOCKET spoofing is closed.
- BH29-18 opt-outs: findings_guard forces the eight opt-outs;
  the ccc first-download arm is the one stated exception (exactly
  the two offline spellings absent, the other six forced).
- BH29-19 PYTHONPATH sitecustomize (info): ambient PYTHONPATH
  strips, builders set exactly the derived source root, no
  sitecustomize/usercustomize ships at that root, and
  PYTHONSAFEPATH keeps a cwd plant from executing. A plant inside
  the source root itself would execute -- that root is the
  checkout under test, the named bound.

Checkout-only: this module imports tools/ builders and censuses
examples/, so it needs a tests/CHECKOUT_ONLY entry at integration
(coordinator-owned; not registered here).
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

OPT_OUTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
}

# BH29-17: probe3 retained_verbatim (147) minus the benign kept set.
STRIP29 = (
    "GLIBC_TUNABLES",
    "MALLOC_CHECK_",
    "ASAN_OPTIONS",
    "UBSAN_OPTIONS",
    "TSAN_OPTIONS",
    "LSAN_OPTIONS",
    "MSAN_OPTIONS",
    "GCOV_PREFIX",
    "CLASSPATH",
    "DOTNET_ROOT",
    "NUGET_PACKAGES",
    "VCPKG_ROOT",
    "KSH_ENV",
    "PROMPT_COMMAND",
    "PS4",
    "BASHOPTS",
    "SHELLOPTS",
    "CDPATH",
    "GLOBIGNORE",
    "IFS",
    "INPUTRC",
    "HISTFILE",
    "TERMINFO",
    "TERMINFO_DIRS",
    "MANPATH",
    "INFOPATH",
    "TCL_LIBRARY",
    "TK_LIBRARY",
    "R_LIBS",
    "R_LIBS_USER",
    "JULIA_DEPOT_PATH",
    "OCTAVE_PATH",
    "MATLABPATH",
    "MAXIMA_PREFIX",
    "GUILE_LOAD_PATH",
    "CHICKEN_REPOSITORY",
    "RACKETPLTCOLLECTS",
    "GOPATH",
    "GOCACHE",
    "GOMODCACHE",
    "GOPROXY",
    "GOSUMDB",
    "GONOSUMDB",
    "GOINSECURE",
    "GONOSUMCHECK",
    "GO111MODULE",
    "YARN_CACHE_FOLDER",
    "DENO_DIR",
    "BUN_INSTALL",
    "NVM_DIR",
    "FNM_DIR",
    "HATCH_DATA_DIR",
    "TWINE_USERNAME",
    "HOMEBREW_PREFIX",
    "MAMBA_ROOT_PREFIX",
    "MICROMAMBA_EXE",
    "SCCACHE_DIR",
    "CCACHE_DIR",
    "DISTCC_HOSTS",
    "ICECC_VERSION",
    "GCLOUD_PROJECT",
    "GOOGLE_CLOUD_PROJECT",
    "KUBECACHEDIR",
    "TF_PLUGIN_CACHE_DIR",
    "TF_DATA_DIR",
    "ANSIBLE_CONFIG",
    "ANSIBLE_REMOTE_USER",
    "COMPOSE_FILE",
    "COMPOSE_PROJECT_NAME",
    "SSH_CONFIG",
    "GPG_TTY",
    "HGRCPATH",
    "SVN_CONFIG_DIR",
    "P4PORT",
    "P4USER",
    "CVSROOT",
    "LDAPCONF",
    "LDAPRC",
    "LDAPPASS",
    "PGHOST",
    "PGPORT",
    "PGUSER",
    "PGDATABASE",
    "PGSSLMODE",
    "PGSERVICE",
    "PGOPTIONS",
    "MYSQL_USER",
    "SENTRY_ENVIRONMENT",
    "DD_ENV",
    "NEW_RELIC_APP_NAME",
    "OS_USERNAME",
    "OS_PROJECT_NAME",
    "SWIFT_USERNAME",
    "FLY_ORG",
    "VERCEL_ORG_ID",
    "XDG_CONFIG_DIRS",
    "XDG_DATA_DIRS",
    "XDG_MENU_PREFIX",
    "XDG_CURRENT_DESKTOP",
    "NOTIFY_SOCKET",
    "WATCHDOG_USEC",
    "LISTEN_FDS",
    "INVOCATION_ID",
    "JOURNAL_STREAM",
    "SYSTEMD_PAGER",
    "GNOME_KEYRING_CONTROL",
    "SSL_CERT_PATH",
    "SSL_CIPHER_LIST",
    "NSSDB",
    "PKCS11_MODULE",
    "P11_KIT_CONFIG",
    "SOFTHSM2_CONF",
    "GSSAPI_CONFIG",
    "SASL_PATH",
    "HEIMDAL_CONFIG",
    "HELM_REGISTRY_CONFIG",
    "FOO_KEYFILE",
    "FOO_IDENTITY",
    "FOO_IDENTITY_FILE",
    "FOO_CRED",
    "FOO_CREDS",
    "FOO_PWD_FILE",
    "FOO_SHADOW",
    "FOO_DECRYPT",
    "FOO_CIPHER",
    "FOO_HMAC",
    "FOO_MAC",
    "FOO_NONCE",
    "FOO_TOTP",
    "FOO_MFA",
    "FOO_2FA",
    "FOO_RECOVERY",
    "FOO_BACKUP_CODE",
    "FOO_INVITE",
    "FOO_DID",
    "FOO_WALLET",
    "FOO_XPRV",
    "FOO_XPUB",
    "FOO_BIP39",
    "FOO_ENTROPY",
)
KEPT29 = ("PATH", "TZ", "LANG", "LC_ALL", "LANGUAGE", "NO_PROXY", "no_proxy")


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


class CredentialRing29Tests(unittest.TestCase):
    """BH29-17: retained ring strips in all nine copies."""

    def test_all_nine_builders_strip_ring29(self) -> None:
        hostile = dict.fromkeys(STRIP29 + KEPT29, "sentinel-value")
        hostile["GOPROXY"] = "https://u:sentinelpass@goproxy.invalid,direct"
        hostile["CVSROOT"] = ":pserver:u:sentinelpass@cvs.invalid:/repo"
        hostile["P4PORT"] = "ssl:u:sentinelpass@p4.invalid:1666"
        with patch.dict(os.environ, hostile):
            for module in BUILDERS:
                with self.subTest(builder=module.__name__):
                    env = module._scrubbed_child_env()
                    self.assertEqual([n for n in STRIP29 if n in env], [])
                    self.assertNotIn("sentinelpass", repr(env))
                    for name in KEPT29:
                        self.assertEqual(env.get(name), "sentinel-value", name)

    def test_notify_socket_spoof_closed(self) -> None:
        with patch.dict(os.environ, {"NOTIFY_SOCKET": "/sentinel.sock"}):
            env = render_worker._scrubbed_child_env()
        self.assertNotIn("NOTIFY_SOCKET", env)
        mutant = {**env, "NOTIFY_SOCKET": "/sentinel.sock"}
        self.assertIn("NOTIFY_SOCKET", mutant)

    def test_mutant_notify_ring_removed_is_killed(self) -> None:
        # BH30-11 added the NOTIFY_ prefix, so the mutant must
        # remove both the exact name and the prefix to retain.
        names = render_worker._CREDENTIAL_NAMES
        prefixes = render_worker._CREDENTIAL_PREFIXES
        self.assertIn("NOTIFY_SOCKET", names)
        self.assertIn("NOTIFY_", prefixes)
        with patch.dict(os.environ, {"NOTIFY_SOCKET": "/sentinel.sock"}):
            self.assertNotIn("NOTIFY_SOCKET", render_worker._scrubbed_child_env())
            try:
                render_worker._CREDENTIAL_NAMES = frozenset(  # type: ignore[misc]
                    n for n in names if n != "NOTIFY_SOCKET"
                )
                render_worker._CREDENTIAL_PREFIXES = tuple(  # type: ignore[misc]
                    p for p in prefixes if p != "NOTIFY_"
                )
                mutant = render_worker._scrubbed_child_env()
            finally:
                render_worker._CREDENTIAL_NAMES = names  # type: ignore[misc]
                render_worker._CREDENTIAL_PREFIXES = prefixes  # type: ignore[misc]
        self.assertEqual(mutant.get("NOTIFY_SOCKET"), "/sentinel.sock")
        self.assertIs(render_worker._CREDENTIAL_NAMES, names)

    def test_scrub_copies_byte_identical(self) -> None:
        blocks = {_block_text(Path(m.__file__)) for m in BUILDERS}  # type: ignore[arg-type]
        self.assertEqual(len(blocks), 1)


class Userinfo29Tests(unittest.TestCase):
    """BH29-16: residual userinfo shapes strip; path is the bound."""

    CASES = (
        ("//u:sentinelpass@proxy.invalid:8443", "//proxy.invalid:8443"),
        (
            "https://index.invalid/simple?api-key=sentineltoken&x=1",
            "https://index.invalid/simple?x=1",
        ),
        (
            "https://index.invalid/simple?x-api-key=sentineltoken&x=1",
            "https://index.invalid/simple?x=1",
        ),
        (
            "https://index.invalid/simple?%74oken=sentineltoken&x=1",
            "https://index.invalid/simple?x=1",
        ),
        ("https://index.invalid/simple;token=sentineltoken", "https://index.invalid/simple"),
        (
            "https://index.invalid/simple#token=sentineltoken&y=2",
            "https://index.invalid/simple#y=2",
        ),
        (
            "https://index.invalid/simple?next=u:sentinelpass@evil.invalid",
            "https://index.invalid/simple?next=evil.invalid",
        ),
        (
            "https://index.invalid/simple?next=//u:sentinelpass@evil.invalid/",
            "https://index.invalid/simple?next=//evil.invalid/",
        ),
        ("https://index.invalid/simple?key=sentineltoken&x=1", "https://index.invalid/simple?x=1"),
        ("https://index.invalid/simple?private_key=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?session=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?cookie=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?jwt=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?bearer=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?pwd=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?otp=sentineltoken", "https://index.invalid/simple"),
        ("https://index.invalid/simple?sig=sentineltoken", "https://index.invalid/simple"),
        (
            "https://index.invalid/simple?AWSAccessKeyId=sentineltoken",
            "https://index.invalid/simple",
        ),
        ("https://index.invalid/simple?token&x=1", "https://index.invalid/simple?x=1"),
    )

    def test_residual_shapes_strip(self) -> None:
        for value, expected in self.CASES:
            with self.subTest(value=value):
                self.assertEqual(render_worker._strip_url_userinfo(value), expected)

    def test_encoded_nested_userinfo_dropped(self) -> None:
        value = (
            "https://index.invalid/simple?redirect="
            "https%3A%2F%2Fu%3Asentinelpass%40evil.invalid%2F&x=1"
        )
        out = render_worker._strip_url_userinfo(value)
        self.assertNotIn("sentinelpass", out)
        self.assertIn("x=1", out)

    def test_path_segment_is_stated_bound(self) -> None:
        value = "https://index.invalid/simple/sentineltoken/"
        self.assertEqual(render_worker._strip_url_userinfo(value), value)
        fragment = "https://index.invalid/simple#sentineltoken"
        self.assertEqual(render_worker._strip_url_userinfo(fragment), fragment)
        block = _block_text(Path(render_worker.__file__))  # type: ignore[arg-type]
        self.assertIn("bare path segment", block)

    def test_sdist_default_env_has_no_sentinel(self) -> None:
        ambient = {
            "PATH": "/usr/bin",
            "HTTPS_PROXY": "//u:sentinelpass@proxy.invalid:8443",
            "PIP_INDEX_URL": "https://index.invalid/simple?api-key=sentineltoken",
            "https_proxy": "https://proxy.invalid:8443",
        }
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, ambient, clear=True),
        ):
            env = sdist_scope._clean_env(Path(temp))
        self.assertNotIn("sentinel", repr(env))
        self.assertEqual(env["HTTPS_PROXY"], "//proxy.invalid:8443")

    def test_mutant_strip_identity_is_killed(self) -> None:
        original = render_worker._strip_url_userinfo
        try:
            render_worker._strip_url_userinfo = lambda v: v  # type: ignore[misc]
            mutant = render_worker._strip_url_userinfo(self.CASES[0][0])
        finally:
            render_worker._strip_url_userinfo = original  # type: ignore[misc]
        self.assertIn("sentinelpass", mutant)
        self.assertNotIn("sentinelpass", render_worker._strip_url_userinfo(self.CASES[0][0]))


class FixedHomeModeTests(unittest.TestCase):
    """BH29-14: fixed wrapper HOMEs are 0700, stable, repaired."""

    def _assert_mode_0700(self, home: str) -> None:
        mode = stat.S_IMODE(Path(home).stat().st_mode)
        self.assertEqual(mode, 0o700, f"{home} mode {oct(mode)}")

    def test_fixed_homes_0700_and_stable(self) -> None:
        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for rel in ("home", "w/home", "build-home"):
                    (root / rel).mkdir(parents=True, exist_ok=True)
                    os.chmod(root / rel, 0o755)  # noqa: S103 -- permissive plant under repair
                envs = {
                    "ccc": cocoindex._environment(root, root / "c", root / "r"),
                    "crawl": crawl4ai.tool_environment(root),
                    "local_ci": local_ci._environment(root, root / "w"),
                    "release": release_build._build_env(root, 0),
                    "sdist": sdist_scope._clean_env(root),
                    "sdist_install": sdist_scope._clean_env(root, keep_egress_credentials=True),
                }
                for name, env in envs.items():
                    with self.subTest(builder=name):
                        self._assert_mode_0700(env["HOME"])
                self.assertEqual(
                    cocoindex._environment(root, root / "c", root / "r")["HOME"],
                    envs["ccc"]["HOME"],
                )
                self.assertEqual(crawl4ai.tool_environment(root)["HOME"], envs["crawl"]["HOME"])
        finally:
            os.umask(old_umask)

    def test_manifest_wheel_home_0700(self) -> None:
        captured: list[dict[str, str]] = []

        def fake_run(*args: object, **kwargs: object) -> object:
            captured.append(kwargs["env"])  # type: ignore[arg-type]
            return types.SimpleNamespace(returncode=1, stdout=b"", stderr=b"")

        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with (
                    patch.object(artifact_manifest.subprocess, "run", fake_run),
                    self.assertRaises(artifact_manifest.ManifestFailure),
                ):
                    artifact_manifest._build_wheel(root, root / "out", 0)
                self.assertTrue(captured)
                self._assert_mode_0700(captured[-1]["HOME"])
        finally:
            os.umask(old_umask)


class TmpdirFallbackTests(unittest.TestCase):
    """BH29-15: fallback never under ambient TMPDIR."""

    def test_fallback_when_tmp_unusable(self) -> None:
        with tempfile.TemporaryDirectory() as ambient:
            real_isdir = os.path.isdir

            def fake_isdir(path: object) -> bool:
                return False if path == "/tmp" else real_isdir(path)  # noqa: S108 -- simulated unusable base  # type: ignore[arg-type]

            with (
                patch.dict(
                    os.environ,
                    {"TMPDIR": ambient, "TEMP": ambient, "TMP": ambient},
                ),
                patch.object(os.path, "isdir", fake_isdir),
            ):
                home = render_worker._fresh_isolated_home()
            try:
                self.assertFalse(home.startswith(ambient), home)
                self.assertTrue(Path(home, "tmp").is_dir())
            finally:
                shutil.rmtree(home, ignore_errors=True)
                if home in render_worker._ISOLATED_HOMES:
                    render_worker._ISOLATED_HOMES.remove(home)

    def test_fallback_when_base_mkdtemp_raises(self) -> None:
        with tempfile.TemporaryDirectory() as ambient:
            real_mkdtemp = tempfile.mkdtemp

            def flaky(prefix: str = "", dir: str | None = None) -> str:
                if dir is not None:
                    raise OSError("base unusable")
                return real_mkdtemp(prefix=prefix)

            with (
                patch.dict(os.environ, {"TMPDIR": ambient}),
                patch.object(tempfile, "mkdtemp", flaky),
            ):
                home = render_worker._fresh_isolated_home()
            try:
                self.assertFalse(home.startswith(ambient), home)
            finally:
                shutil.rmtree(home, ignore_errors=True)
                if home in render_worker._ISOLATED_HOMES:
                    render_worker._ISOLATED_HOMES.remove(home)


class OptOutUniversalityTests(unittest.TestCase):
    """BH29-18: findings forces opt-outs; ccc arm is exact."""

    def test_findings_guard_forces_opt_outs(self) -> None:
        seen: dict[str, object] = {}

        def runner(*args: object, **kwargs: object) -> object:
            seen.update(kwargs)
            return types.SimpleNamespace(returncode=1, stdout="")

        ambient = {
            "PATH": "/usr/bin",
            "DEEPSOURCE_TOKEN": "ds-sentinel",
            "HF_HUB_OFFLINE": "0",
            "DO_NOT_TRACK": "0",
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
        assert isinstance(env, dict)
        for name, value in OPT_OUTS.items():
            self.assertEqual(env.get(name), value, name)
        mutant = {k: v for k, v in env.items() if k != "DO_NOT_TRACK"}
        self.assertNotEqual(mutant.get("DO_NOT_TRACK"), OPT_OUTS["DO_NOT_TRACK"])

    def test_ccc_first_download_arm_exact_exception(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}):
                env = cocoindex._environment(root, root / "c", root / "r")
        self.assertNotIn("HF_HUB_OFFLINE", env)
        self.assertNotIn("TRANSFORMERS_OFFLINE", env)
        for name, value in OPT_OUTS.items():
            if name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
                continue
            self.assertEqual(env.get(name), value, name)


BUILDER_NAME_RE = re.compile(
    r"^(_scrubbed_child_env|_worker_environment|_git_child_env|git_env|"
    r"_git_environment|tool_environment|_environment|smoke_env|_clean_env|"
    r"_build_env|_pin_hub_offline_env|_pin_egress_env|_pin_vllm_environment)$"
)
SCAN_BASES = ("model_protocol_lab", "tools", "examples")


def _is_environ(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
        isinstance(node, ast.Name) and node.id == "environ"
    )


def _inline_env_copy(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "dict":
            return any(_is_environ(arg) for arg in node.args)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "copy":
            return _is_environ(node.func.value)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "update":
            return any(_is_environ(arg) for arg in node.args)
    if isinstance(node, ast.Dict):
        return any(
            key is None and _is_environ(value)
            for key, value in zip(node.keys, node.values, strict=True)
        )
    if isinstance(node, ast.DictComp):
        return any(
            _is_environ(gen.iter)
            or (
                isinstance(gen.iter, ast.Call)
                and isinstance(gen.iter.func, ast.Attribute)
                and _is_environ(gen.iter.func.value)
            )
            for gen in node.generators
        )
    return False


def _discover(root: Path) -> set[tuple[str, str, str]]:
    found: set[tuple[str, str, str]] = set()
    for base in SCAN_BASES:
        if not (root / base).is_dir():
            continue
        for path in sorted(nonempty_rglob(root / base, "*.py")):
            rel = path.relative_to(root).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"))

            def visit(node: ast.AST, qual: str, rel: str = rel) -> None:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        child_qual = f"{qual}.{child.name}" if qual else child.name
                        if BUILDER_NAME_RE.match(child.name):
                            kind = "async" if isinstance(child, ast.AsyncFunctionDef) else "def"
                            found.add((rel, child_qual, kind))
                        for sub in ast.walk(child):
                            if _inline_env_copy(sub):
                                found.add((rel, child_qual, "inline"))
                                break
                        visit(child, child_qual)
                    elif isinstance(child, ast.ClassDef):
                        child_qual = f"{qual}.{child.name}" if qual else child.name
                        visit(child, child_qual)
                    elif isinstance(child, ast.Assign):
                        for target in child.targets:
                            if isinstance(target, ast.Name) and (BUILDER_NAME_RE.match(target.id)):
                                kind = "lambda" if isinstance(child.value, ast.Lambda) else "alias"
                                found.add((rel, target.id, kind))
                        visit(child, qual)
                    else:
                        visit(child, qual)

            visit(tree, "")
    return found


EXPECTED_CENSUS = {
    ("model_protocol_lab/backends.py", "_pin_hub_offline_env", "def"),
    ("model_protocol_lab/doctor.py", "_pin_hub_offline_env", "def"),
    ("model_protocol_lab/render_worker.py", "_pin_hub_offline_env", "def"),
    ("model_protocol_lab/render_worker.py", "_scrubbed_child_env", "def"),
    ("model_protocol_lab/render_worker.py", "_scrubbed_child_env", "inline"),
    ("model_protocol_lab/render_worker.py", "_worker_environment", "def"),
    ("model_protocol_lab/servingbackends.py", "_pin_vllm_environment", "def"),
    ("tools/artifact_manifest.py", "_scrubbed_child_env", "def"),
    ("tools/artifact_manifest.py", "_scrubbed_child_env", "inline"),
    ("tools/artifact_smoke.py", "_scrubbed_child_env", "def"),
    ("tools/artifact_smoke.py", "_scrubbed_child_env", "inline"),
    ("tools/artifact_smoke.py", "smoke_env", "def"),
    ("tools/cocoindex_agent_search.py", "_environment", "def"),
    ("tools/cocoindex_agent_search.py", "_git_child_env", "def"),
    ("tools/cocoindex_agent_search.py", "_scrubbed_child_env", "def"),
    ("tools/cocoindex_agent_search.py", "_scrubbed_child_env", "inline"),
    ("tools/coverage_gate.py", "_scrubbed_child_env", "def"),
    ("tools/coverage_gate.py", "_scrubbed_child_env", "inline"),
    ("tools/coverage_gate.py", "git_env", "def"),
    ("tools/crawl4ai_research.py", "_pin_egress_env", "def"),
    ("tools/crawl4ai_tool.py", "_scrubbed_child_env", "def"),
    ("tools/crawl4ai_tool.py", "_scrubbed_child_env", "inline"),
    ("tools/crawl4ai_tool.py", "tool_environment", "def"),
    ("tools/crawl4ai_tool.py", "_create_venv", "inline"),
    ("tools/local_ci.py", "_environment", "def"),
    ("tools/local_ci.py", "_git_environment", "def"),
    ("tools/local_ci.py", "_scrubbed_child_env", "def"),
    ("tools/local_ci.py", "_scrubbed_child_env", "inline"),
    ("tools/release_build.py", "_build_env", "def"),
    ("tools/release_build.py", "_scrubbed_child_env", "def"),
    ("tools/release_build.py", "_scrubbed_child_env", "inline"),
    ("tools/sdist_scope.py", "_clean_env", "def"),
    ("tools/sdist_scope.py", "_scrubbed_child_env", "def"),
    ("tools/sdist_scope.py", "_scrubbed_child_env", "inline"),
}


class DriftCensus29Tests(unittest.TestCase):
    """BH29-13: all 15 probe2 shapes caught (10 formerly evading)."""

    PLANTS = {
        "toplevel_10th": (
            "tools/tenth_builder.py",
            "def _scrubbed_child_env():\n    return {}\n",
        ),
        "nested_def": (
            "tools/nested_builder.py",
            "def outer():\n    def _scrubbed_child_env():\n"
            "        return {}\n    return _scrubbed_child_env\n",
        ),
        "class_method": (
            "tools/class_builder.py",
            "class B:\n    def _scrubbed_child_env(self):\n        return {}\n",
        ),
        "async_def": (
            "tools/async_builder.py",
            "async def _scrubbed_child_env():\n    return {}\n",
        ),
        "renamed_builder": (
            "tools/renamed_builder.py",
            "def _child_env():\n    import os\n    return dict(os.environ)\n",
        ),
        "lambda_assign": (
            "tools/lambda_builder.py",
            "import os\n_scrubbed_child_env = lambda: dict(os.environ)\n",
        ),
        "alias_assign": (
            "tools/alias_builder.py",
            "import os\ndef _real():\n    return dict(os.environ)\n_scrubbed_child_env = _real\n",
        ),
        "examples_dir": (
            "examples/evil_builder.py",
            "def _scrubbed_child_env():\n    return {}\n",
        ),
        "subpackage": (
            "tools/subpkg/evil_builder.py",
            "def _scrubbed_child_env():\n    return {}\n",
        ),
        "inline_renamed_var": (
            "tools/inline_evil.py",
            "import os\ndef spawn():\n"
            "    child_environment = {k: v for k, v in os.environ.items()}\n"
            "    return child_environment\n",
        ),
        "inline_env_copy": (
            "tools/inline_copy.py",
            "import os\ndef spawn():\n    env = os.environ.copy()\n    return env\n",
        ),
        "inline_dict_environ": (
            "tools/inline_dict.py",
            "import os\ndef spawn():\n    env = dict(os.environ)\n    return env\n",
        ),
        "inline_star": (
            "tools/inline_star.py",
            "import os\ndef spawn():\n    env = {**os.environ}\n    return env\n",
        ),
        "inline_env_update": (
            "tools/inline_update.py",
            "import os\ndef spawn():\n    env = {}\n    env.update(os.environ)\n    return env\n",
        ),
        "getenv_builder": (
            "tools/getenv_builder.py",
            "import os\ndef _environment():\n    return {'HOME': os.getenv('HOME')}\n",
        ),
    }

    def test_census_matches_registry(self) -> None:
        self.assertEqual(_discover(REPO_ROOT), EXPECTED_CENSUS)

    def test_every_plant_shape_caught(self) -> None:
        baseline = _discover(REPO_ROOT)
        for name, (rel, content) in self.PLANTS.items():
            with self.subTest(plant=name):
                with tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    for base in SCAN_BASES:
                        shutil.copytree(
                            REPO_ROOT / base,
                            root / base,
                            ignore=shutil.ignore_patterns("__pycache__"),
                        )
                    plant = root / rel
                    plant.parent.mkdir(parents=True, exist_ok=True)
                    plant.write_text(content, encoding="utf-8")
                    discovered = _discover(root)
                self.assertTrue(discovered - baseline, name)
                self.assertNotEqual(discovered, EXPECTED_CENSUS)


class PythonpathSitecustomizeTests(unittest.TestCase):
    """BH29-19 (info): exact derived PYTHONPATH, no shipped plant."""

    def test_builders_set_exact_derived_pythonpath(self) -> None:
        with patch.dict(os.environ, {"PYTHONPATH": "/sentinel-pp"}):
            worker = render_worker._worker_environment()
            scrub = render_worker._scrubbed_child_env()
        self.assertEqual(worker["PYTHONPATH"], str(REPO_ROOT))
        self.assertNotIn("PYTHONPATH", scrub)
        with tempfile.TemporaryDirectory() as temp:
            local = local_ci._environment(REPO_ROOT, Path(temp) / "w")
        self.assertEqual(local["PYTHONPATH"], str(REPO_ROOT))

    def test_no_sitecustomize_ships_at_source_root(self) -> None:
        for name in ("sitecustomize.py", "usercustomize.py"):
            self.assertFalse((REPO_ROOT / name).exists(), name)

    def test_cwd_plant_blocked_pythonpath_plant_is_bound(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "sitecustomize.py").write_text(
                "import os\n"
                "open(os.path.join(os.environ['MARKER_DIR'], 'ran'), 'w')"
                ".write('ran')\n",
                encoding="utf-8",
            )
            marker = root / "marker"
            marker.mkdir()
            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin"),
                "HOME": str(root),
                "PYTHONSAFEPATH": "1",
                "PYTHONNOUSERSITE": "1",
                "MARKER_DIR": str(marker),
            }
            subprocess.run(
                [sys.executable, "-c", "print('ok')"],
                cwd=root,
                env=base_env,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertFalse((marker / "ran").exists())
            subprocess.run(
                [sys.executable, "-c", "print('ok')"],
                cwd=root,
                env={**base_env, "PYTHONPATH": str(root)},
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            self.assertTrue((marker / "ran").exists())


class Cycle337DirectScrubBranchTests(unittest.TestCase):
    """Direct pins for the isolated-HOME fallback and URL scrub."""

    def test_fresh_isolated_home_fallback_ignores_ambient_tmpdir(self) -> None:
        real_mkdtemp = tempfile.mkdtemp
        attempts: list[dict[str, object]] = []

        def flaky_mkdtemp(*args: object, **kwargs: object) -> str:
            attempts.append(dict(kwargs))
            if len(attempts) == 1:
                raise OSError("base unavailable")
            return real_mkdtemp(*args, **kwargs)  # type: ignore[arg-type]

        with (
            patch.dict(
                os.environ,
                {"TMPDIR": "/sentinel-tmp", "TEMP": "/sentinel-temp", "TMP": "/sentinel-t"},
            ),
            patch("tempfile.mkdtemp", flaky_mkdtemp),
        ):
            home = render_worker._fresh_isolated_home()
            # Ambient spellings are restored after the fallback.
            self.assertEqual(os.environ["TMPDIR"], "/sentinel-tmp")
            self.assertEqual(os.environ["TEMP"], "/sentinel-temp")
            self.assertEqual(os.environ["TMP"], "/sentinel-t")
        self.assertEqual(len(attempts), 2)
        self.assertIn("dir", attempts[0])
        self.assertNotIn("dir", attempts[1])
        self.assertFalse(home.startswith("/sentinel"))
        self.assertTrue(os.path.isdir(os.path.join(home, "tmp")))
        self.assertEqual(stat.S_IMODE(os.stat(home).st_mode), 0o700)
        self.assertIn(home, render_worker._ISOLATED_HOMES)

    def test_sensitive_query_key_spellings(self) -> None:
        for key in ("%74oken", "api-key", "x-api-key", "auth", "sig", "session_id"):
            self.assertTrue(render_worker._is_sensitive_query_key(key), key)
        for key in ("monkey", "signal", "keep", "page"):
            self.assertFalse(render_worker._is_sensitive_query_key(key), key)

    def test_strip_url_userinfo_shapes(self) -> None:
        cases = {
            "https://user:pass@host:8080/p;token=abc;keep=1?q=1&api-key=zz"
            "#frag=1&token=zz": "https://host:8080/p;keep=1?q=1#frag=1",
            "//user@host/path": "//host/path",
            "user:pass@host:3128": "host:3128",
            "https:/\\\\user:pass@host/p": "https:/\\\\host/p",
            "https://host/p?next=https://u:p@inner/x&ok=1": (
                "https://host/p?next=https://inner/x&ok=1"
            ),
            "https://host/p?next=%2F%2Fu%40inner&ok=1": "https://host/p?ok=1",
            "https://host/plain?keep=1#section": "https://host/plain?keep=1#section",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(render_worker._strip_url_userinfo(value), expected)


if __name__ == "__main__":
    unittest.main()
