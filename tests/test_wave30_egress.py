"""Wave-30 egress repairs (BH30-3/10/11/12/18, lane D).

Dispositions, none suppressed:
- BH30-3 (HIGH) fixed HOME/TMPDIR symlink following: every
  fixed-root builder refuses a symlinked/file/dangling root
  fail-closed (no env built, no chmod through the link);
  normal roots stay byte-stable and 0700.
- BH30-10 drift-guard census: builder bindings in every form,
  inline environ copies in every scope, fuzz/docs/.github/
  scripts/root/.pyi/.pyw/extensionless locations, and spawn
  sites (inheriting spawners are a distinct census kind).
- BH30-11 credential ring round 2: the 79 retained names strip
  except the benign kept set (OS/TERM/COLORTERM/LANG/TZ/
  SOURCE_DATE_EPOCH/PATH); BASH_FUNC_* code import is closed.
- BH30-12 userinfo: sensitive-key token forms, matrix nested
  userinfo, list-valued entries, encoded-separator smuggling,
  and NO_PROXY/no_proxy userinfo strip. A sentinel in host
  position (next=user@host) is not a credential and stays;
  bare path-segment/fragment credentials remain the bound.
- BH30-18 findings_guard: mkdtemp fallback never lands under
  ambient TMPDIR/TEMP/TMP; tmp is 0700; the builder is inside
  the census registry (inline + spawner-default entries).

Checkout-only: imports tools/ builders and censuses the tree;
registered in tests/CHECKOUT_ONLY.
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


class FixedRootSymlinkTests(unittest.TestCase):
    """BH30-3: symlinked/file/dangling fixed roots fail closed."""

    def _plant(self, root: Path, rel: str, kind: str) -> Path:
        victim = root / "victim"
        victim.mkdir(exist_ok=True)
        os.chmod(victim, 0o755)  # noqa: S103 -- permissive victim plant
        (victim / ".gitconfig").write_text("sentinel", encoding="utf-8")
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if kind == "symlink":
            target.symlink_to(victim, target_is_directory=True)
        elif kind == "dangling":
            target.symlink_to(root / "absent", target_is_directory=True)
        else:
            target.write_text("file", encoding="utf-8")
        return victim

    def _builders(self, root: Path) -> dict[str, object]:
        return {
            "ccc": lambda: cocoindex._environment(root, root / "c", root / "r"),
            "crawl": lambda: crawl4ai.tool_environment(root),
            "local_ci": lambda: local_ci._environment(root, root / "w"),
            "release": lambda: release_build._build_env(root, 0),
            "sdist": lambda: sdist_scope._clean_env(root),
            "sdist_install": lambda: sdist_scope._clean_env(root, keep_egress_credentials=True),
        }

    # (builder, planted relative root) for HOME and TMP arms.
    ARMS = (
        ("ccc", "home"),
        ("ccc", "tmp"),
        ("crawl", "home"),
        ("crawl", "tmp"),
        ("crawl", "browsers"),
        ("local_ci", "w/home"),
        ("local_ci", "w/tmp"),
        ("local_ci", "w/cache"),
        ("release", "build-home"),
        ("release", "tmp"),
        ("sdist", "home"),
        ("sdist_install", "install-home"),
    )

    def test_symlinked_roots_refused_victim_untouched(self) -> None:
        for builder, rel in self.ARMS:
            for kind in ("symlink", "dangling", "file"):
                with (
                    self.subTest(builder=builder, rel=rel, kind=kind),
                    tempfile.TemporaryDirectory() as temp,
                ):
                    root = Path(temp)
                    victim = self._plant(root, rel, kind)
                    with self.assertRaises(OSError):
                        self._builders(root)[builder]()  # type: ignore[operator]
                    self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o755)

    def test_manifest_wheel_symlinked_home_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            victim = self._plant(root, "out/.mpl-build-home", "symlink")
            with (
                patch.object(
                    artifact_manifest.subprocess,
                    "run",
                    side_effect=AssertionError("child must not spawn"),
                ),
                self.assertRaises(OSError),
            ):
                artifact_manifest._build_wheel(root, root / "out", 0)
            self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o755)

    def test_normal_roots_stable_0700(self) -> None:
        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                for name, build in self._builders(root).items():
                    env = build()  # type: ignore[operator]
                    for key in ("HOME", "TMPDIR"):
                        mode = stat.S_IMODE(Path(env[key]).stat().st_mode)
                        self.assertEqual(mode, 0o700, f"{name} {key}")
                        self.assertFalse(Path(env[key]).is_symlink())
                again = cocoindex._environment(root, root / "c", root / "r")
                self.assertEqual(again["HOME"], str(root / "home"))
        finally:
            os.umask(old_umask)

    def test_render_worker_fixed_root_arms(self) -> None:
        """Package copy of the scrub block: every arm executed."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fresh = root / "a" / "home"
            self.assertEqual(render_worker._ensure_fixed_root(str(fresh)), str(fresh))
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o700)
            os.chmod(fresh, 0o755)  # noqa: S103 -- mode-repair plant
            render_worker._ensure_fixed_root(str(fresh))
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o700)
            for kind in ("symlink", "dangling", "file"):
                with self.subTest(kind=kind):
                    victim = self._plant(root, f"plant-{kind}", kind)
                    with self.assertRaises(OSError):
                        render_worker._ensure_fixed_root(str(root / f"plant-{kind}"))
                    self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o755)

    def test_mutant_old_mkdir_chmod_behaviour_is_killed(self) -> None:
        """Named mutant: pre-BH30-3 mkdir+chmod follows the link."""

        def old_ensure(path: str) -> str:
            target = Path(path)
            try:
                target.mkdir(parents=True, exist_ok=True)
                target.chmod(0o700)
            except OSError:
                pass
            return path

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            victim = self._plant(root, "home", "symlink")
            with patch.object(cocoindex, "_ensure_fixed_root", old_ensure):
                env = cocoindex._environment(root, root / "c", root / "r")
            # Mutant: HOME resolves to the victim, victim chmodded.
            self.assertEqual(Path(env["HOME"]).resolve(), victim.resolve())
            self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o700)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            victim = self._plant(root, "home", "symlink")
            with self.assertRaises(OSError):
                cocoindex._environment(root, root / "c", root / "r")
            self.assertEqual(stat.S_IMODE(victim.stat().st_mode), 0o755)


# BH30-11: probe2 retained_verbatim (79) minus the benign kept set.
STRIP30 = (
    "WATCHDOG_PID",
    "LISTEN_PID",
    "LISTEN_FDNAMES",
    "USERNAME",
    "USERDOMAIN",
    "COMPUTERNAME",
    "COMSPEC",
    "PATHEXT",
    "BASH_FUNC_foo%%",
    "PS1",
    "PS2",
    "PS0",
    "FIGNORE",
    "HOSTFILE",
    "TMOUT",
    "GNUMAKEFLAGS",
    "MFLAGS",
    "RUSTDOCFLAGS",
    "RUSTC",
    "RUSTC_WRAPPER",
    "NM",
    "RANLIB",
    "STRIP",
    "OBJCOPY",
    "LINKER",
    "OTEL_EXPORTER_OTLP_HEADERS",
    "OTEL_RESOURCE_ATTRIBUTES",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
    "DD_SITE",
    "DD_AGENT_HOSTNAME",
    "GITHUB_ACTOR",
    "GITHUB_REPOSITORY",
    "GITHUB_REF",
    "GH_CONFIG_DIR",
    "GITLAB_USER_ID",
    "JENKINS_USER",
    "BUILDKITE_AGENT_NAME",
    "WANDB_ENTITY",
    "MLFLOW_TRACKING_USERNAME",
    "LANGSMITH_PROJECT",
    "GCP_PROJECT",
    "GOOGLE_PROJECT",
    "CLOUDSDK_CORE_PROJECT",
    "CLOUDSDK_CONFIG",
    "KUBE_CONFIG_PATH",
    "SUDO_COMMAND",
    "SUDO_UID",
    "SUDO_GID",
    "PKEXEC_UID",
    "MAIL",
    "MAILPATH",
    "WINDOWID",
    "AT_SPI_BUS_ADDRESS",
    "PIPEWIRE_REMOTE",
    "HATCH_ENV",
    "NETRC_FILE",
    "LIBPATH",
    "SHLIB_PATH",
    "_RLD_LIST",
    "LDR_CNTRL",
    "HOSTNAME2",
    "KUBECONFIG_CURRENT_CONTEXT",
    "KIND_EXPERIMENTAL_PROVIDER",
    "GSSAPI_MECH",
    "GONOSUMDB2",
    "HOMESHARE",
    "LOGONSERVER",
    "CLIENTNAME",
    "GNOME_KEYRING_PID",
    "NOTIFY_SOCKET2",
    "WATCHDOG_USEC2",
    "LISTEN_FDS2",
    "JOURNALD_SOCKET",
)
KEPT30 = ("OS", "TERM", "COLORTERM", "LANG", "TZ", "SOURCE_DATE_EPOCH")


class CredentialRing30Tests(unittest.TestCase):
    """BH30-11: ring round 2 strips in all nine copies."""

    def test_all_nine_builders_strip_ring30(self) -> None:
        hostile = dict.fromkeys(STRIP30 + KEPT30, "sentinel-value")
        with patch.dict(os.environ, hostile):
            for module in BUILDERS:
                with self.subTest(builder=module.__name__):
                    env = module._scrubbed_child_env()
                    self.assertEqual([n for n in STRIP30 if n in env], [])
                    for name in KEPT30:
                        self.assertEqual(env.get(name), "sentinel-value", name)

    def test_bash_func_code_import_closed(self) -> None:
        hostile = {"BASH_FUNC_foo%%": "() { echo PWNED; }", "PATH": "/usr/bin:/bin"}
        with patch.dict(os.environ, hostile, clear=True):
            env = render_worker._scrubbed_child_env()
        self.assertNotIn("BASH_FUNC_foo%%", env)
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash absent")
        proc = subprocess.run(
            [bash, "-c", "foo"],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertNotIn("PWNED", proc.stdout)

    def test_mutant_bash_func_prefix_removed_is_killed(self) -> None:
        prefixes = render_worker._CREDENTIAL_PREFIXES
        self.assertIn("BASH_FUNC_", prefixes)
        hostile = {"BASH_FUNC_foo%%": "() { echo PWNED; }"}
        with patch.dict(os.environ, hostile):
            self.assertNotIn("BASH_FUNC_foo%%", render_worker._scrubbed_child_env())
            try:
                render_worker._CREDENTIAL_PREFIXES = tuple(  # type: ignore[misc]
                    p for p in prefixes if p != "BASH_FUNC_"
                )
                mutant = render_worker._scrubbed_child_env()
            finally:
                render_worker._CREDENTIAL_PREFIXES = prefixes  # type: ignore[misc]
        self.assertEqual(mutant.get("BASH_FUNC_foo%%"), "() { echo PWNED; }")

    def test_scrub_copies_byte_identical(self) -> None:
        blocks = {_block_text(Path(m.__file__)) for m in BUILDERS}  # type: ignore[arg-type]
        self.assertEqual(len(blocks), 1)


class Userinfo30Tests(unittest.TestCase):
    """BH30-12: token keys, matrix values, lists, NO_PROXY."""

    CASES = (
        ("https://h.invalid/p?pass=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?user_pwd=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?access_key=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?account_key=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?storage_key=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?master_key=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?encryption_key=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?x-sig=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?mysig=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?otp_code=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?code=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?csrf=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?nonce=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?refresh=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?private=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?pin=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        ("https://h.invalid/p?sas=SENTINELPASS&x=1", "https://h.invalid/p?x=1"),
        (
            "https://h.invalid/p;next=u:SENTINELPASS@evil.invalid",
            "https://h.invalid/p;next=evil.invalid",
        ),
        ("https://h.invalid/p;pass=SENTINELPASS;keep=1", "https://h.invalid/p;keep=1"),
        ("https://h.invalid/p;access_key=SENTINELPASS", "https://h.invalid/p"),
        ("https://h.invalid/p#pass=SENTINELPASS&y=2", "https://h.invalid/p#y=2"),
        (
            "https://u:SENTINELPASS@h1.invalid,https://u2:SENTINELPASS@h2.invalid",
            "https://h1.invalid,https://h2.invalid",
        ),
        (
            "https://u:SENTINELPASS@h1.invalid;https://u2:SENTINELPASS@h2.invalid",
            "https://h1.invalid;https://h2.invalid",
        ),
        (
            "u:SENTINELPASS@h1.invalid u2:SENTINELPASS@h2.invalid",
            "h1.invalid h2.invalid",
        ),
        ("https://h.invalid/p?x=1%26token%3DSENTINELPASS", "https://h.invalid/p"),
        (
            "https://u:SENTINELPASS@h.invalid/p;token=SENTINELPASS"
            "?pass=SENTINELPASS#sig=SENTINELPASS",
            "https://h.invalid/p",
        ),
        # Benign controls stay byte-identical.
        (
            "https://h.invalid/p?monkey=1&signal=2&page=3",
            "https://h.invalid/p?monkey=1&signal=2&page=3",
        ),
        ("localhost,.invalid", "localhost,.invalid"),
        # Host-position sentinel is not a credential (stated bound).
        (
            "https://h.invalid/p?next=user@h.invalid&x=1",
            "https://h.invalid/p?next=user@h.invalid&x=1",
        ),
    )

    def test_residual_shapes_strip(self) -> None:
        for value, expected in self.CASES:
            with self.subTest(value=value):
                self.assertEqual(render_worker._strip_url_userinfo(value), expected)

    def test_no_proxy_userinfo_stripped_by_default(self) -> None:
        ambient = {
            "PATH": "/usr/bin",
            "NO_PROXY": "u:SENTINELPASS@h.invalid,localhost",
            "no_proxy": "u:SENTINELPASS@h2.invalid",
        }
        with patch.dict(os.environ, ambient, clear=True):
            env = render_worker._scrubbed_child_env()
            kept = render_worker._scrubbed_child_env(keep_egress_credentials=True)
        self.assertEqual(env["NO_PROXY"], "h.invalid,localhost")
        self.assertEqual(env["no_proxy"], "h2.invalid")
        # Install/download arm keeps egress credentials by design.
        self.assertIn("SENTINELPASS", kept["NO_PROXY"])

    def test_mutant_pass_token_removed_is_killed(self) -> None:
        tokens = render_worker._SENSITIVE_QUERY_TOKENS
        self.assertIn("pass", tokens)
        value = "https://h.invalid/p?pass=SENTINELPASS&x=1"
        self.assertNotIn("SENTINELPASS", render_worker._strip_url_userinfo(value))
        try:
            render_worker._SENSITIVE_QUERY_TOKENS = frozenset(  # type: ignore[misc]
                t for t in tokens if t != "pass"
            )
            mutant = render_worker._strip_url_userinfo(value)
        finally:
            render_worker._SENSITIVE_QUERY_TOKENS = tokens  # type: ignore[misc]
        self.assertIn("SENTINELPASS", mutant)


class FindingsGuard30Tests(unittest.TestCase):
    """BH30-18: fallback placement + tmp mode."""

    def _run_guard(self, output_root: Path, ambient: Path) -> dict[str, object]:
        seen: dict[str, object] = {}

        def runner(*args: object, **kwargs: object) -> object:
            env = kwargs["env"]
            assert isinstance(env, dict)
            seen["env"] = dict(env)
            seen["tmp_mode"] = stat.S_IMODE(Path(env["TMPDIR"]).stat().st_mode)
            seen["home_mode"] = stat.S_IMODE(Path(env["HOME"]).stat().st_mode)
            return types.SimpleNamespace(returncode=1, stdout="")

        env = {
            "PATH": "/usr/bin",
            "DEEPSOURCE_TOKEN": "ds-sentinel",
            "TMPDIR": str(ambient),
            "TEMP": str(ambient),
            "TMP": str(ambient),
        }
        with patch.dict(os.environ, env, clear=True):
            findings_guard.deepsource_status(
                "o/r",
                "a" * 40,
                output_root,
                runner,  # type: ignore[arg-type]
            )
        return seen

    def test_fallback_never_under_ambient_tmpdir(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ambient = root / "ambient"
            ambient.mkdir()
            unusable = root / "a-file"
            unusable.write_text("x", encoding="utf-8")
            seen = self._run_guard(unusable, ambient)
        env = seen["env"]
        assert isinstance(env, dict)
        self.assertFalse(env["HOME"].startswith(str(ambient)), env["HOME"])
        self.assertFalse(env["TMPDIR"].startswith(str(ambient)), env["TMPDIR"])
        self.assertEqual(seen["tmp_mode"], 0o700)
        self.assertEqual(seen["home_mode"], 0o700)

    def test_normal_arm_tmp_0700(self) -> None:
        old_umask = os.umask(0o022)
        try:
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                ambient = root / "ambient"
                ambient.mkdir()
                seen = self._run_guard(root / "out", ambient)
        finally:
            os.umask(old_umask)
        self.assertEqual(seen["tmp_mode"], 0o700)


# --- BH30-10 drift-guard census -------------------------------------
# Detector: builder-name bindings in every binding form, inline
# environ copies in every scope (module/class/lambda/defaults),
# getattr/vars environ spellings, aliased environ imports, and
# spawn sites. An inheriting spawner (no env=, env=None,
# os.system/exec-inherit, bare-environ execve) is the distinct
# "spawner-inherit" kind, of which the tree must have none;
# "**kwargs" spawners are "spawner-unverified", also none.
# Residuals, stated: census entries collapse per (file, scope,
# kind), so a second env=-carrying spawner in an already
# censused scope does not change the set (an inheriting one
# does, via its kind); dynamically computed builder names
# (setattr with a non-literal, globals()[name]) and
# multiprocessing/ctypes spawn routes are not censused.
BUILDER_NAME_RE = re.compile(
    r"^(_scrubbed_child_env|_worker_environment|_git_child_env|git_env|_git_environment|tool_environment|_environment|smoke_env|_clean_env|_build_env|_pin_hub_offline_env|_pin_egress_env|_pin_vllm_environment|_ensure_fixed_root)$"
)
SCAN_BASES = ("model_protocol_lab", "tools", "examples", "fuzz", "docs", ".github/scripts")
SPAWN_ATTRS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
OS_INHERIT = {
    "system",
    "popen",
    "popen2",
    "popen3",
    "popen4",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "execv",
    "execvp",
    "fork",
    "posix_spawnp",
}
OS_ENV_ARG = {"execve", "execvpe", "posix_spawn"}


def _const_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _const_str(node.left), _const_str(node.right)
        if a is not None and b is not None:
            return a + b
    return None


def _is_environ(node, aliases):
    return (isinstance(node, ast.Attribute) and node.attr == "environ") or (
        isinstance(node, ast.Name) and (node.id == "environ" or node.id in aliases)
    )


def _environ_ref(node, aliases):
    """Node denotes the environ mapping itself (incl getattr/vars spellings)."""
    if _is_environ(node, aliases):
        return True
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
    ):
        return _const_str(node.args[1]) == "environ"
    if isinstance(node, ast.Subscript):
        sl = _const_str(node.slice)
        if sl == "environ":
            v = node.value
            if (
                isinstance(v, ast.Call)
                and isinstance(v.func, ast.Name)
                and v.func.id in ("vars", "globals", "locals")
            ):
                return True
            if isinstance(v, ast.Attribute) and v.attr == "__dict__":
                return True
    return False


def _inline_copy(node, aliases):
    # any environ-as-value use except read-only accessors handled by caller walk
    if _environ_ref(node, aliases):
        return True
    if isinstance(node, (ast.DictComp, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        for gen in node.generators:
            it = gen.iter
            if _environ_ref(it, aliases):
                return True
            if (
                isinstance(it, ast.Call)
                and isinstance(it.func, ast.Attribute)
                and it.func.attr in ("items", "keys", "values")
                and _environ_ref(it.func.value, aliases)
            ):
                return True
        # allowlist dictcomp {k: os.environ[k] for k in (...)}
        return bool(
            isinstance(node, ast.DictComp)
            and isinstance(node.value, ast.Subscript)
            and _environ_ref(node.value.value, aliases)
        )
    return False


def _targets(node):
    if isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, (ast.Tuple, ast.List)):
        for e in node.elts:
            yield from _targets(e)
    elif isinstance(node, ast.Starred):
        yield from _targets(node.value)


def _discover30(root: Path) -> set[tuple[str, str, str]]:
    found = set()
    files = []
    for base in SCAN_BASES:
        d = root / base
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if (
                    p.is_file()
                    and (p.suffix in (".py", ".pyi", ".pyw") or p.suffix == "")
                    and "__pycache__" not in p.parts
                ):
                    files.append(p)
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix in (".py", ".pyi", ".pyw"):
            files.append(p)
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError, ValueError):
            continue
        aliases = set()
        subprocess_names = {"subprocess"}
        spawn_names = {}
        os_names = {"os"}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module == "os":
                for a in n.names:
                    if a.name == "environ":
                        aliases.add(a.asname or a.name)
                    if a.name in OS_INHERIT | OS_ENV_ARG:
                        spawn_names[a.asname or a.name] = ("os", a.name)
            if isinstance(n, ast.ImportFrom) and n.module == "subprocess":
                for a in n.names:
                    if a.name in SPAWN_ATTRS:
                        spawn_names[a.asname or a.name] = ("subprocess", a.name)
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.name == "subprocess":
                        subprocess_names.add(a.asname or a.name)
                    if a.name == "os":
                        os_names.add(a.asname or a.name)

        # walk with qual + parent
        def visit(
            node,
            qual,
            parent=None,
            rel=rel,
            aliases=aliases,
            subprocess_names=subprocess_names,
            spawn_names=spawn_names,
            os_names=os_names,
        ):
            for child in ast.iter_child_nodes(node):
                cqual = qual
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    cqual = f"{qual}.{child.name}" if qual else child.name
                    if BUILDER_NAME_RE.match(child.name):
                        kind = (
                            "async"
                            if isinstance(child, ast.AsyncFunctionDef)
                            else ("class" if isinstance(child, ast.ClassDef) else "def")
                        )
                        found.add((rel, cqual, kind))
                    # spawner default runner=subprocess.run
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        for d in list(child.args.defaults) + [
                            d for d in child.args.kw_defaults if d
                        ]:
                            if (
                                isinstance(d, ast.Attribute)
                                and d.attr in SPAWN_ATTRS
                                and isinstance(d.value, ast.Name)
                                and d.value.id in subprocess_names
                            ):
                                found.add((rel, cqual, "spawner-default"))
                # builder-name bindings, every form
                bound = []
                if isinstance(child, ast.Assign):
                    for t in child.targets:
                        bound += list(_targets(t))
                    # dynamic: globals()['x']= / vars()['x']= / __dict__['x']=
                    for t in child.targets:
                        if isinstance(t, ast.Subscript):
                            nm = _const_str(t.slice)
                            if nm and BUILDER_NAME_RE.match(nm):
                                bound.append(nm)
                elif isinstance(
                    child,
                    (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor),
                ):
                    bound += list(_targets(child.target))
                elif isinstance(child, (ast.With, ast.AsyncWith)):
                    for item in child.items:
                        if item.optional_vars:
                            bound += list(_targets(item.optional_vars))
                elif isinstance(child, (ast.Import, ast.ImportFrom)):
                    for a in child.names:
                        nm = a.asname or a.name.split(".")[0]
                        if BUILDER_NAME_RE.match(nm):
                            bound.append(nm)
                elif isinstance(child, ast.ExceptHandler) and child.name:
                    bound.append(child.name)
                elif isinstance(child, ast.comprehension):
                    bound += list(_targets(child.target))
                for nm in bound:
                    if BUILDER_NAME_RE.match(nm):
                        kind = (
                            "lambda"
                            if isinstance(child, ast.Assign) and isinstance(child.value, ast.Lambda)
                            else "binding"
                        )
                        found.add((rel, f"{qual}.{nm}" if qual else nm, kind))
                # setattr(..., 'builder', ...)
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Name)
                    and child.func.id == "setattr"
                    and len(child.args) >= 2
                ):
                    nm = _const_str(child.args[1])
                    if nm and BUILDER_NAME_RE.match(nm):
                        found.add((rel, f"{qual}.{nm}" if qual else nm, "binding"))
                # inline environ copy: environ-as-value, excluding
                # accessor parents (.get/.items/... call, subscript
                # read, `in`, attribute access chain handled here)
                if _inline_copy(child, aliases):
                    # exclude accessor/subscript-read parents
                    accessor = isinstance(parent, ast.Attribute) and parent.value is child
                    subscript_read = (
                        isinstance(parent, ast.Subscript) and parent.value is child
                    ) or isinstance(parent, ast.Compare)
                    # environ.items() is flagged at comprehension level
                    if not accessor and not subscript_read:
                        found.add((rel, qual or "<module>", "inline"))
                # spawners
                if isinstance(child, ast.Call):
                    func = child.func
                    kind = None
                    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                        base, attr = func.value.id, func.attr
                        if base in subprocess_names and attr in SPAWN_ATTRS:
                            kind = "subprocess"
                        elif base in os_names and attr in OS_INHERIT:
                            kind = "os-inherit"
                        elif base in os_names and attr in OS_ENV_ARG:
                            kind = "os-env"
                    elif isinstance(func, ast.Name) and func.id in spawn_names:
                        kind = (
                            "subprocess"
                            if spawn_names[func.id][0] == "subprocess"
                            else (
                                "os-inherit" if spawn_names[func.id][1] in OS_INHERIT else "os-env"
                            )
                        )
                    if kind == "subprocess":
                        env_kw = [k for k in child.keywords if k.arg == "env"]
                        star = [k for k in child.keywords if k.arg is None]
                        if env_kw and not (
                            isinstance(env_kw[0].value, ast.Constant)
                            and env_kw[0].value.value is None
                        ):
                            found.add((rel, qual or "<module>", "spawner"))
                        elif star:
                            found.add((rel, qual or "<module>", "spawner-unverified"))
                        else:
                            found.add((rel, qual or "<module>", "spawner-inherit"))
                    elif kind == "os-inherit":
                        found.add((rel, qual or "<module>", "spawner-inherit"))
                    elif kind == "os-env":
                        # env is 3rd positional (execve/execvpe) / posix_spawn env kw
                        env_arg = child.args[2] if len(child.args) >= 3 else None
                        env_kw = [k for k in child.keywords if k.arg == "env"]
                        val = (
                            env_arg
                            if env_arg is not None
                            else (env_kw[0].value if env_kw else None)
                        )
                        if (
                            val is None
                            or _environ_ref(val, aliases)
                            or (isinstance(val, ast.Constant) and val.value is None)
                        ):
                            found.add((rel, qual or "<module>", "spawner-inherit"))
                        else:
                            found.add((rel, qual or "<module>", "spawner"))
                visit(child, cqual, child)

        visit(tree, "")
    return found


EXPECTED_CENSUS30 = {
    ("model_protocol_lab/backends.py", "_pin_hub_offline_env", "def"),
    ("model_protocol_lab/backends.py", "_pin_hub_offline_env", "inline"),
    ("model_protocol_lab/doctor.py", "_pin_hub_offline_env", "def"),
    ("model_protocol_lab/doctor.py", "_pin_hub_offline_env", "inline"),
    ("model_protocol_lab/render_worker.py", "RenderSession._spawn_and_init", "spawner"),
    ("model_protocol_lab/render_worker.py", "_ensure_fixed_root", "def"),
    ("model_protocol_lab/render_worker.py", "_pin_hub_offline_env", "def"),
    ("model_protocol_lab/render_worker.py", "_pin_hub_offline_env", "inline"),
    ("model_protocol_lab/render_worker.py", "_scrubbed_child_env", "def"),
    ("model_protocol_lab/render_worker.py", "_scrubbed_child_env", "inline"),
    ("model_protocol_lab/render_worker.py", "_worker_environment", "def"),
    ("model_protocol_lab/servingbackends.py", "_pin_vllm_environment", "def"),
    ("model_protocol_lab/servingbackends.py", "_pin_vllm_environment", "inline"),
    ("tools/artifact_manifest.py", "_build_wheel", "inline"),
    ("tools/artifact_manifest.py", "_build_wheel", "spawner"),
    ("tools/artifact_manifest.py", "_ensure_fixed_root", "def"),
    ("tools/artifact_manifest.py", "_expected_catalog_bytes", "inline"),
    ("tools/artifact_manifest.py", "_expected_catalog_bytes", "spawner"),
    ("tools/artifact_manifest.py", "_scrubbed_child_env", "def"),
    ("tools/artifact_manifest.py", "_scrubbed_child_env", "inline"),
    ("tools/artifact_smoke.py", "_ensure_fixed_root", "def"),
    ("tools/artifact_smoke.py", "_run", "spawner"),
    ("tools/artifact_smoke.py", "_scrubbed_child_env", "def"),
    ("tools/artifact_smoke.py", "_scrubbed_child_env", "inline"),
    ("tools/artifact_smoke.py", "create_venv", "spawner"),
    ("tools/artifact_smoke.py", "smoke_env", "def"),
    ("tools/cocoindex_agent_search.py", "_ensure_fixed_root", "def"),
    ("tools/cocoindex_agent_search.py", "_environment", "def"),
    ("tools/cocoindex_agent_search.py", "_git_child_env", "def"),
    ("tools/cocoindex_agent_search.py", "_run", "spawner"),
    ("tools/cocoindex_agent_search.py", "_scrubbed_child_env", "def"),
    ("tools/cocoindex_agent_search.py", "_scrubbed_child_env", "inline"),
    ("tools/cocoindex_agent_search.py", "tracked_files", "spawner"),
    ("tools/coverage_gate.py", "_ensure_fixed_root", "def"),
    ("tools/coverage_gate.py", "_scrubbed_child_env", "def"),
    ("tools/coverage_gate.py", "_scrubbed_child_env", "inline"),
    ("tools/coverage_gate.py", "git_bytes", "spawner"),
    ("tools/coverage_gate.py", "git_env", "def"),
    ("tools/crawl4ai_research.py", "_pin_egress_env", "def"),
    ("tools/crawl4ai_research.py", "_pin_egress_env", "inline"),
    ("tools/crawl4ai_tool.py", "_create_venv", "inline"),
    ("tools/crawl4ai_tool.py", "_ensure_fixed_root", "def"),
    ("tools/crawl4ai_tool.py", "_pinned_chromium_revisions", "spawner"),
    ("tools/crawl4ai_tool.py", "_run", "spawner"),
    ("tools/crawl4ai_tool.py", "_scrubbed_child_env", "def"),
    ("tools/crawl4ai_tool.py", "_scrubbed_child_env", "inline"),
    ("tools/crawl4ai_tool.py", "main", "spawner"),
    ("tools/crawl4ai_tool.py", "tool_environment", "def"),
    ("tools/crawl4ai_tool.py", "verify_versions", "spawner"),
    ("tools/diff_coverage_gate.py", "_git_show_many", "spawner"),
    ("tools/findings_guard.py", "_evaluate_inventory", "spawner-default"),
    ("tools/findings_guard.py", "deepsource_status", "inline"),
    ("tools/findings_guard.py", "deepsource_status", "spawner-default"),
    ("tools/findings_guard.py", "evaluate", "spawner-default"),
    ("tools/local_ci.py", "Runner.command", "spawner"),
    ("tools/local_ci.py", "_ensure_fixed_root", "def"),
    ("tools/local_ci.py", "_environment", "def"),
    ("tools/local_ci.py", "_git", "spawner"),
    ("tools/local_ci.py", "_git_environment", "def"),
    ("tools/local_ci.py", "_scrubbed_child_env", "def"),
    ("tools/local_ci.py", "_scrubbed_child_env", "inline"),
    ("tools/native_precision_check.py", "_environment", "binding"),
    ("tools/native_precision_check.py", "run_child", "spawner"),
    ("tools/release_build.py", "_build_env", "def"),
    ("tools/release_build.py", "_build_env", "inline"),
    ("tools/release_build.py", "_build_once", "spawner"),
    ("tools/release_build.py", "_ensure_fixed_root", "def"),
    ("tools/release_build.py", "_scrubbed_child_env", "def"),
    ("tools/release_build.py", "_scrubbed_child_env", "inline"),
    ("tools/sdist_scope.py", "_clean_env", "def"),
    ("tools/sdist_scope.py", "_ensure_fixed_root", "def"),
    ("tools/sdist_scope.py", "_run", "spawner"),
    ("tools/sdist_scope.py", "_scrubbed_child_env", "def"),
    ("tools/sdist_scope.py", "_scrubbed_child_env", "inline"),
}


class DriftCensus30Tests(unittest.TestCase):
    """BH30-10: 38/38 probe plants caught; registry exact."""

    PLANTS = {
        # known-name via other binding forms
        "annassign_lambda": (
            "tools/p.py",
            "import os\n_scrubbed_child_env: object = lambda: dict(os.environ)\n",
        ),
        "tuple_unpack": (
            "tools/p.py",
            "import os\ndef _r(): return dict(os.environ)\n_scrubbed_child_env, _x = _r, None\n",
        ),
        "walrus": (
            "tools/p.py",
            "import os\n(_scrubbed_child_env := (lambda: dict(os.environ)))\n",
        ),
        "for_target": (
            "tools/p.py",
            "import os\nfor _scrubbed_child_env in [lambda: dict(os.environ)]: pass\n",
        ),
        "with_as": (
            "tools/p.py",
            "import os, contextlib\nwith contextlib.nullcontext(lambda: dict(os.environ))"
            " as _scrubbed_child_env: pass\n",
        ),
        "globals_subscript": (
            "tools/p.py",
            "import os\nglobals()['_scrubbed_child_env']=lambda: dict(os.environ)\n",
        ),
        "setattr_self": (
            "tools/p.py",
            "import os,sys\nsetattr(sys.modules[__name__],'_scrubbed_child_env',"
            "lambda: dict(os.environ))\n",
        ),
        "augassign": ("tools/p.py", "_scrubbed_child_env=None\n"),
        "import_alias_builder": ("tools/p.py", "from os import environ as _scrubbed_child_env\n"),
        "partial_assign": (
            "tools/p.py",
            "import os,functools\n_scrubbed_child_env=functools.partial(dict,os.environ)\n",
        ),
        # inline copy shapes, renamed function
        "bare_environ_assign": (
            "tools/p.py",
            "import os\ndef spawn():\n env=os.environ\n return env\n",
        ),
        "bare_environ_return": ("tools/p.py", "import os\ndef spawn():\n return os.environ\n"),
        "environ_pipe": ("tools/p.py", "import os\ndef spawn():\n return os.environ | {}\n"),
        "dict_star_environ": (
            "tools/p.py",
            "import os\ndef spawn():\n return dict(**os.environ)\n",
        ),
        "dict_of_copy": ("tools/p.py", "import os\ndef spawn():\n return {**dict(os.environ)}\n"),
        "copy_copy": (
            "tools/p.py",
            "import os,copy\ndef spawn():\n return copy.copy(os.environ)\n",
        ),
        "copy_deepcopy": (
            "tools/p.py",
            "import os,copy\ndef spawn():\n return copy.deepcopy(os.environ)\n",
        ),
        "environ_class_call": (
            "tools/p.py",
            "import os\ndef spawn():\n return type(os.environ)(os.environ)\n",
        ),
        "from_import_alias": (
            "tools/p.py",
            "from os import environ as _env\ndef spawn():\n return dict(_env)\n",
        ),
        "getattr_environ": (
            "tools/p.py",
            "import os\ndef spawn():\n return dict(getattr(os,'environ'))\n",
        ),
        "vars_os": ("tools/p.py", "import os\ndef spawn():\n return dict(vars(os)['environ'])\n"),
        "environ_items_listcomp": (
            "tools/p.py",
            "import os\ndef spawn():\n return dict([(k,v) for k,v in os.environ.items()])\n",
        ),
        "environ_getenv_loop": (
            "tools/p.py",
            "import os\ndef spawn():\n return {k:os.getenv(k) for k in os.environ}\n",
        ),
        "module_level_inline": ("tools/p.py", "import os\nCHILD_ENV=dict(os.environ)\n"),
        "class_body_inline": ("tools/p.py", "import os\nclass B:\n CHILD_ENV=dict(os.environ)\n"),
        "lambda_body_inline_renamed": ("tools/p.py", "import os\nspawn=lambda: dict(os.environ)\n"),
        "default_arg_inline": (
            "tools/p.py",
            "import os\ndef spawn(env=dict(os.environ)):\n return env\n",
        ),
        "setdefault_update": (
            "tools/p.py",
            "import os\ndef spawn():\n env={}\n [env.__setitem__(k,v) "
            "for k,v in os.environ.items()]\n return env\n",
        ),
        # other locations
        "fuzz_dir": ("fuzz/p.py", "def _scrubbed_child_env():\n return {}\n"),
        "root_py": ("p.py", "def _scrubbed_child_env():\n return {}\n"),
        "docs_py": ("docs/p.py", "def _scrubbed_child_env():\n return {}\n"),
        "github_scripts": (".github/scripts/p.py", "def _scrubbed_child_env():\n return {}\n"),
        "pyi_stub": ("tools/p.pyi", "def _scrubbed_child_env() -> dict: ...\n"),
        "noext_script": ("tools/p", "def _scrubbed_child_env():\n return {}\n"),
        # spawner inheriting env, no builder at all
        "spawner_inherit": (
            "tools/p.py",
            "import subprocess\ndef spawn():\n return subprocess.run(['x'])\n",
        ),
        "spawner_env_none": (
            "tools/p.py",
            "import subprocess\ndef spawn():\n return subprocess.run(['x'],env=None)\n",
        ),
        "spawner_os_system": ("tools/p.py", "import os\ndef spawn():\n return os.system('x')\n"),
        "spawner_execvpe_bare": (
            "tools/p.py",
            "import os\ndef spawn():\n os.execvpe('x',['x'],os.environ)\n",
        ),
    }

    def test_census_matches_registry(self) -> None:
        self.assertEqual(_discover30(REPO_ROOT), EXPECTED_CENSUS30)

    def test_no_inheriting_or_unverified_spawner(self) -> None:
        kinds = {kind for _, _, kind in _discover30(REPO_ROOT)}
        self.assertNotIn("spawner-inherit", kinds)
        self.assertNotIn("spawner-unverified", kinds)

    def test_every_plant_shape_caught(self) -> None:
        # Discovery is per-file additive (proven by the registry
        # equality above), so each plant is censused alone in an
        # empty root: a non-empty result is the catch.
        for name, (rel, content) in self.PLANTS.items():
            with self.subTest(plant=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plant = root / rel
                plant.parent.mkdir(parents=True, exist_ok=True)
                plant.write_text(content, encoding="utf-8")
                self.assertTrue(_discover30(root), name)

    def test_mutant_spawner_blind_detector_is_killed(self) -> None:
        """Named mutant: wave-29 census (builders only) evades
        the inheriting-spawner plants; the BH30-10 detector
        names them spawner-inherit."""
        for name in ("spawner_inherit", "spawner_env_none", "spawner_os_system"):
            rel, content = self.PLANTS[name]
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                plant = root / rel
                plant.parent.mkdir(parents=True, exist_ok=True)
                plant.write_text(content, encoding="utf-8")
                found = _discover30(root)
            self.assertIn("spawner-inherit", {k for _, _, k in found}, name)
            # The mutant (drop spawner kinds) sees nothing.
            self.assertFalse(
                {entry for entry in found if not entry[2].startswith("spawner")},
                name,
            )


if __name__ == "__main__":
    unittest.main()
