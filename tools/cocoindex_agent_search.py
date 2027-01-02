"""Local, external-mirror CocoIndex Code routing for development agents.

This tool is never imported by the lab's measurement runtime. Install and index explicitly;
search refuses stale source or runtime identity. Exact source reads remain authoritative.
Adapted from strmt7/FlitzZip tools/cocoindex_agent_search.py (MIT).

Installation uses the fully hash-pinned dependency closure in
tools/requirements/cocoindex.txt, enforced with --require-hashes on both the
uv and the pip install paths (cycle 228, audit finding B-03). The complete lock,
interpreter ABI and platform scope the installation and index receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from tools.agent_context import relative_source_path, safe_path
else:
    from agent_context import relative_source_path, safe_path

ROOT = Path(__file__).resolve().parent.parent
# Git is a hard dependency of this tool (its inventory is defined over
# git's own file listing); resolve it once to an absolute path so no
# call site ever starts a process from a partial executable path.
_GIT = shutil.which("git")
if _GIT is None:
    raise RuntimeError("git executable not found on PATH")
_GIT_BIN: str = _GIT
VERSION = "0.2.44"
LOCK = ROOT / "tools" / "requirements" / "cocoindex.txt"
MODEL = "Snowflake/snowflake-arctic-embed-xs"
INDEX_SUFFIXES = (
    ".py",
    ".pyi",
    ".js",
    ".ts",
    ".sh",
    ".ps1",
    ".html",
    ".css",
)
SETTINGS = (
    "embedding:\n  provider: sentence-transformers\n"
    f"  model: {MODEL}\n  device: cpu\n"
    "daemon:\n  idle_timeout_minutes: 1\n"
    "  keep_alive_with_mcp: false\n"
)
PROJECT_SETTINGS = (
    "include_patterns:\n"
    + "".join(f"  - '**/*{suffix}'\n" for suffix in INDEX_SUFFIXES)
    + "exclude_patterns:\n  - 'tests/**'\n"
    "  - 'third_party/**'\n"
    "  - '.cocoindex_code/**'\n  - '**/.cocoindex_code/**'\n"
)
CONFIG_DIGEST = hashlib.sha256((SETTINGS + PROJECT_SETTINGS).encode("utf-8")).hexdigest()


def home() -> Path:
    """Purpose: Select external agent state
    Inputs: environment
    Outputs: safe absolute cache path.
    """
    override = os.environ.get("AGENT_CODE_HOME")
    if override:
        path = Path(override).expanduser()
        if not path.is_absolute():
            raise ValueError("AGENT_CODE_HOME must be an absolute path")
        selected = path.resolve()
    else:
        base = (
            os.environ.get("LOCALAPPDATA")
            or os.environ.get("XDG_DATA_HOME")
            or str(Path.home() / ".local" / "share")
        )
        selected = (Path(base) / "model-protocol-lab" / "agent-code").resolve()
    if selected.is_relative_to(ROOT):
        raise ValueError("agent index state must remain outside the checkout")
    return selected


def _runtime_identity() -> dict[str, object]:
    """Return the external tool identity for the current lock and interpreter.

    Returns
    -------
    dict[str, object]
        Complete canonical lock hash, tool release, interpreter ABI and
        native platform. Newline normalization matches Git text storage.
    """
    abi = f"{sys.implementation.name}-{sys.version_info.major}.{sys.version_info.minor}"
    return {
        "schema": 1,
        "cocoindex_code": VERSION,
        "lock_sha256": hashlib.sha256(LOCK.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "python_abi": abi,
        "platform": sys.platform,
        "machine": platform.machine(),
    }


def _runtime_key(identity: dict[str, object]) -> str:
    """Hash the complete runtime identity for a portable path component."""
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _paths(base: Path, repo: Path, identity: dict[str, object]) -> tuple[Path, Path, Path, Path]:
    """Scope installation and index state to one exact runtime identity."""
    key = _runtime_key(identity)
    digest = hashlib.sha256(f"{repo.resolve()}\0{key}".encode()).hexdigest()[:16]
    return (
        base / f"venv-{VERSION}-py{sys.version_info.major}{sys.version_info.minor}-{key}",
        base / "mirrors" / digest,
        base / "config" / digest,
        base / "runtime" / key / digest,
    )


def paths(base: Path, repo: Path = ROOT) -> tuple[Path, Path, Path, Path]:
    """Resolve the external installation, mirror, settings and runtime paths.

    Parameters
    ----------
    base
        External tool cache root, outside the source checkout.
    repo
        Source checkout whose code index is isolated from other checkouts.

    Returns
    -------
    tuple[Path, Path, Path, Path]
        Environment, code mirror, configuration and daemon directories
        scoped to the current complete lock and interpreter ABI.
    """
    return _paths(base, repo, _runtime_identity())


def _atomic_json(path: Path, record: dict[str, object]) -> None:
    """Write a local JSON receipt atomically without replacing unrelated state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".receipt-", delete=False
        ) as output:
            temporary = Path(output.name)
            output.write((json.dumps(record) + "\n").encode("utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _venv_python(venv: Path) -> Path:
    """Return the interpreter path in the selected virtual environment."""
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _installation_matches(venv: Path, identity: dict[str, object]) -> bool:
    """Check the local receipt and CLI presence for one selected runtime."""
    try:
        receipt = json.loads((venv / "install-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return receipt == identity and ccc_path(venv).is_file() and _venv_python(venv).is_file()


def ccc_path(venv: Path) -> Path:
    """Purpose: Locate the pinned CLI
    Inputs: virtual environment
    Outputs: platform executable path.
    """
    return venv / ("Scripts/ccc.exe" if os.name == "nt" else "bin/ccc")


def _run(
    args: list[str], *, cwd: Path | None = None, timeout: int, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    """Purpose: Run a bounded child
    Inputs: argv/cwd/timeout/env
    Outputs: captured result or failure.
    """
    # Callers build pinned ccc/venv/pip commands; timeout always set.
    return subprocess.run(  # nosec B603 -- argv list, shell disabled
        args,
        cwd=cwd,
        env=env,
        timeout=timeout,
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors="replace",
    )


def install(base: Path) -> None:
    """Install or verify the tool bound to the complete current lock.

    Parameters
    ----------
    base
        External tool cache root. Existing environments for other locks or
        interpreter ABIs remain untouched.

    Raises
    ------
    RuntimeError
        The selected installation receipt, executable version or lock
        changes unexpectedly.
    """
    identity = _runtime_identity()
    venv, _mirror, config, runtime = _paths(base, ROOT, identity)
    # Every install child, the ccc version probe included, runs with
    # the hardened environment: an ambient token or a litellm import
    # by ccc must not egress during install either (BH23-3).
    env = _environment(base, config, runtime)
    command = ccc_path(venv)
    python = _venv_python(venv)
    receipt = venv / "install-receipt.json"
    if receipt.is_file():
        if not _installation_matches(venv, identity):
            raise RuntimeError("CocoIndex install receipt changed; inspect the external cache")
        version = _run([str(command), "version"], timeout=30, env=env).stdout.strip()
        if version != VERSION:
            raise RuntimeError(f"existing CocoIndex version {version}; expected {VERSION}")
        _run([str(python), "-m", "pip", "check"], timeout=120, env=env)
        if _runtime_identity() != identity:
            raise RuntimeError("CocoIndex lock changed during verification")
        print(f"CocoIndex Code {version} already installed")
        return
    venv.parent.mkdir(parents=True, exist_ok=True)
    if not python.is_file():
        _run([sys.executable, "-m", "venv", str(venv)], timeout=300, env=env)
    uv = shutil.which("uv")
    if uv:
        _run(
            [uv, "pip", "install", "--python", str(python), "--require-hashes", "-r", str(LOCK)],
            timeout=3600,
            env=env,
        )
    else:
        _run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-input",
                "--require-hashes",
                "-r",
                str(LOCK),
            ],
            timeout=3600,
            env=env,
        )
    _run([str(python), "-m", "pip", "check"], timeout=120, env=env)
    version = _run([str(command), "version"], timeout=30, env=env).stdout.strip()
    if version != VERSION:
        raise RuntimeError(f"CocoIndex version verification failed: {version}")
    if _runtime_identity() != identity:
        raise RuntimeError("CocoIndex lock changed during installation; no receipt written")
    _atomic_json(receipt, identity)
    print(f"Installed CocoIndex Code {version} in {venv}")


def tracked_files(repo: Path) -> list[tuple[str, Path]]:
    """Purpose: Inventory live code
    Inputs: checkout
    Outputs: safe paths without Git-confirmed deletions.
    """
    # _GIT_BIN is resolved absolute at import, fail-closed.
    raw = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [_GIT_BIN, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--deduplicate"],
        cwd=repo,
        timeout=30,
        check=True,
        stdout=subprocess.PIPE,
        env=_git_child_env(),
    ).stdout
    result = []
    deleted: set[str] | None = None
    for name in (part.decode("utf-8", "surrogateescape") for part in raw.split(b"\0") if part):
        rel = relative_source_path(name)
        if rel.parts[0] in ("tests", "third_party"):
            continue
        if rel.suffix.lower() not in INDEX_SUFFIXES:
            continue
        source = safe_path(repo, name)
        if not source.exists() and not source.is_symlink():
            if deleted is None:
                # _GIT_BIN is resolved absolute at import, fail-closed.
                removed = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
                    [_GIT_BIN, "ls-files", "-z", "--deleted"],
                    cwd=repo,
                    timeout=30,
                    check=True,
                    stdout=subprocess.PIPE,
                    env=_git_child_env(),
                ).stdout
                deleted = {
                    part.decode("utf-8", "surrogateescape") for part in removed.split(b"\0") if part
                }
            if name in deleted:
                continue
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"source is not a regular file: {name}")
        if source.stat().st_size > 32 * 1024 * 1024:
            raise ValueError(f"source exceeds 32 MiB index bound: {name}")
        result.append((name, source))
    return result


def source_digest(entries: list[tuple[str, Path]]) -> str:
    """Purpose: Fingerprint indexable bytes.
    Inputs: live path/source entries in any Git inventory order.
    Outputs: canonical SHA-256, unchanged by staging alone.
    """
    digest = hashlib.sha256(b"mpl-cocoindex-source-v2\0")
    ordered = sorted(entries, key=lambda entry: entry[0])
    digest.update(len(ordered).to_bytes(8, "big"))
    for name, source in ordered:
        encoded = name.encode("utf-8", "surrogateescape")
        size = source.stat().st_size
        digest.update(len(encoded).to_bytes(8, "big") + encoded)
        digest.update(size.to_bytes(8, "big"))
        read = 0
        with source.open("rb") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                read += len(block)
                digest.update(block)
        if read != size:
            raise ValueError(f"source changed while digesting: {name}")
    return digest.hexdigest()


def prepare_mirror(mirror: Path, entries: list[tuple[str, Path]]) -> None:
    """Purpose: Synchronize private source mirror
    Inputs: mirror/entries
    Outputs: exact safe copies.
    """
    mirror.mkdir(parents=True, exist_ok=True)
    resolved = mirror.resolve()
    wanted = set()
    for name, source in entries:
        target = mirror.joinpath(*PurePosixPath(name).parts)
        if not target.parent.resolve().is_relative_to(resolved):
            raise ValueError(f"mirror path escapes target: {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            raise ValueError(f"mirror path is a link: {name}")
        wanted.add(target.resolve())
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            shutil.copyfile(source, target)
    for stale in mirror.rglob("*"):
        if not stale.is_file() or ".cocoindex_code" in stale.parts:
            continue
        if stale.resolve() not in wanted:
            if not stale.resolve().is_relative_to(resolved):
                raise ValueError("stale mirror path escapes target")
            stale.unlink()


# Wave-25/26/27/28/29/30 egress discipline (BH25-30, BH26-13/23/24/25,
# BH27 D-1..D-4/D-7, BH28-7/17/18/19/20/24, BH29-13..19,
# BH30-3/11/12): one rule for every
# child-env builder, byte-identical in every copy (the drift
# guard censuses the tree for copies and pins the whole block,
# constants and functions, not just the predicate; wrapper and
# allowlist builders are pinned behaviourally against the same
# discipline). Ambient credentials (exact, case-variant, and
# generic shapes -- including the BH28-17 ring: SSLKEYLOGFILE,
# GCONV_PATH, KRB5*, compiler/build flags, generic *_PROXY /
# *_PASSPHRASE / *_ASKPASS and identity/redirect shapes),
# redirect variables, interpreter/loader/git execution variables
# (the whole PYTHON namespace -- PYTHONPYCACHEPREFIX crafted
# bytecode and PYTHONOPTIMIZE assert-stripping included --
# PYTEST_*/COVERAGE_*/LD_*/DYLD_*/GIT_*/NODE_*/PERL*/RUBY*/
# OPENSSL_*), and the HOME family (operator config/token files)
# never reach a child; the eight proven opt-outs,
# PYTHONNOUSERSITE and PYTHONSAFEPATH are forced, never
# inherited. HOME is replaced with a fresh isolated directory
# per scrub call (BH28-18: never shared between children, so one
# child cannot plant token/config state for the next; never
# under ambient TMPDIR; removed at process exit), TMPDIR/TEMP/
# TMP point inside it, and USER/LOGNAME are neutral. Callers
# that legitimately need a home, temp dir or search path set an
# isolated one explicitly after scrubbing (fixed roots keep
# daemon fingerprints stable). Proxy and package-index variables
# pass through as host egress config, but embedded credentials
# (userinfo and sensitive query/fragment parameters) are
# stripped by default: only install/download children that must
# authenticate to the proxy/index keep them
# (keep_egress_credentials). NO_PROXY/no_proxy pass as host
# egress config with any embedded userinfo stripped the same
# way (BH30-12: a bypass-list entry can carry u:pass@host).
# This remains a
# denylist: a credential shape none of the names, prefixes,
# suffixes or substrings below recognise still passes, which is
# why foreign-code children use allowlists instead.
_EGRESS_OPT_OUTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag, not a credential
    "DO_NOT_TRACK": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
}
# Host egress configuration that survives scrubbing (see above).
_EGRESS_KEPT_NAMES = frozenset(
    {"PIP_EXTRA_INDEX_URL", "PIP_INDEX_URL", "UV_DEFAULT_INDEX", "UV_INDEX_URL"}
)
# Retained egress variables that may embed userinfo credentials;
# scrubbing strips the userinfo unless the caller keeps it.
_EGRESS_CREDENTIAL_BEARING_NAMES = _EGRESS_KEPT_NAMES | frozenset(
    {"ALL_PROXY", "FTP_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"}
)
_CREDENTIAL_NAMES = frozenset(
    {
        "ACTIONS_ID_TOKEN_REQUEST_URL",
        "ANT_OPTS",
        "APPDATA",
        "AR",
        "AWKPATH",
        "AWS_ACCESS_KEY_ID",
        "AWS_CONFIG_FILE",
        "BASH_ENV",
        "BROWSER",
        "CC",
        "CFLAGS",
        "CPP",
        "CPPFLAGS",
        "CXX",
        "CXXFLAGS",
        "DATABASE_URL",
        "DISPLAY",
        "DOCKER_CONFIG",
        "DOCKER_HOST",
        "EDITOR",
        "ENV",
        "EXINIT",
        "FCEDIT",
        "FONTCONFIG_FILE",
        "GCONV_PATH",
        "GNUPGHOME",
        "GOFLAGS",
        "GPG_AGENT_INFO",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "HOSTALIASES",
        "HOSTNAME",
        "IPYTHONDIR",
        "JDK_JAVA_OPTIONS",
        "KUBECONFIG",
        "LD",
        "LDFLAGS",
        "LESS",
        "LESSCLOSE",
        "LESSOPEN",
        "LOCALAPPDATA",
        "LOCALDOMAIN",
        "LOCPATH",
        "LOGNAME",
        "MAKEFLAGS",
        "MANPAGER",
        "MPLCONFIGDIR",
        "NETRC",
        "NLSPATH",
        "OLDPWD",
        "PAGER",
        "PGPASSFILE",
        "PWD",
        "PYTHONBREAKPOINT",
        "PYTHONEXECUTABLE",
        "PYTHONHOME",
        "PYTHONINSPECT",
        "PYTHONNOUSERSITE",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
        "PYTHONWARNINGS",
        "REDIS_URL",
        "RES_OPTIONS",
        "RUSTFLAGS",
        "SBT_OPTS",
        "SHELL",
        "SHLVL",
        "SSH_ASKPASS",
        "SSLKEYLOGFILE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SUDO_ASKPASS",
        "SUDO_USER",
        "TCLLIBPATH",
        "TEMP",
        "TMP",
        "TMPDIR",
        "TZDIR",
        "USER",
        "USERPROFILE",
        "VIMINIT",
        "VISUAL",
        "WAYLAND_DISPLAY",
        "WGETRC",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "ZDOTDIR",
        "_",
        "_JAVA_OPTIONS",
        "ANSIBLE_CONFIG",
        "ANSIBLE_REMOTE_USER",
        "ASAN_OPTIONS",
        "BASHOPTS",
        "BUN_INSTALL",
        "CCACHE_DIR",
        "CDPATH",
        "CHICKEN_REPOSITORY",
        "CLASSPATH",
        "COMPOSE_FILE",
        "COMPOSE_PROJECT_NAME",
        "CVSROOT",
        "DD_ENV",
        "DENO_DIR",
        "DISTCC_HOSTS",
        "DOTNET_ROOT",
        "FLY_ORG",
        "FNM_DIR",
        "GCLOUD_PROJECT",
        "GCOV_PREFIX",
        "GLIBC_TUNABLES",
        "GLOBIGNORE",
        "GNOME_KEYRING_CONTROL",
        "GO111MODULE",
        "GOCACHE",
        "GOINSECURE",
        "GOMODCACHE",
        "GONOSUMCHECK",
        "GONOSUMDB",
        "GOOGLE_CLOUD_PROJECT",
        "GOPATH",
        "GOPROXY",
        "GOSUMDB",
        "GPG_TTY",
        "GSSAPI_CONFIG",
        "GUILE_LOAD_PATH",
        "HATCH_DATA_DIR",
        "HEIMDAL_CONFIG",
        "HELM_REGISTRY_CONFIG",
        "HGRCPATH",
        "HISTFILE",
        "HOMEBREW_PREFIX",
        "ICECC_VERSION",
        "IFS",
        "INFOPATH",
        "INPUTRC",
        "INVOCATION_ID",
        "JOURNAL_STREAM",
        "JULIA_DEPOT_PATH",
        "KSH_ENV",
        "KUBECACHEDIR",
        "LDAPCONF",
        "LDAPPASS",
        "LDAPRC",
        "LISTEN_FDS",
        "LSAN_OPTIONS",
        "MALLOC_CHECK_",
        "MAMBA_ROOT_PREFIX",
        "MANPATH",
        "MATLABPATH",
        "MAXIMA_PREFIX",
        "MICROMAMBA_EXE",
        "MSAN_OPTIONS",
        "MYSQL_USER",
        "NEW_RELIC_APP_NAME",
        "NOTIFY_SOCKET",
        "NSSDB",
        "NUGET_PACKAGES",
        "NVM_DIR",
        "OCTAVE_PATH",
        "OS_PROJECT_NAME",
        "OS_USERNAME",
        "P11_KIT_CONFIG",
        "P4PORT",
        "P4USER",
        "PGDATABASE",
        "PGHOST",
        "PGOPTIONS",
        "PGPORT",
        "PGSERVICE",
        "PGSSLMODE",
        "PGUSER",
        "PKCS11_MODULE",
        "PROMPT_COMMAND",
        "PS4",
        "RACKETPLTCOLLECTS",
        "R_LIBS",
        "R_LIBS_USER",
        "SASL_PATH",
        "SCCACHE_DIR",
        "SENTRY_ENVIRONMENT",
        "SHELLOPTS",
        "SOFTHSM2_CONF",
        "SSH_CONFIG",
        "SSL_CERT_PATH",
        "SSL_CIPHER_LIST",
        "SVN_CONFIG_DIR",
        "SWIFT_USERNAME",
        "SYSTEMD_PAGER",
        "TCL_LIBRARY",
        "TERMINFO",
        "TERMINFO_DIRS",
        "TF_DATA_DIR",
        "TF_PLUGIN_CACHE_DIR",
        "TK_LIBRARY",
        "TSAN_OPTIONS",
        "TWINE_USERNAME",
        "UBSAN_OPTIONS",
        "VCPKG_ROOT",
        "VERCEL_ORG_ID",
        "WATCHDOG_USEC",
        "XDG_CONFIG_DIRS",
        "XDG_CURRENT_DESKTOP",
        "XDG_DATA_DIRS",
        "XDG_MENU_PREFIX",
        "YARN_CACHE_FOLDER",
        # BH30-11 ring round 2: systemd spoof siblings, toolchain
        # execution names, credential/config carriers, identity.
        "AT_SPI_BUS_ADDRESS",
        "CLIENTNAME",
        "COMSPEC",
        "COMPUTERNAME",
        "FIGNORE",
        "GCP_PROJECT",
        "GOOGLE_PROJECT",
        "GONOSUMDB2",
        "GSSAPI_MECH",
        "HATCH_ENV",
        "HOMESHARE",
        "HOSTFILE",
        "HOSTNAME2",
        "KIND_EXPERIMENTAL_PROVIDER",
        "LDR_CNTRL",
        "LIBPATH",
        "LINKER",
        "LOGONSERVER",
        "MAIL",
        "MAILPATH",
        "MFLAGS",
        "NETRC_FILE",
        "NM",
        "OBJCOPY",
        "PATHEXT",
        "PIPEWIRE_REMOTE",
        "PS0",
        "PS1",
        "PS2",
        "RANLIB",
        "RUSTC",
        "SHLIB_PATH",
        "STRIP",
        "TMOUT",
        "USERDOMAIN",
        "USERNAME",
        "WINDOWID",
        "_RLD_LIST",
    }
)
_CREDENTIAL_SUFFIXES = (
    "_ACCESS",
    "_ACCOUNT_ID",
    "_ADDR",
    "_API_BASE",
    "_API_KEYS",
    "_ASKPASS",
    "_BASE_URL",
    "_BROWSER",
    "_CERT",
    "_CLIENT_ID",
    "_CONFIG_FILE",
    "_CONNECTION",
    "_CONNECTION_STRING",
    "_CONNECT_STRING",
    "_EDITOR",
    "_ENDPOINT",
    "_ENDPOINTS",
    "_GATEWAY",
    "_HOME",
    "_HOST",
    "_INDEX",
    "_KEY",
    "_KEYS",
    "_KEYSTORE",
    "_KEY_ID",
    "_LOGIN",
    "_MIRROR",
    "_MNEMONIC",
    "_OTP",
    "_PASS",
    "_PASSPHRASE",
    "_PASS_ID",
    "_PEM",
    "_PIN",
    "_PROXY",
    "_PWD",
    "_REFRESH",
    "_REGISTRY",
    "_SALT",
    "_SEED",
    "_SERVER",
    "_SESSION",
    "_SESSIONS",
    "_SESSION_ID",
    "_SIGNATURE",
    "_SUBSCRIPTION_ID",
    "_TENANT_ID",
    "_URI",
    "_URL",
    "_VAULT",
    "_2FA",
    "_BACKUP_CODE",
    "_BIP39",
    "_CIPHER",
    "_CRED",
    "_CREDS",
    "_DECRYPT",
    "_DID",
    "_ENTROPY",
    "_HMAC",
    "_IDENTITY",
    "_IDENTITY_FILE",
    "_INVITE",
    "_KEYFILE",
    "_MAC",
    "_MFA",
    "_NONCE",
    "_OPTIONS",
    "_PWD_FILE",
    "_RECOVERY",
    "_SHADOW",
    "_TOTP",
    "_WALLET",
    "_XPUB",
    "_XPRV",
    "FLAGS",
    "_WRAPPER",
    "_HEADERS",
    "_PROJECT",
    "_ENTITY",
    "_USERNAME",
    "_USER_ID",
    "_CONFIG_DIR",
    "_CONFIG_PATH",
)
_CREDENTIAL_SUBSTRINGS = (
    "APIKEY",
    "ASKPASS",
    "AUTH",
    "BEARER",
    "CONNECTION",
    "COOKIE",
    "CREDENTIAL",
    "DSN",
    "ENCRYPTION",
    "JWT",
    "KEYLOG",
    "KEYSTORE",
    "MNEMONIC",
    "PASSPHRASE",
    "PASSWD",
    "PASSWORD",
    "PRIVATE",
    "SECRET",
    "SESSION",
    "SIGNING",
    "TOKEN",
    "WEBHOOK",
    "BIP39",
    "CIPHER",
    "ENTROPY",
    "HMAC",
    "IDENTITY",
    "KEYFILE",
    "NONCE",
    "RECOVERY",
    "SHADOW",
    "TOTP",
    "WALLET",
)
# Whole provider/tool namespaces are ambient-decided surface: strip
# the namespace, then force back only the proven opt-outs (and any
# isolated value a caller sets explicitly after scrubbing). The
# PIP_/UV_ namespaces keep only the index names above; PYTHON
# (no underscore) covers every interpreter variable, present and
# future, including PYTHONPYCACHEPREFIX/PYTHONOPTIMIZE.
_CREDENTIAL_PREFIXES = (
    "AGE_",
    "ANTHROPIC_",
    "AWS_",
    "AZURE_",
    "CARGO_",
    "CMAKE_",
    "COCOINDEX_",
    "CONDA_",
    "CONSUL_",
    "COVERAGE_",
    "DBUS_",
    "DOCKER_",
    "DYLD_",
    "FONTCONFIG_",
    "GEMINI_",
    "GIT_",
    "GNUTLS_",
    "GRADLE_",
    "HF_",
    "HUGGINGFACE_",
    "JAVA_",
    "JUPYTER_",
    "KRB5",
    "LD_",
    "LITELLM_",
    "LUA_",
    "MAVEN_",
    "NODE_",
    "NOMAD_",
    "NPM_",
    "OPENAI_",
    "OPENSSL_",
    "PERL",
    "PIP_",
    "PKG_CONFIG_",
    "PLAYWRIGHT_",
    "PYTEST_",
    "PYTHON",
    "RUBY",
    "RUSTUP_",
    "SENTENCE_TRANSFORMERS_",
    "SESSION_",
    "SOPS_",
    "TRANSFORMERS_",
    "UV_",
    "VAULT_",
    "VLLM_",
    "ANSIBLE_",
    "BASH_FUNC_",
    "BUILDKITE_",
    "CLOUDSDK_",
    "COMPOSE_",
    "DD_",
    "GH_",
    "GITHUB_",
    "GITLAB_",
    "GNOME_KEYRING",
    "JENKINS_",
    "JOURNALD_",
    "KUBE",
    "LANGSMITH_",
    "LISTEN_",
    "MLFLOW_",
    "NOTIFY_",
    "OTEL_",
    "PKEXEC_",
    "SUDO_",
    "WANDB_",
    "WATCHDOG_",
    "GPG_",
    "HELM_",
    "LDAP",
    "NEW_RELIC_",
    "PKCS11_",
    "SENTRY_",
    "SSH_",
    "SSL_",
    "SVN_",
    "SYSTEMD_",
    "TF_",
    "TWINE_",
    "XDG_",
)
_REDIRECT_NAMES = frozenset(
    {
        "CURL_CA_BUNDLE",
        "HUGGINGFACE_CO_STAGING",
        "PIP_CONFIG_FILE",
        "REQUESTS_CA_BUNDLE",
        "UV_CONFIG_FILE",
        "VIRTUAL_ENV",
    }
)
# Fresh isolated HOME per scrub call (BH28-18). Every created
# home is registered for removal at process exit; a child that
# outlives the parent (the ccc daemon) runs under its wrapper's
# fixed root, never under a scrub home, so exit cleanup cannot
# pull a live daemon's home away.
_ISOLATED_HOMES: list[str] = []
_ISOLATED_HOME_CLEANUP_REGISTERED = False


def _cleanup_isolated_homes() -> None:
    import shutil

    while _ISOLATED_HOMES:
        shutil.rmtree(_ISOLATED_HOMES.pop(), ignore_errors=True)


def _fresh_isolated_home() -> str:
    """A new 0700 isolated HOME, never under ambient TMPDIR."""
    global _ISOLATED_HOME_CLEANUP_REGISTERED
    import atexit
    import tempfile

    base: str | None = None
    if os.name == "nt":
        system_root = os.environ.get("SYSTEMROOT", "")
        candidate = os.path.join(system_root, "Temp") if system_root else ""
        base = candidate if candidate and os.path.isdir(candidate) else None
    elif os.path.isdir("/tmp"):  # noqa: S108 # nosec B108 -- mkdtemp 0700 subdir; ambient TMPDIR must not place it
        base = "/tmp"  # noqa: S108 # nosec B108 -- see above
    # BH29-15: the fallback must never land under ambient
    # TMPDIR/TEMP/TMP. tempfile caches its tempdir on first use
    # and reads those variables then, so a bare mkdtemp() in a
    # fresh process inherits the ambient placement. Scrub them
    # (and the cache) around the fallback call, then restore.
    home = None
    if base is not None:
        try:
            home = tempfile.mkdtemp(prefix="mpl-isolated-home-", dir=base)
        except OSError:
            home = None
    if home is None:
        saved = {
            name: os.environ.pop(name) for name in ("TMPDIR", "TEMP", "TMP") if name in os.environ
        }
        tempfile.tempdir = None
        try:
            home = tempfile.mkdtemp(prefix="mpl-isolated-home-")
        finally:
            os.environ.update(saved)
            tempfile.tempdir = None
    os.mkdir(os.path.join(home, "tmp"), 0o700)
    _ISOLATED_HOMES.append(home)
    if not _ISOLATED_HOME_CLEANUP_REGISTERED:
        atexit.register(_cleanup_isolated_homes)
        _ISOLATED_HOME_CLEANUP_REGISTERED = True
    return home


def _is_credential_or_redirect(name: str) -> bool:
    upper = name.upper()
    if upper in _EGRESS_KEPT_NAMES or upper in _EGRESS_CREDENTIAL_BEARING_NAMES:
        return False
    if upper == "NO_PROXY":
        return False
    return (
        upper in _CREDENTIAL_NAMES
        or upper in _REDIRECT_NAMES
        or upper in _EGRESS_OPT_OUTS
        or upper.startswith(_CREDENTIAL_PREFIXES)
        or upper.endswith(_CREDENTIAL_SUFFIXES)
        or any(part in upper for part in _CREDENTIAL_SUBSTRINGS)
    )


_SENSITIVE_QUERY_KEYS = (
    "accesskey",
    "accesskeyid",
    "accesstoken",
    "accountkey",
    "apikey",
    "auth",
    "authorization",
    "bearer",
    "clientsecret",
    "cookie",
    "credential",
    "csrf",
    "encryptionkey",
    "jwt",
    "masterkey",
    "nonce",
    "passwd",
    "password",
    "private",
    "privatekey",
    "refresh",
    "secret",
    "secretkey",
    "session",
    "signature",
    "signingkey",
    "storagekey",
    "token",
    "xsrf",
)
# Short sensitive spellings match as a whole key token
# (user_pwd, access_key, x-sig, otp_code) or as a key suffix
# (mysig, userpwd), never as a bare substring: monkey/signal
# stay benign (BH29-16), BH30-12 closes the token forms.
_SENSITIVE_QUERY_TOKENS = frozenset(
    {"code", "csrf", "key", "otp", "pass", "pin", "pwd", "sas", "sig", "xsrf"}
)


def _is_sensitive_query_key(key: str) -> bool:
    # BH29-16: percent-encoded (%74oken) and hyphenated
    # (api-key, x-api-key) spellings normalise to the same key.
    import re
    from urllib.parse import unquote_plus

    decoded = unquote_plus(key).lower()
    normalised = "".join(char for char in decoded if char.isalnum())
    tokens = [token for token in re.split(r"[^a-z0-9]+", decoded) if token]
    if any(token in _SENSITIVE_QUERY_TOKENS for token in tokens):
        return True
    if normalised in _SENSITIVE_QUERY_TOKENS:
        return True
    if normalised.endswith(("pass", "pwd", "sig")) and len(normalised) > 4:
        return True
    return any(
        part == normalised or (len(part) > 3 and part in normalised)
        for part in _SENSITIVE_QUERY_KEYS
    )


def _scrub_nested_value(value: str) -> str | None:
    """Scrub a parameter value carrying nested userinfo.

    Returns None when the value must be dropped whole
    (percent-encoded nested userinfo or an encoded separator
    smuggling a sensitive parameter, BH30-12).
    """
    from urllib.parse import unquote_plus

    decoded = unquote_plus(value)
    if decoded != value:
        # ?x=1%26token%3D<secret>: the decoded form carries a
        # second, sensitive parameter behind an encoded
        # separator; it cannot be re-encoded safely, drop it.
        for chunk in decoded.replace(";", "&").split("&")[1:]:
            if _is_sensitive_query_key(chunk.partition("=")[0]):
                return None
        if "@" in decoded and "@" not in value:
            return None
    if "@" in value and ("://" in value or value.startswith("//") or ":" in value.split("@", 1)[0]):
        return _strip_url_userinfo(value)
    return value


def _scrub_query_params(text: str) -> str:
    import re

    kept: list[str] = []
    for param in re.split(r"[&;]", text):
        key, separator, value = param.partition("=")
        if _is_sensitive_query_key(key):
            continue
        if separator and ("@" in value or "%40" in value.lower() or "%26" in value.lower()):
            scrubbed = _scrub_nested_value(value)
            if scrubbed is None:
                continue
            param = f"{key}={scrubbed}"
        kept.append(param)
    return "&".join(kept)


def _strip_url_userinfo(value: str) -> str:
    """Drop credentials from a proxy/index URL (BH27 D-4, BH28-19).

    Only the authority is rewritten: an ``@`` in the path, query,
    fragment or after a backslash never promotes a new host, and
    the destination a child would have used is preserved.
    Scheme-less spellings (``user:pass@host:port``) and backslash
    scheme spellings (``https:/\\\\user:pass@host``) are handled;
    sensitive query/fragment parameters (``?token=...``) are
    dropped. List-valued spellings (comma, semicolon or
    whitespace separated, BH30-12) scrub every entry, and matrix
    parameter values carrying nested userinfo are scrubbed like
    query values. A credential embedded as a bare path segment
    cannot be distinguished from a path and is not claimed here.
    """
    # BH30-12: list-valued proxy/index/NO_PROXY spellings: every
    # entry is scrubbed, not just the first authority. A comma
    # or whitespace inside a single URL's path/query scrubs to
    # itself unless an entry carries userinfo, which is exactly
    # the credential being removed.
    for separator in (",", " ", "\t"):
        if separator in value:
            return separator.join(
                _strip_url_userinfo(entry) if entry else entry for entry in value.split(separator)
            )
    if ";" in value:
        head, _, rest = value.partition(";")
        # A semicolon list (proxy;proxy) has a scheme or userinfo
        # in a later entry; a matrix parameter (path;key=value)
        # is handled below, where values are scrubbed too.
        if "://" in rest or rest.startswith("//"):
            return ";".join(_strip_url_userinfo(entry) for entry in value.split(";"))
    # BH29-16: matrix parameters are scrubbed below; a bare
    # fragment (like a bare path segment) cannot be distinguished
    # from a legitimate anchor and is the stated bound, while
    # key=value fragment parameters are scrubbed like the query.
    main, hash_separator, fragment = value.partition("#")
    main, query_separator, query = main.partition("?")
    if main.startswith("//"):
        prefix, rest = "//", main[2:]
    elif "://" in main:
        scheme, separator, rest = main.partition("://")
        prefix = f"{scheme}{separator}"
    else:
        prefix, rest = "", main
        colon = main.find(":")
        if colon > 0 and main[0].isalpha():
            scheme = main[:colon]
            after = main[colon + 1 :]
            slashes = len(after) - len(after.lstrip("/\\"))
            if slashes and all(char.isalnum() or char in "+.-" for char in scheme):
                prefix, rest = main[: colon + 1 + slashes], after[slashes:]
    end = len(rest)
    for delimiter in ("/", "\\"):
        index = rest.find(delimiter)
        if index != -1:
            end = min(end, index)
    authority, tail = rest[:end], rest[end:]
    if "@" in authority:
        authority = authority.rpartition("@")[2]
    if ";" in tail:
        segments = tail.split(";")
        kept_segments = [segments[0]]
        for segment in segments[1:]:
            key, separator, segment_value = segment.partition("=")
            if _is_sensitive_query_key(key):
                continue
            if separator and (
                "@" in segment_value
                or "%40" in segment_value.lower()
                or "%26" in segment_value.lower()
            ):
                # BH30-12: matrix values get the query treatment;
                # nested userinfo there retained whole before.
                scrubbed = _scrub_nested_value(segment_value)
                if scrubbed is None:
                    continue
                segment = f"{key}={scrubbed}"
            elif "@" in segment and ":" in segment.split("@", 1)[0]:
                segment = _strip_url_userinfo(segment)
            kept_segments.append(segment)
        tail = ";".join(kept_segments)
    rebuilt = prefix + authority + tail
    if query_separator:
        scrubbed_query = _scrub_query_params(query)
        if scrubbed_query:
            rebuilt = f"{rebuilt}?{scrubbed_query}"
    if hash_separator:
        scrubbed_fragment = _scrub_query_params(fragment) if "=" in fragment else fragment
        if scrubbed_fragment:
            rebuilt = f"{rebuilt}#{scrubbed_fragment}"
    return rebuilt


def _ensure_fixed_root(path: str) -> str:
    """Create/repair a fixed HOME/TMP root, refusing symlinks.

    BH30-3: a prior child sharing a fixed root can replace the
    root itself with a symlink to the operator home; the old
    mkdir(exist_ok=True)+chmod(0700) then handed the next child
    the operator home as its "isolated" HOME and chmodded the
    target. Fail closed instead: a symlink, a regular file, a
    dangling link, or any non-directory at the root raises
    OSError and no child env is built. The mode repair goes
    through a no-follow directory fd where the platform has
    one, so chmod can never follow a swapped-in link. The
    parent chain is the operator-supplied root (cache/work
    dir); only the final component is the fixed root a prior
    child can replace, and that is the component refused here.
    """
    import stat as _stat

    try:
        info = os.lstat(path)
    except FileNotFoundError:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            info = os.lstat(path)
        else:
            info = os.lstat(path)
    if _stat.S_ISLNK(info.st_mode) or not _stat.S_ISDIR(info.st_mode):
        raise OSError(f"fixed isolated root is not a real directory: {path}")
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    if flags and hasattr(os, "fchmod"):
        fd = os.open(path, os.O_RDONLY | flags)
        try:
            if not _stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(f"fixed isolated root is not a real directory: {path}")
            os.fchmod(fd, 0o700)
        finally:
            os.close(fd)
    else:  # Windows: no no-follow fd; the lstat above refused links.
        os.chmod(path, 0o700)
    return path


def _scrubbed_child_env(
    *, offline: bool = True, keep_egress_credentials: bool = False
) -> dict[str, str]:
    """Ambient env minus credentials/redirects/execution surface.

    ``offline=False`` is only for the ccc first-download arm: both
    offline spellings are absent (never ambient-decided) while the
    other six opt-outs stay forced. ``keep_egress_credentials``
    is only for install/download children (ccc/crawl/sdist pip
    installs) that must authenticate to the ambient proxy/index;
    every other child gets the same egress config with embedded
    credentials stripped (BH27 D-4, BH28-7/19). HOME/USERPROFILE
    are a fresh isolated directory per call, TMPDIR/TEMP/TMP
    point inside it, USER/LOGNAME are neutral, and
    PYTHONSAFEPATH/PYTHONNOUSERSITE are forced (BH28-18/24).
    Matching is case-insensitive, so lowercase spellings of
    stripped/forced names never survive (BH26 Windows-case lead;
    on Windows ``os.environ`` itself is case-insensitive, so
    kept-name duplicates cannot arise from the ambient env there,
    and on POSIX both spellings are legitimately distinct, e.g.
    ``no_proxy``/``NO_PROXY``).
    """
    result = {
        key: value for key, value in os.environ.items() if not _is_credential_or_redirect(key)
    }
    if not keep_egress_credentials:
        for key in list(result):
            if key.upper() in _EGRESS_CREDENTIAL_BEARING_NAMES:
                result[key] = _strip_url_userinfo(result[key])
    home = _fresh_isolated_home()
    result["HOME"] = home
    result["USERPROFILE"] = home
    isolated_tmp = os.path.join(home, "tmp")
    result["TMPDIR"] = isolated_tmp
    result["TEMP"] = isolated_tmp
    result["TMP"] = isolated_tmp
    result["USER"] = "mpl-isolated"
    result["LOGNAME"] = "mpl-isolated"
    result.update(_EGRESS_OPT_OUTS)
    result["PYTHONNOUSERSITE"] = "1"
    result["PYTHONSAFEPATH"] = "1"
    if not offline:
        result.pop("HF_HUB_OFFLINE", None)
        result.pop("TRANSFORMERS_OFFLINE", None)
    return result


def _git_child_env() -> dict[str, str]:
    """Scrubbed env hardened for git children (BH26-23).

    The scrub strips every ambient ``GIT_*`` (GIT_DIR/GIT_WORK_TREE
    redirect, GIT_CONFIG_COUNT fsmonitor execution); global/system
    config is pinned off and repo-local execution keys are
    overridden through env config, which outranks ``.git/config``.
    """
    env = _scrubbed_child_env()
    env.update(
        {
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "core.fsmonitor",
            "GIT_CONFIG_VALUE_0": "false",
            "GIT_CONFIG_KEY_1": "core.hooksPath",
            "GIT_CONFIG_VALUE_1": "/dev/null",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    return env


# BH25-29: the complete pinned-model snapshot file set (the real
# snapshot carries 11 files, not the 4 previously checked).
_MODEL_SNAPSHOT_FILES = (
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


def _model_snapshot_cached(base: Path) -> bool:
    """Whether a complete pinned-model snapshot sits in ``base``'s HF cache.

    Wave-24 BH24-23: without ``HF_HUB_OFFLINE=1`` every cold daemon
    (idle timeout 1 minute) HEAD-checks huggingface.co per model file
    before embedding from cache. Offline may only be forced once the
    snapshot is complete, or the first index could never download it;
    a partial snapshot therefore counts as absent.
    """
    hub = base / "hf-cache" / "hub" / f"models--{MODEL.replace('/', '--')}"
    # BH25-29: hub resolves refs/main, not "any" snapshot; an empty
    # or partial referenced snapshot is not cached, so offline is
    # never forced onto a load that cannot succeed (and the
    # re-download self-heal stays available).
    try:
        ref = (hub / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if not ref or "/" in ref or "\\" in ref or ref in (".", ".."):
        return False
    candidate = hub / "snapshots" / ref
    if candidate.is_symlink() or not candidate.is_dir():
        return False
    for name in _MODEL_SNAPSHOT_FILES:
        target = candidate / name
        try:
            if not target.is_file() or target.stat().st_size <= 0:
                return False
        except OSError:
            return False
    # BH26-28: presence+nonempty is content-blind -- 1-byte garbage
    # in all 11 files counted as cached, forcing offline onto an
    # unloadable snapshot and disabling self-heal. JSON members
    # must parse, and the safetensors header must parse with every
    # tensor's data offsets inside the file.
    for name in _MODEL_SNAPSHOT_FILES:
        if not name.endswith(".json"):
            continue
        try:
            json.loads((candidate / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
    return _safetensors_header_ok(candidate / "model.safetensors")


def _safetensors_header_ok(path: Path) -> bool:
    """Whether ``path`` carries a parseable safetensors header.

    Bounded: reads the 8-byte header length and the header only,
    never tensor data. Every non-metadata entry must declare
    ``data_offsets`` inside the file's data section.
    """
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return False
            header_len = int.from_bytes(prefix, "little")
            if header_len <= 0 or header_len > 64 * 1024 * 1024 or 8 + header_len > size:
                return False
            header = json.loads(handle.read(header_len))
    except (OSError, ValueError):
        return False
    if not isinstance(header, dict) or not header:
        return False
    data_size = size - 8 - header_len
    tensors = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            return False
        offsets = entry.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(type(item) is int for item in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_size
        ):
            return False
        tensors += 1
    return tensors > 0


def _environment(base: Path, config: Path, runtime: Path) -> dict[str, str]:
    """Purpose: Isolate CLI state
    Inputs: external paths
    Outputs: child environment with dependency telemetry disabled.

    The opt-outs are the spellings proven against the pinned closure
    (wave-23 BH23-3/BH23-4): litellm's import-time model-cost-map
    fetch ignores ``LITELLM_TELEMETRY``/``DO_NOT_TRACK`` and is
    suppressed only by ``LITELLM_LOCAL_MODEL_COST_MAP=True`` (exact
    ``true``; ``=1`` does not work) or ``LITELLM_OFFLINE_MODE=true``,
    and huggingface-hub's agent-registry fetch is suppressed by
    ``HF_HUB_DISABLE_TELEMETRY=1``. Ambient Hugging Face tokens are
    dropped rather than inherited: the pinned embedding model is
    public, and ``get_token()`` reads them even under
    ``HF_HUB_DISABLE_IMPLICIT_TOKEN=1``. This is not an offline
    claim: until a complete model snapshot is cached, every cold
    daemon load contacts huggingface.co (HEAD freshness checks per
    model file; the first index also downloads the model). Once the
    snapshot is cached the child is forced ``HF_HUB_OFFLINE=1`` --
    the arm wave 24 proved makes zero socket calls -- so steady-state
    index/search egress nothing. Unrelated ambient credentials
    (GitHub/DeepSource/OpenAI) are stripped too (D24-3 lead).
    """
    # BH25-20/30: scrub credentials and every ambient redirect
    # (HF_ENDPOINT/cache overrides/staging/token-path, daemon
    # supervision) so the snapshot check and the child always agree
    # on cache and endpoint. Ambient offline values never decide:
    # both spellings absent until cached (first download stays
    # possible), both forced once cached (BH24-23).
    # BH27 D-4: install/first-download children keep proxy/index
    # userinfo (they must authenticate to the host egress); git
    # children above get it stripped.
    result = _scrubbed_child_env(offline=_model_snapshot_cached(base), keep_egress_credentials=True)
    # BH28-18: TMPDIR under the same fixed root (never the scrub
    # home, never ambient), so daemon fingerprints stay stable and
    # install temp files land on the cache filesystem, not /tmp.
    # BH29-14/BH30-3: fixed HOME/TMP stay stable (daemon
    # fingerprint) and 0700, but a root replaced by a symlink
    # or file fails closed -- never followed, never chmodded
    # through, no env built on top of it.
    _ensure_fixed_root(str(base / "home"))
    _ensure_fixed_root(str(base / "tmp"))
    result.update(
        {
            # BH26-25: isolated HOME under the tool cache root; the
            # operator's ~/.netrc / token files are unreachable.
            "HOME": str(base / "home"),
            "USERPROFILE": str(base / "home"),
            "TMPDIR": str(base / "tmp"),
            "TEMP": str(base / "tmp"),
            "TMP": str(base / "tmp"),
            "COCOINDEX_CODE_DIR": str(config),
            "COCOINDEX_CODE_RUNTIME_DIR": str(runtime),
            "COCOINDEX_DISABLE_USAGE_TRACKING": "1",
            "HF_HOME": str(base / "hf-cache"),
        }
    )
    return result


def _pinned_settings_text(path: Path, refusal: str) -> str | None:
    """Existing pinned-settings text, or None when the file is absent.

    A file that exists but cannot be read as UTF-8 text — corrupt
    bytes from an interrupted write, a directory in its place —
    is exactly the "state is not what we pinned" situation the
    settings guards exist for, so it gets the guard's fixed
    refusal instead of a raw decode/FS error (wave-15 BH15-5).
    """
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RuntimeError(refusal) from exc


def _daemon_env_fingerprint(env: dict[str, str]) -> str:
    """Digest of the full child env a daemon must be born under.

    BH26-28: the previous 12-key fingerprint could not see
    PYTHONPATH/HOME/credential/proxy differences, so a daemon born
    under one ambient env was reused under another. The whole
    scrubbed env is bound now; any retained-variable change
    (PATH, proxy, locale) refuses reuse until the daemon idles
    out -- stated recurrence, fail-closed by design.
    """
    payload = dict(sorted(env.items()))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _daemon_socket_identity(runtime: Path) -> list[int] | None:
    try:
        stat = (runtime / "daemon.sock").stat()
    except OSError:
        return None
    return [stat.st_ino, stat.st_mtime_ns]


def _guard_daemon_env(runtime: Path, env: dict[str, str]) -> None:
    """Refuse reuse of a daemon not provably born under ``env`` (BH25-28).

    The ccc handshake binds version + settings mtime only, never the
    environment, so a daemon born outside the wrapper (ambient token,
    telemetry on, offline unset) would silently serve wrapper calls.
    The wrapper therefore fingerprints its child env in the runtime
    dir before a daemon exists and binds the daemon socket's identity
    after the call that births it. A pre-existing socket with no
    matching fingerprint/identity refuses (fail closed); the remedy
    is to let the daemon idle out (1 minute) or remove the stale
    socket once no daemon is running.
    """
    runtime.mkdir(parents=True, exist_ok=True)
    fingerprint = _daemon_env_fingerprint(env)
    identity = _daemon_socket_identity(runtime)
    record_path = runtime / "mpl-env-fingerprint.json"
    if identity is None:
        _atomic_json(record_path, {"schema": 1, "env_sha256": fingerprint, "socket": None})
        return
    try:
        recorded = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        recorded = None
    if (
        not isinstance(recorded, dict)
        or recorded.get("schema") != 1
        or recorded.get("env_sha256") != fingerprint
        or recorded.get("socket") != identity
    ):
        raise RuntimeError(
            "existing CocoIndex daemon was not started by this wrapper "
            "under the hardened environment; refusing to reuse it -- "
            "wait for its idle timeout or stop it, then retry"
        )


def _record_daemon_env(runtime: Path, env: dict[str, str]) -> None:
    """Bind the (possibly just-born) daemon socket to ``env``."""
    identity = _daemon_socket_identity(runtime)
    if identity is not None:
        _atomic_json(
            runtime / "mpl-env-fingerprint.json",
            {
                "schema": 1,
                "env_sha256": _daemon_env_fingerprint(env),
                "socket": identity,
            },
        )


def index(base: Path, repo: Path = ROOT) -> None:
    """Purpose: Refresh semantic index
    Inputs: external base/checkout
    Outputs: fresh marker or error.
    """
    identity = _runtime_identity()
    venv, mirror, config, runtime = _paths(base, repo, identity)
    command = ccc_path(venv)
    if not _installation_matches(venv, identity):
        raise RuntimeError("run install before indexing")
    entries = tracked_files(repo)
    if not entries:
        raise RuntimeError("no indexable source files; refusing an empty index")
    digest = source_digest(entries)
    prepare_mirror(mirror, entries)
    settings = config / "global_settings.yml"
    settings.parent.mkdir(parents=True, exist_ok=True)
    existing = _pinned_settings_text(
        settings, "CocoIndex settings changed; inspect before indexing"
    )
    if existing is not None and existing != SETTINGS:
        raise RuntimeError("CocoIndex settings changed; inspect before indexing")
    settings.write_text(SETTINGS, encoding="utf-8")
    project = mirror / ".cocoindex_code" / "settings.yml"
    project.parent.mkdir(parents=True, exist_ok=True)
    previous = _pinned_settings_text(
        project, "CocoIndex project settings changed; inspect before indexing"
    )
    if previous is not None and previous != PROJECT_SETTINGS:
        raise RuntimeError("CocoIndex project settings changed; inspect before indexing")
    project.write_text(PROJECT_SETTINGS, encoding="utf-8")
    runtime.mkdir(parents=True, exist_ok=True)
    env = _environment(base, config, runtime)
    _guard_daemon_env(runtime, env)
    output = _run([str(command), "index"], cwd=mirror, timeout=3600, env=env).stdout
    _record_daemon_env(runtime, env)
    # Indexed-count binding (BH19-11), grammar pinned to captured
    # real ccc output (0.2.42; see tests/test_cycle291_wave19_fence.py):
    #   Indexing: N files listed | A added, D deleted, R reprocessed,
    #   U unchanged, error: E     ...     Files:  N
    # The marker is written only when the indexer itself reports
    # exactly the tracked inventory, fully accounted, error-free.
    indexing = re.findall(
        r"^Indexing: ([0-9]+) files listed \| ([0-9]+) added, ([0-9]+) deleted, "
        r"([0-9]+) reprocessed, ([0-9]+) unchanged, error: ([0-9]+)$",
        output,
        re.MULTILINE,
    )
    stats_files = re.findall(r"^  Files:\s+([0-9]+)$", output, re.MULTILINE)
    counts_ok = False
    if len(indexing) == 1 and len(stats_files) == 1:
        listed, added, _deleted, reprocessed, unchanged, errors = (
            int(value) for value in indexing[0]
        )
        counts_ok = (
            listed == len(entries)
            and int(stats_files[0]) == listed
            and added + reprocessed + unchanged == listed
            and errors == 0
        )
    if not counts_ok or source_digest(tracked_files(repo)) != digest:
        raise RuntimeError(
            "index errors or source changed during indexing; no active marker written"
        )
    if _runtime_identity() != identity or not _installation_matches(venv, identity):
        raise RuntimeError("CocoIndex runtime changed during indexing; no active marker written")
    marker = base / "active" / (mirror.name + ".json")
    _atomic_json(
        marker,
        {
            "schema": 3,
            "source_digest": digest,
            "config_digest": CONFIG_DIGEST,
            "cocoindex_code": VERSION,
            "runtime": identity,
            "files": len(entries),
        },
    )
    print(f"Indexed {len(entries)} Git-visible source files; source SHA-256 {digest[:16]}")
    print(output[-2000:])


def record_search_use(
    base: Path,
    repo: Path,
    digest: str,
    query: str,
    hit_count: int,
    *,
    identity: dict[str, object] | None = None,
) -> None:
    """Record successful source routing without retaining query text."""
    selected = _runtime_identity() if identity is None else identity
    mirror = _paths(base, repo, selected)[1]
    target = base / "active" / (mirror.name + ".usage.json")
    _atomic_json(
        target,
        {
            "schema": 2,
            "source_digest": digest,
            "config_digest": CONFIG_DIGEST,
            "cocoindex_code": VERSION,
            "runtime": selected,
            "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
            "hit_count": hit_count,
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )


_DISPLAY_CONTROL = re.compile(
    r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def _display_excerpt(value: str, limit: int = 160) -> str:
    """Return a bounded, single-line operator preview without terminal controls."""
    return _DISPLAY_CONTROL.sub("", " ".join(value.split()))[:limit]


def _validated_hits(
    output: str,
    allowed: dict[str, tuple[str, ...]],
    fetch: int,
    limit: int,
) -> list[tuple[str, int, int, float, str]]:
    """Validate the local indexer's bounded response before recording successful routing.

    Parameters
    ----------
    output
        JSON returned by the selected search process.
    allowed
        Canonical paths mapped to their exact source lines; every
        hit's excerpt must be a contiguous slice (whitespace-
        normalized, order and multiplicity preserved) of the cited
        start..end lines (BH19-11, BH20-30: set membership let a
        reordered or duplicated excerpt pass). Score is a ranking
        hint bounded to the cosine range [-1, 1] the captured
        output exhibits; 1e308/-999 scores refuse.
    fetch
        Requested upper bound on the tool's raw result list.
    limit
        Maximum distinct files to return.

    Returns
    -------
    list[tuple[str, int, int, float, str]]
        Canonical path, inclusive start and end line, finite score and
        bounded operator excerpt for each distinct source file.

    Raises
    ------
    RuntimeError
        The response fails its shape, bound or indexed-source checks.
    """
    try:
        payload = json.loads(output)
    except ValueError as exc:
        raise RuntimeError("invalid CocoIndex search response") from exc
    if type(payload) is not dict:
        raise RuntimeError("invalid CocoIndex search response")
    if payload.get("success") is not True:
        message = payload.get("message")
        detail = _display_excerpt(message) if type(message) is str else "unavailable"
        raise RuntimeError(f"CocoIndex search failed: {detail}")
    rows = payload.get("results")
    if type(rows) is not list or len(rows) > fetch:
        raise RuntimeError("invalid CocoIndex search result count")
    distinct: list[tuple[str, int, int, float, str]] = []
    seen: set[str] = set()
    for row in rows:
        if type(row) is not dict:
            raise RuntimeError("invalid CocoIndex search result")
        name, start, end = row.get("file_path"), row.get("start_line"), row.get("end_line")
        score, content = row.get("score"), row.get("content")
        if os.name == "nt" and type(name) is str:
            name = name.replace("\\", "/")
        try:
            # JSON numbers decode to exact int/float; bool is excluded explicitly.
            score_value = (
                float(score)
                if isinstance(score, (int, float)) and not isinstance(score, bool)
                else None
            )
            finite_score = (
                score_value is not None
                and math.isfinite(score_value)
                and -1.0 <= score_value <= 1.0
            )
        except OverflowError:
            score_value = None
            finite_score = False
        if (
            type(name) is not str
            or name not in allowed
            or _DISPLAY_CONTROL.search(name) is not None
            or type(start) is not int
            or type(end) is not int
            or not 1 <= start <= end
            or end > len(allowed.get(name, ()))
            or not finite_score
            or score_value is None
            or score_value is None
            or type(content) is not str
            or not _display_excerpt(content)
        ):
            raise RuntimeError("invalid CocoIndex search result")
        cited = [" ".join(line.split()) for line in allowed[name][start - 1 : end]]
        excerpt_lines = [" ".join(line.split()) for line in content.splitlines()]
        while excerpt_lines and not excerpt_lines[0]:
            excerpt_lines.pop(0)
        while excerpt_lines and not excerpt_lines[-1]:
            excerpt_lines.pop()
        contiguous = bool(excerpt_lines) and any(
            cited[offset : offset + len(excerpt_lines)] == excerpt_lines
            for offset in range(len(cited) - len(excerpt_lines) + 1)
        )
        if not contiguous:
            raise RuntimeError("CocoIndex hit content does not match cited source lines")
        if name not in seen and len(distinct) < limit:
            distinct.append((name, start, end, score_value, _display_excerpt(content)))
            seen.add(name)
    return distinct


def search(base: Path, query: str, limit: int, repo: Path = ROOT, path: str | None = None) -> None:
    """Purpose: Route a conceptual query
    Inputs: fresh index/query/limit/path
    Outputs: bounded hints.
    """
    if (
        type(limit) is not int
        or not 1 <= limit <= 10
        or type(query) is not str
        or not query.strip()
    ):
        raise ValueError("search requires a query and limit between 1 and 10")
    if path and any(mark in path for mark in "*?["):
        raise ValueError(
            "wildcard path filters were unreliable in CocoIndex Code 0.2.42 "
            "and are refused here; "
            "search broadly, then validate files with rg"
        )
    identity = _runtime_identity()
    venv, mirror, config, runtime = _paths(base, repo, identity)
    marker = base / "active" / (mirror.name + ".json")
    if not marker.is_file():
        raise RuntimeError("no active index; run index explicitly")
    recorded = json.loads(marker.read_text(encoding="utf-8"))
    entries = tracked_files(repo)
    current = source_digest(entries)
    allowed = {
        name: tuple(source.read_text(encoding="utf-8", errors="replace").splitlines())
        for name, source in entries
    }
    if (
        type(recorded) is not dict
        or recorded.get("schema") != 3
        or recorded.get("source_digest") != current
        or recorded.get("config_digest") != CONFIG_DIGEST
        or recorded.get("cocoindex_code") != VERSION
        or recorded.get("runtime") != identity
        or recorded.get("files") != len(entries)
        or not entries
    ):
        raise RuntimeError("index is stale; run index before semantic search")
    if not _installation_matches(venv, identity):
        raise RuntimeError("run install before semantic search")
    if path is not None and path not in allowed:
        raise ValueError("path is not an indexed repository source")
    command = ccc_path(venv)
    fetch = max(20, limit * 5)
    args = [str(command), "search", "--limit", str(fetch), "--json"]
    if path:
        args += ["--path", path]
    env = _environment(base, config, runtime)
    _guard_daemon_env(runtime, env)
    output = _run(args + [query], cwd=mirror, timeout=180, env=env).stdout
    _record_daemon_env(runtime, env)
    hits = _validated_hits(output, allowed, fetch, limit)
    if source_digest(tracked_files(repo)) != current:
        raise RuntimeError(
            "source changed during semantic search; refresh index before using results"
        )
    if _runtime_identity() != identity or not _installation_matches(venv, identity):
        raise RuntimeError("CocoIndex installation changed during semantic search")
    if hits:
        record_search_use(base, repo, current, query, len(hits), identity=identity)
    for name, start, end, score, excerpt in hits:
        print(f"{name}:{start}-{end} score={score:.3f} {excerpt}")
    print(f"results={len(hits)}; confirm exact paths with rg")


def main(argv: list[str] | None = None) -> int:
    """Purpose: Dispatch CLI actions
    Inputs: optional argv
    Outputs: zero or an actionable failure.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("install")
    sub.add_parser("index")
    find = sub.add_parser("search")
    find.add_argument("query")
    find.add_argument("--limit", type=int, default=5)
    find.add_argument(
        "--path",
        help="exact repository-relative file after initial routing; wildcards are rejected",
    )
    args = parser.parse_args(argv)
    base = home()
    if args.action == "install":
        install(base)
    elif args.action == "index":
        index(base)
    else:
        if not 1 <= args.limit <= 10 or not args.query.strip():
            parser.error("search requires a query and limit between 1 and 10")
        search(base, args.query, args.limit, path=args.path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.stdout:
            print(exc.stdout[-3000:], file=sys.stderr)
        print(f"error: CocoIndex agent search: {exc}", file=sys.stderr)
        raise SystemExit(3) from None
