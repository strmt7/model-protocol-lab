#!/usr/bin/env python3
"""Rehearse release readiness for one clean commit on Linux.

Maintainers use the receipt to see which local and hosted evidence still
blocks a release candidate. See the stable release ledger for tool setup.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tempfile
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools import (
        coverage_gate,
        deepsource_github,
        diff_coverage_gate,
        findings_guard,
        hosted_codeql,
        hosted_native_precision,
        release_policy,
        sdist_scope,
    )
    from tools import local_ci_checks as checks
else:
    import coverage_gate
    import deepsource_github
    import diff_coverage_gate
    import findings_guard
    import hosted_codeql
    import hosted_native_precision
    import local_ci_checks as checks
    import release_policy
    import sdist_scope

REPOSITORY = release_policy.DEFAULT_REPO
TOOL_VERSION = 4
LANES = (
    "static",
    "suite",
    "docs",
    "security",
    "analyzers",
    "artifacts",
    "platforms",
    "ci-readback",
)
STATUS_ORDER = {"pass": 0, "missing": 1, "blocked": 2, "fail": 3}  # nosec B105 -- sort ranks
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
LOCK_ROOT = Path("tools/requirements")
FULL_SUITE_TIMEOUT = 3 * 60 * 60
OUTPUT_LIMIT = 4 * 1024 * 1024
SDIST_DIAGNOSTIC_TAIL = 64 * 1024
GIT_LOCAL_OVERRIDES = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)
TEST_SCRIPTS = ("model-protocol-lab", "model-protocol-lab-mcp")
DOCS_TESTS = (
    "tests.test_cycle87_docs_coherence_audit",
    "tests.test_cycle133_docs_coherence_audit",
    "tests.test_cycle178_docs_currency",
    "tests.test_cycle214_docs_site",
)

_ENV_PROBE = """
import json
import platform
from importlib.metadata import distributions
from packaging.markers import default_environment
from packaging.utils import canonicalize_name
from packaging.version import Version

packages = {}
for distribution in distributions():
    name = distribution.metadata.get("Name")
    if name:
        packages.setdefault(canonicalize_name(name), []).append(str(Version(distribution.version)))
print(json.dumps({
    "python": platform.python_version(),
    "markers": default_environment(),
    "packages": packages,
}))
"""

_SUITE_PROBE = """
import json
import shutil
import sys

import model_protocol_lab

print(json.dumps({
    "origin": model_protocol_lab.__file__,
    "scripts": {name: shutil.which(name) for name in sys.argv[1:]},
}))
"""


class SourceError(ValueError):
    """Local source identity could not be established."""


@dataclass
class Lane:
    """Record each check even when another check has already failed."""

    id: str
    sha: str
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def add(self, check: str, status: str, **details: Any) -> None:
        """Record a scoped observation and its disposition."""
        self.evidence.append({"check": check, "status": status, **details})

    def receipt(self) -> dict[str, Any]:
        """Combine the check statuses for this lane."""
        status = max(
            (row["status"] for row in self.evidence),
            key=STATUS_ORDER.__getitem__,
            default="missing",
        )
        return {"id": self.id, "sha": self.sha, "status": status, "evidence": self.evidence}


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


def _git_environment() -> dict[str, str]:
    # BH25-30/36: git children (and, via _environment, every lane
    # child) get the scrubbed discipline -- no ambient credential or
    # redirect, opt-outs forced.
    return {
        **{
            key: value
            for key, value in _scrubbed_child_env().items()
            if key not in GIT_LOCAL_OVERRIDES
        },
        # BH26-23: global/system config pinned off; repo-local
        # execution keys overridden via env config (outranks
        # .git/config). Ambient GIT_* never survives the scrub.
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.fsmonitor",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "core.hooksPath",
        "GIT_CONFIG_VALUE_1": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }


def _git(source: Path, *args: str) -> str:
    env = _git_environment()
    git_bin = shutil.which("git", path=env.get("PATH"))
    if git_bin is None:
        raise SourceError("git executable not found on PATH")
    try:
        # Absolute git, internally built subcommand args; the source
        # path is the operator's checkout, one argv element after -C.
        run = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
            [git_bin, "-C", str(source), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SourceError(f"Git could not verify the checkout ({type(error).__name__})") from None
    return run.stdout.strip()


def source_identity(source: Path, sha: str) -> str:
    """Require the requested revision and an unmodified checkout.

    Parameters
    ----------
    source
        Canonical path to the Git checkout root.
    sha
        Full commit SHA required at the checkout HEAD.

    Returns
    -------
    str
        The Git tree ID of that clean checkout.

    Raises
    ------
    SourceError
        Git could not verify the checkout, or HEAD or the working tree differs.
    """
    if _git(source, "rev-parse", "--show-toplevel") != source.as_posix():
        raise SourceError("run from the checkout root")
    if _git(source, "rev-parse", "HEAD") != sha:
        raise SourceError("checkout HEAD differs from the requested commit")
    if _git(source, "status", "--porcelain=v1", "--untracked-files=normal"):
        raise SourceError("checkout has tracked or untracked changes")
    # Porcelain status is blind to skip-worktree (S) and
    # assume-unchanged (lowercase) index bits, which hide local
    # edits from the cleanliness proof (movement review
    # 2026-12-16).
    hidden = [
        line
        for line in _git(source, "ls-files", "-v").splitlines()
        if line[:1] == "S" or (line[:1].islower() and line[:1].isalpha())
    ]
    if hidden:
        raise SourceError("checkout hides changes behind index bits: " + hidden[0][2:])
    return _git(source, "rev-parse", "HEAD^{tree}")


def _capture(stream: IO[bytes]) -> tuple[bytes, dict[str, Any]]:
    digest = hashlib.sha256()
    stream.seek(0)
    prefix = stream.read(OUTPUT_LIMIT)
    digest.update(prefix)
    size = len(prefix)
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    # Test summaries are at the end. Complete JSON evidence is checked separately.
    if size > OUTPUT_LIMIT:
        stream.seek(-OUTPUT_LIMIT, os.SEEK_END)
        prefix = stream.read(OUTPUT_LIMIT)
    return prefix, {"sha256": digest.hexdigest(), "bytes": size}


def _kill_group(pid: int) -> bool:
    if sys.platform == "win32":
        # Process-group cleanup is POSIX-only; Windows has no killpg.
        return False
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    return True


@dataclass
class Runner:
    """Execute fixed commands in the disposable tree and hash their output."""

    source: Path
    work: Path
    sha: str
    environment: dict[str, str]
    diagnostics_dir: Path | None = None

    def command(
        self,
        lane: Lane,
        label: str,
        args: list[str],
        *,
        timeout: int = 900,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[bytes] | None:
        print(f"[{lane.id}] {label}", file=sys.stderr, flush=True)
        display = [Path(args[0]).name, *[arg.replace(str(self.work), "$WORK") for arg in args[1:]]]
        if "-c" in display[:3]:
            display[display.index("-c") + 1] = "<probe>"
        with (
            tempfile.TemporaryFile(dir=self.work) as stdout,
            tempfile.TemporaryFile(dir=self.work) as stderr,
        ):
            try:
                # Lane commands built internally (interpreter/tool paths
                # from the disposable tree, SHA validated); stdin DEVNULL,
                # output to temp files, POSIX process-group cleanup.
                process = subprocess.Popen(  # nosec B603 -- argv list, shell disabled
                    args,
                    cwd=cwd or self.source,
                    env={**self.environment, **(env or {})},
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                )
            except OSError as error:
                lane.add(label, "missing", command=display, reason=type(error).__name__)
                return None
            try:
                try:
                    returncode = process.wait(timeout=timeout)
                finally:
                    leftovers = _kill_group(process.pid)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                process.wait()
                if isinstance(error, KeyboardInterrupt):
                    raise
                lane.add(label, "missing", command=display, reason="timed out", timeout=timeout)
                return None
            if leftovers:
                lane.add(label, "missing", command=display, reason="command left a process group")
                return None
            output, stdout_record = _capture(stdout)
            errors, stderr_record = _capture(stderr)
        lane.add(
            label,
            "pass" if returncode == 0 else "fail",
            command=display,
            exit_code=returncode,
            stdout=stdout_record,
            stderr=stderr_record,
        )
        return subprocess.CompletedProcess(args, returncode, output, errors)

    def require_clean(self, lane: Lane) -> bool:
        """Check that the previous command left the candidate source intact."""
        try:
            source_identity(self.source, self.sha)
        except SourceError as error:
            lane.add("source identity", "fail", reason=str(error))
            return False
        return True


def _environment(source: Path, work: Path) -> dict[str, str]:
    # Inherited selection or import settings would change what the suite measures.
    excluded = {
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONOPTIMIZE",
        "PYTHONPYCACHEPREFIX",
        "PYTEST_ADDOPTS",
        "PYTEST_PLUGINS",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "DEEPSOURCE_TOKEN",
        # BH24-24: HF tokens must not reach dev-hf test children.
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITLEAKS_CONFIG",
        "GITLEAKS_CONFIG_TOML",
    }
    # BH29-14/BH30-3: fixed work HOME/TMP/cache are 0700 and
    # symlink-refusing, fail-closed (no suppressed OSError).
    _ensure_fixed_root(str(work / "home"))
    _ensure_fixed_root(str(work / "tmp"))
    _ensure_fixed_root(str(work / "cache"))
    return {
        **{
            key: value
            for key, value in _git_environment().items()
            if key not in excluded and not key.startswith("COVERAGE_")
        },
        "PYTHONPATH": str(source),
        "PYTHONNOUSERSITE": "1",
        "PYTHONSAFEPATH": "1",
        "PATH": os.pathsep.join(
            (str(Path(sys.executable).absolute().parent), os.environ.get("PATH", os.defpath))
        ),
        "TMPDIR": str(work / "tmp"),
        "TEMP": str(work / "tmp"),
        "TMP": str(work / "tmp"),
        # BH26-25: isolated HOME inside the disposable work dir.
        "HOME": str(work / "home"),
        "USERPROFILE": str(work / "home"),
        "XDG_CACHE_HOME": str(work / "cache"),
        # BH24-24: force (never inherit) the proven egress opt-outs so
        # a disabling ambient value cannot re-enable hub/litellm
        # fetches in children running against the dev-hf closure.
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag
        "DO_NOT_TRACK": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_OFFLINE_MODE": "true",
        "LITELLM_TELEMETRY": "False",
    }


def _tool_python(role: str) -> str:
    configured = os.environ.get(f"MPL_{role}_PYTHON")
    # The venv interpreter is often a symlink. Resolving it loses the venv.
    return str(Path(configured).absolute()) if configured else sys.executable


def _toolchain(runner: Runner, lane: Lane, python: str, locks: list[Path]) -> bool:
    paths = [runner.source / lock for lock in [LOCK_ROOT / "pip.txt", *locks]]
    probe = runner.command(lane, "inspect toolchain", [python, "-c", _ENV_PROBE])
    if probe is None or probe.returncode:
        return False
    try:
        data = checks.json_object(probe.stdout)
        expected = checks.installed_pins(paths, data)
        packages = data["packages"]
        differences = sorted(
            name for name, version in expected.items() if set(packages.get(name, [])) != {version}
        )
    except (OSError, ValueError, KeyError, TypeError):
        lane.add(
            "locked environment", "missing", reason="could not read installed versions or pins"
        )
        return False
    lane.add(
        "locked environment",
        "missing" if differences else "pass",
        python=data["python"],
        platform=data["markers"]["sys_platform"],
        provenance="installed versions",
        locks={path.relative_to(runner.source).as_posix(): checks.sha256(path) for path in paths},
        expected_distributions=len(expected),
        mismatched_distributions=differences,
    )
    return not differences


def _static(runner: Runner, lane: Lane) -> None:
    python = _tool_python("STATIC")
    if _toolchain(runner, lane, python, [LOCK_ROOT / "dev.txt"]):
        scope = ["model_protocol_lab", "tests", "examples", "tools"]
        for label, args in (
            ("CI lint", ["ruff", "check", *scope]),
            ("CI format", ["ruff", "format", "--check", *scope]),
            ("checkout lint", ["ruff", "check", "."]),
            ("checkout format", ["ruff", "format", "--check", "."]),
            ("type check", ["mypy", "model_protocol_lab"]),
            ("strict type check", ["mypy", "--strict", "model_protocol_lab"]),
            ("type check (tools)", ["mypy", "-p", "tools"]),
        ):
            runner.command(lane, label, [python, "-m", *args])
    audit = _tool_python("AUDIT")
    if _toolchain(runner, lane, audit, [LOCK_ROOT / "audit.txt"]):
        runner.command(lane, "Bandit", [audit, "-m", "bandit", "-r", "model_protocol_lab/", "-q"])
        runner.command(lane, "Bandit (tools)", [audit, "-m", "bandit", "-r", "tools", "-q"])


def _test_result(
    lane: Lane,
    label: str,
    run: subprocess.CompletedProcess[bytes] | None,
    parse: Callable[[bytes], dict[str, int]],
) -> dict[str, int] | None:
    if run is None or run.returncode:
        return None
    try:
        output = run.stdout + b"\n" + run.stderr if parse is checks.unittest_counts else run.stdout
        result = parse(output)
    except checks.EvidenceError as error:
        lane.add(label, "missing", reason=str(error))
        return None
    lane.add(label, "pass", **result)
    return result


def _docs(runner: Runner, lane: Lane) -> None:
    python = _tool_python("DOCS")
    if _toolchain(runner, lane, python, [Path("requirements-docs.txt")]):
        runner.command(
            lane,
            "strict MkDocs",
            [python, "-m", "mkdocs", "build", "--strict", "-d", str(runner.work / "site")],
        )
    tests = runner.command(lane, "docs coherence", [sys.executable, "-m", "unittest", *DOCS_TESTS])
    _test_result(lane, "docs test counts", tests, checks.unittest_counts)


def _suite(runner: Runner, lane: Lane, diff_base: str | None = None) -> None:
    if not runner.require_clean(lane) or not _toolchain(
        runner, lane, sys.executable, [LOCK_ROOT / "dev-hf.txt"]
    ):
        return
    probe = runner.command(
        lane,
        "test import and launcher probe",
        [sys.executable, "-c", _SUITE_PROBE, *TEST_SCRIPTS],
        cwd=runner.work / "tmp",
    )
    if probe is None or probe.returncode:
        return
    try:
        installation = checks.json_object(probe.stdout)
        origin = Path(installation["origin"]).resolve()
    except (ValueError, KeyError, TypeError):
        lane.add("test installation", "missing", reason="invalid subprocess probe")
        return
    expected = runner.source / "model_protocol_lab/__init__.py"
    if origin != expected:
        lane.add("test installation", "fail", reason="child process imports a different checkout")
        return
    bin_dir = Path(sys.executable).absolute().parent
    if installation.get("scripts") != {name: str(bin_dir / name) for name in TEST_SCRIPTS}:
        lane.add("test installation", "missing", reason="install both launchers in the test venv")
        return
    for name, flag in zip(TEST_SCRIPTS, ("--version", "--self-test"), strict=True):
        launch = runner.command(
            lane, f"test launcher {name}", [str(bin_dir / name), flag], cwd=runner.work / "tmp"
        )
        if launch is None or launch.returncode:
            return
    lane.add("test installation", "pass", scripts=list(TEST_SCRIPTS))
    pytest = runner.command(
        lane,
        "full pytest",
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--color=no",
            "--disable-plugin-autoload",
            "-p",
            "no:cacheprovider",
            "-p",
            "_hypothesis_pytestplugin",
            "-p",
            "anyio.pytest_plugin",
        ],
        timeout=FULL_SUITE_TIMEOUT,
    )
    _test_result(lane, "pytest test counts", pytest, checks.pytest_counts)
    clean = runner.require_clean(lane)
    if pytest is None or not clean:
        return
    coverage = [sys.executable, "-m", "coverage"]
    environment = {"COVERAGE_FILE": str(runner.work / "coverage.data")}
    unittest = runner.command(
        lane,
        "coverage unittest",
        [*coverage, "run", "-m", "unittest", "discover", "-s", "tests", "-t", "."],
        timeout=FULL_SUITE_TIMEOUT,
        env=environment,
    )
    result = _test_result(lane, "unittest test counts", unittest, checks.unittest_counts)
    clean = runner.require_clean(lane)
    if result is None or not clean:
        return
    runner.command(
        lane, "CI coverage floor", [*coverage, "report", "--fail-under=95"], env=environment
    )
    path = runner.work / "coverage.json"
    report = runner.command(
        lane, "coverage JSON", [*coverage, "json", "-o", str(path)], env=environment
    )
    if report is None or report.returncode:
        return
    try:
        totals = coverage_gate.CoverageTotals.from_report(
            path.read_bytes(),
            expected_files=coverage_gate.package_roster(runner.source, runner.sha),
        )
    except (OSError, ValueError, RecursionError):
        lane.add(
            "precise coverage floor", "missing", reason="invalid branch and statement evidence"
        )
        return
    lane.add(
        "precise coverage floor",
        "pass" if totals.passes else "fail",
        minimum=coverage_gate.MINIMUM,
        percent_covered=100 * totals.covered / totals.total,
        coverage_sha256=checks.sha256(path),
        **asdict(totals),
    )
    try:
        base = diff_base or _git(runner.source, "rev-parse", f"{runner.sha}^")
        diff = diff_coverage_gate.evaluate(runner.source, base, runner.sha, path.read_bytes())
    except (OSError, ValueError, RecursionError):
        lane.add(
            "diff coverage floor",
            "missing",
            reason="diff or coverage evidence could not be measured",
        )
        return
    lane.add(
        "diff coverage floor",
        "pass" if diff.passes else "fail",
        minimum=diff_coverage_gate.MINIMUM,
        base=diff.base,
        head=diff.head,
        percent_covered=(100 * diff.covered / diff.total) if diff.total else None,
        covered_lines=diff.covered_lines,
        executable_lines=diff.executable_lines,
        covered_branches=diff.covered_branches,
        branch_arcs=diff.branch_arcs,
        covered_units=diff.covered,
        total_units=diff.total,
        excluded_lines=diff.excluded_lines,
        context_units=diff.context_units,
        capped_context_lines=diff.capped_context_lines,
        missing=list(diff.missing[:50]),
        missing_omitted=max(0, len(diff.missing) - 50),
    )


def _scanner(runner: Runner, lane: Lane) -> None:
    binary = os.environ.get("MPL_GITLEAKS_BIN") or shutil.which("gitleaks")
    if not binary or not Path(binary).absolute().is_file():
        lane.add("Gitleaks", "missing", reason="the pinned scanner is unavailable")
        return
    binary = str(Path(binary).absolute())
    controls = runner.command(
        lane,
        "Gitleaks sensitivity",
        [sys.executable, "-m", "unittest", "tests.test_gitleaks_sensitivity", "-v"],
        env={"MPL_GITLEAKS_BIN": binary},
    )
    result = _test_result(lane, "Gitleaks control counts", controls, checks.unittest_counts)
    if result != {"tests": 6, "skipped": 0}:
        lane.add("Gitleaks sensitivity", "missing", reason="six executed controls are required")
        return
    if _git(runner.source, "rev-parse", "--is-shallow-repository") != "false":
        lane.add("Gitleaks history", "missing", reason="the checkout has shallow history")
        return
    lane.add("Gitleaks binary", "pass", sha256=checks.sha256(Path(binary)))
    runner.command(
        lane,
        "Gitleaks history",
        [binary, "git", "--redact", "--config", ".gitleaks.toml", f"--log-opts={runner.sha}", "."],
    )


def _audit(runner: Runner, lane: Lane) -> None:
    python = _tool_python("AUDIT")
    if not _toolchain(runner, lane, python, [LOCK_ROOT / "audit.txt"]):
        return
    try:
        manifests, pins = checks.dependency_inventory(runner.source)
    except (OSError, ValueError, KeyError, TypeError) as error:
        lane.add("dependency manifest inventory", "missing", reason=type(error).__name__)
        return
    lane.add("dependency manifest inventory", "pass", manifests=manifests, version_pairs=len(pins))
    # Mirror CI's networked hash-truth leg (wave-17 BH17-33): the
    # offline guards compare locks to the recorded manifest, so a
    # consistent lock+manifest forgery needs this PyPI check.
    runner.command(
        lane,
        "lock hash truth",
        [python, "tools/lock_hash_truth.py", "--check"],
    )
    # pip-audit keys requirements by name. Give it one version per name in
    # each input so that overlapping locks cannot hide a version.
    groups: dict[str, list[str]] = {}
    for name, version in sorted(pins):
        groups.setdefault(name, []).append(version)
    for index in range(max(map(len, groups.values()))):
        expected = {
            (name, versions[index]) for name, versions in groups.items() if index < len(versions)
        }
        path = runner.work / f"audit-{index + 1}.txt"
        path.write_text(
            "".join(f"{name}=={version}\n" for name, version in sorted(expected)), encoding="utf-8"
        )
        result = runner.command(
            lane,
            f"audit version set {index + 1}",
            [
                python,
                "-m",
                "pip_audit",
                "--disable-pip",
                "--no-deps",
                "--strict",
                "--format",
                "json",
                "--progress-spinner",
                "off",
                "-r",
                str(path),
            ],
        )
        if result is None:
            continue
        try:
            findings = checks.audit_findings(result.stdout, expected)
        except (ValueError, RecursionError):
            lane.add(
                "audit version coverage", "missing", reason="dependency inventory is incomplete"
            )
            continue
        lane.add(
            "audit version coverage",
            "fail" if findings or result.returncode else "pass",
            requirements_sha256=checks.sha256(path),
            audited_versions=len(expected),
            findings=findings,
        )


def _artifacts(runner: Runner, lane: Lane, version: str) -> None:
    python = _tool_python("BUILD")
    if not _toolchain(
        runner, lane, python, [LOCK_ROOT / "pip-setuptools.txt", LOCK_ROOT / "build.txt"]
    ):
        return
    if not runner.require_clean(lane):
        return
    output = runner.work / "dist"
    build = runner.work / "build-record.json"
    smoke = runner.work / "smoke-result.json"
    scope = runner.work / "scope-result.json"
    epoch = int(_git(runner.source, "show", "-s", "--format=%ct", runner.sha))
    result = runner.command(
        lane,
        "reproducible build",
        [
            python,
            "tools/release_build.py",
            "--source",
            ".",
            "--output",
            str(output),
            "--epoch",
            str(epoch),
            "--expect-version",
            version,
            "--build-record",
            str(build),
        ],
    )
    if result is None or result.returncode:
        return
    wheels, sdists = list(output.glob("*.whl")), list(output.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        lane.add("build inputs", "fail", reason="expected one wheel and one source distribution")
        return
    wheel, sdist = wheels[0], sdists[0]
    runner.command(lane, "Twine", [python, "-m", "twine", "check", str(wheel), str(sdist)])
    result = runner.command(
        lane,
        "installed wheel smoke",
        [
            python,
            "tools/artifact_smoke.py",
            "--wheel",
            str(wheel),
            "--source-tree",
            ".",
            "--work",
            str(runner.work / "wheel-smoke"),
            "--result-json",
            str(smoke),
        ],
    )
    if result is None or result.returncode:
        return
    try:
        record = checks.json_object(build.read_bytes())
        receipt = checks.json_object(smoke.read_bytes())
        digests = {kind: checks.sha256(path) for kind, path in (("wheel", wheel), ("sdist", sdist))}
        valid = (
            record["tool"] == "release_build"
            and record["epoch"] == epoch
            and record["version"] == version
            and record["verdict"] == "identical"
            and all(
                record[k]["sha256_run1"] == record[k]["sha256_run2"] == digests[k]
                and record[k]["name"] == path.name
                for k, path in (("wheel", wheel), ("sdist", sdist))
            )
            and receipt["tool"] == "artifact_smoke"
            and receipt["result"] == "passed"
            and receipt["artifact"] == {"name": wheel.name, "sha256": digests["wheel"]}
        )
    except (OSError, ValueError, KeyError, TypeError):
        valid = False
    if not valid:
        lane.add(
            "artifact evidence",
            "fail",
            reason="build or smoke receipt does not match the artifacts",
        )
        return
    try:
        with tempfile.TemporaryDirectory(dir=runner.work, prefix="sdist-") as scope_work:
            scope_path = Path(scope_work)
            command = [
                python,
                "tools/sdist_scope.py",
                "--sdist",
                str(sdist),
                "--source-tree",
                ".",
                "--phase",
                "run",
                "--result-json",
                str(scope),
            ]
            if runner.diagnostics_dir is not None:
                command += ["--work", str(scope_path)]
            result = runner.command(
                lane,
                "executed sdist scope",
                command,
                timeout=FULL_SUITE_TIMEOUT,
                env={"TMPDIR": scope_work},
            )
            if runner.diagnostics_dir is not None and (result is None or result.returncode):
                _retain_scope_diagnostics(
                    scope_path, runner.diagnostics_dir, result.stderr if result is not None else b""
                )
    except OSError:
        lane.add("sdist workspace", "fail", reason="could not prepare or clean up scope work")
        return
    if result is None or not runner.require_clean(lane):
        return
    try:
        scope_result = checks.json_object(scope.read_bytes())
    except (OSError, ValueError, RecursionError):
        scope_result = {}
    scope_matches = (
        scope_result.get("tool") == "sdist_scope"
        and scope_result.get("phase") == "run"
        and scope_result.get("artifact") == {"name": sdist.name, "sha256": digests["sdist"]}
    )
    if result.returncode:
        failure = sdist_scope.failure_details(scope_result.get("failure"))
        if scope_matches and scope_result.get("result") == "failed" and failure is not None:
            stage, reason = failure
            lane.add(
                "sdist evidence",
                "fail",
                stage=stage,
                reason=reason,
                artifact=scope_result["artifact"],
                phase="run",
            )
        return
    valid_scope = (
        scope_matches
        and scope_result.get("result") == "passed"
        and isinstance(scope_result.get("report"), list)
        and "run: green" in scope_result["report"]
    )
    if not valid_scope:
        lane.add("sdist evidence", "fail", reason="missing executed scope for the built sdist")
        return
    manifest_args = [python, "tools/artifact_manifest.py"]
    for label, args in (
        (
            "emit artifact manifest and SBOM",
            [
                "emit",
                "--source",
                ".",
                "--commit",
                runner.sha,
                "--epoch",
                str(epoch),
                "--build-record",
                str(build),
                "--smoke-result",
                str(smoke),
                "--scope-result",
                str(scope),
            ],
        ),
        ("rebuild wheel from sdist", ["rebuild-check", "--epoch", str(epoch)]),
        ("verify artifact manifest", ["verify", "--source", "."]),
    ):
        result = runner.command(lane, label, [*manifest_args, *args, "--dist", str(output)])
        if result is None or result.returncode:
            return
    manifest = output / "artifact-manifest.json"
    sbom = output / "sbom.cdx.json"
    try:
        data = checks.json_object(manifest.read_bytes())
        sbom_digest = checks.sha256(sbom)
        manifest_matches = (
            data["source"]["repository"] == REPOSITORY
            and data["source"]["commit"] == runner.sha
            and data["source"]["source_date_epoch"] == epoch
            and data["package"]["version"] == version
            and data["sbom"]["file"] == sbom.name
            and data["sbom"]["sha256"] == sbom_digest
        )
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        manifest_matches = False
    if not manifest_matches:
        lane.add("artifact manifest binding", "fail", reason="manifest source or SBOM differs")
        return
    lane.add(
        "artifact evidence",
        "pass",
        epoch=epoch,
        wheel_sha256=digests["wheel"],
        sdist_sha256=digests["sdist"],
        build_record_sha256=checks.sha256(build),
        smoke_receipt_sha256=checks.sha256(smoke),
        scope_receipt_sha256=checks.sha256(scope),
        scope_report=scope_result["report"],
        manifest_sha256=checks.sha256(manifest),
        sbom_sha256=sbom_digest,
    )


def _codeql_inventory(lane: Lane, token: str | None) -> None:
    if not token:
        lane.add(
            "open CodeQL alerts", "blocked", reason="GitHub security-events read access is needed"
        )
        return
    try:
        analysis, alerts = findings_guard.read_codeql_inventory(REPOSITORY, token, lane.sha)
    except findings_guard.CodeQLEvidenceError as error:
        lane.add("open CodeQL alerts", "missing", reason=str(error))
        return
    count = len(alerts)
    lane.add(
        "open CodeQL alerts",
        "pass" if count <= findings_guard.CODEQL_LIMIT else "fail",
        open_alerts=count,
        limit=findings_guard.CODEQL_LIMIT,
        analysis=analysis,
        observed_at=datetime.now(UTC).isoformat(),
    )


def _job(
    lane: Lane, name: str, run: dict[str, Any] | None, jobs: list[dict[str, Any]] | None
) -> None:
    if run is None or run.get("head_sha") != lane.sha or run.get("status") != "completed":
        lane.add(name, "missing", reason="no completed exact-commit workflow run")
        return
    run_id = run["id"]
    workflow = run.get("workflow", run.get("path"))
    identity = {"run_id": run_id, "workflow": workflow}
    if "run_attempt" in run:
        identity["run_attempt"] = run["run_attempt"]
    if run.get("conclusion") in ("cancelled", "skipped"):
        lane.add(name, "missing", conclusion=run["conclusion"], **identity)
        return
    if jobs is None or any(not release_policy.job_matches_run(j, run, lane.sha) for j in jobs):
        lane.add(name, "missing", reason="no complete exact-run job evidence", **identity)
        return
    matches = [j for j in jobs if j.get("name") == name]
    if len(matches) != 1 or matches[0].get("status") != "completed":
        lane.add(name, "missing", reason="expected one completed required job", **identity)
        return
    conclusion = matches[0].get("conclusion")
    if not isinstance(conclusion, str):
        lane.add(name, "missing", reason="required job conclusion is unavailable", **identity)
        return
    status = {"success": "pass", "failure": "fail"}.get(conclusion, "missing")
    if "run_attempt" in run:
        identity.update(job_id=matches[0]["id"], job_attempt=matches[0]["run_attempt"])
    lane.add(name, status, conclusion=conclusion, **identity)


def _platforms(lane: Lane, bundle: dict[str, Any] | None, token: str | None) -> None:
    if bundle is not None:
        names = {
            "ci": tuple(
                name
                for name in release_policy.REQUIRED_JOBS["ci"]
                if name.startswith("tests (Python ")
            ),
            "windows": release_policy.REQUIRED_JOBS["windows"],
            "smoke": release_policy.REQUIRED_JOBS["smoke"],
        }
        for key, cells in names.items():
            run = bundle["runs"].get(key)
            jobs = bundle["ci_jobs"] if key == "ci" else bundle["workflow_jobs"].get(key)
            # A static or audit failure within CI does not disprove a tested platform.
            if (
                jobs is None
                and run
                and run["status"] == "completed"
                and run["conclusion"] == "failure"
            ):
                with contextlib.suppress(release_policy.PolicyError):
                    jobs = release_policy.read_candidate_jobs(REPOSITORY, run, token)
            for name in cells:
                _job(lane, name, run, jobs)
    else:
        lane.add(
            "platform matrix", "missing", reason="exact GitHub workflow evidence is unavailable"
        )

    fuzz_job = "fuzz results loader (atheris)"
    try:
        run = release_policy.read_candidate_run(REPOSITORY, lane.sha, "fuzz.yml", token)
        jobs = (
            release_policy.read_candidate_jobs(REPOSITORY, run, token)
            if run and run["status"] == "completed"
            else None
        )
    except (release_policy.PolicyError, KeyError):
        lane.add(fuzz_job, "missing", reason="exact Fuzz workflow evidence is unavailable")
        return
    _job(lane, fuzz_job, run, jobs)


def _analyzers(
    runner: Runner,
    lane: Lane,
    bundle: dict[str, Any] | None,
    capture: Path | None,
    observation: deepsource_github.Observation | None = None,
) -> None:
    """Record the analyzer gate without equating app checks with full findings."""
    run = bundle["runs"].get("codeql") if bundle is not None else None
    jobs = bundle["workflow_jobs"].get("codeql") if bundle is not None else None
    if run and run["status"] == "completed" and run["conclusion"] == "failure":
        lane.add("CodeQL workflow", "fail", run_id=run["id"], conclusion="failure")
    _job(lane, "CodeQL (Python)", run, jobs)
    if observation is not None:
        if observation["commit"] != lane.sha or observation["repository"] != REPOSITORY:
            raise ValueError("DeepSource GitHub observation does not match the audited source")
        if observation["analysis"] == "quota-exhausted":
            lane.add(
                "DeepSource",
                "blocked",
                reason="RR-05: provider-reported analysis quota exhausted",
                github=observation,
            )
            return
    if capture is None:
        lane.add(
            "DeepSource",
            "blocked",
            reason="RR-05: a current exact-commit inventory is required",
            github=observation,
        )
        return
    try:
        evidence = checks.read_deepsource_capture(
            capture, runner.work / "inventory-replay", REPOSITORY, lane.sha
        )
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        lane.add(
            "DeepSource", "missing", reason="capture is incomplete or fails exact-source validation"
        )
        return
    healthy = evidence["analysis_status"] == "SUCCESS" and evidence["total_count"] == 0
    lane.add("DeepSource", "pass" if healthy else "fail", **evidence)


def _archived_codeql(lane: Lane, archive: Path, token: str | None) -> None:
    check = "archived CodeQL observation integrity"
    try:
        evidence = hosted_codeql.read_archive(archive, lane.sha, token)
    except (hosted_codeql.ArchiveEvidenceError, release_policy.PolicyError) as error:
        lane.add(check, "missing", reason=str(error))
        return
    lane.add(check, "pass", **evidence)


def _archived_native_precision(lane: Lane, archive: Path, token: str | None) -> None:
    """Record authenticated native and complete base-layer outcomes together."""
    check = "archived Windows native precision evidence"
    try:
        evidence = hosted_native_precision.read_archive(archive, lane.sha, token)
    except (hosted_native_precision.ArchiveEvidenceError, release_policy.PolicyError) as error:
        lane.add(check, "missing", reason=str(error))
        return
    passed = (
        evidence["receipt"]["verdict"] == "pass"
        and evidence["base_status"] == "pass"
        and evidence["job_conclusion"] == "success"
    )
    lane.add(check, "pass" if passed else "fail", **evidence)


def _ci_readback(lane: Lane, bundle: dict[str, Any] | None) -> None:
    """Record exact workflow and optional native dependency readiness.

    Parameters
    ----------
    lane
        Readback lane receiving the policy observation.
    bundle
        Exact candidate evidence or None when the service did not return it.
    """
    if bundle is None:
        lane.add(
            "release policy", "missing", reason="exact GitHub workflow evidence is unavailable"
        )
        return
    reasons = release_policy.evaluate_evidence(bundle)
    missing = {"absent", "incomplete", "skipped", "cancelled"}
    status = "pass"
    if reasons:
        status = (
            "missing" if all(reason.partition(":")[0] in missing for reason in reasons) else "fail"
        )
    lane.add(
        "release policy",
        status,
        reasons=reasons,
        native_runtime=bundle.get("native_runtime", {"status": "not_recorded"}),
        runs=bundle["runs"],
        jobs={"ci": bundle["ci_jobs"], **bundle["workflow_jobs"]},
    )


def _remote(
    runner: Runner,
    lanes: dict[str, Lane],
    version: str,
    capture: Path | None,
    codeql_archive: Path | None = None,
    native_precision_archive: Path | None = None,
) -> None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    _codeql_inventory(lanes["security"], token)
    print("[ci-readback] read exact-commit GitHub evidence", file=sys.stderr, flush=True)
    try:
        built = release_policy.build_bundle(REPOSITORY, runner.sha, version, token)
        bundle: dict[str, Any] | None = built if built["sha"] == runner.sha else None
    except release_policy.PolicyError:
        bundle = None
    _analyzers(
        runner,
        lanes["analyzers"],
        bundle,
        capture,
        deepsource_github.observe(REPOSITORY, runner.sha, token),
    )
    if codeql_archive is not None:
        _archived_codeql(lanes["analyzers"], codeql_archive, token)
    _platforms(lanes["platforms"], bundle, token)
    if native_precision_archive is not None:
        _archived_native_precision(lanes["platforms"], native_precision_archive, token)
    _ci_readback(lanes["ci-readback"], bundle)


def _readiness_receipt(sha: str, tree: str, version: str, lanes: dict[str, Lane]) -> dict[str, Any]:
    results = [lanes[key].receipt() for key in LANES]
    ready = all(row["status"] == "pass" and row["sha"] == sha for row in results)
    return {
        "sha": sha,
        "tree": tree,
        "tool_version": TOOL_VERSION,
        "version": version,
        "observed_at": datetime.now(UTC).isoformat(),
        "lanes": results,
        "overall": "ready" if ready else "not-ready",
    }


def _run_readiness(
    origin: Path,
    sha: str,
    tree: str,
    capture: Path | None,
    diff_base: str | None = None,
    codeql_archive: Path | None = None,
    diagnostics_dir: Path | None = None,
    native_precision_archive: Path | None = None,
) -> dict[str, Any]:
    lanes = {key: Lane(key, sha) for key in LANES}
    with tempfile.TemporaryDirectory(prefix="mpl-local-ci-") as directory:
        work = Path(directory).resolve()
        if work.is_relative_to(origin):
            raise SourceError("the temporary directory must be outside the checkout")
        source = work / "source"
        _git(
            origin,
            "clone",
            "--shared",
            "--no-checkout",
            "--no-tags",
            "--",
            str(origin),
            str(source),
        )
        _git(source, "checkout", "--detach", sha)
        if source_identity(source, sha) != tree:
            raise SourceError("disposable checkout has a different source tree")
        (work / "tmp").mkdir()
        runner = Runner(source, work, sha, _environment(source, work), diagnostics_dir)
        version = tomllib.loads((source / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
        for key, action in (
            ("static", _static),
            ("docs", _docs),
            ("security", _scanner),
            ("security", _audit),
        ):
            if runner.require_clean(lanes[key]):
                action(runner, lanes[key])
        _artifacts(runner, lanes["artifacts"], version)
        _suite(runner, lanes["suite"], diff_base)
        _remote(runner, lanes, version, capture, codeql_archive, native_precision_archive)
    if source_identity(origin, sha) != tree:
        raise SourceError("checkout source identity changed during the rehearsal")
    return _readiness_receipt(sha, tree, version, lanes)


def _receipt_destination(source: Path, path: Path) -> Path:
    if path.is_symlink():
        raise SourceError("the receipt path is a symbolic link")
    dest = path.resolve()
    git_dirs = (
        source / ".git",
        Path(_git(source, "rev-parse", "--absolute-git-dir")).resolve(),
        Path(_git(source, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve(),
    )
    if any(dest.is_relative_to(directory) for directory in git_dirs):
        raise SourceError("the receipt path is inside Git metadata")
    if dest.is_relative_to(source):
        relative = dest.relative_to(source).as_posix()
        if _git(source, "--literal-pathspecs", "ls-files", "--", relative):
            raise SourceError("the receipt path is a tracked source file")
    return dest


def _new_diagnostics_directory(source: Path, path: Path) -> Path:
    """Create a fresh private directory outside the source and Git metadata.

    Parameters
    ----------
    source
        Checkout whose tracked sources and Git metadata are protected.
    path
        Requested destination with an existing parent directory.

    Returns
    -------
    Path
        Resolved newly created diagnostics directory.

    Raises
    ------
    SourceError
        The destination is already in use or violates the source protections.
    OSError
        The directory could not be created.
    """
    dest = _receipt_destination(source, path)
    if dest.is_relative_to(source):
        raise SourceError("the diagnostics directory must be outside the checkout")
    try:
        dest.mkdir(mode=0o700)
    except FileExistsError as error:
        raise SourceError("the diagnostics directory must be new") from error
    return dest


def _retain_scope_diagnostics(work: Path, destination: Path, stderr: bytes) -> None:
    """Copy bounded failure tails from the owned scope before cleanup.

    Parameters
    ----------
    work
        Temporary workspace allocated to this source distribution test.
    destination
        Caller-selected private directory outside the checkout.
    stderr
        Captured scope command stderr, possibly empty after interruption.
    """
    try:
        if stderr:
            _write_receipt(
                destination / "sdist-scope.stderr",
                stderr[-SDIST_DIAGNOSTIC_TAIL:].decode("utf-8", "replace"),
            )
        for name in ("sdist-collection-failure.log", "sdist-run-failure.log"):
            for path in work.glob(f"scope-*/{name}"):
                if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                    continue
                with path.open("rb") as log:
                    data = log.read(2 * SDIST_DIAGNOSTIC_TAIL + 1024)
                _write_receipt(destination / name, data.decode("utf-8", "replace"))
    except OSError:
        print("local CI could not retain the private sdist diagnostics", file=sys.stderr)


def _write_receipt(path: Path, receipt: str) -> None:
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(receipt.encode("utf-8"))
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Run the non-publishing readiness rehearsal.

    Parameters
    ----------
    argv
        Command-line arguments, or None to read the process arguments.

    Returns
    -------
    int
        Process status. Zero marks a ready receipt, one marks a blocked receipt, two
        marks a setup or evidence error, and 130 marks interruption.

    Raises
    ------
    SystemExit
        Argparse handles help or a usage error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sha", required=True, help="full lowercase commit SHA of the clean checkout"
    )
    parser.add_argument(
        "--json-out", type=Path, help="also save the readiness receipt to this file"
    )
    parser.add_argument(
        "--diff-base",
        help="full lowercase commit SHA bounding diff coverage (default: candidate parent)",
    )
    parser.add_argument(
        "--deepsource-inventory",
        type=Path,
        help="directory of a separately collected complete DeepSource inventory for this commit",
    )
    parser.add_argument(
        "--codeql-archive",
        type=Path,
        help="original ZIP from the exact Findings guard attempt, for historical CodeQL evidence",
    )
    parser.add_argument(
        "--native-precision-archive",
        type=Path,
        help="original ZIP from the latest exact Windows native precision attempt",
    )
    parser.add_argument(
        "--diagnostics-dir",
        type=Path,
        help="fresh private directory outside the checkout for bounded sdist failure logs",
    )
    args = parser.parse_args(argv)
    if not SHA_PATTERN.fullmatch(args.sha):
        parser.error("--sha must be a full lowercase 40-character commit SHA")
    if args.diff_base is not None and not SHA_PATTERN.fullmatch(args.diff_base):
        parser.error("--diff-base must be a full lowercase 40-character commit SHA")
    if sys.platform != "linux":
        parser.error("the full local release suite is supported on Linux")
    if sys.version_info[:2] not in {(3, 11), (3, 12), (3, 13)}:
        parser.error("use a supported Python version from 3.11 through 3.13")
    source = Path.cwd().resolve()
    if source != Path(__file__).resolve().parent.parent:
        parser.error("run tools/local_ci.py from its checkout root")
    try:
        tree = source_identity(source, args.sha)
        dest = _receipt_destination(source, args.json_out) if args.json_out is not None else None
        diagnostics = None
        if args.diagnostics_dir is not None:
            if dest is not None and args.diagnostics_dir.resolve() == dest:
                raise SourceError("the diagnostics directory and receipt file must differ")
            diagnostics = _new_diagnostics_directory(source, args.diagnostics_dir)
        result = _run_readiness(
            source,
            args.sha,
            tree,
            args.deepsource_inventory,
            args.diff_base,
            args.codeql_archive,
            diagnostics,
            args.native_precision_archive,
        )
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if dest is not None:
            _write_receipt(_receipt_destination(source, dest), payload)
    except SourceError as error:
        print(f"local CI: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"local CI could not complete its receipt ({type(error).__name__})", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("local CI interrupted", file=sys.stderr)
        return 130
    print(payload, end="")
    return 0 if result["overall"] == "ready" else 1


def _handle_termination(_signum: int, _frame: Any) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _handle_termination)
    raise SystemExit(main())
