"""Sdist-scope test runner: the shipped suite's declared scope, executed.

Monday morning: whoever cuts or verifies a release runs this against
the built sdist and learns exactly which part of the shipped test
suite the tarball can honestly verify — and that the rest is named,
with reasons, instead of silently failing.

Why this exists (RR-12): the sdist ships the full test suite, but
part of it audits the checkout itself — modules that import the
checkout's ``tools/`` package, read ``docs/`` or ``.github/`` at
import time, or read ``examples/`` and other checkout content at run
time. In an sdist-only extraction those modules error at collection
or fail (measured on the 0.2.0 tree: 14 collection errors caused by
checkout content; the remaining collection errors in a bare
environment are the [hf] stack, an environment scope the test-layer
manifest already declares separately). The honest contract is a
declared, narrower scope, not shipping the whole tree in the
tarball:

* ``tests/CHECKOUT_ONLY`` (shipped in the sdist) names every test
  module that requires checkout content, with the reason per module.
* This runner extracts the sdist (tarfile ``data`` filter, the
  pinned method), builds the project's own test environment in a
  venv — the hashed ``tools/requirements`` locks CI's suite jobs
  use (pip, the pinned build stack, dev-hf) plus the sdist itself
  installed non-editable. An isolated interpreter checks that the
  generated wheel imports from the new environment's site-packages.
  With a scrubbed environment and the extraction as the working
  directory, pytest collects the declared scope from the extracted
  source and runs it when ``--phase run`` is requested.

The execution environment is bound before anything runs
(BH20-10): the extracted tree may contain only the declared
sdist members (root files, package, egg-info, shipped tests and
their named helpers), ``pyproject.toml`` and the package/test
helper bytes must match the source tree, and ``setup.cfg`` must
be the inert ``[egg_info]`` stub. A ``conftest.py`` that deselects
tests, a ``pytest.ini``/addopts override, a ``setup.py``, a
``tests/__init__.py`` or a foreign package therefore refuses
pre-venv instead of running green; pytest is additionally invoked
with ``-o addopts=`` so no config file can inject options.

The declared scope is the dev test layers (base + posix from
``tests/test_layers.json``) minus ``tests/CHECKOUT_ONLY``. The hf
layer is the [hf] extra's environment scope, declared in the layer
manifest, not an sdist defect, and stays out of this runner's scope
by that declaration. A module that gains a checkout dependency
without joining ``tests/CHECKOUT_ONLY`` fails this runner — a
collection error or a red run — which is the point: the manifest
cannot silently rot.

Usage: python tools/sdist_scope.py --sdist dist/<sdist file> \
    --source-tree . [--phase collect|run] [--work DIR]
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tarfile
import tempfile
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from tools import artifact_census as census
else:
    import artifact_census as census

_COMMAND_TIMEOUT = 3600
_FAILURE_STAGES = frozenset(
    {
        "scope input",
        "prepare scope work",
        "read source archive",
        "extract sdist",
        "select sdist test modules",
        "create venv",
        "install pip lock",
        "install build stack",
        "install dev-hf lock",
        "install the sdist",
        "package origin probe",
        "sdist-only collection",
        "sdist-only run",
    }
)
_FAILURE_REASONS = frozenset(
    {
        "invalid input",
        "timed out",
        "insufficient disk space",
        "could not start",
        "subprocess failed",
        "subprocess reported insufficient disk space",
        "archive changed",
        "storage unavailable",
    }
)


class ScopeFailure(Exception):
    """The sdist-scope verification ran and failed."""

    def __init__(self, message: str, *, stage: str = "scope input", reason: str = "invalid input"):
        super().__init__(message)
        self.stage = stage
        self.reason = reason


def failure_details(value: object) -> tuple[str, str] | None:
    """Accept only the scope runner's fixed diagnostic labels.

    Parameters
    ----------
    value
        Proposed failure object from an archive-test receipt.

    Returns
    -------
    tuple[str, str] | None
        The recognized stage and reason, or None when either value is outside the
        vocabulary.
    """
    if not isinstance(value, dict):
        return None
    stage, reason = value.get("stage"), value.get("reason")
    if (
        isinstance(stage, str)
        and stage in _FAILURE_STAGES
        and isinstance(reason, str)
        and reason in _FAILURE_REASONS
    ):
        return stage, reason
    return None


def _storage_reason(error: OSError) -> str:
    return "insufficient disk space" if error.errno == errno.ENOSPC else "storage unavailable"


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


def _clean_env(tmp: Path, *, keep_egress_credentials: bool = False) -> dict[str, str]:
    """The only environment the sdist-scope subprocesses may see.

    No PYTHONPATH/PYTHONHOME (the checkout must be unreachable), and
    TMPDIR points inside the work directory — a small /tmp tmpfs
    cannot hold the dev-hf stack's unpack or the suite's tempdirs.
    The host's network configuration (proxy and index variables)
    passes through: it configures the machine's egress, not the
    checkout, and the hashed installs need it to reach an index.
    BH28-7: embedded proxy/index credentials are stripped by
    default -- only the pip-install arm
    (``keep_egress_credentials=True``) keeps userinfo and the
    ambient pip cache; venv creation, the origin probe and the
    shipped-code pytest run stripped, under a HOME the install
    children never shared.
    """
    env: dict[str, str] = {}
    passthrough = (
        "PATH",
        "SystemRoot",
        "windir",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "PIP_INDEX_URL",
        "PIP_EXTRA_INDEX_URL",
    )
    for key in passthrough:
        if key in os.environ:
            env[key] = os.environ[key]
    if keep_egress_credentials:
        if "PIP_CACHE_DIR" in os.environ:
            env["PIP_CACHE_DIR"] = os.environ["PIP_CACHE_DIR"]
    else:
        for key in list(env):
            if key.upper() in _EGRESS_CREDENTIAL_BEARING_NAMES:
                env[key] = _strip_url_userinfo(env[key])
    env["TMPDIR"] = str(tmp)
    env["TEMP"] = str(tmp)
    env["TMP"] = str(tmp)
    # BH25-14: HOME is isolated inside the work dir so shipped test
    # code cannot read an operator token file (~/.cache/huggingface/
    # token), and the eight opt-outs are forced -- the dev-hf closure
    # installed and run under this env must not egress or telemeter.
    # BH28-7/18: install and shipped-code arms get separate homes.
    home = tmp / ("install-home" if keep_egress_credentials else "home")
    # BH29-14/BH30-3: fixed HOME is 0700 and symlink-refusing.
    _ensure_fixed_root(str(home))
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["USER"] = "mpl-isolated"
    env["LOGNAME"] = "mpl-isolated"
    env.update(_EGRESS_OPT_OUTS)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def parse_checkout_only(text: str) -> list[tuple[str, str]]:
    """Parse tests/CHECKOUT_ONLY: ``module | reason`` per line.

    Blank lines and ``#`` comments are skipped. A line without a
    reason, a duplicate module, or a name that is not a test module
    file is a ScopeFailure — the manifest is a contract, not notes.

    Parameters
    ----------
    text
        Decoded checkout-only test declaration.

    Returns
    -------
    list[tuple[str, str]]
        Module and reason pairs in declaration order.

    Raises
    ------
    ScopeFailure
        A declaration is malformed, duplicated, or empty.
    """
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        module, sep, reason = line.partition("|")
        module = module.strip()
        reason = reason.strip()
        if not sep or not reason:
            raise ScopeFailure(f"CHECKOUT_ONLY line {lineno} carries no reason: {raw!r}")
        if not re.fullmatch(r"test_[A-Za-z0-9_.-]*\.py", module):
            raise ScopeFailure(f"CHECKOUT_ONLY line {lineno} is not a test module: {raw!r}")
        if module in seen:
            raise ScopeFailure(f"CHECKOUT_ONLY lists {module} twice")
        seen.add(module)
        entries.append((module, reason))
    if not entries:
        raise ScopeFailure("CHECKOUT_ONLY names no modules")
    return entries


def layer_scope(layers_text: str) -> tuple[list[str], list[str]]:
    """(in-scope, hf) module lists from tests/test_layers.json.

    In scope for the sdist contract = base + posix layers (the dev
    suite). The hf layer needs the [hf] extra's environment and is
    excluded by layer, never by CHECKOUT_ONLY.

    The shape is validated, not merely navigated: each layer must
    be a list of module-name strings. A layer given as an object or
    a string would otherwise be silently reinterpreted (keys, or
    single characters) into a garbage module selection.

    Parameters
    ----------
    layers_text
        Decoded JSON test-layer declaration.

    Returns
    -------
    tuple[list[str], list[str]]
        Two lists in declared order. The first is the base and POSIX scope, and the
        second is the optional Hugging Face layer.

    Raises
    ------
    ScopeFailure
        The expected layer lists cannot be read from the declaration.
    """

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON member {key!r}")
            result[key] = value
        return result

    try:
        data = json.loads(layers_text, object_pairs_hook=unique)
    except ValueError as error:
        raise ScopeFailure(f"test_layers.json is malformed: {error}") from error
    if (
        not isinstance(data, dict)
        or not set(data)
        <= {
            "about",
            "blocked_in_simulation",
            "func_level",
            "layers",
            "module_counts",
            "posix_classes",
            "posix_methods",
            "schema",
            "tracked_imports",
        }
        or "layers" not in data
        or not isinstance(data.get("layers"), dict)
        or set(data["layers"]) != {"base", "hf", "posix"}
    ):
        raise ScopeFailure("test_layers.json is malformed: layers are not exact")
    layers = data["layers"]

    def modules(name: str) -> list[str]:
        """Modules."""
        value = layers.get(name)
        if (
            not isinstance(value, list)
            or (name == "base" and not value)
            or not all(
                isinstance(m, str) and re.fullmatch(r"test_[A-Za-z0-9_.-]*\.py", m) for m in value
            )
        ):
            raise ScopeFailure(
                f"test_layers.json is malformed: layer {name!r} is not a list of module names"
            )
        return sorted(value)

    in_scope = modules("base") + modules("posix")
    hf = modules("hf")
    declared = in_scope + hf
    if len(set(declared)) != len(declared):
        raise ScopeFailure("test_layers.json declares a module more than once")
    return in_scope, hf


def _retain_failure_output(path: Path | None, stdout: bytes, stderr: bytes) -> None:
    """Keep bounded pytest output in the private scope workspace when requested."""
    if path is None:
        return
    tail = 64 * 1024
    with suppress(OSError), path.open("xb") as log:
        log.write(b"--- stdout tail ---\n" + stdout[-tail:])
        log.write(b"\n--- stderr tail ---\n" + stderr[-tail:])


def _run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    label: str,
    timeout: int = _COMMAND_TIMEOUT,
    failure_output: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Execute a scoped subprocess with a scrubbed environment.

    Parameters
    ----------
    argv
        Interpreter, command and arguments to run.
    cwd
        Directory visible as the subprocess's current working directory.
    env
        Environment mapping supplied to the child.
    label
        Stage name recorded in any failure receipt.
    timeout
        Maximum wait in seconds.
    failure_output
        Optional private workspace file for the output tails on failure.

    Returns
    -------
    subprocess.CompletedProcess[bytes]
        Successful process with captured stdout and stderr.

    Raises
    ------
    ScopeFailure
        The command failed, could not start, or reached its timeout.
    """
    try:
        # Callers build venv/pip/pytest commands; env scrubbed by
        # _environment; timeout always set.
        result = subprocess.run(  # nosec B603 -- argv list, shell disabled
            argv, cwd=cwd, env=env, capture_output=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as error:
        _retain_failure_output(failure_output, error.stdout or b"", error.stderr or b"")
        raise ScopeFailure(f"{label}: {error}", stage=label, reason="timed out") from error
    except OSError as error:
        reason = "insufficient disk space" if error.errno == errno.ENOSPC else "could not start"
        raise ScopeFailure(f"{label}: {error}", stage=label, reason=reason) from error
    if result.returncode != 0:
        _retain_failure_output(failure_output, result.stdout, result.stderr)
        tail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = tail[-1] if tail else f"no stderr, exit {result.returncode}"
        reason = (
            "subprocess reported insufficient disk space"
            if b"[Errno 28]" in result.stderr
            else "subprocess failed"
        )
        raise ScopeFailure(
            f"{label}: exited {result.returncode}: {detail}", stage=label, reason=reason
        )
    return result


def _venv_python(venv: Path) -> Path:
    """Return the venv python."""
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _files_byte_equal(left: Path, right: Path) -> bool:
    """Streaming byte equality; a missing/unreadable side is unequal."""
    try:
        if left.stat().st_size != right.stat().st_size:
            return False
        with left.open("rb") as left_stream, right.open("rb") as right_stream:
            while True:
                left_block = left_stream.read(1024 * 1024)
                right_block = right_stream.read(1024 * 1024)
                if left_block != right_block:
                    return False
                if not left_block:
                    return True
    except OSError:
        return False


_SCOPE_ROOT_FILES = frozenset(
    {
        "CHANGELOG.md",
        "CODE_OF_CONDUCT.md",
        "CONTRIBUTING.md",
        "LICENSE",
        "MANIFEST.in",
        "PKG-INFO",
        "README.md",
        "pyproject.toml",
        "setup.cfg",
    }
)
_SCOPE_EGG_INFO = frozenset(
    {
        "PKG-INFO",
        "SOURCES.txt",
        "dependency_links.txt",
        "entry_points.txt",
        "requires.txt",
        "top_level.txt",
    }
)
_SCOPE_TEST_FILES = frozenset(
    {
        "tests/_mutation_gate.py",
        "tests/_test_conventions.py",
        "tests/data/UnicodeData.txt",
        "tests/CHECKOUT_ONLY",
        "tests/test_layers.json",
    }
)
_SCOPE_DIRS = frozenset(
    {"model_protocol_lab", "model_protocol_lab.egg-info", "tests", "tests/data"}
)
_SETUP_CFG_STUB = "[egg_info]\ntag_build = \ntag_date = 0\n\n"


def _bind_execution_tree(root: Path, source_tree: Path) -> None:
    """Refuse an extracted sdist whose execution files diverge.

    Set binding (BH21-18), not shape binding: the extracted file set
    must equal the set derived from the source tree -- root files,
    egg-info, the source package's exact module set (an extra
    ``model_protocol_lab/evil.py`` or ``conftest.py`` refuses by
    name, where the shape allowlist accepted any ``.py``), the
    source test modules and their named helpers. Every non-generated
    member byte-binds to source; generated members (PKG-INFO,
    egg-info) bind through the census generated-member checks, so
    scope standalone reaches the same verdict as the emit pipeline.
    """
    package_dir = source_tree / "model_protocol_lab"
    source_package = (
        {
            f"model_protocol_lab/{path.name}"
            for path in package_dir.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and (path.suffix == ".py" or path.name == "py.typed")
        }
        if package_dir.is_dir()
        else set()
    )
    source_tests = (
        {
            f"tests/{path.name}"
            for path in (source_tree / "tests").glob("test_*.py")
            if path.is_file()
        }
        if (source_tree / "tests").is_dir()
        else set()
    )
    expected = (
        set(_SCOPE_ROOT_FILES)
        | {f"model_protocol_lab.egg-info/{name}" for name in _SCOPE_EGG_INFO}
        | set(_SCOPE_TEST_FILES)
        | source_package
        | source_tests
    )
    offenders: list[str] = []
    actual: set[str] = set()
    for current, dirs, files in os.walk(root):
        current_path = Path(current)
        for name in dirs:
            entry = current_path / name
            relative = entry.relative_to(root).as_posix()
            if entry.is_symlink() or relative not in _SCOPE_DIRS:
                offenders.append(relative + "/")
        for name in files:
            entry = current_path / name
            relative = entry.relative_to(root).as_posix()
            if entry.is_symlink() or not entry.is_file():
                offenders.append(relative)
                continue
            actual.add(relative)
    offenders += sorted(actual - expected)
    offenders += [f"missing {name}" for name in sorted(expected - actual)]
    if offenders:
        raise ScopeFailure(
            "sdist carries undeclared execution files: " + ", ".join(sorted(offenders)[:8]),
            stage="select sdist test modules",
            reason="invalid input",
        )
    # Byte-bind everything the source tree declares byte-for-byte:
    # config, docs a recipient reads, package and test modules.
    generated = {"PKG-INFO", "setup.cfg"} | {
        f"model_protocol_lab.egg-info/{name}" for name in _SCOPE_EGG_INFO
    }
    for relative in sorted(expected - generated):
        if not _files_byte_equal(root / relative, source_tree / relative):
            raise ScopeFailure(
                f"sdist {relative} differs from the source tree",
                stage="select sdist test modules",
                reason="invalid input",
            )
    setup_cfg = root / "setup.cfg"
    try:
        setup_text = setup_cfg.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        setup_text = ""
    if setup_text != _SETUP_CFG_STUB:
        raise ScopeFailure(
            "sdist setup.cfg is not the inert [egg_info] stub",
            stage="select sdist test modules",
            reason="invalid input",
        )
    # Generated members bind to pyproject through the census checks
    # (positive METADATA binding included), never to their own text.
    project = census._project_table(source_tree)
    findings: list[str] = []
    for relative in sorted(generated - {"setup.cfg"}):
        try:
            text = (root / relative).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            findings.append(f"{relative} is unreadable")
            continue
        if relative.endswith("PKG-INFO"):
            findings += census._metadata_findings("sdist", relative, text, source_tree, project)
        elif relative.endswith("entry_points.txt"):
            findings += census._entry_points_findings("sdist", relative, text, project)
        elif relative.endswith("requires.txt"):
            findings += census._requires_txt_findings(relative, text, project)
        elif relative.endswith("top_level.txt"):
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if lines != ["model_protocol_lab"]:
                findings.append(f"{relative} diverges from model_protocol_lab")
        elif relative.endswith("dependency_links.txt"):
            if text.strip():
                findings.append(f"{relative} is not empty")
        elif relative.endswith("SOURCES.txt"):
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) != len(set(lines)) or set(lines) != actual - {"PKG-INFO", "setup.cfg"}:
                findings.append(f"{relative} diverges from the sdist member set")
    if findings:
        raise ScopeFailure(
            "sdist generated members diverge: " + "; ".join(findings[:8]),
            stage="select sdist test modules",
            reason="invalid input",
        )


def run_scope(
    sdist: Path,
    source_tree: Path,
    work: Path,
    phase: str,
    *,
    expected_archive: dict[str, str] | None = None,
) -> list[str]:
    """Install an sdist and execute its declared source-test scope.

    Parameters
    ----------
    sdist
        Source archive from the reproducible build.
    source_tree
        Checkout supplying the hash-pinned test and build locks.
    work
        Directory for the isolated extraction, virtual environment, and
        local test diagnostics. Each run creates its own child directory.
    phase
        Use ``collect`` to check collection or ``run`` to execute the tests.
    expected_archive
        Optional expected archive name and SHA-256 for identity checks.

    Returns
    -------
    list[str]
        Scope counts, isolated install origin, and completed test phases.

    Raises
    ------
    ScopeFailure
        The archive, package install, or declared test scope could not be
        verified under the selected phase.
    """
    if phase not in ("collect", "run"):
        raise ScopeFailure(f"unknown sdist scope phase: {phase!r}")
    identity = _archive_identity(sdist) if expected_archive is None else expected_archive
    requirements = source_tree.resolve() / "tools" / "requirements"
    lock_names = ("pip.txt", "pip-setuptools.txt", "build.txt", "dev-hf.txt")
    for name in lock_names:
        if not (requirements / name).is_file():
            raise ScopeFailure(f"source tree is missing a runner input: {requirements / name}")
    try:
        parent = work.resolve()
        parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="scope-", dir=parent))
        tmp = work / "tmp"
        tmp.mkdir()
    except OSError as error:
        raise ScopeFailure(
            "could not prepare scope work",
            stage="prepare scope work",
            reason=_storage_reason(error),
        ) from error
    snapshot = work / sdist.name
    try:
        shutil.copyfile(sdist, snapshot)
    except OSError as error:
        raise ScopeFailure(
            "could not copy the sdist", stage="read source archive", reason=_storage_reason(error)
        ) from error
    if _archive_identity(snapshot) != identity:
        raise ScopeFailure(
            "sdist changed before scope verification",
            stage="read source archive",
            reason="archive changed",
        )
    env = _clean_env(tmp)
    install_env = _clean_env(tmp, keep_egress_credentials=True)
    try:
        with tarfile.open(snapshot, "r:gz") as archive:
            archive.extractall(work / "sdist", filter="data")
    except (tarfile.TarError, OSError, EOFError) as error:
        # The data filter fails closed on traversal members, escaping
        # links and non-gzip input; the refusal is a ScopeFailure with
        # a named message (as in artifact_manifest.rebuild_check),
        # never a raw tarfile traceback out of the CLI.
        reason = _storage_reason(error) if isinstance(error, OSError) else "invalid input"
        raise ScopeFailure(
            f"sdist extraction refused (data filter): {error}", stage="extract sdist", reason=reason
        ) from error
    candidates = [path for path in (work / "sdist").iterdir() if path.is_dir()]
    if len(candidates) != 1:
        raise ScopeFailure(f"sdist extracted to an unexpected layout: {candidates}")
    root = candidates[0]
    manifest_path = root / "tests" / "CHECKOUT_ONLY"
    if not manifest_path.is_file():
        raise ScopeFailure("the sdist does not ship tests/CHECKOUT_ONLY")
    _bind_execution_tree(root, source_tree)
    # BH19-6: classification + shipped test content bind to source,
    # never to the sdist's own declaration.
    for rel in ("tests/CHECKOUT_ONLY", "tests/test_layers.json"):
        if not _files_byte_equal(root / rel, source_tree / rel):
            raise ScopeFailure(f"sdist {rel} differs from the source tree")
    checkout_only = parse_checkout_only(manifest_path.read_text(encoding="utf-8"))
    layers_path = root / "tests" / "test_layers.json"
    in_scope, hf = layer_scope(layers_path.read_text(encoding="utf-8"))
    shipped = {path.name for path in (root / "tests").glob("test_*.py")}
    source_shipped = {path.name for path in (source_tree / "tests").glob("test_*.py")}
    if shipped != source_shipped or any(
        not _files_byte_equal(root / "tests" / name, source_tree / "tests" / name)
        for name in shipped
    ):
        raise ScopeFailure("sdist shipped test modules differ from the source tree")
    for module, _reason in checkout_only:
        if module not in shipped:
            raise ScopeFailure(f"CHECKOUT_ONLY names a module the sdist does not ship: {module}")
        if module not in in_scope and module not in hf:
            raise ScopeFailure(f"CHECKOUT_ONLY names a module in no test layer: {module}")
    declared = set(in_scope) | set(hf)
    if shipped != declared:
        missing = ", ".join(sorted(declared - shipped))
        unexpected = ", ".join(sorted(shipped - declared))
        raise ScopeFailure(
            "The sdist test modules do not match the test layers. "
            f"Missing modules {missing or 'none'}. Unexpected modules {unexpected or 'none'}.",
            stage="select sdist test modules",
            reason="invalid input",
        )
    # A listed module may also sit in the hf layer (checkout-bound
    # AND heavy): the layer declaration excludes it from this
    # runner's scope either way, and the manifest stays the complete
    # census of checkout dependencies.
    excluded = {module for module, _reason in checkout_only} | set(hf)
    selected = [f"tests/{module}" for module in in_scope if module not in excluded]
    if not selected:
        raise ScopeFailure("the sdist scope selects no modules")
    venv = work / "venv"
    _run([sys.executable, "-m", "venv", str(venv)], cwd=work, env=env, label="create venv")
    python = _venv_python(venv)
    pip = [str(python), "-m", "pip", "install", "--quiet", "--no-input", "--require-hashes"]
    _run(
        [*pip, "-r", str(requirements / "pip.txt")],
        cwd=work,
        env=install_env,
        label="install pip lock",
    )
    _run(
        [
            *pip,
            "-r",
            str(requirements / "pip-setuptools.txt"),
            "-r",
            str(requirements / "build.txt"),
        ],
        cwd=work,
        env=install_env,
        label="install build stack",
    )
    _run(
        [*pip, "-r", str(requirements / "dev-hf.txt")],
        cwd=work,
        env=install_env,
        label="install dev-hf lock",
    )
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-input",
            "--no-deps",
            "--no-build-isolation",
            str(snapshot),
        ],
        cwd=work,
        env=env,
        label="install the sdist",
    )
    probe = _run(
        [
            str(python),
            "-I",
            "-c",
            "import sysconfig; from pathlib import Path; "
            "import model_protocol_lab; "
            "print(Path(model_protocol_lab.__file__).resolve().relative_to("
            "Path(sysconfig.get_path('purelib')).resolve()).as_posix())",
        ],
        cwd=work,
        env=env,
        label="package origin probe",
    )
    if probe.stdout.strip() != b"model_protocol_lab/__init__.py":
        raise ScopeFailure(
            "the installed package origin is unexpected",
            stage="package origin probe",
            reason="invalid input",
        )
    report = [
        f"scope: {len(selected)} of {len(in_scope)} dev-layer modules "
        f"({len(checkout_only)} checkout-only, {len(hf)} hf-layer excluded by layer)",
        "origin: model_protocol_lab/__init__.py in the isolated venv site-packages",
    ]
    # -o addopts= : no config file in the extraction may inject
    # pytest options (BH20-10 defense in depth behind the byte
    # binding of pyproject.toml above).
    pytest = [
        str(python),
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
        *selected,
    ]
    _run(
        [*pytest, "--collect-only"],
        cwd=root,
        env=env,
        label="sdist-only collection",
        failure_output=work / "sdist-collection-failure.log",
    )
    report.append("collection: zero errors")
    if phase == "run":
        junit_path = work / "sdist-run-junit.xml"
        _run(
            [*pytest, f"--junitxml={junit_path}"],
            cwd=root,
            env=env,
            label="sdist-only run",
            timeout=4 * _COMMAND_TIMEOUT,
            failure_output=work / "sdist-run-failure.log",
        )
        # Exit 0 alone is skip-blind: an all-skipped run exits 0,
        # so a module that gained a checkout dependency behind a
        # skipIf guard would report green without executing
        # (movement review 2026-12-16). The junit record must
        # show executed tests in every selected module; a module
        # with zero executed tests fails the run by name.
        executed, skipped = _verify_executed(junit_path, selected)
        report.append(f"run: executed {executed}, skipped {skipped}")
        report.append("run: green")
    return report


def _verify_executed(junit_path: Path, selected: list[str]) -> tuple[int, int]:
    """Require executed (non-skipped) tests in every selected module.

    Returns (executed, skipped) totals. A selected module whose
    tests all skipped -- the signature of a checkout dependency
    hiding behind a skip guard -- fails the run by name, as do
    a missing/unreadable junit record and any failure or error
    the exit code somehow masked.
    """
    # DTD/entity declarations are rejected below before parsing;
    # keep this comment paired with the B314 note at the parse.
    import xml.etree.ElementTree as element_tree  # nosec B405 -- DTD rejected below

    try:
        raw = junit_path.read_bytes()
        # The junit record is pytest's own output in our temp
        # dir; reject any DTD/entity machinery outright so the
        # parse below has no XXE or expansion surface. BH20-25:
        # the guard is decode-aware — a byte-substring check is
        # blind to UTF-16/32 encodings ElementTree auto-detects,
        # so only strict UTF-8 (pytest's own output encoding) is
        # accepted, and the markers are checked in the decoded
        # text. A non-UTF-8 encoding declaration is refused too.
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ScopeFailure(
                "the sdist-only run record is not UTF-8",
                stage="sdist-only run",
                reason="subprocess failed",
            ) from None
        if "\x00" in text:
            # BOM-less UTF-16/32 decodes as NUL-interleaved UTF-8.
            raise ScopeFailure(
                "the sdist-only run record is not UTF-8",
                stage="sdist-only run",
                reason="subprocess failed",
            )
        declaration = text[:200].lower()
        if "encoding=" in declaration and not any(
            marker in declaration for marker in ("utf-8", "utf8", "us-ascii", "ascii")
        ):
            raise ScopeFailure(
                "the sdist-only run record declares a non-UTF-8 encoding",
                stage="sdist-only run",
                reason="subprocess failed",
            )
        if "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise ScopeFailure(
                "the sdist-only run record carries a document type declaration",
                stage="sdist-only run",
                reason="subprocess failed",
            )
        tree = element_tree.ElementTree(
            element_tree.fromstring(text)  # noqa: S314 # nosec B314 -- DTD rejected above
        )
    except (OSError, element_tree.ParseError) as error:
        raise ScopeFailure(
            "the sdist-only run produced no readable junit record",
            stage="sdist-only run",
            reason="subprocess failed",
        ) from error
    root = tree.getroot()
    if root is None:
        raise ScopeFailure(
            "the sdist-only run produced no readable junit record",
            stage="sdist-only run",
            reason="subprocess failed",
        )
    executed_by_module: dict[str, int] = {}
    executed = 0
    skipped = 0
    seen_cases: set[tuple[str, str]] = set()
    for case in root.iter("testcase"):
        classname = case.get("classname", "")
        identity = (classname, case.get("name", ""))
        if not classname or not identity[1] or identity in seen_cases:
            raise ScopeFailure(
                "the sdist-only run record carries duplicate or unnamed testcases",
                stage="sdist-only run",
                reason="subprocess failed",
            )
        seen_cases.add(identity)
        if case.find("failure") is not None or case.find("error") is not None:
            raise ScopeFailure(
                "the sdist-only run record carries a failure the exit code masked",
                stage="sdist-only run",
                reason="subprocess failed",
            )
        if case.find("skipped") is not None:
            skipped += 1
            continue
        executed += 1
        # Classname is the dotted module for plain functions and
        # module.Class for methods; credit both readings.
        for module in {classname, classname.rsplit(".", 1)[0]}:
            executed_by_module[module] = executed_by_module.get(module, 0) + 1
    # BH19-32: stored suite totals must agree with recomputation.
    suites = [element for element in root.iter() if element.tag == "testsuite"]
    declared: list[tuple[int, ...]] = []
    for suite in suites:
        try:
            declared.append(
                tuple(int(suite.get(k, "")) for k in ("tests", "failures", "errors", "skipped"))
            )
        except ValueError:
            raise ScopeFailure(
                "junit suite totals are malformed",
                stage="sdist-only run",
                reason="subprocess failed",
            ) from None
    totals = (executed + skipped, 0, 0, skipped)
    summed = tuple(sum(d[i] for d in declared) for i in range(4)) if declared else None
    if summed != totals:
        raise ScopeFailure(
            "junit suite totals disagree with testcases",
            stage="sdist-only run",
            reason="subprocess failed",
        )
    if executed == 0:
        raise ScopeFailure(
            "the sdist-only run executed no tests",
            stage="sdist-only run",
            reason="subprocess failed",
        )
    silent = [
        path
        for path in selected
        if executed_by_module.get("tests." + Path(path).stem, 0) == 0
        and executed_by_module.get(Path(path).stem, 0) == 0
    ]
    if silent:
        raise ScopeFailure(
            "selected modules executed no tests: " + ", ".join(silent[:5]),
            stage="sdist-only run",
            reason="subprocess failed",
        )
    return executed, skipped


def _archive_identity(sdist: Path) -> dict[str, str]:
    if not sdist.is_file():
        raise ScopeFailure(f"sdist not found: {sdist}", stage="read source archive")
    try:
        with sdist.open("rb") as handle:
            return {"name": sdist.name, "sha256": hashlib.file_digest(handle, "sha256").hexdigest()}
    except OSError as error:
        raise ScopeFailure(
            "could not hash the sdist", stage="read source archive", reason=_storage_reason(error)
        ) from error


def main(argv: list[str] | None = None) -> int:
    """Run the archive check from ``argv`` and return its process status.

    Parameters
    ----------
    argv
        Command-line arguments, or None to read the process arguments.

    Returns
    -------
    int
        Process status for collecting or running the declared archive scope. A
        successful execution returns zero.

    Raises
    ------
    SystemExit
        Argparse handles help or a usage error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist", type=Path, required=True, help="the sdist to verify")
    parser.add_argument(
        "--source-tree",
        type=Path,
        default=Path("."),
        help="checkout carrying tools/requirements (the runner's own inputs)",
    )
    parser.add_argument("--phase", choices=("collect", "run"), default="run")
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="keep each invocation under this directory (default: remove temporary work)",
    )
    parser.add_argument(
        "--result-json",
        type=Path,
        default=None,
        help="write a JSON result for the sdist and selected phase, including a failed stage",
    )
    args = parser.parse_args(argv)
    sdist = args.sdist.resolve()
    result: dict[str, object] = {"tool": "sdist_scope", "phase": args.phase}
    report: list[str] = []
    try:
        identity = _archive_identity(sdist) if args.result_json is not None else None
        if identity is not None:
            result["artifact"] = identity
        with ExitStack() as stack:
            work = args.work
            if work is None:
                try:
                    work = Path(
                        stack.enter_context(tempfile.TemporaryDirectory(prefix="mpl_sdist_scope_"))
                    )
                except OSError as error:
                    raise ScopeFailure(
                        "could not create scope work",
                        stage="prepare scope work",
                        reason=_storage_reason(error),
                    ) from error
            report = run_scope(
                sdist, args.source_tree.resolve(), work, args.phase, expected_archive=identity
            )
        if identity is not None and _archive_identity(sdist) != identity:
            raise ScopeFailure(
                "sdist changed during scope execution",
                stage="read source archive",
                reason="archive changed",
            )
    except ScopeFailure as error:
        print(f"sdist scope FAILED: {error}", file=sys.stderr)
        result.update(result="failed", failure={"stage": error.stage, "reason": error.reason})
    except OSError as error:
        print("sdist scope FAILED: could not access scope work", file=sys.stderr)
        result.update(
            result="failed",
            failure={"stage": "prepare scope work", "reason": _storage_reason(error)},
        )
    else:
        result.update(result="passed", report=report)
    if args.result_json is not None:
        try:
            args.result_json.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
            )
        except OSError:
            print("sdist scope FAILED: could not write the result", file=sys.stderr)
            return 1
    if result["result"] == "failed":
        return 1
    for line in report:
        print(f"  {line}")
    print("sdist scope: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
