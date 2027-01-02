#!/usr/bin/env python3
"""Check the exact combined statement and branch coverage against 95%.

The totals are recomputed from the per-file evidence, never trusted.
With ``--repo``/``--head`` the evidence roster is also bound to the
package at that commit: the per-file keys must name exactly the
package ``.py`` files present at head, so a fake-only, diluted, or
omitting report is an evidence error, not a pass. Non-regular or
non-Python payloads under the package (symlink, gitlink, bytecode,
archive) are refused while computing that roster, because they are
importable code the coverage evidence cannot name.

``# pragma: no branch`` is not admitted evidence (BH20-19):
coverage.py counts a pragma-suppressed arc as a covered branch in
its summary while omitting it from the arc lists, so the summary
cannot be recomputed from the evidence. That shape is refused with
a named reason rather than a generic disagreement, and a pin test
keeps the pragma out of the package source.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .json_input import decode_json
else:
    from json_input import decode_json

MINIMUM = 95
PACKAGE = "model_protocol_lab"
_PACKAGE_ALLOWLIST = frozenset({f"{PACKAGE}/py.typed"})
_GIT_ENV_OVERRIDES = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_ATTR_SOURCE",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_SYSTEM",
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


def git_env() -> dict[str, str]:
    """Return an environment that cannot redirect git's evidence reads."""
    return {
        **{
            key: value
            for key, value in _scrubbed_child_env().items()
            if key not in _GIT_ENV_OVERRIDES
        },
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_SYSTEM": "/dev/null",
        # BH26-23: repo-local execution keys overridden via env
        # config; ambient GIT_* never survives the scrub.
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.fsmonitor",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "core.hooksPath",
        "GIT_CONFIG_VALUE_1": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
    }


def git_bytes(repo: Path, *args: str) -> bytes:
    """Run git in ``repo`` and return stdout bytes, failing closed.

    The environment cannot redirect the read (see ``git_env``), and
    the diff prefix options are pinned so repo-local config cannot
    rename the ``a/``/``b/`` prefixes the diff parser expects.
    """
    env = git_env()
    git_bin = shutil.which("git", path=env.get("PATH"))
    if git_bin is None:
        raise ValueError("git executable not found on PATH")
    try:
        # Absolute git, internally built argv; the repo path is the
        # operator's checkout, one argv element after -C.
        run = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
            [
                git_bin,
                "-C",
                str(repo),
                "-c",
                "core.quotePath=false",
                "-c",
                "diff.mnemonicPrefix=false",
                "-c",
                "diff.noprefix=false",
                *args,
            ],
            env=env,
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"git could not read the evidence ({type(error).__name__})") from None
    if run.returncode:
        raise ValueError("git could not resolve the diff base/head evidence")
    return run.stdout


def package_roster(repo: Path, head: str, package: str = PACKAGE) -> frozenset[str]:
    """Return the package ``.py`` paths at ``head``, refusing payloads.

    Every tree entry under the package must be a regular file: a
    symlink, gitlink, or non-Python payload (bytecode, extension,
    archive) is importable code the coverage evidence cannot name,
    so its presence is an evidence error rather than a zero
    denominator. ``py.typed`` is the one allowlisted non-Python file.
    """
    raw = git_bytes(repo, "ls-tree", "-r", "-z", head, "--", package)
    roster: set[str] = set()
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        meta, _, path_bytes = entry.partition(b"\t")
        parts = meta.split(b" ")
        if len(parts) != 3:
            raise ValueError("git tree entry is malformed")
        mode = parts[0].decode("ascii", "replace")
        kind = parts[1].decode("ascii", "replace")
        try:
            path = path_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("package path is not UTF-8") from None
        if mode == "120000":
            raise ValueError(f"symlink under the package is unmeasured code: {path}")
        if mode == "160000" or kind == "commit":
            raise ValueError(f"gitlink under the package is unmeasured code: {path}")
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError(f"non-regular entry under the package: {path} ({mode} {kind})")
        if path in _PACKAGE_ALLOWLIST:
            continue
        if not path.startswith(f"{package}/") or not path.endswith(".py"):
            raise ValueError(f"non-Python payload under the package: {path}")
        roster.add(path)
    if not roster:
        raise ValueError("package roster at head is empty")
    return frozenset(roster)


@dataclass(frozen=True)
class CoverageTotals:
    """Integer counts from a branch-enabled coverage.py JSON report."""

    covered_lines: int
    num_statements: int
    covered_branches: int
    num_branches: int

    @classmethod
    def from_report(
        cls, raw: bytes, expected_files: Collection[str] | None = None
    ) -> CoverageTotals:
        """Read and validate the statement and branch denominators.

        When ``expected_files`` is given (the package roster at the
        measured head), the report's per-file keys must equal it
        exactly: fabricated, extra, or omitted files refuse.
        """
        report = decode_json(raw)
        if not isinstance(report, dict):
            raise ValueError("coverage report must be a JSON object")
        meta = report.get("meta")
        if not isinstance(meta, dict) or meta.get("branch_coverage") is not True:
            raise ValueError("coverage JSON does not contain branch coverage")
        totals = report.get("totals")
        if not isinstance(totals, dict):
            raise ValueError("coverage JSON has no totals")
        keys = ("covered_lines", "num_statements", "covered_branches", "num_branches")
        counts = []
        for key in keys:
            value = totals.get(key)
            if type(value) is not int:
                raise ValueError("coverage counts must be integers")
            counts.append(value)
        lines, statements, covered_branches, branches = counts
        if not (0 <= lines <= statements and 0 <= covered_branches <= branches):
            raise ValueError("coverage counts disagree with their denominators")
        if not statements or not branches:
            raise ValueError("coverage needs positive statement and branch denominators")
        files = report.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("coverage JSON has no per-file evidence")
        if expected_files is not None and any(not isinstance(path, str) for path in files):
            raise ValueError("coverage per-file evidence is malformed")
        if expected_files is not None and set(files) != set(expected_files):
            extra = sorted(set(files) - set(expected_files))[:5]
            absent = sorted(set(expected_files) - set(files))[:5]
            raise ValueError(
                "coverage roster does not match the package at head "
                f"(extra {extra}, absent {absent})"
            )
        recomputed = [0, 0, 0, 0]
        for path, record in files.items():
            if not isinstance(path, str) or not path or not isinstance(record, dict):
                raise ValueError("coverage per-file evidence is malformed")
            line_sets = []
            for key in ("executed_lines", "missing_lines"):
                value = record.get(key)
                if (
                    not isinstance(value, list)
                    or any(type(item) is not int or item <= 0 for item in value)
                    or len(set(value)) != len(value)
                ):
                    raise ValueError(f"coverage {key} for {path} is malformed")
                line_sets.append(set(value))
            if line_sets[0] & line_sets[1]:
                raise ValueError(f"coverage lines for {path} are both executed and missing")
            arc_sets = []
            for key in ("executed_branches", "missing_branches"):
                value = record.get(key)
                arcs = set()
                if not isinstance(value, list):
                    raise ValueError(f"coverage {key} for {path} is malformed")
                for item in value:
                    if (
                        not isinstance(item, list)
                        or len(item) != 2
                        or type(item[0]) is not int
                        or type(item[1]) is not int
                        or item[0] <= 0
                        or item[1] == 0
                    ):
                        raise ValueError(f"coverage {key} for {path} is malformed")
                    arcs.add((item[0], item[1]))
                if len(arcs) != len(value):
                    raise ValueError(f"coverage {key} for {path} contains duplicates")
                arc_sets.append(arcs)
            if arc_sets[0] & arc_sets[1]:
                raise ValueError(f"coverage branches for {path} are both executed and missing")
            summary = record.get("summary")
            if summary is not None:
                if not isinstance(summary, dict):
                    raise ValueError(f"coverage summary for {path} is malformed")
                expected_summary = {
                    "covered_lines": len(line_sets[0]),
                    "num_statements": len(line_sets[0]) + len(line_sets[1]),
                    "covered_branches": len(arc_sets[0]),
                    "num_branches": len(arc_sets[0]) + len(arc_sets[1]),
                }
                if any(summary.get(key) != value for key, value in expected_summary.items()):
                    # BH20-19: a '# pragma: no branch' arc is counted
                    # covered in the summary but omitted from the arc
                    # lists; name that shape instead of reporting a
                    # generic evidence disagreement.
                    covered_excess = summary.get("covered_branches")
                    total_excess = summary.get("num_branches")
                    if (
                        summary.get("covered_lines") == expected_summary["covered_lines"]
                        and summary.get("num_statements") == expected_summary["num_statements"]
                        and type(covered_excess) is int
                        and type(total_excess) is int
                        and covered_excess - expected_summary["covered_branches"]
                        == total_excess - expected_summary["num_branches"]
                        > 0
                    ):
                        suppressed = covered_excess - expected_summary["covered_branches"]
                        raise ValueError(
                            f"coverage summary for {path} counts {suppressed} branch(es) "
                            "suppressed by '# pragma: no branch'; suppressed branches "
                            "are not admitted evidence -- remove the pragma"
                        )
                    raise ValueError(f"coverage summary for {path} disagrees with its evidence")
            recomputed[0] += len(line_sets[0])
            recomputed[1] += len(line_sets[0]) + len(line_sets[1])
            recomputed[2] += len(arc_sets[0])
            recomputed[3] += len(arc_sets[0]) + len(arc_sets[1])
        if recomputed != counts:
            # Same pragma shape at totals level when per-file
            # summaries are absent (BH20-19).
            if (
                recomputed[0] == counts[0]
                and recomputed[1] == counts[1]
                and counts[2] - recomputed[2] == counts[3] - recomputed[3] > 0
            ):
                raise ValueError(
                    f"coverage totals count {counts[2] - recomputed[2]} branch(es) "
                    "suppressed by '# pragma: no branch'; suppressed branches "
                    "are not admitted evidence -- remove the pragma"
                )
            raise ValueError("coverage totals disagree with per-file evidence")
        return cls(lines, statements, covered_branches, branches)

    @property
    def covered(self) -> int:
        return self.covered_lines + self.covered_branches

    @property
    def total(self) -> int:
        return self.num_statements + self.num_branches

    @property
    def passes(self) -> bool:
        return 100 * self.covered >= MINIMUM * self.total


_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*\Z")


def resolve_commit(repo: Path, ref: str, label: str) -> str:
    """Resolve ``ref`` to a full commit SHA, refusing unsafe spellings."""
    if not _REF.fullmatch(ref) or ".." in ref or ref.endswith(("/", ".", ".lock")):
        raise ValueError(f"{label} is not a safe git ref")
    resolved = (
        git_bytes(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
        .decode("ascii", "replace")
        .strip()
    )
    if not re.fullmatch(r"[0-9a-f]{40}", resolved):
        raise ValueError(f"{label} did not resolve to a commit")
    return resolved


def main(argv: list[str] | None = None) -> int:
    """Report the measured ratio and return its exact gate result.

    With ``--repo``/``--head`` the report roster is bound to the
    package files at that head; without them the verdict is over
    the report's self-declared roster and says so.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="coverage.py JSON report")
    parser.add_argument("--repo", type=Path, help="repository root for roster binding")
    parser.add_argument("--head", help="head commit or ref for roster binding")
    args = parser.parse_args(argv)
    if (args.repo is None) != (args.head is None):
        print("Coverage evidence error: --repo and --head must be given together", file=sys.stderr)
        return 2
    try:
        expected: frozenset[str] | None = None
        if args.repo is not None:
            expected = package_roster(args.repo, resolve_commit(args.repo, args.head, "head"))
        totals = CoverageTotals.from_report(args.report.read_bytes(), expected_files=expected)
    except (OSError, ValueError, RecursionError) as error:
        print(f"Coverage evidence error: {error}", file=sys.stderr)
        return 2
    result = "passed" if totals.passes else "failed"
    bound = "roster bound to head" if expected is not None else "roster UNBOUND"
    print(
        f"Exact {MINIMUM}% coverage gate {result} "
        f"({totals.covered}/{totals.total} covered; {bound})"
    )
    return 0 if totals.passes else 1


if __name__ == "__main__":
    raise SystemExit(main())
