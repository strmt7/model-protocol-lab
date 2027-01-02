"""Install and invoke the lab's isolated, self-hosted development crawler.

This product includes software developed by UncleCode (https://x.com/unclecode)
as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai).

Adapted from strmt7/FlitzZip tools/crawl4ai_tool.py (MIT). FlitzZip-specific
machinery (Windows process-ownership contracts, NLTK security source builds,
repaired-wheel admission) is intentionally not ported: this repo installs the
upstream release directly with a fully hash-pinned dependency lock
(tools/requirements/crawl4ai.txt, enforced with --require-hashes). The
Chromium build Playwright downloads is identified by the revision pinned in
the hash-verified Playwright wheel's browsers.json; install verifies the
installed revision directory against it and records the revision in the
install receipt. Upstream publishes no content hash for the browser archives
themselves, so that download rests on HTTPS and the pinned revision alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "tools" / "requirements" / "crawl4ai.txt"
VERSION = "0.9.5"
ATTRIBUTION = (
    "This product includes software developed by UncleCode (https://x.com/unclecode) "
    "as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai)."
)


def cache_home(override: str | None = None) -> Path:
    """Resolve the portable crawler cache outside the source checkout.

    Parameters
    ----------
    override
        Absolute cache path, with an optional tilde. An unset value uses
        ``MPL_CRAWL4AI_HOME`` or the platform's per-user cache directory.

    Returns
    -------
    Path
        Resolved absolute cache path.

    Raises
    ------
    ValueError
        The explicit path is relative or resolves inside the source checkout.
    """
    selected = override or os.environ.get("MPL_CRAWL4AI_HOME")
    if selected:
        result = Path(selected).expanduser()
        if not result.is_absolute():
            raise ValueError("Crawler home must be an absolute path")
    elif sys.platform == "win32":
        result = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local")))
        result = result / "model-protocol-lab/crawl4ai"
    elif sys.platform == "darwin":
        result = Path.home() / "Library/Caches/model-protocol-lab/crawl4ai"
    else:
        result = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        result = result / "model-protocol-lab/crawl4ai"
    result = result.resolve()
    if result == ROOT or ROOT in result.parents:
        raise ValueError("Crawler environment must stay outside the source checkout")
    return result


def text_identity(path: Path) -> str:
    """Hash the bytes at ``path`` with CRLF normalized to LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def environment_paths(home: Path) -> tuple[Path, Path, str]:
    """Identify the interpreter for one locked crawler installation.

    Parameters
    ----------
    home
        External cache root.

    Returns
    -------
    tuple[Path, Path, str]
        Version-specific environment directory, interpreter path, and SHA-256
        of the lock after newline normalization.
    """
    identity = text_identity(LOCK)
    name = f"{VERSION}-py{sys.version_info.major}{sys.version_info.minor}-{identity[:16]}"
    directory = home / name
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return directory, python, identity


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


def tool_environment(home: Path) -> dict[str, str]:
    """Return the child process environment for crawler cache root ``home``.

    The returned copy includes Playwright and crawler cache settings and
    applies the integration's telemetry defaults. The litellm opt-outs
    use the spellings proven against litellm 1.114.2 (wave-23 BH23-3):
    ``LITELLM_TELEMETRY="False"`` alone does not stop its import-time
    model-cost-map fetch, while ``LITELLM_LOCAL_MODEL_COST_MAP="True"``
    (exact ``true``; ``"1"`` does not work) and
    ``LITELLM_OFFLINE_MODE="true"`` do. Wave 24 probed this closure's
    ``unclecode-litellm`` fork (D24-3): it honours ONLY
    ``LITELLM_LOCAL_MODEL_COST_MAP="True"`` -- ``LITELLM_OFFLINE_MODE``
    alone and ``=1`` both still fetch -- so that variable must never
    be removed in reliance on offline mode. Ambient credentials
    (Hugging Face, GitHub, DeepSource, OpenAI) are dropped rather
    than inherited: nothing in this closure needs one, and the hub
    is forced offline since no model download is legitimate here.
    """
    # BH25-20/30: scrub credentials and redirects (including
    # PLAYWRIGHT_DOWNLOAD_HOST, so browser archives cannot come from
    # an ambient host) and force the eight opt-outs.
    # BH27 D-4: pip/playwright install and the crawl browser keep
    # proxy/index userinfo (host egress authentication); no other
    # scrubbed child does.
    env = _scrubbed_child_env(keep_egress_credentials=True)
    # BH28-18: TMPDIR under the same fixed root, never ambient.
    # BH29-14/BH30-3: fixed roots are 0700 and symlink-refusing
    # (see cocoindex wrapper); browsers/data roots handed to
    # the child get the same refusal.
    _ensure_fixed_root(str(home / "home"))
    _ensure_fixed_root(str(home / "tmp"))
    _ensure_fixed_root(str(home / "browsers"))
    _ensure_fixed_root(str(home / "data"))
    env.update(
        # BH26-25: isolated HOME under the crawler cache root.
        HOME=str(home / "home"),
        USERPROFILE=str(home / "home"),
        TMPDIR=str(home / "tmp"),
        TEMP=str(home / "tmp"),
        TMP=str(home / "tmp"),
        PLAYWRIGHT_BROWSERS_PATH=str(home / "browsers"),
        CRAWL4_AI_BASE_DIRECTORY=str(home / "data"),
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def _run(args: list[str], env: dict[str, str], timeout: float = 900) -> None:
    """Run child ``args`` with ``env`` and a ``timeout`` in seconds.

    Capture UTF-8 output, including stderr, for a nonzero-exit exception.
    """
    # Callers build venv python/pip/playwright commands from the lock.
    subprocess.run(  # nosec B603 -- argv list, shell disabled
        args,
        env=env,
        timeout=timeout,
        check=True,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors="replace",
    )


def verify_versions(python: Path, env: dict[str, str]) -> None:
    """Check the crawler package version in the selected interpreter.

    Parameters
    ----------
    python
        Interpreter executable inside the crawler environment.
    env
        Child process environment for the version probe.

    Raises
    ------
    ValueError
        The installed Crawl4AI version differs from the reviewed pin.
    subprocess.SubprocessError
        The version probe exits unsuccessfully or exceeds its deadline.
    """
    # Pinned crawl4ai venv interpreter, literal version probe.
    output = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [
            str(python),
            "-c",
            "import importlib.metadata; print(importlib.metadata.version('crawl4ai'))",
        ],
        env=env,
        timeout=60,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ).stdout.strip()
    if output != VERSION:
        raise ValueError(
            f"crawler version {output} does not match the reviewed integration {VERSION}"
        )


def _playwright_platform_key() -> str:
    """The browsers.json revisionOverrides key for this host, if known."""
    if sys.platform == "darwin":
        major = platform.mac_ver()[0].split(".")[0]
        if major.isdigit():
            suffix = "-arm64" if platform.machine() == "arm64" else ""
            return f"mac{major}{suffix}"
    if sys.platform.startswith("linux"):
        # BH26-28: browsers.json keys Linux overrides by Ubuntu
        # release (ubuntu20.04-x64 / ubuntu22.04-x64), never by the
        # bare "linux" sys.platform spelling.
        try:
            release = Path("/etc/os-release").read_text(encoding="utf-8")
        except OSError:
            release = ""
        fields = dict(line.split("=", 1) for line in release.splitlines() if "=" in line)
        if fields.get("ID", "").strip('"') == "ubuntu":
            version = fields.get("VERSION_ID", "").strip('"')
            arch = "arm64" if platform.machine() in ("aarch64", "arm64") else "x64"
            if version:
                return f"ubuntu{version}-{arch}"
        return "linux"
    return sys.platform


def _chromium_revision(
    browsers_json: str, name: str = "chromium", *, platform_key: str | None = None
) -> str:
    """Read the numeric revision for ``name`` from ``browsers_json``.

    Raise RuntimeError when the requested browser has no usable
    revision. BH25-31: duplicate entries, leading-zero/oversized
    revisions and non-JSON input refuse instead of silently picking
    the first entry; a ``revisionOverrides`` entry for this platform
    wins over the base revision (that is the directory Playwright
    actually installs, e.g. ffmpeg-1010 on mac12).
    """
    try:
        document = json.loads(browsers_json)
    except ValueError as exc:
        raise RuntimeError("browsers.json is not valid JSON") from exc
    browsers = document.get("browsers") if isinstance(document, dict) else None
    if not isinstance(browsers, list):
        raise RuntimeError("browsers.json does not contain a browser list")
    matches = [
        browser for browser in browsers if isinstance(browser, dict) and browser.get("name") == name
    ]
    if len(matches) != 1:
        raise RuntimeError(f"browsers.json does not pin exactly one {name} revision")
    browser = matches[0]
    overrides = browser.get("revisionOverrides")
    revision = browser.get("revision", "")
    if isinstance(overrides, dict):
        key = _playwright_platform_key() if platform_key is None else platform_key
        if key in overrides:
            revision = overrides[key]
    revision = str(revision)
    if (
        not revision.isascii()
        or not revision.isdigit()
        or len(revision) > 10
        or (len(revision) > 1 and revision.startswith("0"))
    ):
        raise RuntimeError(f"browsers.json does not pin a usable {name} revision")
    return revision


def _pinned_chromium_revisions(python: Path, env: dict[str, str]) -> tuple[str, str, str]:
    """Read full Chromium and headless shell revisions from ``python``'s Playwright.

    The bounded child probe uses ``env`` and reads the manifest shipped in
    the hash-pinned wheel. Return the browser revision followed by the shell.
    """
    probe = (
        "import pathlib, playwright;"
        "print((pathlib.Path(playwright.__file__).parent"
        " / 'driver' / 'package' / 'browsers.json').read_text(encoding='utf-8'))"
    )
    # Pinned crawl4ai venv interpreter, literal browsers.json probe.
    completed = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [str(python), "-c", probe],
        env=env,
        timeout=120,
        check=False,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors="replace",
    )
    if completed.returncode != 0 or not completed.stdout:
        raise RuntimeError("could not read browsers.json from the installed Playwright")
    return (
        _chromium_revision(completed.stdout),
        _chromium_revision(completed.stdout, "chromium-headless-shell"),
        # Playwright installs ffmpeg beside Chromium for video capture;
        # the reuse check must cover it or a cache missing ffmpeg is
        # silently reused (wave-24 ffmpeg lead).
        _chromium_revision(completed.stdout, "ffmpeg"),
    )


def _browser_revisions_present(env: dict[str, str], chromium: str, shell: str, ffmpeg: str) -> bool:
    """Check chromium, shell and ffmpeg revisions in the browser cache from ``env``."""
    browsers = Path(env["PLAYWRIGHT_BROWSERS_PATH"])

    def _populated(directory: Path) -> bool:
        # BH25-31/BH26-28: an empty directory -- or one holding a
        # single 1-byte file -- is not an installed browser. A real
        # chromium/headless-shell/ffmpeg payload is megabytes; the
        # floor is set far below any real binary and far above
        # placeholder garbage.
        try:
            return directory.is_dir() and any(
                entry.is_file() and entry.stat().st_size >= 512 * 1024
                for entry in directory.rglob("*")
            )
        except OSError:
            return False

    return (
        _populated(browsers / f"chromium-{chromium}")
        and _populated(browsers / f"chromium_headless_shell-{shell}")
        and _populated(browsers / f"ffmpeg-{ffmpeg}")
    )


def _can_reuse_install(receipt: Path, python: Path, identity: str, env: dict[str, str]) -> bool:
    """Determine whether the crawler cache can be reused.

    Parameters
    ----------
    receipt
        Existing cache's installation receipt file.
    python
        Interpreter expected to host the cached installation.
    identity
        Normalized digest of the current dependency lock.
    env
        Child process environment with the intended Chromium cache path.

    Returns
    -------
    bool
        Whether the cached interpreter, dependency identity, and both
        pinned browser revision directories pass the reuse checks.
    """
    if not receipt.is_file() or not python.is_file():
        return False
    try:
        recorded = json.loads(receipt.read_text(encoding="utf-8"))
        if not isinstance(recorded, dict) or (
            recorded.get("schema") != 1
            or recorded.get("version") != VERSION
            or recorded.get("lock_sha256") != identity
            # BH25-31: the recorded platform must match this host;
            # a receipt from another platform proves nothing here.
            or recorded.get("platform") != platform.system()
        ):
            return False
        verify_versions(python, env)
        chromium, shell, ffmpeg = _pinned_chromium_revisions(python, env)
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.SubprocessError):
        return False
    # BH25-31: all three revisions must be recorded and match; an
    # old receipt missing shell/ffmpeg is not reusable.
    return (
        recorded.get("chromium_revision") == chromium
        and recorded.get("chromium_headless_shell_revision") == shell
        and recorded.get("ffmpeg_revision") == ffmpeg
        and _browser_revisions_present(env, chromium, shell, ffmpeg)
    )


def _write_install_receipt(
    receipt: Path, identity: str, chromium: str, shell: str, ffmpeg: str
) -> None:
    """Publish the verified crawler identity in one file replacement.

    Bind ``receipt`` to lock digest ``identity`` and the pinned ``chromium``
    and ``shell`` revisions. Clean up any temporary file on failure.
    """
    record = {
        "schema": 1,
        "version": VERSION,
        "lock_sha256": identity,
        "platform": platform.system(),
        "chromium_revision": chromium,
        "chromium_headless_shell_revision": shell,
        "ffmpeg_revision": ffmpeg,
    }
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=receipt.parent, prefix=".install-", delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(record, output)
            output.write("\n")
        temporary.replace(receipt)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _create_venv(directory: Path, env: dict[str, str]) -> None:
    """Create a venv whose ensurepip child sees only ``env``.

    BH26-32: ``venv.EnvBuilder.create`` spawns ensurepip with the
    ambient process env (CPython strips PYTHONPATH/PYTHONHOME
    itself, but credentials/LD_PRELOAD/HOME rode along). The
    process env is swapped for the scrubbed child env for the
    duration of the create and restored afterwards.
    """
    saved = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(env)
        venv.EnvBuilder(with_pip=True).create(directory)
    finally:
        os.environ.clear()
        os.environ.update(saved)


def install(home: Path) -> Path:
    """Provision or reuse the locked crawler and its Chromium components.

    Parameters
    ----------
    home
        External cache root that owns the Python environment, downloads, and
        local receipt. Provisioning may contact the package and browser hosts.

    Returns
    -------
    Path
        Isolated interpreter whose installed crawler version and pinned
        browser directories have passed the checks.

    Raises
    ------
    ValueError
        The installed crawler version differs from the pin after provisioning.
    RuntimeError
        Playwright's browser revisions are missing or the download is incomplete.
    subprocess.SubprocessError
        A provisioning child exits unsuccessfully or exceeds its deadline.
    """
    directory, python, identity = environment_paths(home)
    receipt = directory / "install-receipt.json"
    env = tool_environment(home)
    if _can_reuse_install(receipt, python, identity, env):
        return python
    home.mkdir(parents=True, exist_ok=True)
    if not python.exists():
        _create_venv(directory, env)
    _run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--no-input",
            "--require-hashes",
            "-r",
            str(LOCK),
        ],
        env,
        timeout=1800,
    )
    _run([str(python), "-m", "pip", "check"], env, timeout=120)
    verify_versions(python, env)
    _run([str(python), "-m", "playwright", "install", "chromium"], env, timeout=1800)
    chromium, shell, ffmpeg = _pinned_chromium_revisions(python, env)
    if not _browser_revisions_present(env, chromium, shell, ffmpeg):
        raise RuntimeError(
            f"Playwright browser cache is missing pinned Chromium {chromium}, "
            f"shell {shell} or ffmpeg {ffmpeg}"
        )
    _write_install_receipt(receipt, identity, chromium, shell, ffmpeg)
    return python


def doctor(home: Path) -> bool:
    """Print crawler cache and installation diagnostics for ``home`` as JSON.

    If the interpreter exists, include pip's dependency check and the exact
    crawler-version check. The command uses the existing installation only.
    """
    directory, python, identity = environment_paths(home)
    report = {
        "version": VERSION,
        "lock_sha256": identity,
        "home": str(home),
        "directory": str(directory),
        "python_exists": python.exists(),
    }
    if python.exists():
        env = tool_environment(home)
        try:
            _run([str(python), "-m", "pip", "check"], env, timeout=120)
            report["pip_check"] = "ok"
        except subprocess.CalledProcessError as exc:
            report["pip_check"] = f"failed: {exc}"
        try:
            verify_versions(python, env)
            report["version_check"] = "ok"
        except (ValueError, subprocess.CalledProcessError) as exc:
            report["version_check"] = f"failed: {exc}"
    print(json.dumps(report, indent=2))
    return bool(
        report["python_exists"]
        and report.get("pip_check") == "ok"
        and report.get("version_check") == "ok"
    )


def check_lock(home: Path, requirements: Path = LOCK) -> None:
    """Resolve the package lock in an isolated disposable environment.

    Parameters
    ----------
    home
        External root for the temporary environment.
    requirements
        Hash-pinned requirements file to resolve. The crawler lock is the default.

    Raises
    ------
    subprocess.SubprocessError
        The resolver exits unsuccessfully or exceeds its deadline.

    On success, print JSON containing the normalized lock digest. The resolver
    runs in dry-run mode.
    """
    lines = [
        line.strip()
        for line in requirements.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError("requirements lock contains no pins")
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lock-validation-", dir=home) as owned:
        directory = Path(owned)
        _create_venv(directory, tool_environment(home))
        python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        _run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--dry-run",
                "--ignore-installed",
                "--disable-pip-version-check",
                "--no-input",
                "--require-hashes",
                "-r",
                str(requirements),
            ],
            tool_environment(home),
            timeout=900,
        )
    print(json.dumps({"dependency_lock": "resolved", "lock_sha256": text_identity(requirements)}))


def main(argv: list[str] | None = None) -> int:
    """Run the selected crawler maintenance or research command.

    Parameters
    ----------
    argv
        Arguments without the program name. None uses the process arguments.

    Returns
    -------
    int
        Zero for completed maintenance, or the exit status of the delegated
        Crawl4AI or qualification command.

    Raises
    ------
    SystemExit
        The parser handles help or rejects invalid arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__, epilog=ATTRIBUTION)
    parser.add_argument(
        "--home",
        help="Absolute external cache root; environment override: MPL_CRAWL4AI_HOME",
    )
    parser.add_argument("command", choices=("install", "doctor", "crawl", "qualify", "check-lock"))
    parser.add_argument(
        "arguments",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected tool",
    )
    args = parser.parse_args(argv)
    remaining = args.arguments
    if remaining and remaining[0] == "--":
        remaining = remaining[1:]
    home = cache_home(args.home)
    env = tool_environment(home)
    if args.command == "check-lock":
        if remaining:
            parser.error("check-lock takes no additional arguments")
        check_lock(home)
        return 0
    if args.command == "install":
        if remaining:
            parser.error("install takes no additional arguments")
        python = install(home)
        print(json.dumps({"installed": VERSION, "python": str(python)}))
        return 0
    if args.command == "doctor":
        if remaining:
            parser.error("doctor takes no additional arguments")
        return 0 if doctor(home) else 1
    python = install(home)
    if args.command == "crawl":
        command = [str(python), "-m", "crawl4ai.cli", "crawl", *remaining]
    else:
        command = [str(python), "-m", "tools.crawl4ai_research", args.command, *remaining]
    # Operator-tail forwarding: executable/module are fixed (pinned
    # venv python -m crawl4ai.cli / tools.crawl4ai_research); the
    # remaining argv is the operator's own CLI tail, argv-list form
    # so no shell interpretation. Intentional, not fixed-argv.
    completed = subprocess.run(  # nosec B603 -- operator tail, shell disabled
        command, env=env, timeout=1800, check=False
    )
    return completed.returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"crawl4ai: {error}", file=sys.stderr)
        raise SystemExit(1) from error
