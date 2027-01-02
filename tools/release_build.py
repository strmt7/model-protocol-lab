"""Pinned reproducible release build for model-protocol-lab.

Builds the sdist and the wheel twice, from two independent copies of the
source tree, and requires identical SHA-256 hashes for both artifacts.
Filesystem timestamps otherwise leak into wheel entry dates and sdist tar
metadata (verified in the cycle-201 release-readiness audit: two copies
of the same tree produced different artifacts; under SOURCE_DATE_EPOCH
the wheel matched but the sdist still carried raw member mtimes and the
build user's name). The procedure here removes both leaks:

1. Copy the tree (no .git, venvs, caches, or prior build output).
2. Normalize every file and directory mtime to the epoch.
3. Build the sdist with SOURCE_DATE_EPOCH set, then rewrite the tar
   deterministically (member mtime = epoch, uid/gid = 0, empty
   uname/gname, member modes canonicalized — 0o644 for plain files,
   0o755 for directories and executables — gzip header mtime = 0).
   The mode step matters: tar member modes are a fingerprint of the
   checkout's umask, so without it two checkouts of identical content
   under different umasks produce different sdist hashes (cycle 228,
   finding F-A2 of the deployment-preparation audit).
4. Build the wheel from the normalized sdist, so one canonical input
   produces the wheel. Extraction of the sdist for this step — and
   for any from-sdist rebuild or verification — uses Python's
   ``tarfile`` with ``filter="data"`` (see ``_build_once``); that is
   the pinned extraction method (finding F-A1): GNU tar preserves
   permission bits the data filter normalizes, which silently
   changed the resulting wheel hash before modes were canonicalized.
5. Repeat from a second copy; compare hashes. On a mismatch, name the
   members that differ instead of rebuilding until it happens to match.
6. Census gate (tools/artifact_census.py, W5-4): the built wheel and
   sdist must carry exactly the declared members — package code +
   py.typed + dist-info in the wheel; package files, test modules,
   the named root/egg-info/test files in the sdist — and the source
   tree must carry no stray file in the package tree. A census
   finding fails the build before anything is copied to the output
   directory.

Builds run with ``--no-isolation``: the PEP 517 backend is the
setuptools version pinned exactly in pyproject.toml's
``[build-system] requires``, and ``python -m build`` refuses to run
when the ambient environment carries a different one. The invoking
environment must therefore first install the hash-pinned requirements
(tools/requirements/pip.txt, pip-setuptools.txt and build.txt) —
the release workflow does exactly that; a bare environment fails
closed with "Unmet dependencies" instead of silently building with
whatever backend version happens to be current (cycle 228, audit
finding B-02).

Usage: python tools/release_build.py --source . --output dist \
    --epoch 1700000000
The epoch for a real release is the tagged commit's timestamp
(`SOURCE_DATE_EPOCH` convention); any fixed value demonstrates the
reproducibility property.

Three refusals guard the build before anything is produced: a source
tree containing symlinks is rejected by name (links are never
dereferenced into artifacts), `--expect-version X` fails unless
the tree's package version is exactly X — the release workflow passes
the tag's version, binding the tag to the artifacts it publishes —
and the artifact census (tools/artifact_census.py) rejects a source
tree carrying a stray file in the package tree. After the double
build, the same census checks the built wheel and sdist before
their hashes are published to the output directory.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from tools import artifact_census
    from tools.release_tree import MAX_SOURCE_DATE_EPOCH, excluded, tree_digest
else:
    import artifact_census
    from release_tree import MAX_SOURCE_DATE_EPOCH, excluded, tree_digest


def _copy_tree(source: Path, dest: Path) -> None:
    """Copy only the inputs covered by the source fingerprint."""

    def ignore(location: str, names: list[str]) -> list[str]:
        directory = Path(location)
        return [
            name
            for name in names
            if excluded(name, at_root=directory == source, directory=(directory / name).is_dir())
        ]

    shutil.copytree(source, dest, ignore=ignore)


def _find_symlinks(source: Path) -> list[Path]:
    """Symlinks in the buildable tree (excluded directories pruned).

    copytree follows links by default, so before cycle 202 a symlink
    in the source silently copied its target's *contents* into the
    release artifacts — and a dangling link aborted the build with a
    raw shutil.Error. A git tree can carry committed symlinks, so the
    build rejects them by name instead of dereferencing them.
    """
    found: list[Path] = []
    for root, dirs, files in os.walk(source):
        directory = Path(root)
        at_root = directory == source
        dirs[:] = [name for name in dirs if not excluded(name, at_root=at_root, directory=True)]
        included_files = [
            name for name in files if not excluded(name, at_root=at_root, directory=False)
        ]
        for name in dirs + included_files:
            path = directory / name
            if path.is_symlink():
                found.append(path)
    return sorted(found)


def _find_non_regular(source: Path) -> list[Path]:
    """FIFO/device/socket entries in the buildable tree (BH19-33 lead).

    The census source check covers the package tree only; a FIFO
    elsewhere would hang copytree. Refuse by name before building.
    """
    found: list[Path] = []
    for root, dirs, files in os.walk(source):
        directory = Path(root)
        at_root = directory == source
        dirs[:] = [name for name in dirs if not excluded(name, at_root=at_root, directory=True)]
        for name in files:
            if excluded(name, at_root=at_root, directory=False):
                continue
            path = directory / name
            if not path.is_symlink() and not stat.S_ISREG(path.lstat().st_mode):
                found.append(path)
    return sorted(found)


def _package_version(source: Path) -> str:
    """Return the package version."""
    with (source / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    project = data.get("project")
    version = project.get("version") if isinstance(project, dict) else None
    if type(version) is not str or not version:
        raise SystemExit("release build failed: pyproject.toml has no project.version")
    return version


def _first(paths: Iterable[Path], label: str) -> Path:
    """The sole glob match, or a named failure instead of a silent choice."""
    matches = sorted(paths)
    if not matches:
        raise SystemExit(f"release build failed: no {label} artifact")
    if len(matches) != 1:
        raise SystemExit(
            f"release build failed: expected exactly one {label} artifact, found {len(matches)}"
        )
    return matches[0]


def _normalize_mtimes(root: Path, epoch: int) -> None:
    """Normalize mtimes."""
    for path in sorted(root.rglob("*")):
        os.utime(path, (epoch, epoch))
    os.utime(root, (epoch, epoch))


def _canonical_mode(member: tarfile.TarInfo) -> int:
    """Canonical tar member mode: 0o755 for dirs/executables, else 0o644.

    Executability is the only mode bit with semantic content in an
    sdist (a script must stay a script); every other bit — group/other
    write above all — is a fingerprint of the umask the checkout or
    build happened to run under, so it is erased.
    """
    if member.isdir() or member.mode & 0o111:
        return 0o755
    return 0o644


def normalize_sdist_bytes(data: bytes, epoch: int) -> bytes:
    """Rewrite a .tar.gz sdist deterministically; pure function of the input.

    Every member gets mtime=epoch, uid=gid=0, empty uname/gname and a
    canonical mode (see ``_canonical_mode``); the gzip wrapper gets
    mtime=0. Member order and contents are preserved. Applying it
    twice yields the same bytes as applying it once.
    """
    raw = gzip.decompress(data)
    out_buffer = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as source,
        tarfile.open(fileobj=out_buffer, mode="w", format=tarfile.PAX_FORMAT) as target,
    ):
        for member in source.getmembers():
            member.mtime = epoch
            member.uid = 0
            member.gid = 0
            member.uname = ""
            member.gname = ""
            member.mode = _canonical_mode(member)
            # Files setuptools generates during the build carry a PAX
            # extended header with the build-time float mtime, which
            # addfile would re-emit over the normalized header field —
            # drop every time key so the epoch above is the only one.
            member.pax_headers = {
                key: value
                for key, value in member.pax_headers.items()
                if key not in ("mtime", "atime", "ctime")
            }
            extracted = source.extractfile(member) if member.isfile() else None
            target.addfile(member, extracted)
    gzip_buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gzip_buffer, mtime=0) as handle:
        handle.write(out_buffer.getvalue())
    return gzip_buffer.getvalue()


def _sha256(path: Path) -> str:
    """Return the sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Archive-reader ceilings for _member_digests, mirroring pack.py's
# RTI-02 producer ceilings (and artifact_manifest's twin constants):
# a member's uncompressed size, the member count, and the aggregate
# uncompressed size. Reads stream under them and refuse by name over
# them instead of materialising members unboundedly in memory.
_MAX_MEMBER_BYTES = 64 * 1024 * 1024
_MAX_MEMBERS = 1024
_MAX_TOTAL_MEMBER_BYTES = 256 * 1024 * 1024


def _digest_stream(stream: IO[bytes], name: str) -> tuple[str, int]:
    """SHA-256 of one member, streamed in chunks under the member ceiling."""
    digest = hashlib.sha256()
    size = 0
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > _MAX_MEMBER_BYTES:
            raise SystemExit(
                f"release build failed: archive member exceeds the "
                f"{_MAX_MEMBER_BYTES}-byte member ceiling: {name}"
            )
        digest.update(chunk)
    return digest.hexdigest(), size


def _member_digests(path: Path) -> dict[str, str]:
    """Per-member content digests, for naming what differs on a mismatch."""
    members: dict[str, str] = {}
    total = 0

    def add(name: str, digest: str, size: int) -> None:
        """Add."""
        nonlocal total
        if name in members:
            raise SystemExit(f"release build failed: duplicate archive member {name}")
        members[name] = digest
        total += size
        if total > _MAX_TOTAL_MEMBER_BYTES:
            raise SystemExit(
                f"release build failed: archive members exceed the "
                f"{_MAX_TOTAL_MEMBER_BYTES}-byte aggregate ceiling: {path.name}"
            )

    if path.suffix == ".whl" or path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as zip_archive:
            infos = zip_archive.infolist()
            if len(infos) > _MAX_MEMBERS:
                raise SystemExit(
                    f"release build failed: {path.name}: {len(infos)} members "
                    f"exceeds the ceiling of {_MAX_MEMBERS}"
                )
            for info in infos:
                if info.is_dir():
                    add(info.filename, hashlib.sha256(b"").hexdigest(), 0)
                    continue
                with zip_archive.open(info) as stream:
                    digest, size = _digest_stream(stream, info.filename)
                add(info.filename, digest, size)
    else:
        with tarfile.open(path, "r:gz") as tar_archive:
            tar_members = tar_archive.getmembers()
            if len(tar_members) > _MAX_MEMBERS:
                raise SystemExit(
                    f"release build failed: {path.name}: {len(tar_members)} members "
                    f"exceeds the ceiling of {_MAX_MEMBERS}"
                )
            for member in tar_members:
                if member.isdir():
                    add(member.name, hashlib.sha256(b"").hexdigest(), 0)
                elif member.isfile():
                    extracted = tar_archive.extractfile(member)
                    if extracted is None:
                        raise SystemExit(
                            f"release build failed: unreadable archive member {member.name}"
                        )
                    with extracted:
                        digest, size = _digest_stream(extracted, member.name)
                    add(member.name, digest, size)
                else:
                    raise SystemExit(
                        f"release build failed: non-regular archive member {member.name}"
                    )
    return members


def _report_mismatch(label: str, first: Path, second: Path) -> None:
    """Report mismatch."""
    print(f"MISMATCH: {label} artifacts differ", file=sys.stderr)
    print(f"  first : {_sha256(first)}  {first}", file=sys.stderr)
    print(f"  second: {_sha256(second)}  {second}", file=sys.stderr)
    first_members = _member_digests(first)
    second_members = _member_digests(second)
    for name in sorted(set(first_members) | set(second_members)):
        if first_members.get(name) != second_members.get(name):
            print(f"  differing member: {name}", file=sys.stderr)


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


def _build_env(work: Path, epoch: int) -> dict[str, str]:
    """Allowlisted build env (BH25-16): the wheel is built from the
    unpacked sdist, whose setup.py is archive-supplied code, so no
    ambient credential or operator HOME reaches the build child."""
    env = {
        key: os.environ[key]
        for key in ("PATH", "SystemRoot", "windir", "LANG", "LC_ALL", "TZ")
        if key in os.environ
    }
    home = work / "build-home"
    tmp = work / "tmp"
    # BH29-14/BH30-3: fixed build HOME/TMP are 0700, never
    # umask-wide, and symlink-refusing (fail-closed).
    _ensure_fixed_root(str(home))
    _ensure_fixed_root(str(tmp))
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    # BH28-18/24: isolated TMPDIR, forced PYTHONSAFEPATH, neutral
    # identity -- never the ambient TEMP/TMP.
    env["TMPDIR"] = str(tmp)
    env["TEMP"] = str(tmp)
    env["TMP"] = str(tmp)
    env["USER"] = "mpl-isolated"
    env["LOGNAME"] = "mpl-isolated"
    env.update(_EGRESS_OPT_OUTS)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    env["SOURCE_DATE_EPOCH"] = str(epoch)
    return env


def _build_once(source: Path, work: Path, epoch: int, expected_tree: str) -> tuple[Path, Path]:
    """Build once."""
    tree = work / "tree"
    _copy_tree(source, tree)
    if tree_digest(tree) != expected_tree:
        raise SystemExit("release build refused: copied source tree differs from the build input")
    _normalize_mtimes(tree, epoch)
    dist = work / "dist"
    dist.mkdir(parents=True)
    env = _build_env(work, epoch)
    # sys.executable -m build (sdist, then wheel from unpacked sdist).
    subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--sdist",
            "--outdir",
            str(dist),
            str(tree),
        ],
        check=True,
        env=env,
    )
    sdist = _first(dist.glob("*.tar.gz"), "sdist")
    sdist.write_bytes(normalize_sdist_bytes(sdist.read_bytes(), epoch))
    unpacked = work / "unpacked"
    unpacked.mkdir()
    with tarfile.open(sdist, "r:gz") as archive:
        archive.extractall(unpacked, filter="data")
    package_dir = _first(unpacked.iterdir(), "unpacked package directory")
    # sys.executable -m build (sdist, then wheel from unpacked sdist).
    subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--wheel",
            "--outdir",
            str(dist),
            str(package_dir),
        ],
        check=True,
        env=env,
    )
    wheel = _first(dist.glob("*.whl"), "wheel")
    return sdist, wheel


def main(argv: list[str] | None = None) -> int:
    """Return the main."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument(
        "--expect-version",
        default=None,
        help="Fail before building unless the tree's package version "
        "equals this value (the release workflow passes the tag's "
        "version, so a mistagged release cannot publish artifacts "
        "whose internal version disagrees with the tag name)",
    )
    parser.add_argument(
        "--build-record",
        type=Path,
        default=None,
        help="Write a JSON record of both build invocations' artifact "
        "hashes and the reproducibility verdict (consumed by "
        "tools/artifact_manifest.py)",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.epoch <= MAX_SOURCE_DATE_EPOCH:
        # os.utime raises a raw OverflowError for absurd epochs; the
        # CLI contract is a clean usage failure instead (cycle 202).
        parser.error(f"--epoch must be between 0 and {MAX_SOURCE_DATE_EPOCH}")
    source = args.source.resolve()
    # Output/record inside the source tree would mutate the tree
    # after its digest is taken (BH19-33 lead).
    for label, candidate in (("output", args.output), ("build record", args.build_record)):
        if candidate is not None and candidate.resolve().is_relative_to(source):
            print(
                f"release build refused: {label} is inside the source tree: {candidate}",
                file=sys.stderr,
            )
            return 2
    if args.build_record is not None and args.build_record.is_symlink():
        print(
            f"release build refused: build record is a symlink: {args.build_record}",
            file=sys.stderr,
        )
        return 2
    if args.build_record is not None and args.build_record.exists():
        if not args.build_record.is_file():
            print(
                f"release build refused: build record is not a file: {args.build_record}",
                file=sys.stderr,
            )
            return 2
        # Never leave a stale identical record readable after a
        # refused build (BH19-33); the fresh record is written only
        # after copy + copy-hash verification succeed.
        args.build_record.unlink()
    symlinks = _find_symlinks(source)
    if symlinks:
        for link in symlinks:
            print(f"release build refused: symlink in source tree: {link}", file=sys.stderr)
        return 2
    if args.expect_version is not None:
        version = _package_version(source)
        if version != args.expect_version:
            print(
                f"release build refused: expected version {args.expect_version}, "
                f"tree carries {version}",
                file=sys.stderr,
            )
            return 2
    non_regular = _find_non_regular(source)
    if non_regular:
        for path in non_regular:
            print(
                f"release build refused: non-regular file in source tree: {path}", file=sys.stderr
            )
        return 2
    source_findings = artifact_census.check_source_tree(source)
    if source_findings:
        for finding in source_findings:
            print(f"release build refused: {finding}", file=sys.stderr)
        return 2
    source_tree_digest = tree_digest(source)
    results: list[tuple[Path, Path]] = []
    with tempfile.TemporaryDirectory(prefix="mpl_release_") as tmp:
        for run in (1, 2):
            results.append(
                _build_once(source, Path(tmp) / f"run{run}", args.epoch, source_tree_digest)
            )
        if tree_digest(source) != source_tree_digest:
            print(
                "release build refused: the source tree changed during the build", file=sys.stderr
            )
            return 2
        (sdist_a, wheel_a), (sdist_b, wheel_b) = results
        ok = True
        if _sha256(sdist_a) != _sha256(sdist_b):
            _report_mismatch("sdist", sdist_a, sdist_b)
            ok = False
        if _sha256(wheel_a) != _sha256(wheel_b):
            _report_mismatch("wheel", wheel_a, wheel_b)
            ok = False
        archive_findings = []
        if ok:
            archive_findings = artifact_census.check_wheel(
                wheel_a, source
            ) + artifact_census.check_sdist(sdist_a, source)
            if archive_findings:
                ok = False
        record = {
            "tool": "release_build",
            "version": _package_version(source),
            "epoch": args.epoch,
            "source_tree_digest": source_tree_digest,
            "sdist": {
                "name": sdist_a.name,
                "sha256_run1": _sha256(sdist_a),
                "sha256_run2": _sha256(sdist_b),
            },
            "wheel": {
                "name": wheel_a.name,
                "sha256_run1": _sha256(wheel_a),
                "sha256_run2": _sha256(wheel_b),
            },
            "census_findings": archive_findings,
            "verdict": "identical" if ok else "mismatch",
        }
        if archive_findings:
            for finding in archive_findings:
                print(f"release build refused: {finding}", file=sys.stderr)
            return 1
        if not ok:
            return 1
        output = args.output
        output.mkdir(parents=True, exist_ok=True)
        expected_names = {sdist_a.name, wheel_a.name}
        stale = [
            path
            for path in output.iterdir()
            if path.name not in expected_names
            and (path.name.endswith(".whl") or path.name.endswith(".tar.gz"))
        ]
        if stale:
            for path in sorted(stale):
                print(f"release build refused: stale artifact in output: {path}", file=sys.stderr)
            return 1
        for artifact in (sdist_a, wheel_a):
            target = output / artifact.name
            if target.is_symlink():
                print(
                    f"release build refused: output artifact is a symlink: {target}",
                    file=sys.stderr,
                )
                return 1
            if target.exists() and target.stat().st_nlink > 1:
                print(
                    f"release build refused: output artifact is hardlinked: {target}",
                    file=sys.stderr,
                )
                return 1
            shutil.copyfile(artifact, target)
            if _sha256(target) != _sha256(artifact):
                print(f"release build refused: copied artifact differs: {target}", file=sys.stderr)
                return 1
            print(f"{_sha256(target)}  {target}")
    if args.build_record is not None:
        args.build_record.parent.mkdir(parents=True, exist_ok=True)
        args.build_record.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print("reproducible: both builds produced identical artifacts")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError) as error:
        print(f"release build refused: {error}", file=sys.stderr)
        raise SystemExit(2) from None
