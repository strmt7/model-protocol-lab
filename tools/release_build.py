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
import contextlib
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


# Wave-25/26/27 egress discipline (BH25-30, BH26-13/23/24/25,
# BH27 D-1..D-4/D-7): one rule for every child-env builder,
# byte-identical in every copy (the wave-27 drift guard pins the
# whole block, constants and functions, not just the predicate).
# Ambient credentials (exact, case-variant, and generic shapes),
# redirect variables, interpreter/loader/git execution variables
# (the whole PYTHON namespace -- PYTHONPYCACHEPREFIX crafted
# bytecode and PYTHONOPTIMIZE assert-stripping included --
# PYTEST_*/COVERAGE_*/LD_*/DYLD_*/GIT_*/NODE_*/PERL*/RUBY*/
# OPENSSL_*), and the HOME family (operator config/token files)
# never reach a child; the eight proven opt-outs and
# PYTHONNOUSERSITE are forced, never inherited, and HOME is
# replaced with an isolated directory (deleting it alone leaves
# the passwd-database fallback resolving the operator home).
# Callers that legitimately need a home or a search path set an
# isolated one explicitly after scrubbing. Proxy and
# package-index variables pass through as host egress config,
# but embedded userinfo credentials are stripped by default:
# only install/download children that must authenticate to the
# proxy/index keep them (keep_egress_credentials). This remains
# a denylist: a credential shape none of the names, prefixes,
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
    {"ALL_PROXY", "FTP_PROXY", "HTTP_PROXY", "HTTPS_PROXY"}
)
_CREDENTIAL_NAMES = frozenset(
    {
        "ACTIONS_ID_TOKEN_REQUEST_URL",
        "APPDATA",
        "AWS_ACCESS_KEY_ID",
        "AWS_CONFIG_FILE",
        "BASH_ENV",
        "BROWSER",
        "DATABASE_URL",
        "DISPLAY",
        "DOCKER_CONFIG",
        "DOCKER_HOST",
        "EDITOR",
        "ENV",
        "FCEDIT",
        "GNUPGHOME",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "JDK_JAVA_OPTIONS",
        "KUBECONFIG",
        "LESSCLOSE",
        "LESSOPEN",
        "LOCALAPPDATA",
        "NETRC",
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
        "SHELL",
        "SHLVL",
        "SSH_ASKPASS",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SUDO_ASKPASS",
        "USERPROFILE",
        "VISUAL",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "ZDOTDIR",
        "_",
        "_JAVA_OPTIONS",
    }
)
_CREDENTIAL_SUFFIXES = (
    "_ADDR",
    "_API_BASE",
    "_API_KEYS",
    "_BASE_URL",
    "_CONFIG_FILE",
    "_CONNECTION_STRING",
    "_ENDPOINT",
    "_ENDPOINTS",
    "_HOME",
    "_KEY",
    "_KEYS",
    "_KEY_ID",
    "_PASS",
    "_PASS_ID",
    "_PWD",
    "_SESSION",
    "_SESSIONS",
    "_SESSION_ID",
    "_URI",
    "_URL",
)
_CREDENTIAL_SUBSTRINGS = (
    "APIKEY",
    "AUTH",
    "BEARER",
    "COOKIE",
    "CREDENTIAL",
    "DSN",
    "ENCRYPTION",
    "JWT",
    "PASSWORD",
    "PASSWD",
    "PRIVATE",
    "SECRET",
    "SESSION",
    "SIGNING",
    "TOKEN",
    "WEBHOOK",
)
# Whole provider/tool namespaces are ambient-decided surface: strip
# the namespace, then force back only the proven opt-outs (and any
# isolated value a caller sets explicitly after scrubbing). The
# PIP_/UV_ namespaces keep only the index names above; PYTHON
# (no underscore) covers every interpreter variable, present and
# future, including PYTHONPYCACHEPREFIX/PYTHONOPTIMIZE.
_CREDENTIAL_PREFIXES = (
    "ANTHROPIC_",
    "AWS_",
    "AZURE_",
    "CARGO_",
    "COCOINDEX_",
    "CONDA_",
    "CONSUL_",
    "COVERAGE_",
    "DBUS_",
    "DOCKER_",
    "DYLD_",
    "GEMINI_",
    "GIT_",
    "GRADLE_",
    "HF_",
    "HUGGINGFACE_",
    "JAVA_",
    "LD_",
    "LITELLM_",
    "NODE_",
    "NOMAD_",
    "NPM_",
    "OPENAI_",
    "OPENSSL_",
    "PERL",
    "PIP_",
    "PLAYWRIGHT_",
    "PYTEST_",
    "PYTHON",
    "RUBY",
    "RUSTUP_",
    "SENTENCE_TRANSFORMERS_",
    "SESSION_",
    "TRANSFORMERS_",
    "UV_",
    "VAULT_",
    "VLLM_",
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
# Per-process isolated HOME replacement (BH27 D-2): created once,
# reused so repeated scrubs in one process agree (daemon
# fingerprints bind the resulting env). Callers with their own
# isolated home overwrite it after scrubbing.
_ISOLATED_HOME: str | None = None


def _is_credential_or_redirect(name: str) -> bool:
    upper = name.upper()
    if upper in _EGRESS_KEPT_NAMES:
        return False
    return (
        upper in _CREDENTIAL_NAMES
        or upper in _REDIRECT_NAMES
        or upper in _EGRESS_OPT_OUTS
        or upper.startswith(_CREDENTIAL_PREFIXES)
        or upper.endswith(_CREDENTIAL_SUFFIXES)
        or any(part in upper for part in _CREDENTIAL_SUBSTRINGS)
    )


def _strip_url_userinfo(value: str) -> str:
    """Drop ``user:password@`` from a proxy/index URL (BH27 D-4).

    Scheme-less proxy spellings (``user:pass@host:port``) are
    handled too; a value with no userinfo passes unchanged.
    """
    scheme, separator, rest = value.partition("://")
    if not separator:
        scheme, rest = "", value
    authority, slash, tail = rest.partition("/")
    if "@" not in authority:
        return value
    rebuilt = authority.rpartition("@")[2] + slash + tail
    return f"{scheme}://{rebuilt}" if separator else rebuilt


def _scrubbed_child_env(
    *, offline: bool = True, keep_egress_credentials: bool = False
) -> dict[str, str]:
    """Ambient env minus credentials/redirects/execution surface.

    ``offline=False`` is only for the ccc first-download arm: both
    offline spellings are absent (never ambient-decided) while the
    other six opt-outs stay forced. ``keep_egress_credentials``
    is only for install/download children (ccc/crawl) that must
    authenticate to the ambient proxy/index; every other child
    gets the same egress config with userinfo stripped (BH27
    D-4). HOME/USERPROFILE are replaced with an isolated
    directory, never merely deleted (BH27 D-2). Matching is
    case-insensitive, so lowercase spellings of stripped/forced
    names never survive (BH26 Windows-case lead; on Windows
    ``os.environ`` itself is case-insensitive, so kept-name
    duplicates cannot arise from the ambient env there, and on
    POSIX both spellings are legitimately distinct, e.g.
    ``no_proxy``/``NO_PROXY``).
    """
    global _ISOLATED_HOME
    result = {
        key: value for key, value in os.environ.items() if not _is_credential_or_redirect(key)
    }
    if not keep_egress_credentials:
        for key in list(result):
            if key.upper() in _EGRESS_CREDENTIAL_BEARING_NAMES:
                result[key] = _strip_url_userinfo(result[key])
    if _ISOLATED_HOME is None:
        import tempfile

        _ISOLATED_HOME = tempfile.mkdtemp(prefix="mpl-isolated-home-")
    result["HOME"] = _ISOLATED_HOME
    result["USERPROFILE"] = _ISOLATED_HOME
    result.update(_EGRESS_OPT_OUTS)
    result["PYTHONNOUSERSITE"] = "1"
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
        for key in ("PATH", "SystemRoot", "windir", "TEMP", "TMP", "LANG", "LC_ALL", "TZ")
        if key in os.environ
    }
    home = work / "build-home"
    with contextlib.suppress(OSError):
        home.mkdir(parents=True, exist_ok=True)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env.update(_EGRESS_OPT_OUTS)
    env["PYTHONNOUSERSITE"] = "1"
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
