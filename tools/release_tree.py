"""Select and hash the same source inputs for building and verification.

Digest version 4 (BH20-29) length-frames every entry field as
bytes: the v3 text format ``symlink:{target}{suffix}  {path}``
was not injective (a crafted name/target pair collided), xattrs
and hardlink topology were unbound, and a non-UTF-8 filename
crashed the UTF-8 payload encode. V4 binds symlink targets,
xattr names/values, hardlink grouping (the group's first path),
mode extras and content digests, each length-framed, with paths
and targets as raw filesystem bytes. Versions 1-3 remain
readable byte-for-byte for old records; new digests are v4 and
manifest verify refuses older versions (downgrade refusal).
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import NoReturn

DIGEST_VERSION = 4
MAX_SOURCE_DATE_EPOCH = 253402300799

_BUILD_OUTPUTS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".coverage",
        ".tox",
    }
)
_ROOT_BUILD_OUTPUTS = frozenset({".git", ".venv", "venv", "dist", "build", ".tox"})
_CACHE_OUTPUTS = frozenset(
    {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".coverage"}
)


def _generated_root_file(name: str) -> bool:
    return name in {".git", ".coverage"} or name.startswith(".coverage.")


def excluded(name: str, *, at_root: bool, directory: bool) -> bool:
    """Exclude generated state from both the copy and its fingerprint.

    Cache names are generated at any depth. Build-output names are
    root-scoped in digest version 3: a nested ``dist`` or ``build``
    directory is source content, not checkout state, and must not make
    two different trees fingerprint alike.
    """
    if name in _CACHE_OUTPUTS:
        return True
    if at_root and (name in _ROOT_BUILD_OUTPUTS or name.endswith(".egg-info")):
        return True
    if directory:
        return at_root and name in {"site", ".hypothesis"}
    return at_root and _generated_root_file(name)


def _raise_walk_error(error: OSError) -> NoReturn:
    raise error


def _entry_kind(path: Path) -> str:
    info = path.lstat()
    mode = info.st_mode
    # Security-relevant bits beyond any-exec (setuid/gid, sticky,
    # other write), hardlink count and device identity bind;
    # ordinary 0644/0600/0444 collapse is accepted (git tracks only
    # exec; sdist normalizes modes) so legit digests are unchanged.
    extra = mode & 0o7002  # not group-write: umask 002 checkouts are legit
    suffix = f":mode{extra:o}" if extra else ""
    if stat.S_ISLNK(mode):
        return f"symlink:{os.readlink(path)}{suffix}"
    if stat.S_ISDIR(mode):
        return f"directory{suffix}"
    if stat.S_ISREG(mode):
        kind = "executable" if mode & 0o111 else "file"
        if info.st_nlink > 1:
            suffix += f":nlink{info.st_nlink}"
        return f"{kind}{suffix}"
    if stat.S_ISFIFO(mode):
        return f"fifo{suffix}"
    if stat.S_ISSOCK(mode):
        return f"socket{suffix}"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        kind = "char" if stat.S_ISCHR(mode) else "block"
        # os.major/minor and st_rdev are POSIX-only in typeshed; on
        # Windows device entries do not occur, so the raw rdev (0)
        # is the honest binding there.
        rdev = int(getattr(info, "st_rdev", 0))
        major = getattr(os, "major", None)
        minor = getattr(os, "minor", None)
        major_id = int(major(rdev)) if callable(major) else rdev
        minor_id = int(minor(rdev)) if callable(minor) else 0
        return f"device:{kind}:{major_id}:{minor_id}{suffix}"
    return f"non-regular{suffix}"


def tree_digest(
    source: Path,
    *,
    legacy: bool = False,
    ignore_test_state: bool = False,
    version: int | None = None,
) -> str:
    """Hash the sorted relative paths and bytes of the selected files."""
    if version is None:
        version = 1 if legacy else DIGEST_VERSION
    if version not in (1, 2, 3, 4):
        raise ValueError(f"unsupported tree digest version: {version}")
    if version == 4:
        return _tree_digest_v4(source)
    entries = []
    for location, directories, filenames in os.walk(source, onerror=_raise_walk_error):
        directory = Path(location)
        at_root = directory == source
        if version == 1:
            directories[:] = [
                name
                for name in directories
                if name not in _BUILD_OUTPUTS and name != "site" and not name.endswith(".egg-info")
            ]
            if at_root and ignore_test_state:
                directories[:] = [name for name in directories if name != ".hypothesis"]
                filenames = [name for name in filenames if not _generated_root_file(name)]
        elif version == 2:
            directories[:] = [
                name
                for name in directories
                if name not in _BUILD_OUTPUTS and not name.endswith(".egg-info")
            ]
            filenames = [
                name
                for name in filenames
                if name not in _BUILD_OUTPUTS
                and not name.endswith(".egg-info")
                and not (at_root and _generated_root_file(name))
            ]
        else:
            directories[:] = [
                name for name in directories if not excluded(name, at_root=at_root, directory=True)
            ]
            filenames = [
                name for name in filenames if not excluded(name, at_root=at_root, directory=False)
            ]
            for name in directories:
                path = directory / name
                entries.append(f"{_entry_kind(path)}  {path.relative_to(source).as_posix()}")
        for name in filenames:
            path = directory / name
            if version == 3 and not stat.S_ISREG(path.lstat().st_mode):
                entries.append(f"{_entry_kind(path)}  {path.relative_to(source).as_posix()}")
                continue
            if not stat.S_ISREG(path.lstat().st_mode):
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            kind = _entry_kind(path) if version == 3 else ""
            prefix = f"{kind}:" if kind else ""
            entries.append(f"{prefix}{digest}  {path.relative_to(source).as_posix()}")
    separator = "\n" if version == 1 else "\x00"
    payload = (separator.join(sorted(entries)) + separator).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def _framed(data: bytes) -> bytes:
    """Length-framed field: injective concatenation by construction."""
    return str(len(data)).encode("ascii") + b":" + data


def _xattr_frame(path: Path) -> bytes:
    """Framed xattr name/value set of one entry (BH20-29)."""
    listxattr = getattr(os, "listxattr", None)
    getxattr = getattr(os, "getxattr", None)
    if listxattr is None or getxattr is None:
        return _framed(b"xattr-unavailable")
    try:
        names = sorted(listxattr(path, follow_symlinks=False))
    except OSError as error:
        return _framed(f"xattr-error:{error.errno}".encode("ascii"))
    parts = []
    for name in names:
        try:
            value = getxattr(path, name, follow_symlinks=False)
        except OSError as error:
            value = f"xattr-error:{error.errno}".encode("ascii")
        parts.append(_framed(os.fsencode(name)) + _framed(value))
    return _framed(b"".join(parts))


def _tree_digest_v4(source: Path) -> str:
    """Version-4 digest: length-framed byte entries, xattrs bound."""
    collected: list[tuple[Path, bytes, bool]] = []
    for location, directories, filenames in os.walk(source, onerror=_raise_walk_error):
        directory = Path(location)
        at_root = directory == source
        directories[:] = [
            name for name in directories if not excluded(name, at_root=at_root, directory=True)
        ]
        filenames = [
            name for name in filenames if not excluded(name, at_root=at_root, directory=False)
        ]
        for name in directories:
            path = directory / name
            collected.append((path, os.fsencode(path.relative_to(source).as_posix()), True))
        for name in filenames:
            path = directory / name
            collected.append((path, os.fsencode(path.relative_to(source).as_posix()), False))
    # Hardlink topology: group regular files by inode identity; the
    # group's representative is its first path, so rewiring which
    # paths share an inode changes the digest (BH20-29).
    groups: dict[tuple[int, int], bytes] = {}
    for path, relative, is_directory in collected:
        if is_directory:
            continue
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
            key = (info.st_dev, info.st_ino)
            if key not in groups or relative < groups[key]:
                groups[key] = relative
    entries: list[bytes] = []
    for path, relative, _is_directory in collected:
        info = path.lstat()
        mode = info.st_mode
        extra = mode & 0o7002
        if stat.S_ISLNK(mode):
            kind = b"symlink"
            detail = os.fsencode(os.readlink(path))
        elif stat.S_ISDIR(mode):
            kind = b"directory"
            detail = b""
        elif stat.S_ISREG(mode):
            kind = b"executable" if mode & 0o111 else b"file"
            with path.open("rb") as stream:
                detail = hashlib.file_digest(stream, "sha256").hexdigest().encode("ascii")
            if info.st_nlink > 1:
                detail += _framed(b"nlink" + str(info.st_nlink).encode("ascii"))
                detail += _framed(groups.get((info.st_dev, info.st_ino), b""))
        elif stat.S_ISFIFO(mode):
            kind = b"fifo"
            detail = b""
        elif stat.S_ISSOCK(mode):
            kind = b"socket"
            detail = b""
        elif stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
            kind = b"char" if stat.S_ISCHR(mode) else b"block"
            detail = str(int(getattr(info, "st_rdev", 0))).encode("ascii")
        else:
            kind = b"non-regular"
            detail = b""
        entries.append(
            b"v4"
            + _framed(kind)
            + _framed(relative)
            + _framed(detail)
            + _framed(oct(extra).encode("ascii") if extra else b"")
            + _xattr_frame(path)
        )
    payload = b"\x00".join(sorted(entries)) + b"\x00"
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
