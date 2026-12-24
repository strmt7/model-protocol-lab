"""Select and hash the same source inputs for building and verification."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import NoReturn

DIGEST_VERSION = 3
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
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        return f"symlink:{os.readlink(path)}"
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISREG(mode):
        return "executable" if mode & 0o111 else "file"
    if stat.S_ISFIFO(mode):
        return "fifo"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        return "device"
    return "non-regular"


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
    if version not in (1, 2, 3):
        raise ValueError(f"unsupported tree digest version: {version}")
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
