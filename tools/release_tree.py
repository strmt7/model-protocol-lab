"""Select and hash the same source inputs for building and verification."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import NoReturn

DIGEST_VERSION = 2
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


def _generated_root_file(name: str) -> bool:
    return name in {".git", ".coverage"} or name.startswith(".coverage.")


def excluded(name: str, *, at_root: bool, directory: bool) -> bool:
    """Exclude generated state from both the copy and its fingerprint."""
    if name in _BUILD_OUTPUTS or name.endswith(".egg-info"):
        return True
    if directory:
        return at_root and name in {"site", ".hypothesis"}
    return at_root and _generated_root_file(name)


def _raise_walk_error(error: OSError) -> NoReturn:
    raise error


def tree_digest(source: Path, *, legacy: bool = False, ignore_test_state: bool = False) -> str:
    """Hash the sorted relative paths and bytes of the selected files."""
    entries = []
    for location, directories, filenames in os.walk(source, onerror=_raise_walk_error):
        directory = Path(location)
        at_root = directory == source
        if legacy:
            # Earlier manifests pruned directory names only, including site.
            directories[:] = [
                name
                for name in directories
                if name not in _BUILD_OUTPUTS and name != "site" and not name.endswith(".egg-info")
            ]
            if at_root and ignore_test_state:
                directories[:] = [name for name in directories if name != ".hypothesis"]
                filenames = [name for name in filenames if not _generated_root_file(name)]
        else:
            directories[:] = [
                name for name in directories if not excluded(name, at_root=at_root, directory=True)
            ]
            filenames = [
                name for name in filenames if not excluded(name, at_root=at_root, directory=False)
            ]
        for name in filenames:
            path = directory / name
            if not stat.S_ISREG(path.lstat().st_mode):
                continue
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            entries.append(f"{digest}  {path.relative_to(source).as_posix()}")
    # A file name can contain a newline. NUL separates records unambiguously.
    separator = "\n" if legacy else "\x00"
    payload = (separator.join(sorted(entries)) + separator).encode("utf-8")
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"
