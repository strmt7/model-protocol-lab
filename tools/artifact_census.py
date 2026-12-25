"""Build-time census gate for release artifacts (W5-4).

A release artifact carries exactly the declared members, and the
documented surface cannot silently diverge from the shipped one.
Who uses this on Monday morning: the release engineer, before a
publish-capable job, to prove the wheel and sdist contain nothing
but what the build declares — no tests in the wheel, no weights,
no caches, no personal paths, no checkout content in the sdist.

Rules (all derived by execution from the current tree's real
artifacts, not from the readiness prose — the readiness census
counted 75 package modules; the tree now carries 78, and the gate
checks classes, not a frozen member list):

- Source tree (checked before building): every file under
  ``model_protocol_lab/`` is a ``.py`` module or ``py.typed``.
  Anything else (weights, notes, loose ``.pyc``) is named and the
  build is refused, whether or not the backend would have packaged
  it. Entries are judged by type as well as name: a symlink, FIFO,
  socket or device in the package tree is named as non-regular and
  refused, so the build's refusal vocabulary is never escaped by a
  special file dying inside the copy. The census uses the same
  generated-file exclusions as the build copy.
- Wheel: members are the package ``.py`` files + ``py.typed`` + the
  six dist-info files (``METADATA``, ``WHEEL``, ``RECORD``,
  ``entry_points.txt``, ``top_level.txt``,
  ``licenses/LICENSE``) under the dist-info directory for the
  source tree's version. Completeness runs both ways: no unexpected
  member, no missing module, no duplicate member, no wrong-version
  dist-info directory.
- Sdist: members are the nine named root files, the package files,
  the six regenerated egg-info files, the ``test_*.py`` modules,
  and the five named non-module test files
  (``tests/_mutation_gate.py``, ``tests/_test_conventions.py``,
  ``tests/data/UnicodeData.txt``,
  ``tests/CHECKOUT_ONLY``, ``tests/test_layers.json``). No
  ``docs/``, ``examples/``, ``tools/``, ``.github/``, ``site/``, or
  any other checkout content. Setuptools ships only the
  ``test_*.py`` modules by default, so every further file the
  shipped suite needs is named, here and in ``MANIFEST.in``: the
  mutation-gate helper (imported by the six shipped in-place gates
  and their verdict pins) and the vendored census data file. The
  remaining underscore helper (``tests/_collect_cache.py``) and
  ``tests/__init__.py`` are not shipped and are not required by
  the declared scope — the helper's importers are declared
  checkout-only, and the scope runner executes from the extraction
  root, where the shipped modules' ``tests.*`` imports resolve
  against the extraction's ``tests/`` directory (measured by the
  executed scope run, not assumed). Every member is enumerated,
  not only regular files: a symlink, hardlink, FIFO or device
  member is a named finding with its kind and target, never
  invisible.

``tools/release_build.py`` calls these checks on every build: the
source tree before building, the built wheel and sdist before their
hashes are published to the output directory. This module is also
runnable standalone for inspection:

Usage: python tools/artifact_census.py --source . --wheel dist/*.whl \\
    --sdist dist/*.tar.gz
With neither --wheel nor --sdist, only the source tree is checked.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from tools.release_tree import excluded
else:
    from release_tree import excluded

_PACKAGE = "model_protocol_lab"
_DIST_FILES = (
    "METADATA",
    "WHEEL",
    "RECORD",
    "entry_points.txt",
    "top_level.txt",
    "licenses/LICENSE",
)
_ROOT_FILES = (
    "CHANGELOG.md",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "MANIFEST.in",
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
    "setup.cfg",
)
_EGG_INFO_FILES = (
    "PKG-INFO",
    "SOURCES.txt",
    "dependency_links.txt",
    "entry_points.txt",
    "requires.txt",
    "top_level.txt",
)
_TEST_FILES = (
    "tests/_mutation_gate.py",
    "tests/_test_conventions.py",
    "tests/data/UnicodeData.txt",
    "tests/CHECKOUT_ONLY",
    "tests/test_layers.json",
)


def _package_version(source: Path) -> str:
    """Return the source tree's package version."""
    with (source / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    project = data.get("project")
    version = project.get("version") if isinstance(project, dict) else None
    if type(version) is not str or not version:
        raise SystemExit("artifact census failed: pyproject.toml has no project.version")
    return version


def _pruned_walk(root: Path, errors: list[str] | None = None) -> list[Path]:
    """Files under root, with build-excluded directories pruned."""

    def record(error: OSError) -> None:
        if errors is not None:
            errors.append(f"source:unreadable: {error.filename or root}: {error.strerror or error}")

    found: list[Path] = []
    for current, dirs, files in os.walk(root, onerror=record):
        dirs[:] = [name for name in dirs if not excluded(name, at_root=False, directory=True)]
        for name in files:
            if not excluded(name, at_root=False, directory=False):
                found.append(Path(current) / name)
    return sorted(found)


def _package_files(source: Path) -> set[str]:
    """Relative paths of the package files the build would copy."""
    package = source / _PACKAGE
    if not package.is_dir():
        return set()
    return {path.relative_to(source).as_posix() for path in _pruned_walk(package)}


def _test_modules(source: Path) -> set[str]:
    """Relative paths of the shipped test modules (test_*.py)."""
    tests = source / "tests"
    if not tests.is_dir():
        return set()
    return {
        path.relative_to(source).as_posix()
        for path in sorted(tests.glob("test_*.py"))
        if path.is_file()
    }


def _package_entries(source: Path, errors: list[str] | None = None) -> list[Path]:
    """Every entry under the package (dirs and files), build-pruned.

    Directory entries are included so a symlinked directory is
    judged itself, not silently skipped by the walk (os.walk does
    not descend into symlinked directories, so without this the
    entry is invisible).
    """
    package = source / _PACKAGE
    if not package.is_dir():
        return []

    def record(error: OSError) -> None:
        if errors is not None:
            errors.append(
                f"source:unreadable: {error.filename or package}: {error.strerror or error}"
            )

    found: list[Path] = []
    for current, dirs, files in os.walk(package, onerror=record):
        dirs[:] = [name for name in dirs if not excluded(name, at_root=False, directory=True)]
        for name in dirs + [
            name for name in files if not excluded(name, at_root=False, directory=False)
        ]:
            found.append(Path(current) / name)
    return sorted(found)


def _non_regular_kind(path: Path) -> str | None:
    """Kind of a non-regular filesystem entry, or None if regular.

    Regular files and real directories return None. A symlink is
    named as such whatever it points at: the build copies the tree,
    and a link's target is not part of the declared tree.
    """
    if path.is_symlink():
        return "symlink"
    mode = path.lstat().st_mode
    if stat.S_ISREG(mode) or stat.S_ISDIR(mode):
        return None
    if stat.S_ISFIFO(mode):
        return "fifo"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode) or stat.S_ISBLK(mode):
        return "device"
    return "not a regular file"


def _source_denominator_findings(source: Path) -> list[str]:
    """Findings when the source package denominator was not exercised."""
    package = source / _PACKAGE
    if not source.is_dir():
        return [f"source:missing: {source}"]
    if package.is_symlink() or not package.is_dir():
        return [f"source:missing-package: {_PACKAGE}"]
    findings: list[str] = []
    for required in ("__init__.py", "py.typed"):
        path = package / required
        if path.is_symlink() or not path.is_file():
            findings.append(f"source:missing: {_PACKAGE}/{required}")
    if not any(path.is_file() and not path.is_symlink() for path in package.rglob("*.py")):
        findings.append(f"source:empty-package: {_PACKAGE}")
    return findings


def check_source_tree(source: Path) -> list[str]:
    """Unexpected files in the package tree, as census findings."""
    findings = _source_denominator_findings(source)
    walk_errors: list[str] = []
    entries = _package_entries(source, walk_errors)
    findings.extend(walk_errors)
    for path in entries:
        relative = path.relative_to(source).as_posix()
        kind = _non_regular_kind(path)
        if kind is not None:
            findings.append(f"source:non-regular: {relative}: {kind}")
            continue
        if path.is_dir():
            continue
        if path.name != "py.typed" and not path.name.endswith(".py"):
            findings.append(f"source:unexpected: {relative}")
    return findings


# Same ceiling vocabulary as artifact_manifest._MAX_MEMBER_BYTES.
_MAX_MEMBER_BYTES = 64 * 1024 * 1024
_HASH_CHUNK = 1024 * 1024


def _stream_digest(stream: IO[bytes]) -> tuple[str, int]:
    """SHA-256 hexdigest and byte count of a stream, read in chunks."""
    digest = hashlib.sha256()
    total = 0
    while True:
        block = stream.read(_HASH_CHUNK)
        if not block:
            return digest.hexdigest(), total
        total += len(block)
        digest.update(block)


def _content_finding(
    label: str, name: str, stream: IO[bytes] | None, declared_size: int, source_file: Path
) -> str | None:
    """Bind one archive member's bytes to its source file, streaming.

    Neither side is read whole: a hostile archive member is hashed
    through the extract stream under the member ceiling, and the
    source file is hashed the same way (BH19-26).
    """
    if declared_size > _MAX_MEMBER_BYTES:
        return f"{label}:oversize: {name}"
    if stream is None or not source_file.is_file() or source_file.is_symlink():
        return f"{label}:content: {name} differs from source"
    member_digest, member_size = _stream_digest(stream)
    if member_size > _MAX_MEMBER_BYTES:
        return f"{label}:oversize: {name}"
    with source_file.open("rb") as source_stream:
        source_digest, source_size = _stream_digest(source_stream)
    if member_size != source_size or member_digest != source_digest:
        return f"{label}:content: {name} differs from source"
    return None


def check_wheel(wheel: Path, source: Path) -> list[str]:
    """Census findings for a wheel against the source tree."""
    findings = _source_denominator_findings(source)
    version = _package_version(source)
    expected_dist = f"{_PACKAGE}-{version}.dist-info"
    expected = _package_files(source) | {f"{expected_dist}/{name}" for name in _DIST_FILES}
    expected_dirs = {
        "/".join(member.split("/")[:index])
        for member in expected
        for index in range(1, len(member.split("/")))
    }
    with zipfile.ZipFile(wheel) as archive:
        infos = archive.infolist()
    members: list[str] = []
    seen_dirs: set[str] = set()
    for info in infos:
        name = info.filename
        mode = info.external_attr >> 16
        if mode & 0o7000 or mode & 0o022:
            findings.append(f"wheel:mode: {name}: {oct(mode & 0o7777)}")
        if name.endswith("/"):
            if name in seen_dirs:
                findings.append(f"wheel:duplicate-directory: {name}")
            seen_dirs.add(name)
            if name.rstrip("/") not in expected_dirs:
                findings.append(f"wheel:unexpected-directory: {name}")
            continue
        if stat.S_ISLNK(mode):
            findings.append(f"wheel:non-regular: {name}: symlink")
            continue
        if mode & 0o170000 and not stat.S_ISREG(mode):
            findings.append(f"wheel:non-regular: {name}: member type {oct(mode)}")
            continue
        members.append(name)
    seen: set[str] = set()
    prefixes: set[str] = set()
    for member in members:
        if member in seen:
            findings.append(f"wheel:duplicate: {member}")
            continue
        seen.add(member)
        parts = member.split("/")
        if (
            len(parts) == 2
            and parts[0] == _PACKAGE
            and (parts[1] == "py.typed" or parts[1].endswith(".py"))
        ):
            # Package shape is not enough: the member must be one of
            # the source tree's declared package files (the set check
            # the sdist census already enforces in both directions).
            if member not in expected:
                findings.append(f"wheel:unexpected: {member}")
            continue
        if len(parts) >= 2 and parts[0].endswith(".dist-info"):
            prefixes.add(parts[0])
            rest = "/".join(parts[1:])
            if rest not in _DIST_FILES:
                findings.append(f"wheel:unexpected: {member}")
            continue
        findings.append(f"wheel:unexpected: {member}")
    for prefix in sorted(prefixes):
        if prefix != expected_dist:
            findings.append(f"wheel:version: {prefix} != {expected_dist}")
    for member in sorted(expected - seen):
        findings.append(f"wheel:missing: {member}")
    # Content binding (BH19-26): package members and the bundled
    # license must byte-match the source tree, hashed streaming.
    # Every occurrence is checked, so a duplicate member cannot hide
    # foreign bytes behind a genuine first copy.
    license_member = f"{expected_dist}/licenses/LICENSE"
    bound = _package_files(source) | {license_member}
    with zipfile.ZipFile(wheel) as archive:
        for info in archive.infolist():
            if info.filename not in bound:
                continue
            source_file = (
                source / "LICENSE" if info.filename == license_member else source / info.filename
            )
            with archive.open(info) as stream:
                finding = _content_finding(
                    "wheel", info.filename, stream, info.file_size, source_file
                )
            if finding:
                findings.append(finding)
    return findings


def _tar_member_kind(info: tarfile.TarInfo) -> str:
    """Kind of a non-regular tar member, with its target where it has one."""
    if info.issym():
        return f"symlink to {info.linkname}"
    if info.islnk():
        return f"hardlink to {info.linkname}"
    if info.isfifo():
        return "fifo"
    if info.isdev():
        return "device"
    return f"member type {info.type!r}"


def check_sdist(sdist: Path, source: Path) -> list[str]:
    """Census findings for an sdist against the source tree."""
    findings = _source_denominator_findings(source)
    version = _package_version(source)
    expected_top = f"{_PACKAGE}-{version}"
    expected = set(_ROOT_FILES)
    expected |= _package_files(source)
    expected |= {f"{_PACKAGE}.egg-info/{name}" for name in _EGG_INFO_FILES}
    expected |= _test_modules(source)
    expected |= set(_TEST_FILES)
    with tarfile.open(sdist, "r:gz") as archive:
        infos = archive.getmembers()
    tops: set[str] = set()
    seen_dirs = set()
    relative: list[str] = []
    non_regular: list[tuple[str, str]] = []
    for info in infos:
        parts = info.name.split("/")
        tops.add(parts[0])
        name = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
        if info.mode & 0o7000 or info.mode & 0o022:
            findings.append(f"sdist:mode: {name}: {oct(info.mode & 0o7777)}")
        if info.isdir():
            if info.name.rstrip("/") in seen_dirs:
                findings.append(f"sdist:duplicate-directory: {name}")
            seen_dirs.add(info.name.rstrip("/"))
            expected_dirs = {
                "/".join(member.split("/")[:index])
                for member in expected
                for index in range(1, len(member.split("/")))
            }
            if name not in expected_dirs and info.name.rstrip("/") != expected_top:
                findings.append(f"sdist:unexpected-directory: {name}")
            continue
        if not info.isfile():
            # A link, FIFO or device member is a finding with its
            # kind and target — enumerating only regular files made
            # it invisible, and a relative symlink can materialise
            # through extraction into an undeclared file downstream.
            non_regular.append((name, _tar_member_kind(info)))
            continue
        relative.append(name)
    for top in sorted(tops):
        if top != expected_top:
            findings.append(f"sdist:version: {top} != {expected_top}")
    seen: set[str] = set()
    for name in relative:
        if name in seen:
            findings.append(f"sdist:duplicate: {name}")
            continue
        seen.add(name)
        if name in expected:
            continue
        findings.append(f"sdist:unexpected: {name}")
    for name, kind in non_regular:
        findings.append(f"sdist:non-regular: {name}: {kind}")
    for member in sorted(expected - seen):
        findings.append(f"sdist:missing: {member}")
    # Content binding (BH19-26): every expected member byte-matches
    # the source tree except generated PKG-INFO/setup.cfg/egg-info
    # (identity-checked elsewhere). Hashed streaming, per occurrence.
    generated = {"PKG-INFO", "setup.cfg"}
    with tarfile.open(sdist, "r:gz") as archive:
        for info in archive.getmembers():
            if not info.isfile():
                continue
            parts = info.name.split("/")
            member = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
            if member not in seen or member not in expected or member in generated:
                continue
            if member.startswith(f"{_PACKAGE}.egg-info/"):
                continue
            finding = _content_finding(
                "sdist", member, archive.extractfile(info), info.size, source / member
            )
            if finding:
                findings.append(finding)
    return findings


def check_artifacts(
    source: Path, wheel: Path | None = None, sdist: Path | None = None
) -> list[str]:
    """All census findings for a source tree and its artifacts."""
    findings = check_source_tree(source)
    if wheel is not None:
        findings += check_wheel(wheel, source)
    if sdist is not None:
        findings += check_sdist(sdist, source)
    return list(dict.fromkeys(findings))


def main(argv: list[str] | None = None) -> int:
    """Return the main."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--wheel", type=Path, default=None)
    parser.add_argument("--sdist", type=Path, default=None)
    args = parser.parse_args(argv)
    source = args.source.resolve()
    findings = check_artifacts(source, args.wheel, args.sdist)
    if findings:
        for finding in findings:
            print(f"artifact census failed: {finding}", file=sys.stderr)
        return 2
    print("artifact census passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
