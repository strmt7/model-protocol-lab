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

Generated members are content-bound to ``pyproject.toml`` (BH20-4):
METADATA/PKG-INFO identity, ``Requires-Dist``/``Provides-Extra``,
``Requires-Python``, license, summary, classifiers, keywords and
project URLs; ``entry_points.txt`` against ``[project.scripts]``
(and gui/entry-point groups); ``WHEEL`` purelib ``py3-none-any``
tags; ``RECORD`` row set, hashes and sizes against the actual
members; ``top_level.txt``; sdist ``setup.cfg`` (the inert
``[egg_info]`` stub only), egg-info ``requires.txt`` sections,
``dependency_links.txt`` and ``SOURCES.txt`` against the member
set. The native fence (pyproject) and the artifact fence meet
here: an extra-gated ``Requires-Dist`` the source does not declare
is a finding even though no installer would fetch it without the
extra. Hostile archives (bad CRC, truncation, lying sizes) are
findings, never exceptions (BH20-21); duplicate directories are
judged after slash normalization (BH20-28).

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
import base64
import csv
import hashlib
import io
import os
import re
import stat
import sys
import tarfile
import tomllib
import zipfile
import zlib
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


_ARCHIVE_ERRORS = (
    zipfile.BadZipFile,
    tarfile.TarError,
    EOFError,
    OSError,
    RuntimeError,
    zlib.error,
)
_GENERATED_LIMIT = 16 * 1024 * 1024


def _normalize_name(name: str) -> str:
    """PEP 503 normalized distribution/extra name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _canonical_marker(marker: str) -> str:
    """Whitespace/quote-normalized environment marker."""
    text = marker.strip().replace("'", '"')
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*(==|!=|<=|>=|<|>|~=|===)\s*", r" \1 ", text)
    return text.strip()


def _canonical_requirement(text: str, extra: str | None = None) -> tuple[object, ...] | None:
    """Canonical (name, extras, specifiers, marker) or None if unparsable.

    Specifier order is not semantic (setuptools rewrites
    ``torch>=2.6,<3`` as ``torch<3,>=2.6``), so specifiers compare
    as a sorted set; name/extras compare PEP 503-normalized.
    """
    requirement, _, marker = text.partition(";")
    match = re.fullmatch(
        r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
        r"\s*(?:\[([^\]]*)\])?\s*(.*?)\s*",
        requirement,
    )
    if match is None:
        return None
    name, extras_text, spec_text = match.group(1), match.group(2) or "", match.group(3)
    extras = tuple(
        sorted({_normalize_name(e.strip()) for e in extras_text.split(",") if e.strip()})
    )
    if spec_text.startswith("@"):
        specifiers: tuple[tuple[str, str], ...] = (("@", spec_text[1:].strip()),)
    elif spec_text:
        body = (
            spec_text[1:-1] if spec_text.startswith("(") and spec_text.endswith(")") else spec_text
        )
        parsed = []
        for part in body.split(","):
            item = re.fullmatch(r"\s*(===|==|!=|<=|>=|<|>|~=)\s*([^,\s]+)\s*", part)
            if item is None:
                return None
            parsed.append((item.group(1), item.group(2)))
        specifiers = tuple(sorted(set(parsed)))
    else:
        specifiers = ()
    marker_text = _canonical_marker(marker) if marker.strip() else ""
    if extra is not None:
        extra_marker = f'extra == "{_normalize_name(extra)}"'
        marker_text = f"({marker_text}) and {extra_marker}" if marker_text else extra_marker
    return (_normalize_name(name), extras, specifiers, marker_text)


def _canonical_specifiers(text: str) -> tuple[tuple[str, str], ...] | None:
    """Canonical specifier set of a Requires-Python value."""
    parsed = []
    for part in text.split(","):
        item = re.fullmatch(r"\s*(===|==|!=|<=|>=|<|>|~=)\s*([^,\s]+)\s*", part)
        if item is None:
            return None
        parsed.append((item.group(1), item.group(2)))
    return tuple(sorted(set(parsed)))


def _project_table(source: Path) -> dict[str, object]:
    """The [project] table, or {} when unreadable/malformed."""
    try:
        with (source / "pyproject.toml").open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    project = data.get("project")
    return project if isinstance(project, dict) else {}


def _string_list(value: object) -> list[str]:
    """The value as a list of strings, or [] when it is not one."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    return []


def _expected_requires(project: dict[str, object]) -> list[tuple[object, ...]] | None:
    """Canonical Requires-Dist multiset the project declares."""
    expected: list[tuple[object, ...]] = []
    for requirement in _string_list(project.get("dependencies")):
        canonical = _canonical_requirement(requirement)
        if canonical is None:
            return None
        expected.append(canonical)
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        for extra, requirements in optional.items():
            for requirement in _string_list(requirements):
                canonical = _canonical_requirement(requirement, str(extra))
                if canonical is None:
                    return None
                expected.append(canonical)
    return sorted(expected, key=repr)


def _expected_entry_points(project: dict[str, object]) -> dict[str, dict[str, str]]:
    """Entry-point sections the project declares, empty ones dropped."""
    sections: dict[str, dict[str, str]] = {}
    for key, section in (("scripts", "console_scripts"), ("gui-scripts", "gui_scripts")):
        table = project.get(key)
        if isinstance(table, dict) and table:
            sections[section] = {str(k): _entry_value(str(v)) for k, v in table.items()}
    groups = project.get("entry-points")
    if isinstance(groups, dict):
        for group, table in groups.items():
            if isinstance(table, dict) and table:
                sections[str(group)] = {str(k): _entry_value(str(v)) for k, v in table.items()}
    return sections


def _entry_value(value: str) -> str:
    """Whitespace-normalized entry-point target."""
    return re.sub(r"\s+", "", value)


def _parse_header(text: str) -> tuple[list[tuple[str, str]], str] | None:
    """(fields, body) of an RFC 822-style header, or None if malformed.

    Continuation lines unfold into the previous field; a header
    line without a colon, or a continuation with no field, is
    malformed rather than silently skipped.
    """
    normalized = text.replace("\r\n", "\n")
    head, separator, body = normalized.partition("\n\n")
    if not separator:
        head, body = normalized, ""
    fields: list[tuple[str, str]] = []
    for line in head.splitlines():
        if line[:1] in (" ", "\t"):
            if not fields:
                return None
            key, value = fields[-1]
            fields[-1] = (key, f"{value} {line.strip()}".strip())
            continue
        if ":" not in line:
            return None
        key, value = line.split(":", 1)
        if not key.strip():
            return None
        fields.append((key.strip().lower(), value.strip()))
    return fields, body


def _field_values(fields: list[tuple[str, str]], key: str) -> list[str]:
    """All values of one header field, in order."""
    return [value for name, value in fields if name == key]


def _metadata_findings(
    label: str, member: str, text: str, source: Path, project: dict[str, object]
) -> list[str]:
    """Bind one METADATA/PKG-INFO member to the project declaration."""
    parsed = _parse_header(text)
    if parsed is None:
        return [f"{label}:generated: {member} header is malformed"]
    fields, body = parsed
    findings: list[str] = []

    def refuse(what: str) -> None:
        findings.append(f"{label}:generated: {member} {what} diverges from pyproject.toml")

    for singleton in ("name", "version", "metadata-version"):
        if len(_field_values(fields, singleton)) != 1:
            refuse(f"{singleton} (absent or duplicated)")
    names = _field_values(fields, "name")
    if names and _normalize_name(names[0]) != _normalize_name(str(project.get("name") or "")):
        refuse("name")
    versions = _field_values(fields, "version")
    if versions and versions[0] != str(project.get("version") or ""):
        refuse("version")
    metadata_versions = _field_values(fields, "metadata-version")
    if metadata_versions and not re.fullmatch(r"2\.[0-9]+", metadata_versions[0]):
        refuse("metadata-version")
    expected_requires = _expected_requires(project)
    actual_requires = [_canonical_requirement(v) for v in _field_values(fields, "requires-dist")]
    if (
        expected_requires is None
        or None in actual_requires
        or sorted(actual_requires, key=repr) != expected_requires
    ):
        refuse("requires-dist")
    optional = project.get("optional-dependencies")
    expected_extras = (
        {_normalize_name(str(extra)) for extra in optional} if isinstance(optional, dict) else set()
    )
    if {
        _normalize_name(v) for v in _field_values(fields, "provides-extra")
    } != expected_extras or len(_field_values(fields, "provides-extra")) != len(expected_extras):
        refuse("provides-extra")
    requires_python = project.get("requires-python")
    actual_python = _field_values(fields, "requires-python")
    if isinstance(requires_python, str):
        if len(actual_python) != 1 or _canonical_specifiers(
            actual_python[0]
        ) != _canonical_specifiers(requires_python):
            refuse("requires-python")
    elif actual_python:
        refuse("requires-python")
    license_declared = project.get("license")
    license_values = _field_values(fields, "license-expression") + _field_values(fields, "license")
    if isinstance(license_declared, str):
        if license_values != [license_declared]:
            refuse("license")
    elif license_values and not isinstance(license_declared, dict):
        refuse("license")
    description = project.get("description")
    summaries = _field_values(fields, "summary")
    if isinstance(description, str):
        if summaries != [description]:
            refuse("summary")
    elif summaries:
        refuse("summary")
    classifiers = _string_list(project.get("classifiers"))
    if sorted(_field_values(fields, "classifier")) != sorted(classifiers):
        refuse("classifier")
    keywords = _string_list(project.get("keywords"))
    keyword_values = _field_values(fields, "keywords")
    actual_keywords = (
        [part.strip() for part in keyword_values[0].split(",") if part.strip()]
        if len(keyword_values) == 1
        else []
    )
    if sorted(actual_keywords) != sorted(keywords) or len(keyword_values) > 1:
        refuse("keywords")
    urls = project.get("urls")
    expected_urls = (
        sorted(f"{key}, {value}" for key, value in urls.items()) if isinstance(urls, dict) else []
    )
    if sorted(_field_values(fields, "project-url")) != expected_urls:
        refuse("project-url")
    bound_dynamic = {
        "name",
        "version",
        "requires-dist",
        "provides-extra",
        "requires-python",
        "license",
        "license-expression",
        "summary",
        "classifier",
        "keywords",
        "project-url",
        "description",
    }
    if {v.lower() for v in _field_values(fields, "dynamic")} & bound_dynamic:
        refuse("dynamic (a bound field is declared dynamic)")
    readme = project.get("readme")
    readme_name = readme if isinstance(readme, str) else None
    if isinstance(readme, dict) and isinstance(readme.get("file"), str):
        readme_name = str(readme["file"])
    if readme_name:
        try:
            expected_body = (source / readme_name).read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            expected_body = None
        if expected_body is None or body != expected_body:
            refuse("description body")
    elif body.strip():
        refuse("description body")
    return findings


def _entry_points_findings(
    label: str, member: str, text: str, project: dict[str, object]
) -> list[str]:
    """Bind entry_points.txt to the declared scripts/groups."""
    sections: dict[str, dict[str, str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            if current in sections:
                return [f"{label}:generated: {member} repeats section {current}"]
            sections[current] = {}
            continue
        if current is None or "=" not in line:
            return [f"{label}:generated: {member} is malformed"]
        name, value = line.split("=", 1)
        if name.strip() in sections[current]:
            return [f"{label}:generated: {member} repeats {name.strip()}"]
        sections[current][name.strip()] = _entry_value(value)
    sections = {name: table for name, table in sections.items() if table}
    if sections != _expected_entry_points(project):
        return [f"{label}:generated: {member} diverges from pyproject.toml scripts"]
    return []


def _wheel_file_findings(member: str, text: str) -> list[str]:
    """Bind the WHEEL member: purelib py3-none-any, setuptools-built."""
    parsed = _parse_header(text)
    if parsed is None:
        return [f"wheel:generated: {member} header is malformed"]
    fields, body = parsed
    keys = {key for key, _value in fields}
    ok = (
        not body.strip()
        and keys <= {"wheel-version", "generator", "root-is-purelib", "tag"}
        and _field_values(fields, "wheel-version") == ["1.0"]
        and _field_values(fields, "root-is-purelib") == ["true"]
        and _field_values(fields, "tag") == ["py3-none-any"]
        and all(v.startswith("setuptools") for v in _field_values(fields, "generator"))
        and len(_field_values(fields, "generator")) <= 1
    )
    return [] if ok else [f"wheel:generated: {member} is not the purelib py3-none-any WHEEL"]


def _record_findings(
    member: str, text: str, digests: dict[str, list[tuple[str, int]]]
) -> list[str]:
    """Bind RECORD rows to the actual wheel members, hashes and sizes."""
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return [f"wheel:generated: {member} is not parseable CSV"]
    findings: list[str] = []
    seen: dict[str, tuple[str, str]] = {}
    for row in rows:
        if not row:
            continue
        if len(row) != 3 or row[0] in seen:
            return [f"wheel:generated: {member} has malformed or duplicate rows"]
        seen[row[0]] = (row[1], row[2])
    if set(seen) != set(digests):
        findings.append(f"wheel:generated: {member} rows diverge from the wheel member set")
    for name, occurrences in digests.items():
        if name not in seen:
            continue
        recorded_hash, recorded_size = seen[name]
        if name == member:
            if recorded_hash or recorded_size:
                findings.append(f"wheel:generated: {member} self-row carries a hash/size")
            continue
        for hexdigest, size in occurrences:
            encoded = base64.urlsafe_b64encode(bytes.fromhex(hexdigest)).rstrip(b"=").decode()
            if recorded_hash != f"sha256={encoded}" or recorded_size != str(size):
                findings.append(f"wheel:generated: {member} row for {name} diverges")
                break
    return findings


def _requires_txt_findings(member: str, text: str, project: dict[str, object]) -> list[str]:
    """Bind egg-info requires.txt sections to the declared extras."""
    sections: dict[str, list[tuple[object, ...]]] = {}
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = _normalize_name(line[1:-1].strip())
            if current in sections:
                return [f"sdist:generated: {member} repeats section {current}"]
            sections[current] = []
            continue
        canonical = _canonical_requirement(line)
        if canonical is None:
            return [f"sdist:generated: {member} carries an unparsable requirement"]
        sections.setdefault(current, []).append(canonical)
    expected: dict[str, list[tuple[object, ...]]] = {}
    base = [_canonical_requirement(r) for r in _string_list(project.get("dependencies"))]
    if base:
        expected[""] = sorted((c for c in base if c is not None), key=repr)
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        for extra, requirements in optional.items():
            # requires.txt lines carry no extra marker; the section is it.
            canonicals = [_canonical_requirement(r) for r in _string_list(requirements)]
            if canonicals:
                expected[_normalize_name(str(extra))] = sorted(
                    (c for c in canonicals if c is not None), key=repr
                )
    actual = {name: sorted(values, key=repr) for name, values in sections.items() if values}
    if actual != expected:
        return [f"sdist:generated: {member} diverges from pyproject.toml dependencies"]
    return []


def _setup_cfg_findings(text: str) -> list[str]:
    """The sdist setup.cfg is the inert [egg_info] stub and nothing else."""
    sections: dict[str, dict[str, str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            if current in sections:
                return ["sdist:generated: setup.cfg repeats a section"]
            sections[current] = {}
            continue
        if current is None or ("=" not in line and ":" not in line):
            return ["sdist:generated: setup.cfg is malformed"]
        separator = "=" if "=" in line else ":"
        name, value = line.split(separator, 1)
        sections[current][name.strip().lower()] = value.strip()
    if sections != {"egg_info": {"tag_build": "", "tag_date": "0"}}:
        return ["sdist:generated: setup.cfg is not the inert [egg_info] stub"]
    return []


def _generated_text(
    label: str, member: str, stream: IO[bytes] | None, declared_size: int
) -> tuple[str | None, str | None]:
    """Bounded UTF-8 text of one generated member, or a finding."""
    if stream is None or declared_size > _GENERATED_LIMIT:
        return None, f"{label}:generated: {member} is unreadable or oversize"
    try:
        raw = stream.read(_GENERATED_LIMIT + 1)
    except _ARCHIVE_ERRORS as error:
        return None, f"{label}:unreadable-member: {member}: {error}"
    if len(raw) > _GENERATED_LIMIT:
        return None, f"{label}:generated: {member} is oversize"
    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, f"{label}:generated: {member} is not valid UTF-8"


def _package_version(source: Path) -> str:
    """Return the source tree's package version."""
    try:
        with (source / "pyproject.toml").open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f"pyproject.toml is unreadable: {error}") from error
    project = data.get("project")
    version = project.get("version") if isinstance(project, dict) else None
    if type(version) is not str or not version:
        raise ValueError("pyproject.toml has no project.version")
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
    try:
        member_digest, member_size = _stream_digest(stream)
    except _ARCHIVE_ERRORS as error:
        return f"{label}:unreadable-member: {name}: {error}"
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
    try:
        version = _package_version(source)
    except ValueError as error:
        return findings + [f"source:pyproject: {error}"]
    project = _project_table(source)
    expected_name = f"{_PACKAGE}-{version}-py3-none-any.whl"
    if wheel.name != expected_name:
        findings.append(f"wheel:filename: {wheel.name} != {expected_name}")
    expected_dist = f"{_PACKAGE}-{version}.dist-info"
    expected = _package_files(source) | {f"{expected_dist}/{name}" for name in _DIST_FILES}
    expected_dirs = {
        "/".join(member.split("/")[:index])
        for member in expected
        for index in range(1, len(member.split("/")))
    }
    try:
        with zipfile.ZipFile(wheel) as archive:
            infos = archive.infolist()
    except _ARCHIVE_ERRORS as error:
        return findings + [f"wheel:unreadable: {wheel.name}: {error}"]
    members: list[str] = []
    seen_dirs: set[str] = set()
    for info in infos:
        name = info.filename
        mode = info.external_attr >> 16
        if mode & 0o7000 or mode & 0o022:
            findings.append(f"wheel:mode: {name}: {oct(mode & 0o7777)}")
        if name.endswith("/"):
            # BH20-28: judge duplicates after slash normalization, so
            # "a/" + "a//" is the duplicate it is.
            normalized = name.rstrip("/")
            if normalized in seen_dirs:
                findings.append(f"wheel:duplicate-directory: {name}")
            seen_dirs.add(normalized)
            if normalized not in expected_dirs:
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
    # foreign bytes behind a genuine first copy. Every regular
    # member is also digest-read (BH20-21: a bad CRC anywhere is a
    # finding, not a pass) and the digests bind RECORD (BH20-4).
    license_member = f"{expected_dist}/licenses/LICENSE"
    bound = _package_files(source) | {license_member}
    digests: dict[str, list[tuple[str, int]]] = {}
    generated: dict[str, list[str]] = {}
    try:
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                name = info.filename
                if name.endswith("/"):
                    continue
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode) or (mode & 0o170000 and not stat.S_ISREG(mode)):
                    continue
                if info.file_size > _MAX_MEMBER_BYTES:
                    findings.append(f"wheel:oversize: {name}")
                    digests.setdefault(name, [])
                    continue
                try:
                    with archive.open(info) as stream:
                        if name in bound:
                            source_file = (
                                source / "LICENSE" if name == license_member else source / name
                            )
                            finding = _content_finding(
                                "wheel", name, stream, info.file_size, source_file
                            )
                            if finding:
                                findings.append(finding)
                            # Re-read for the RECORD digest: the
                            # content check consumed the stream.
                            with archive.open(info) as again:
                                digests.setdefault(name, []).append(_stream_digest(again))
                        elif name.startswith(f"{expected_dist}/"):
                            text, finding = _generated_text("wheel", name, stream, info.file_size)
                            if finding:
                                findings.append(finding)
                            elif text is not None:
                                generated.setdefault(name, []).append(text)
                            with archive.open(info) as again:
                                digests.setdefault(name, []).append(_stream_digest(again))
                        else:
                            digests.setdefault(name, []).append(_stream_digest(stream))
                except _ARCHIVE_ERRORS as error:
                    findings.append(f"wheel:unreadable-member: {name}: {error}")
                    digests.setdefault(name, [])
    except _ARCHIVE_ERRORS as error:
        findings.append(f"wheel:unreadable: {wheel.name}: {error}")
    # Generated-member binding (BH20-4), every occurrence.
    for name, texts in generated.items():
        rest = name[len(expected_dist) + 1 :]
        for text in texts:
            if rest == "METADATA":
                findings += _metadata_findings("wheel", name, text, source, project)
            elif rest == "WHEEL":
                findings += _wheel_file_findings(name, text)
            elif rest == "entry_points.txt":
                findings += _entry_points_findings("wheel", name, text, project)
            elif rest == "top_level.txt":
                if [line.strip() for line in text.splitlines() if line.strip()] != [_PACKAGE]:
                    findings.append(f"wheel:generated: {name} diverges from {_PACKAGE}")
            elif rest == "RECORD":
                findings += _record_findings(name, text, digests)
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
    try:
        version = _package_version(source)
    except ValueError as error:
        return findings + [f"source:pyproject: {error}"]
    project = _project_table(source)
    expected_name = f"{_PACKAGE}-{version}.tar.gz"
    if sdist.name != expected_name:
        findings.append(f"sdist:filename: {sdist.name} != {expected_name}")
    expected_top = f"{_PACKAGE}-{version}"
    expected = set(_ROOT_FILES)
    expected |= _package_files(source)
    expected |= {f"{_PACKAGE}.egg-info/{name}" for name in _EGG_INFO_FILES}
    expected |= _test_modules(source)
    expected |= set(_TEST_FILES)
    try:
        with tarfile.open(sdist, "r:gz") as archive:
            infos = archive.getmembers()
    except _ARCHIVE_ERRORS as error:
        return findings + [f"sdist:unreadable: {sdist.name}: {error}"]
    tops: set[str] = set()
    seen_dirs: set[str] = set()
    relative: list[str] = []
    non_regular: list[tuple[str, str]] = []
    expected_dirs = {
        "/".join(member.split("/")[:index])
        for member in expected
        for index in range(1, len(member.split("/")))
    }
    for info in infos:
        parts = info.name.split("/")
        tops.add(parts[0])
        name = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
        if info.mode & 0o7000 or info.mode & 0o022:
            findings.append(f"sdist:mode: {name}: {oct(info.mode & 0o7777)}")
        if info.isdir():
            # BH20-28: normalized duplicate judgment, as for wheels.
            normalized = info.name.rstrip("/")
            if normalized in seen_dirs:
                findings.append(f"sdist:duplicate-directory: {name}")
            seen_dirs.add(normalized)
            if name.rstrip("/") not in expected_dirs and normalized != expected_top:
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
    # the source tree except generated PKG-INFO/setup.cfg/egg-info,
    # whose content binds to pyproject.toml instead (BH20-4).
    # Hashed streaming, per occurrence; every regular member is
    # digest-read so truncation/CRC damage is a finding (BH20-21).
    generated_members = {"PKG-INFO", "setup.cfg"} | {
        f"{_PACKAGE}.egg-info/{name}" for name in _EGG_INFO_FILES
    }
    generated: dict[str, list[str]] = {}
    try:
        with tarfile.open(sdist, "r:gz") as archive:
            for info in archive.getmembers():
                if not info.isfile():
                    continue
                parts = info.name.split("/")
                member = "/".join(parts[1:]) if len(parts) > 1 else parts[0]
                if info.size > _MAX_MEMBER_BYTES:
                    findings.append(f"sdist:oversize: {member}")
                    continue
                try:
                    stream = archive.extractfile(info)
                    if stream is None:
                        findings.append(f"sdist:unreadable-member: {member}")
                        continue
                    with stream:
                        if member in generated_members and member in expected:
                            text, finding = _generated_text("sdist", member, stream, info.size)
                            if finding:
                                findings.append(finding)
                            elif text is not None:
                                generated.setdefault(member, []).append(text)
                        elif member in seen and member in expected:
                            finding = _content_finding(
                                "sdist", member, stream, info.size, source / member
                            )
                            if finding:
                                findings.append(finding)
                        else:
                            _stream_digest(stream)
                except _ARCHIVE_ERRORS as error:
                    findings.append(f"sdist:unreadable-member: {member}: {error}")
    except _ARCHIVE_ERRORS as error:
        findings.append(f"sdist:unreadable: {sdist.name}: {error}")
    for member, texts in generated.items():
        for text in texts:
            if member in ("PKG-INFO", f"{_PACKAGE}.egg-info/PKG-INFO"):
                findings += _metadata_findings("sdist", member, text, source, project)
            elif member == "setup.cfg":
                findings += _setup_cfg_findings(text)
            elif member == f"{_PACKAGE}.egg-info/entry_points.txt":
                findings += _entry_points_findings("sdist", member, text, project)
            elif member == f"{_PACKAGE}.egg-info/requires.txt":
                findings += _requires_txt_findings(member, text, project)
            elif member == f"{_PACKAGE}.egg-info/top_level.txt":
                if [line.strip() for line in text.splitlines() if line.strip()] != [_PACKAGE]:
                    findings.append(f"sdist:generated: {member} diverges from {_PACKAGE}")
            elif member == f"{_PACKAGE}.egg-info/dependency_links.txt":
                if text.strip():
                    findings.append(f"sdist:generated: {member} is not empty")
            elif member == f"{_PACKAGE}.egg-info/SOURCES.txt":
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                # Bind to the archive's actual member set: an
                # unexpected member is its own finding, and
                # SOURCES.txt must not lie about what shipped.
                if len(lines) != len(set(lines)) or set(lines) != seen - {
                    "PKG-INFO",
                    "setup.cfg",
                }:
                    findings.append(f"sdist:generated: {member} diverges from the sdist member set")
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
