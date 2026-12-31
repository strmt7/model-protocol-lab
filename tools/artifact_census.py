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
import binascii
import csv
import fnmatch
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
from email.utils import formataddr
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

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


# BH23-16: tarfile's pax sparse parsing raises ValueError (not
# TarError) on hostile GNU.sparse.* records; a hostile archive
# must earn a named refusal, never crash the census.
_ARCHIVE_ERRORS = (
    zipfile.BadZipFile,
    tarfile.TarError,
    EOFError,
    OSError,
    RuntimeError,
    ValueError,
    zlib.error,
)
_GENERATED_LIMIT = 16 * 1024 * 1024


def _normalize_name(name: str) -> str:
    """PEP 503 normalized distribution/extra name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _split_marker_literals(marker: str) -> list[tuple[bool, str]] | None:
    """(is_literal, text) segments; None on an unterminated literal.

    PEP 508 literals have no escape mechanism: a literal ends at the
    next matching quote, so the other quote may appear inside it.
    """
    segments: list[tuple[bool, str]] = []
    index = 0
    while index < len(marker):
        char = marker[index]
        if char in ("'", '"'):
            end = marker.find(char, index + 1)
            if end < 0:
                return None
            segments.append((True, marker[index + 1 : end]))
            index = end + 1
        else:
            end = index
            while end < len(marker) and marker[end] not in ("'", '"'):
                end += 1
            segments.append((False, marker[index:end]))
            index = end
    return segments


def _canonical_marker(marker: str) -> str | None:
    """Injective marker canonicalization (BH21-17).

    Only text *outside* string literals is rewritten (whitespace and
    operator spacing, the rewriting setuptools itself performs);
    literal content is preserved byte-for-byte, so ``"a==b"`` and
    ``"a == b"`` can never compare equal. Quote style normalizes to
    double quotes only when the content contains neither quote;
    otherwise the original quoting is part of the canonical form
    (``"a'b"`` vs ``'a"b'`` stay distinct). Semantic equivalents
    outside literals (parenthesization, operand order, ``extra``
    case) remain distinct: fail-closed, as before.
    """
    segments = _split_marker_literals(marker.strip())
    if segments is None:
        return None
    out: list[str] = []
    for is_literal, text in segments:
        if is_literal:
            if '"' not in text:
                out.append(f'"{text}"')
            elif "'" not in text:
                out.append(f"'{text}'")
            else:
                return None  # unquotable content: not a PEP 508 literal
        else:
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r"\s*(===|==|!=|<=|>=|<|>|~=)\s*", r" \1 ", text)
            out.append(text)
    return "".join(out).strip()


def _marker_separator(text: str) -> int:
    """Index of the requirement/marker ``;`` outside literals, or -1."""
    segments = _split_marker_literals(text)
    if segments is None:
        return -1
    offset = 0
    for is_literal, segment in segments:
        if not is_literal and ";" in segment:
            return offset + segment.index(";")
        offset += len(segment) + (2 if is_literal else 0)
    return -1


def _canonical_requirement(text: str, extra: str | None = None) -> tuple[object, ...] | None:
    """Canonical (name, extras, specifiers, marker) or None if unparsable.

    Specifier order is not semantic (setuptools rewrites
    ``torch>=2.6,<3`` as ``torch<3,>=2.6``), so specifiers compare
    as a sorted set; name/extras compare PEP 503-normalized.
    """
    separator = _marker_separator(text)
    requirement, marker = (text, "") if separator < 0 else (text[:separator], text[separator + 1 :])
    match = re.fullmatch(
        r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
        r"\s*(?:\[([^\]]*)\])?\s*(.*?)\s*",
        requirement,
    )
    if match is None:
        return None
    name, extras_text, spec_text = match.group(1), match.group(2) or "", match.group(3)
    if match.group(2) is not None:
        # PEP 508 extras grammar: no empty items (``alpha[hf,,serve]``,
        # ``alpha[hf,]``, ``alpha[]`` are spellings packaging rejects;
        # dropping empty items canonicalized them into equality with a
        # declared requirement no installer parses -- B22-5).
        items = [item.strip() for item in extras_text.split(",")]
        if any(
            re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", item) is None
            for item in items
        ):
            return None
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
    canonical_marker = _canonical_marker(marker) if marker.strip() else ""
    if canonical_marker is None:
        return None
    marker_text = canonical_marker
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


def _string_list(value: object) -> list[str] | None:
    """The value as a list of strings, [] absent, None malformed.

    BH24-20: a present-but-malformed declaration (a bare string, a
    list carrying an int) must refuse, never collapse to the empty
    declaration an artifact missing the field would census clean
    against.
    """
    if value is None:
        return []
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    return None


def _expected_requires(project: dict[str, object]) -> list[tuple[object, ...]] | None:
    """Canonical Requires-Dist multiset the project declares."""
    expected: list[tuple[object, ...]] = []
    dependencies = _string_list(project.get("dependencies"))
    if dependencies is None:
        return None
    for requirement in dependencies:
        canonical = _canonical_requirement(requirement)
        if canonical is None:
            return None
        expected.append(canonical)
    optional = project.get("optional-dependencies")
    if optional is not None and not isinstance(optional, dict):
        return None
    if isinstance(optional, dict):
        # BH25-26: extras differing only by case/separator
        # normalize to one Provides-Extra; the duplicate
        # declaration is refused, not double-bound.
        normalized = [_normalize_name(str(extra)) for extra in optional]
        if len(normalized) != len(set(normalized)):
            return None
        for extra, requirements in optional.items():
            declared = _string_list(requirements)
            if declared is None:
                return None
            for requirement in declared:
                canonical = _canonical_requirement(requirement, str(extra))
                if canonical is None:
                    return None
                expected.append(canonical)
    # BH25-26: a duplicated dependency declaration binds to a
    # duplicated Requires-Dist; refuse the declaration shape.
    if len({repr(item) for item in expected}) != len(expected):
        return None
    return sorted(expected, key=repr)


def _expected_entry_points(
    project: dict[str, object],
) -> dict[str, dict[str, str]] | None:
    """Entry-point sections the project declares, empty ones kept.

    A declared-but-empty group is expected exactly as declared; an
    undeclared empty section (``[evil]``) is a divergence, not
    dropped before comparison (B22-5). BH24-20: a malformed table
    or non-string target is None (refuse), never ``str()``-bound
    into the expected entry points.
    """
    sections: dict[str, dict[str, str]] = {}

    def table_values(table: object) -> dict[str, str] | None:
        if not isinstance(table, dict):
            return None
        values: dict[str, str] = {}
        for name, target in table.items():
            # BH25-26: an empty name/target binds literally to an
            # empty entry point no backend emits; refuse.
            if not isinstance(target, str) or not str(name).strip() or not target.strip():
                return None
            values[str(name)] = _entry_value(target)
        return values

    for key, section in (("scripts", "console_scripts"), ("gui-scripts", "gui_scripts")):
        table = project.get(key)
        if table is None:
            continue
        values = table_values(table)
        if values is None or section in sections:
            return None
        sections[section] = values
    groups = project.get("entry-points")
    if groups is not None and not isinstance(groups, dict):
        return None
    if isinstance(groups, dict):
        for group, table in groups.items():
            values = table_values(table)
            # BH25-26: a [project.entry-points] group colliding
            # with scripts/gui-scripts (or a repeated group)
            # overwrote the earlier section, silently dropping
            # the declared scripts from the census.
            if values is None or str(group) in sections or not str(group).strip():
                return None
            sections[str(group)] = values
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
    if "\r" in text.replace("\r\n", ""):
        return None  # bare CR: not a header line ending any parser agrees on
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
        # RFC 5322 field name: printable ASCII except colon, no
        # whitespace. "Requires-Dist : evil" and control characters
        # are malformed, never a respelling of a bound field.
        if re.fullmatch(r"[!-9;-~]+", key) is None:
            return None
        if any(ord(char) < 0x20 and char != "\t" for char in value):
            return None
        fields.append((key.lower(), value.strip()))
    return fields, body


def _field_values(fields: list[tuple[str, str]], key: str) -> list[str]:
    """All values of one header field, in order."""
    return [value for name, value in fields if name == key]


# Headers setuptools generates from [project] (measured against the
# pinned backend; see design). Anything else -- Author spoofed past
# the declared maintainers, Home-page, Provides-Dist, X-* -- is a
# finding naming the header (BH21-8). The set is derived per project
# below: a header is allowed only when the declaration that generates
# it is present, and its value is bound to that declaration.
_METADATA_VERSION = "2.4"  # what the pinned setuptools emits
_DEFAULT_LICENSE_PATTERNS = ("LICEN[CS]E*", "COPYING*", "NOTICE*", "AUTHORS*")
_README_CONTENT_TYPES = {
    ".md": "text/markdown",
    ".rst": "text/x-rst",
    ".txt": "text/plain",
}


def _people_values(project: dict[str, object], key: str) -> tuple[list[str], list[str]] | None:
    """(name-only, email) header values for authors/maintainers.

    Setuptools' measured format: entries with an email go to the
    ``-email`` header (``Name <email>`` via formataddr, bare email
    otherwise), joined ", "; name-only entries go to the plain
    header, joined ", ". An entry with both appears only in the
    ``-email`` header. None when the declaration is malformed.
    """
    entries = project.get(key)
    if entries is None:
        return [], []
    if not isinstance(entries, list):
        return None
    names: list[str] = []
    emails: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or not set(entry) <= {"name", "email"} or not entry:
            return None
        name, email = entry.get("name"), entry.get("email")
        if name is not None and not isinstance(name, str):
            return None
        if email is not None and not isinstance(email, str):
            return None
        # BH25-26: a comma/angle bracket in a name or email makes
        # the joined header parse as a different people list.
        if name is not None and any(char in name for char in ",<>\n\r"):
            return None
        if email is not None and any(char in email for char in ",<> \t\n\r"):
            return None
        if email:
            emails.append(formataddr((name or "", email)))
        elif name:
            names.append(name)
        else:
            return None
    return ([", ".join(names)] if names else []), ([", ".join(emails)] if emails else [])


def _license_files(source: Path, project: dict[str, object]) -> list[str] | None:
    """License files the backend ships, or None if undeclared-shape.

    Declared ``license-files`` globs match segment-wise (``*`` does
    not cross ``/``); absent the declaration, setuptools' default
    root patterns apply. Either way the set is recomputed from the
    source tree, so a ``License-File: ../../etc/passwd`` header
    names a file that was never shipped and diverges.
    """
    patterns = project.get("license-files")
    if patterns is None:
        patterns = list(_DEFAULT_LICENSE_PATTERNS)
    if not isinstance(patterns, list) or not all(isinstance(item, str) for item in patterns):
        return None
    matched: set[str] = set()
    for current, dirs, files in os.walk(source):
        dirs[:] = [name for name in dirs if not excluded(name, at_root=False, directory=True)]
        for name in files:
            relative = (Path(current) / name).relative_to(source).as_posix()
            for pattern in patterns:
                parts, wanted = relative.split("/"), pattern.split("/")
                if len(parts) == len(wanted) and all(
                    fnmatch.fnmatchcase(part, glob)
                    for part, glob in zip(parts, wanted, strict=True)
                ):
                    matched.add(relative)
    return sorted(matched)


def _expected_license_members(
    source: Path, project: dict[str, object], expected_dist: str
) -> dict[str, str] | None:
    """Wheel ``licenses/<relpath>`` members -> source relpath, or None.

    Derived from the same ``_license_files`` set that binds the
    ``License-File`` headers (BH22-22): setuptools ships each matched
    file at ``<dist-info>/licenses/<relpath>`` (measured: a root
    ``NOTICE`` and a nested ``licenses/LICENSE-OTHER`` both preserve
    their relative path). None when the license-file declaration is
    malformed shape -- the caller refuses rather than guessing a
    hardcoded ``licenses/LICENSE``.
    """
    license_files = _license_files(source, project)
    if license_files is None:
        return None
    return {f"{expected_dist}/licenses/{rel}": rel for rel in license_files}


def _metadata_findings(
    label: str, member: str, text: str, source: Path, project: dict[str, object]
) -> list[str]:
    """Bind one METADATA/PKG-INFO member to the project declaration.

    Positive binding (BH21-8): the expected header multiset is
    derived from [project] and the source tree; every header present
    must be expected (unknown headers are named), and every expected
    header's values must equal the declaration's.
    """
    parsed = _parse_header(text)
    if parsed is None:
        return [f"{label}:generated: {member} header is malformed"]
    fields, body = parsed
    findings: list[str] = []

    def refuse(what: str) -> None:
        findings.append(f"{label}:generated: {member} {what} diverges from pyproject.toml")

    expected: dict[str, list[str] | None] = {}

    def bind(key: str, values: list[str] | None) -> None:
        expected[key] = values
        if values is None or sorted(_field_values(fields, key)) != sorted(values):
            refuse(key)

    bind("metadata-version", [_METADATA_VERSION])
    name = project.get("name")
    bind("name", [name] if isinstance(name, str) else None)
    # Name compares PEP 503-normalized below; undo the exact bind.
    if isinstance(name, str):
        findings = [f for f in findings if " name diverges" not in f]
        names = _field_values(fields, "name")
        if len(names) != 1 or _normalize_name(names[0]) != _normalize_name(name):
            refuse("name")
    version = project.get("version")
    bind("version", [version] if isinstance(version, str) else None)
    dynamic_declared = project.get("dynamic")
    if dynamic_declared:
        # A dynamic field is filled by backend code census cannot
        # recompute; refuse the declaration shape, fail-closed.
        refuse("dynamic (project declares dynamic fields census cannot bind)")
    for key, plain, email_key in (
        ("authors", "author", "author-email"),
        ("maintainers", "maintainer", "maintainer-email"),
    ):
        people = _people_values(project, key)
        if people is None:
            bind(plain, None)
            bind(email_key, None)
        else:
            bind(plain, people[0])
            bind(email_key, people[1])
    description = project.get("description")
    bind(
        "summary",
        # BH25-26: an empty description binds to an empty
        # Summary header; refuse the declaration shape.
        [description]
        if isinstance(description, str) and description.strip()
        else []
        if description is None
        else None,
    )
    license_declared = project.get("license")
    if isinstance(license_declared, str):
        # BH25-26: a string license is an SPDX expression
        # (PEP 639); a non-SPDX string bound literally to
        # License-Expression. The identifier table lives with
        # the SBOM derivation; import it lazily (this module is
        # also runnable standalone from tools/).
        _spdx_check = None
        for _module_name in ("tools.artifact_manifest", "artifact_manifest"):
            try:
                import importlib

                _spdx_check = importlib.import_module(_module_name)._is_spdx_expression
                break
            except ImportError:
                continue
        spdx = _spdx_check is not None and _spdx_check(license_declared)
        bind("license-expression", [license_declared] if spdx else None)
        bind("license", [] if spdx else None)
    elif license_declared is None:
        bind("license-expression", [])
        bind("license", [])
    else:
        # Table form folds file content into License:; not a shape
        # this project declares, refused rather than half-bound.
        bind("license-expression", None)
        bind("license", None)
    license_files = _license_files(source, project)
    bind("license-file", license_files)
    bind("dynamic", ["license-file"] if license_files else [])
    urls = project.get("urls")
    bind(
        "project-url",
        # BH25-26: a comma-bearing or empty url label makes the
        # Project-URL header parse at the wrong comma.
        [f"{key}, {value}" for key, value in urls.items()]
        if isinstance(urls, dict)
        and all(isinstance(v, str) and v.strip() for v in urls.values())
        and all(str(key).strip() and "," not in str(key) for key in urls)
        else []
        if urls is None
        else None,
    )
    keywords = _string_list(project.get("keywords"))
    if keywords is not None and (
        any(not keyword.strip() or "," in keyword for keyword in keywords)
        or len(set(keywords)) != len(keywords)
    ):
        keywords = None  # BH25-26: empty/duplicate/comma keyword
    bind(
        "keywords",
        [",".join(keywords)] if keywords else [] if keywords is not None else None,
    )
    classifiers = _string_list(project.get("classifiers"))
    if classifiers is not None and (
        any(not classifier.strip() for classifier in classifiers)
        or len(set(classifiers)) != len(classifiers)
    ):
        classifiers = None  # BH25-26: empty/duplicate classifier
    bind("classifier", classifiers)
    requires_python = project.get("requires-python")
    actual_python = _field_values(fields, "requires-python")
    expected["requires-python"] = actual_python  # value-bound just below
    if isinstance(requires_python, str):
        if len(actual_python) != 1 or _canonical_specifiers(
            actual_python[0]
        ) != _canonical_specifiers(requires_python):
            refuse("requires-python")
    elif requires_python is not None or actual_python:
        # BH24-20: a non-string declaration refuses even when the
        # artifact carries no Requires-Python to diverge from it.
        refuse("requires-python")
    readme = project.get("readme")
    readme_name = readme if isinstance(readme, str) else None
    readme_text: str | None = None
    content_type: str | None = None
    # BH24-20: the readme declaration is a string path or a table
    # with exactly one of file/text, an optional content-type, and
    # no other keys; anything else refuses instead of collapsing
    # to no-readme.
    readme_malformed = readme is not None and not isinstance(readme, (str, dict))
    if isinstance(readme, dict):
        if (
            not set(readme) <= {"file", "text", "content-type"}
            or ("file" in readme) == ("text" in readme)
            or not all(isinstance(value, str) for value in readme.values())
        ):
            readme_malformed = True
        else:
            file_value = readme.get("file")
            text_value = readme.get("text")
            type_value = readme.get("content-type")
            readme_name = file_value if isinstance(file_value, str) else None
            readme_text = text_value if isinstance(text_value, str) else None
            content_type = type_value if isinstance(type_value, str) else None
    # BH25-26: the readme path must stay inside the source tree;
    # an absolute or traversing path made the census read (and
    # bind the artifact body to) a file outside the source.
    if readme_name is not None and (
        not readme_name.strip()
        or Path(readme_name).is_absolute()
        or ".." in Path(readme_name).parts
        or "\\" in readme_name
    ):
        readme_malformed = True
        readme_name = None
    if readme_name and content_type is None:
        content_type = _README_CONTENT_TYPES.get(Path(readme_name).suffix.lower())
    bind(
        "description-content-type",
        None if readme_malformed else [content_type] if content_type else [],
    )
    optional = project.get("optional-dependencies")
    expected_extras = (
        sorted(_normalize_name(str(extra)) for extra in optional)
        if isinstance(optional, dict)
        else []
        if optional is None
        else None
    )
    if expected_extras is not None and len(set(expected_extras)) != len(expected_extras):
        expected_extras = None  # BH25-26: duplicate normalized extra
    bind("provides-extra", expected_extras)
    expected_requires = _expected_requires(project)
    actual_requires = [_canonical_requirement(v) for v in _field_values(fields, "requires-dist")]
    expected["requires-dist"] = _field_values(fields, "requires-dist")
    if (
        expected_requires is None
        or None in actual_requires
        or sorted(actual_requires, key=repr) != expected_requires
    ):
        refuse("requires-dist")
    for key in sorted({key for key, _value in fields} - set(expected)):
        findings.append(
            f"{label}:generated: {member} carries undeclared header {key!r} "
            "with no pyproject.toml declaration generating it"
        )
    if readme_name:
        try:
            resolved = (source / readme_name).resolve()
            if not resolved.is_relative_to(source.resolve()):
                raise OSError("readme escapes the source tree")
            expected_body = resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            expected_body = None
        if expected_body is None or body != expected_body:
            refuse("description body")
    elif readme_text is not None:
        if body != readme_text:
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
    expected_sections = _expected_entry_points(project)
    if expected_sections is None or sections != expected_sections:
        return [f"{label}:generated: {member} diverges from pyproject.toml scripts"]
    return []


def _expected_generator(source: Path) -> str | None:
    """``setuptools (X)`` from the build-system pin, or None unpinned."""
    try:
        with (source / "pyproject.toml").open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    build_system = data.get("build-system")
    requires = build_system.get("requires") if isinstance(build_system, dict) else None
    for requirement in _string_list(requires) or []:
        match = re.fullmatch(r"setuptools==([0-9][0-9A-Za-z.!+*-]*)", requirement.strip())
        if match:
            return f"setuptools ({match.group(1)})"
    return None


def _wheel_file_findings(member: str, text: str, source: Path) -> list[str]:
    """Bind the WHEEL member: purelib py3-none-any, pinned generator.

    Exact key set, each once (a missing Generator is a divergence,
    not an omission); the generator names the exact setuptools the
    build-system pin declares, so ``setuptools-evil`` and a silent
    backend swap both refuse by name.
    """
    parsed = _parse_header(text)
    if parsed is None:
        return [f"wheel:generated: {member} header is malformed"]
    fields, body = parsed
    expected_generator = _expected_generator(source)
    generators = _field_values(fields, "generator")
    generator_ok = (
        generators == [expected_generator]
        if expected_generator is not None
        else len(generators) == 1
        and re.fullmatch(r"setuptools \([0-9]+\.[0-9]+\.[0-9]+\)", generators[0]) is not None
    )
    ok = (
        not body.strip()
        and sorted(key for key, _value in fields)
        == ["generator", "root-is-purelib", "tag", "wheel-version"]
        and _field_values(fields, "wheel-version") == ["1.0"]
        and _field_values(fields, "root-is-purelib") == ["true"]
        and _field_values(fields, "tag") == ["py3-none-any"]
        and generator_ok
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
    declared = _string_list(project.get("dependencies"))
    if declared is None:
        return [f"sdist:generated: {member} diverges from pyproject.toml dependencies"]
    base = [_canonical_requirement(r) for r in declared]
    if base:
        expected[""] = sorted((c for c in base if c is not None), key=repr)
    optional = project.get("optional-dependencies")
    if optional is not None and not isinstance(optional, dict):
        return [f"sdist:generated: {member} diverges from pyproject.toml dependencies"]
    if isinstance(optional, dict):
        for extra, requirements in optional.items():
            # requires.txt lines carry no extra marker; the section is it.
            extra_declared = _string_list(requirements)
            if extra_declared is None:
                return [f"sdist:generated: {member} diverges from pyproject.toml dependencies"]
            canonicals = [_canonical_requirement(r) for r in extra_declared]
            expected[_normalize_name(str(extra))] = sorted(
                (c for c in canonicals if c is not None), key=repr
            )
    actual = {name: sorted(values, key=repr) for name, values in sections.items()}
    if not actual.get(""):
        actual.pop("", None)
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
        key = name.strip().lower()
        if key in sections[current]:
            # configparser/setuptools refuse duplicates; census must
            # not dict-overwrite its way to the inert stub (BH21-7).
            return ["sdist:generated: setup.cfg repeats a key"]
        sections[current][key] = value.strip()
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


def _deflate_is_canonical(payload: bytes, plain: bytes) -> bool:
    """True when payload is zlib's own encoding of plain (BH24-18).

    Any compression level the producer could have chosen counts;
    a hand-padded stream (empty stored blocks, split blocks)
    matches none of them.
    """
    for level in (6, 9, 1, 0, 2, 3, 4, 5, 7, 8):
        compressor = zlib.compressobj(level, zlib.DEFLATED, -15)
        if compressor.compress(plain) + compressor.flush() == payload:
            return True
    return False


def _wheel_container_findings(wheel: Path) -> list[str]:
    """Refuse zip polyglots and reconcile local headers with the CD.

    Census reads the central directory; pip/zipfile tolerate a
    prepended stub, a comment, appended garbage, a hidden local
    file the CD never names, padding gaps, and lying EOCD disk /
    entry-count fields (BH21-6, BH22-21). The censused file must be
    exactly one zip archive: the EOCD is the last 22 bytes with an
    empty comment and single-disk fields, the central directory
    tiles ``[cd_offset, eocd_offset)`` with exactly the EOCD entry
    count, and the local headers tile ``[0, cd_offset)`` exactly,
    each matching its central entry (name bytes, method, flags,
    CRC, compressed/uncompressed sizes; a data descriptor, when
    flag bit 3 is set, must carry the central values). No zip64
    records or zip64 extra fields, no encryption flags.
    """
    try:
        size = wheel.stat().st_size
        # Refuse before reading: a container larger than the member
        # ceiling aggregate is never materialised to be parsed.
        if size > _MAX_MEMBER_BYTES * 4:
            return [f"wheel:container: {wheel.name} exceeds the container ceiling"]
        data = wheel.read_bytes()
    except OSError as error:
        return [f"wheel:unreadable: {wheel.name}: {error}"]
    findings: list[str] = []

    def refuse(what: str) -> None:
        findings.append(f"wheel:container: {wheel.name} {what}")

    if size < 22 or data[-22:-18] != b"PK\x05\x06":
        refuse("does not end with an end-of-central-directory record")
        return findings
    eocd_offset = size - 22
    record = data[eocd_offset:]
    disk = int.from_bytes(record[4:6], "little")
    cd_disk = int.from_bytes(record[6:8], "little")
    entries_disk = int.from_bytes(record[8:10], "little")
    entries_total = int.from_bytes(record[10:12], "little")
    cd_size = int.from_bytes(record[12:16], "little")
    cd_offset = int.from_bytes(record[16:20], "little")
    comment_length = int.from_bytes(record[20:22], "little")
    if comment_length:
        refuse("carries a zip comment")
    if disk or cd_disk:
        refuse("claims a multi-disk archive")
    if entries_disk != entries_total:
        refuse("EOCD entry counts disagree between disk and total")
    if cd_offset + cd_size != eocd_offset:
        refuse(
            "central directory does not end at the "
            "end-of-central-directory record (prepended or appended data)"
        )
        return findings
    if b"PK\x06\x06" in data[cd_offset:] or b"PK\x06\x07" in data[cd_offset:]:
        refuse("carries zip64 records")
    # Parse the central directory exactly.
    central: list[dict[str, Any]] = []
    offset = cd_offset
    while offset < eocd_offset:
        if offset + 46 > eocd_offset or data[offset : offset + 4] != b"PK\x01\x02":
            refuse("central directory does not tile to the EOCD record")
            return findings
        version_made = int.from_bytes(data[offset + 4 : offset + 6], "little")
        version_needed = int.from_bytes(data[offset + 6 : offset + 8], "little")
        flags = int.from_bytes(data[offset + 8 : offset + 10], "little")
        method = int.from_bytes(data[offset + 10 : offset + 12], "little")
        dos_time = int.from_bytes(data[offset + 12 : offset + 14], "little")
        dos_date = int.from_bytes(data[offset + 14 : offset + 16], "little")
        crc = int.from_bytes(data[offset + 16 : offset + 20], "little")
        comp = int.from_bytes(data[offset + 20 : offset + 24], "little")
        uncomp = int.from_bytes(data[offset + 24 : offset + 28], "little")
        name_len = int.from_bytes(data[offset + 28 : offset + 30], "little")
        extra_len = int.from_bytes(data[offset + 30 : offset + 32], "little")
        comment_len = int.from_bytes(data[offset + 32 : offset + 34], "little")
        disk_start = int.from_bytes(data[offset + 34 : offset + 36], "little")
        internal_attr = int.from_bytes(data[offset + 36 : offset + 38], "little")
        external_attr = int.from_bytes(data[offset + 38 : offset + 42], "little")
        local_offset = int.from_bytes(data[offset + 42 : offset + 46], "little")
        end = offset + 46 + name_len + extra_len + comment_len
        if end > eocd_offset:
            refuse("central directory entry overruns the EOCD record")
            return findings
        name = data[offset + 46 : offset + 46 + name_len]
        extra = data[offset + 46 + name_len : offset + 46 + name_len + extra_len]
        if disk_start:
            refuse("central entry claims a non-zero start disk")
        # BH23-25: bytes outside member content are bound too.
        # Per-file comments and extra fields are payload channels
        # the producer never writes; version/internal/DOS fields
        # must carry producer shapes, not arbitrary payload.
        if comment_len:
            refuse(f"central entry for {name!r} carries a per-file comment")
        if extra_len:
            refuse(f"central entry for {name!r} carries an extra field")
        if version_made >> 8 not in (0, 3) or version_made & 0xFF != 20:
            refuse(f"central entry for {name!r} carries a non-producer version-made-by")
        if version_needed != 20:
            refuse(f"central entry for {name!r} carries a non-producer version-needed")
        if internal_attr:
            refuse(f"central entry for {name!r} carries internal attributes")
        if external_attr & 0xFF not in (0, 0x20):
            refuse(f"central entry for {name!r} carries DOS attribute payload")
        if not _dos_datetime_valid(dos_time, dos_date):
            refuse(f"central entry for {name!r} carries an invalid DOS datetime")
        if method not in (0, 8):
            refuse(f"central entry for {name!r} carries unsupported method {method}")
        if 0xFFFFFFFF in (comp, uncomp, local_offset) or _zip_extra_has_zip64(extra):
            refuse("carries zip64 sizes or extra fields")
        if flags & 0x0001:
            refuse("carries an encrypted member")
        if flags & ~0x0808:  # only data-descriptor + UTF-8 name bits
            refuse(f"carries unsupported general-purpose flags {flags:#x}")
        central.append(
            {
                "name": name,
                "flags": flags,
                "method": method,
                "crc": crc,
                "comp": comp,
                "uncomp": uncomp,
                "local_offset": local_offset,
                "dos_time": dos_time,
                "dos_date": dos_date,
                "version_needed": version_needed,
            }
        )
        offset = end
    if len(central) != entries_total:
        refuse(f"EOCD entry count {entries_total} != central directory count {len(central)}")
    # Walk local headers: they must tile [0, cd_offset) exactly and
    # reconcile one-to-one with the central entries by offset.
    by_offset = {int(entry["local_offset"]): entry for entry in central}
    if len(by_offset) != len(central):
        refuse("central entries share a local-header offset")
    offset = 0
    seen_offsets: set[int] = set()
    local_order: list[int] = []
    while offset < cd_offset:
        if offset + 30 > cd_offset or data[offset : offset + 4] != b"PK\x03\x04":
            refuse("local-header region does not tile to the central directory")
            return findings
        version_needed = int.from_bytes(data[offset + 4 : offset + 6], "little")
        flags = int.from_bytes(data[offset + 6 : offset + 8], "little")
        method = int.from_bytes(data[offset + 8 : offset + 10], "little")
        dos_time = int.from_bytes(data[offset + 10 : offset + 12], "little")
        dos_date = int.from_bytes(data[offset + 12 : offset + 14], "little")
        crc = int.from_bytes(data[offset + 14 : offset + 18], "little")
        comp = int.from_bytes(data[offset + 18 : offset + 22], "little")
        uncomp = int.from_bytes(data[offset + 22 : offset + 26], "little")
        name_len = int.from_bytes(data[offset + 26 : offset + 28], "little")
        extra_len = int.from_bytes(data[offset + 28 : offset + 30], "little")
        header_end = offset + 30 + name_len + extra_len
        if header_end > cd_offset:
            refuse("local header overruns the central directory")
            return findings
        name = data[offset + 30 : offset + 30 + name_len]
        extra = data[offset + 30 + name_len : header_end]
        entry = by_offset.get(offset)
        if entry is None:
            refuse(f"local file {name!r} at {offset} is not in the central directory")
            return findings
        seen_offsets.add(offset)
        local_order.append(offset)
        if _zip_extra_has_zip64(extra):
            refuse("carries zip64 extra fields")
        if extra_len:
            refuse(f"local header for {name!r} carries an extra field")
        if (
            name != entry["name"]
            or method != entry["method"]
            or flags != entry["flags"]
            or dos_time != entry["dos_time"]
            or dos_date != entry["dos_date"]
            or version_needed != entry["version_needed"]
        ):
            refuse(f"local header for {name!r} diverges from its central entry")
        # BH23-25: the compressed stream must be exactly one
        # deflate stream (no trailing garbage inside the declared
        # compressed size) decompressing to the central CRC/size.
        entry_uncomp = int(entry["uncomp"])
        if entry_uncomp > _MAX_MEMBER_BYTES:
            refuse(f"member {name!r} exceeds the member ceiling")
        elif method == 8:
            payload = data[header_end : header_end + int(entry["comp"])]
            decompressor = zlib.decompressobj(-15)
            try:
                plain = decompressor.decompress(payload, entry_uncomp + 1)
                plain += decompressor.flush()
            except zlib.error:
                plain = b""
                refuse(f"member {name!r} deflate stream does not decode")
            else:
                if (
                    not decompressor.eof
                    or decompressor.unused_data
                    or len(plain) != entry_uncomp
                    or binascii.crc32(plain) & 0xFFFFFFFF != int(entry["crc"])
                ):
                    refuse(
                        f"member {name!r} deflate stream carries trailing "
                        "garbage or diverges from its central entry"
                    )
                elif not _deflate_is_canonical(payload, plain):
                    # BH24-18: the encoding itself is bound -- empty
                    # stored blocks padding the stream are a payload
                    # channel no producer writes.
                    refuse(f"member {name!r} deflate encoding is not canonical")
        elif method == 0:
            payload = data[header_end : header_end + int(entry["comp"])]
            # BH24-18: a stored member's compressed size IS its
            # uncompressed size; a central uncomp lie is refused
            # even when the CRC matches the stored bytes.
            if int(entry["comp"]) != entry_uncomp:
                refuse(f"member {name!r} stored size diverges from its central entry")
            if binascii.crc32(payload) & 0xFFFFFFFF != int(entry["crc"]):
                refuse(f"member {name!r} stored data diverges from its central CRC")
        entry_comp = int(entry["comp"])
        if flags & 0x0008:
            # Data descriptor: local CRC/sizes may be zero; the
            # descriptor after the data must carry central values.
            if (crc, comp, uncomp) not in ((0, 0, 0), (entry["crc"], entry_comp, entry["uncomp"])):
                refuse(f"local header for {name!r} diverges from its central entry")
            data_end = header_end + entry_comp
            descriptor = data[data_end : data_end + 16]
            if descriptor[:4] == b"PK\x07\x08":
                values = descriptor[4:16]
                descriptor_len = 16
            else:
                values = descriptor[:12]
                descriptor_len = 12
            expected = (
                int(entry["crc"]).to_bytes(4, "little")
                + entry_comp.to_bytes(4, "little")
                + int(entry["uncomp"]).to_bytes(4, "little")
            )
            if values != expected:
                refuse(f"data descriptor for {name!r} diverges from its central entry")
            offset = data_end + descriptor_len
        else:
            if (crc, comp, uncomp) != (entry["crc"], entry_comp, entry["uncomp"]):
                refuse(f"local header for {name!r} diverges from its central entry")
            offset = header_end + entry_comp
        if offset > cd_offset:
            refuse("local file data overruns the central directory")
            return findings
    if offset != cd_offset or seen_offsets != set(by_offset):
        refuse("local headers do not reconcile with the central directory")
    # BH24-18: the producer writes the central directory in local
    # order; a permuted directory is an unbound encoding choice.
    if local_order != [int(entry["local_offset"]) for entry in central]:
        refuse("central directory order diverges from local header order")
    return findings


def _dos_datetime_valid(dos_time: int, dos_date: int) -> bool:
    """True for a real DOS date/time (1980-2107, BH23-25).

    BH24-18: the day must exist in its month/year -- Feb-31 and
    Apr-31 are payload spellings, not dates.
    """
    seconds = (dos_time & 0x1F) * 2
    minutes = (dos_time >> 5) & 0x3F
    hours = (dos_time >> 11) & 0x1F
    day = dos_date & 0x1F
    month = (dos_date >> 5) & 0x0F
    year = 1980 + ((dos_date >> 9) & 0x7F)
    if not (seconds < 60 and minutes < 60 and hours < 24 and 1 <= month <= 12):
        return False
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days = (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    return 1 <= day <= days[month - 1]


def _zip_extra_has_zip64(extra: bytes) -> bool:
    """True when a zip extra field carries the zip64 block (0x0001)."""
    offset = 0
    while offset + 4 <= len(extra):
        tag = int.from_bytes(extra[offset : offset + 2], "little")
        length = int.from_bytes(extra[offset + 2 : offset + 4], "little")
        if tag == 0x0001:
            return True
        offset += 4 + length
    return offset != len(extra)


_PAX_ALLOWED_KEYS = frozenset(
    {
        "path",
        "linkpath",
        "size",
        "mtime",
        "atime",
        "ctime",
        "uid",
        "gid",
        "uname",
        "gname",
        "hdrcharset",
    }
)


def _tar_field_clean(field: bytes) -> bool:
    """NUL-padded printable field: no payload after the terminator."""
    head, separator, tail = field.partition(b"\0")
    if separator and any(tail):
        return False
    return all(0x20 <= byte != 0x7F for byte in head)


def _tar_numeric(field: bytes) -> int | None:
    """Canonical octal numeric field, or None (BH23-25).

    Base-256 (high-bit) encodings and junk after the terminator
    are payload channels the producer never writes for the member
    sizes/ids/times an sdist carries.
    """
    if not field or field[0] & 0x80:
        return None
    # BH25-24: the producer spelling is exact -- zero-padded
    # octal filling the field, one NUL terminator, or the
    # all-NUL device field. Space spellings (including the
    # all-spaces uid that read as 0) are a free spelling channel.
    if not any(field):
        return 0  # producer writes all-NUL device fields
    if not field.endswith(b"\0") or any(byte not in b"01234567" for byte in field[:-1]):
        return None
    return int(field[:-1], 8)


def _pax_records(data: bytes) -> tuple[dict[str, str] | None, str | None]:
    """(records, problem) for one pax header's data (BH23-25/24-18).

    A pax global/per-member header is a payload channel up to the
    member ceiling (comment, SCHILY.xattr, GNU.sparse.*); only the
    keys tarfile's pax writer emits for a regular sdist member
    are admitted, each once -- and BH24-18 binds the VALUES too:
    a 4,000-byte uname, a digit-payload atime, a nan mtime or a
    non-BINARY hdrcharset are payload, not producer metadata.
    """
    offset = 0
    seen: set[str] = set()
    records: dict[str, str] = {}
    while offset < len(data):
        space = data.find(b" ", offset)
        if space < 0:
            return None, "tar pax header record is malformed"
        try:
            length = int(data[offset:space])
        except ValueError:
            return None, "tar pax header record is malformed"
        # BH25-24: the record-length spelling is canonical
        # decimal; ``015``/``+15`` parse through int() but are
        # not producer bytes.
        if data[offset:space] != str(length).encode():
            return None, "tar pax header record length is not canonical"
        record = data[offset : offset + length]
        if length < space - offset + 2 or len(record) != length or not record.endswith(b"\n"):
            return None, "tar pax header record is malformed"
        key, separator, value = record[space - offset + 1 : -1].partition(b"=")
        if not separator:
            return None, "tar pax header record is malformed"
        try:
            key_text = key.decode("ascii")
            value_text = value.decode("utf-8")
        except UnicodeDecodeError:
            return None, "tar pax header record is not utf-8"
        if key_text not in _PAX_ALLOWED_KEYS:
            return None, f"tar pax header carries non-producer key {key_text!r}"
        if key_text in seen:
            return None, f"tar pax header repeats key {key_text!r}"
        seen.add(key_text)
        problem = _pax_value_problem(key_text, value_text)
        if problem is not None:
            return None, problem
        records[key_text] = value_text
        offset += length
    return records, None


def _pax_value_problem(key: str, value: str) -> str | None:
    """Value-shape bound for one admitted pax key (BH24-18)."""
    if key in ("uname", "gname"):
        # tarfile only pax-encodes names that overflow the 32-byte
        # ustar field or are non-ASCII; 64 chars bounds the channel
        # to a plausible account name.
        if not value or len(value) > 64 or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
            return f"tar pax header {key} value is not producer-shaped"
    elif key == "hdrcharset":
        if value != "BINARY":
            return "tar pax header hdrcharset is not BINARY"
    elif key in ("size", "uid", "gid"):
        if re.fullmatch(r"0|[1-9][0-9]{0,9}", value) is None:
            return f"tar pax header {key} is not numeric"
        ceiling = _MAX_MEMBER_BYTES if key == "size" else 2**31 - 1
        if int(value) > ceiling:
            return f"tar pax header {key} exceeds its ceiling"
    elif key in ("mtime", "atime", "ctime"):
        # Canonical decimal epoch, finite and in range: nan/inf/
        # 1e999 and digit-payload fractions refuse.
        if re.fullmatch(r"[0-9]{1,11}(\.[0-9]{1,9})?", value) is None or float(value) > 4102444800:
            return f"tar pax header {key} is not numeric"
    elif key in ("path", "linkpath") and (
        not value or len(value) > 1024 or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value)
    ):
        return f"tar pax header {key} is malformed"
    return None


def _pax_problem(data: bytes) -> str | None:
    """The pax refusal for one header's data, or None."""
    return _pax_records(data)[1]


def _pax_member_problem(
    records: dict[str, str],
    block: bytes,
    numerics: dict[str, int | None],
    typeflag: bytes,
) -> str | None:
    """Cross-bind pax records to the following member (BH24-18).

    tarfile truncates the ustar fields it pax-encodes (name and
    linkname to 100 bytes, uname/gname to 32), so the header must
    carry exactly that truncation of the pax value -- neither
    field is a free payload channel beside the other.

    BH25-24: a pax header the producer would not emit is refused
    outright -- empty, hdrcharset with no non-ASCII value to
    describe, or a record whose value fits the ustar field it
    shadows (short path/uname, in-range size/uid/gid, integral
    mtime). Redundancy is judged here, against the member, not
    in ``_pax_problem`` where no member is known.
    """
    if not records:
        return "tar pax header is empty"
    if "hdrcharset" in records and all(
        value.isascii() for key, value in records.items() if key != "hdrcharset"
    ):
        return "tar pax hdrcharset describes no non-ascii value"
    for key in ("path", "linkpath"):
        if key in records:
            encoded = records[key].encode("utf-8")
            if len(encoded) <= 100 and records[key].isascii():
                return f"tar pax {key} fits the header field it shadows"
    for key in ("uname", "gname"):
        if key in records and len(records[key].encode("utf-8")) <= 32 and records[key].isascii():
            return f"tar pax {key} fits the header field it shadows"
    for key, ceiling in (("size", 8**11), ("uid", 8**7), ("gid", 8**7)):
        if key in records and int(records[key]) < ceiling:
            return f"tar pax {key} fits the header field it shadows"
    if "mtime" in records and "." not in records["mtime"] and int(records["mtime"]) < 8**11:
        return "tar pax mtime fits the header field it shadows"
    if "path" in records:
        encoded = records["path"].encode("utf-8")
        if block[0:100].split(b"\0", 1)[0] != encoded[:100]:
            return "tar pax path diverges from the member header name"
        if any(block[345:500].split(b"\0", 1)[0]):
            return "tar pax path member carries a header prefix"
    if "linkpath" in records:
        if typeflag not in (b"1", b"2"):
            return "tar pax linkpath on a non-link member"
        encoded = records["linkpath"].encode("utf-8")
        if block[157:257].split(b"\0", 1)[0] != encoded[:100]:
            return "tar pax linkpath diverges from the member header linkname"
    for key in ("size", "uid", "gid"):
        if key in records and int(records[key]) != numerics[key]:
            return f"tar pax {key} diverges from the member header"
    for key, field in (("uname", block[265:297]), ("gname", block[297:329])):
        if key in records and field.split(b"\0", 1)[0] != records[key].encode("utf-8")[:32]:
            return f"tar pax {key} diverges from the member header"
    if "mtime" in records and int(float(records["mtime"])) != numerics["mtime"]:
        return "tar pax mtime diverges from the member header"
    return None


def _tar_trailing_findings(sdist: Path, decompressor: Any) -> list[str]:
    """Exact tar layer: one archive, EOF blocks, zero padding only.

    ``tarfile.getmembers()`` stops at the tar EOF (zero) blocks;
    bytes after them are never enumerated, so a second tar or
    garbage rode inside a census-clean sdist readable by
    ``tar --ignore-zeros`` (BH22-9, the BH21-6 polyglot class one
    layer in). This walks the decompressed stream in 512-byte
    blocks: each header block's checksum must verify, member data
    is skipped by its declared size, the archive must end with at
    least two zero blocks, and every byte after the first zero
    block must be zero to a 512-byte boundary. BH23-25 binds the
    remaining payload channels: member-data padding is zero,
    header fields are producer-shaped (ustar magic, canonical
    octal numerics, NUL-padded printable names, zero device
    numbers and header pad, no linkname on a regular member),
    only regular/dir/pax typeflags appear, and pax records carry
    only producer keys. Streaming: the decompressed stream is
    never materialised whole (a pax header is capped and held),
    and a decompressed-size ceiling refuses zip-bomb shapes.
    """
    ceiling = _MAX_MEMBER_BYTES * 8
    buffer = bytearray()
    total = 0
    state = "header"  # header -> data -> header ... -> eof
    data_remaining = 0
    member_remaining = 0
    pax_capture: bytearray | None = None
    pax_header_name: bytes = b""
    pax_own_problem: str | None = None
    pending_pax: dict[str, str] | None = None
    zero_blocks = 0

    def feed(chunk: bytes) -> str | None:
        nonlocal total, state, data_remaining, member_remaining, pax_capture, zero_blocks
        nonlocal pax_header_name, pax_own_problem, pending_pax
        total += len(chunk)
        if total > ceiling:
            return "decompressed tar exceeds the container ceiling"
        buffer.extend(chunk)
        while len(buffer) >= 512:
            block = bytes(buffer[:512])
            del buffer[:512]
            if state == "data":
                valid = min(512, member_remaining)
                if any(block[valid:]):
                    return "tar member data padding is not zero"
                if pax_capture is not None:
                    pax_capture.extend(block[:valid])
                member_remaining -= valid
                data_remaining -= 512
                if data_remaining <= 0:
                    state = "header"
                    if pax_capture is not None:
                        records, problem = _pax_records(bytes(pax_capture))
                        pax_capture = None
                        if problem is not None:
                            return problem
                        # BH24-18: the pax header's own name is the
                        # producer's fixed spelling, and exactly one
                        # pax header precedes a member.
                        if pax_header_name != b"././@PaxHeader":
                            return "tar pax header name is not the producer spelling"
                        if pending_pax is not None:
                            return "tar member carries two pax headers"
                        if pax_own_problem is not None:
                            return pax_own_problem
                        pending_pax = records
                continue
            if not any(block):
                if pending_pax is not None:
                    return "tar pax header has no following member"
                state = "eof"
                zero_blocks += 1
                continue
            if state == "eof":
                return "carries a second tar archive or garbage after the tar EOF blocks"
            computed = sum(block[:148]) + 8 * 0x20 + sum(block[156:])
            # BH25-24: the checksum field spelling is the
            # producer's exact ``%06o\0 `` -- a payload byte after
            # the NUL or a leading space verified before.
            if block[148:156] != b"%06o\0 " % computed:
                return "tar header checksum does not verify"
            if block[257:265] != b"ustar\0" + b"00":
                return "tar header magic is not the producer ustar magic"
            if any(block[500:512]):
                return "tar header pad bytes are not zero"
            typeflag = block[156:157]
            # Regular/dir/pax, plus the non-regular kinds the
            # member census names with their target (symlink,
            # hardlink, device, fifo). Every other typeflag
            # (global pax, GNU longname/longlink, contiguous,
            # volume/dump/multivolume) is an unjudged channel.
            if typeflag not in (b"0", b"\0", b"5", b"x", b"1", b"2", b"3", b"4", b"6"):
                return f"tar member typeflag {typeflag!r} is not a producer typeflag"
            for label, field in (
                ("name", block[0:100]),
                ("uname", block[265:297]),
                ("gname", block[297:329]),
                ("prefix", block[345:500]),
            ):
                if not _tar_field_clean(field):
                    return f"tar header {label} field carries payload"
            if typeflag not in (b"1", b"2") and any(block[157:257].split(b"\0", 1)[0]):
                return "tar regular member carries a linkname payload"
            if not _tar_field_clean(block[157:257]):
                return "tar header linkname field carries payload"
            numerics: dict[str, int | None] = {}
            for label, field in (
                ("mode", block[100:108]),
                ("uid", block[108:116]),
                ("gid", block[116:124]),
                ("size", block[124:136]),
                ("mtime", block[136:148]),
                ("devmajor", block[329:337]),
                ("devminor", block[337:345]),
            ):
                numerics[label] = _tar_numeric(field)
                if numerics[label] is None:
                    return f"tar header {label} field is not canonical octal"
            if typeflag not in (b"3", b"4") and (numerics["devmajor"] or numerics["devminor"]):
                return "tar header device numbers are not zero"
            member_size = numerics["size"] or 0
            if member_size > _MAX_MEMBER_BYTES:
                return "tar member exceeds the member ceiling"
            if typeflag != b"x" and pending_pax is not None:
                # BH24-18: pax records bind to the member they
                # precede -- a genuine pax path no longer frees the
                # ustar header name, and linkpath on a regular
                # member is payload.
                problem = _pax_member_problem(pending_pax, block, numerics, typeflag)
                pending_pax = None
                if problem is not None:
                    return problem
            if typeflag == b"x":
                # BH25-24: the pax header's own header fields are
                # the producer's fixed zeros/empties (measured
                # from tarfile's PAX_FORMAT writer); mode/uname
                # payload on the @PaxHeader member itself was
                # unbound while the following member was judged.
                if (
                    numerics["mode"]
                    or numerics["uid"]
                    or numerics["gid"]
                    or numerics["mtime"]
                    or any(block[265:297].split(b"\0", 1)[0])
                    or any(block[297:329].split(b"\0", 1)[0])
                    or any(block[345:500].split(b"\0", 1)[0])
                ):
                    pax_own_problem = "tar pax header own fields are not the producer zeros"
                pax_header_name = block[0:100].split(b"\0", 1)[0]
                if member_size > 1024 * 1024:
                    return "tar pax header exceeds the pax ceiling"
                pax_capture = bytearray()
                if member_size == 0:
                    records, problem = _pax_records(b"")
                    pax_capture = None
                    if problem is not None:
                        return problem
                    if pax_header_name != b"././@PaxHeader":
                        return "tar pax header name is not the producer spelling"
                    if pending_pax is not None:
                        return "tar member carries two pax headers"
                    if pax_own_problem is not None:
                        return pax_own_problem
                    pending_pax = records
            member_remaining = member_size
            data_remaining = ((member_size + 511) // 512) * 512
            state = "data" if data_remaining else "header"
        return None

    try:
        with sdist.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK):
                problem = feed(decompressor.decompress(chunk))
                if problem is not None:
                    return [f"sdist:container: {sdist.name} {problem}"]
                if decompressor.unused_data:
                    return [
                        f"sdist:container: {sdist.name} carries data after the gzip member "
                        "(trailing bytes or a second gzip member)"
                    ]
            problem = feed(decompressor.flush())
            if problem is not None:
                return [f"sdist:container: {sdist.name} {problem}"]
    except (OSError, zlib.error) as error:
        return [f"sdist:unreadable: {sdist.name}: {error}"]
    if not decompressor.eof:
        return [f"sdist:container: {sdist.name} gzip member is truncated"]
    if buffer:
        return [f"sdist:container: {sdist.name} tar stream does not end on a 512-byte boundary"]
    if state != "eof" or zero_blocks < 2:
        return [f"sdist:container: {sdist.name} tar archive has no EOF zero blocks"]
    return []


def _sdist_container_findings(sdist: Path) -> list[str]:
    """Refuse gzip and tar polyglots: exactly one member, one archive.

    ``tarfile`` stops at the first gzip member and at the tar EOF
    blocks, while ``gzip -dc`` decompresses every member and
    ``tar --ignore-zeros`` reads past the EOF; the censused file
    must be exactly one gzip member (BH21-6) carrying exactly one
    tar archive ending in zero padding (BH22-9). The header name
    setuptools writes (``<name>.tar``) is bound; mtime/OS/XFL carry
    no semantics and stay unbound (lead, stated).
    """
    decompressor = zlib.decompressobj(31)
    try:
        with sdist.open("rb") as handle:
            header = handle.read(10)
            if len(header) == 10 and header[3] & ~0b01000:
                return [
                    f"sdist:container: {sdist.name} gzip header carries "
                    "extra/comment/crc/ftext fields"
                ]
            if len(header) == 10 and header[3] & 0b01000:  # FNAME
                handle.seek(10)
                name = handle.read(256).split(b"\0", 1)[0]
                if name != sdist.name.removesuffix(".gz").encode():
                    return [
                        f"sdist:container: {sdist.name} gzip header name "
                        f"{name!r} is not the sdist tar name"
                    ]
    except OSError as error:
        return [f"sdist:unreadable: {sdist.name}: {error}"]
    return _tar_trailing_findings(sdist, decompressor)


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
    findings += _wheel_container_findings(wheel)
    expected_dist = f"{_PACKAGE}-{version}.dist-info"
    license_members = _expected_license_members(source, project, expected_dist)
    if license_members is None:
        findings.append("wheel:generated: license-files declaration is malformed")
        license_members = {}
    dist_files = {name for name in _DIST_FILES if not name.startswith("licenses/")}
    dist_files |= {member[len(expected_dist) + 1 :] for member in license_members}
    expected = _package_files(source) | {f"{expected_dist}/{name}" for name in dist_files}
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
        # The pinned backend's wheel writer hardcodes RECORD at
        # 0o664 (measured, setuptools 84.2.1); that one member at
        # exactly that mode is genuine, every other group/world
        # write bit is a finding.
        record_mode = name == f"{expected_dist}/RECORD" and (mode & 0o7777) == 0o664
        if (mode & 0o7000 or mode & 0o022) and not record_mode:
            findings.append(f"wheel:mode: {name}: {oct(mode & 0o7777)}")
        if name.endswith("/"):
            # B22-5: a directory entry is judged by type and content:
            # symlink/fifo mode or carried bytes are findings, never
            # an unjudged entry whose bytes no digest covers.
            if mode & 0o170000 and not stat.S_ISDIR(mode):
                findings.append(f"wheel:non-regular: {name}: directory entry type {oct(mode)}")
            if info.file_size or info.CRC:
                findings.append(f"wheel:non-regular: {name}: directory entry carries content")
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
            if rest not in dist_files:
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
    bound = _package_files(source) | set(license_members)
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
                            source_file = source / license_members.get(name, name)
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
                findings += _wheel_file_findings(name, text, source)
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
    findings += _sdist_container_findings(sdist)
    expected_top = f"{_PACKAGE}-{version}"
    # BH22-22 (sdist arm): setuptools ships every matched license
    # file at its source-relative path; the expected set derives
    # from _license_files, not the hardcoded LICENSE root file.
    sdist_license_files = _license_files(source, project)
    if sdist_license_files is None:
        findings.append("sdist:generated: license-files declaration is malformed")
        sdist_license_files = []
    expected = set(_ROOT_FILES) | set(sdist_license_files)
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
