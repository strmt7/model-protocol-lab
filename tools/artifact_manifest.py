"""Bind reproducibility and installed-artifact checks to the built distributions.

Who uses this on Monday morning: the person verifying a downloaded
release before installing it. The attestations (PEP 740 and build
provenance) bind the artifacts' SHA-256 digests; this manifest binds
the *evidence* to the same digests — the reproducible double build,
the archive census, the installed-origin smoke and the sdist-scope
run, each result naming the artifact hash it ran against — plus a
CycloneDX SBOM whose license inventory is enumerated from PyPI JSON
metadata at generation time. ``verify`` checks the recorded bindings
against the artifacts and, when supplied, the source tree.

License resolution cascade (per package, from the PyPI JSON ``info``
of the release whose metadata was read):

1. ``license_expression``, when it parses as an SPDX expression over
   known identifiers;
2. the ``license`` field, when it is an SPDX expression or one of the
   measured free-text forms in ``_LICENSE_TEXT``;
3. an unambiguous OSI classifier (``_CLASSIFIER_LICENSES``); the
   generic "BSD License" classifier is deliberately NOT resolved —
   it does not say which BSD variant applies;
4. otherwise the license is ``NOASSERTION`` in the SBOM and the
   package is named in the manifest's ``sbom.unresolved_licenses`` —
   never silently dropped, never guessed.

The hf closure is range-resolved, so its inventory is a walk of
``requires_dist`` from PyPI JSON (extra-gated requirements excluded);
the recorded version of an hf component is the release whose metadata
was read, not a resolved environment. The dev closure is exactly
``pylock.toml``'s package set, read at its locked versions.

Usage:
    python tools/artifact_manifest.py emit --dist dist --source . \
        --commit <sha> --epoch <SOURCE_DATE_EPOCH> \
        --build-record build-record.json \
        --smoke-result smoke-result.json --scope-result scope-result.json
    python tools/artifact_manifest.py verify --dist dist [--source .]
    python tools/artifact_manifest.py rebuild-check --dist dist \
        --epoch <SOURCE_DATE_EPOCH>

``rebuild-check`` is the from-sdist rebuild under the declared
conditions (W5-6): the sdist is extracted with tarfile's ``data``
filter, the extracted tree's mtimes are normalized to the epoch,
and the wheel is rebuilt with ``SOURCE_DATE_EPOCH`` set. Under
those conditions the rebuilt wheel must be byte-identical to the
manifest's wheel. If the file hash differs but every member's
content digest matches the manifest, the delta is metadata-only
(zip entry timestamps) and the check says so, naming the members
whose timestamps differ — the distinction is checkable from the
manifest's per-member digests instead of being arguable.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess  # nosec B404 -- subprocess is this tool's purpose; calls audited
import sys
import tarfile
import tempfile
import tomllib
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from tools import artifact_census, sdist_scope
    from tools.json_input import decode_json
    from tools.release_tree import DIGEST_VERSION, MAX_SOURCE_DATE_EPOCH
    from tools.release_tree import tree_digest as _tree_digest
else:
    import artifact_census
    import sdist_scope
    from json_input import decode_json
    from release_tree import DIGEST_VERSION, MAX_SOURCE_DATE_EPOCH
    from release_tree import tree_digest as _tree_digest

_SCHEMA = "artifact-manifest-1"
_SBOM_NAME = "sbom.cdx.json"
_REPOSITORY = "strmt7/model-protocol-lab"
_PYPI_BASE = "https://pypi.org"
_MAX_WALK = 512
_TREE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")

_SPDX_IDS = {
    "0BSD",
    "Apache-2.0",
    "CNRI-Python",
    "MIT",
    "MIT-0",
    "BSD-1-Clause",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSL-1.0",
    "ISC",
    "Zlib",
    "MPL-2.0",
    "PSF-2.0",
    "LGPL-2.1-only",
    "LGPL-2.1-or-later",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "GPL-2.0-only",
    "GPL-2.0-or-later",
    "GPL-3.0-only",
    "GPL-3.0-or-later",
    "AGPL-3.0-only",
    "AGPL-3.0-or-later",
    "Unlicense",
    "CC0-1.0",
    "Apache-1.1",
    "Python-2.0",
    # BH23-26: valid SPDX ids the classifier cascade can emit
    # (ZPL-2.1) or dependency metadata commonly carries; emit and
    # verify must roundtrip the same set.
    "ZPL-2.1",
    "CC-BY-4.0",
    "EPL-2.0",
    "BSD-3-Clause-Clear",
}

# SPDX exception identifiers a WITH term may name (BH20-11): an
# invented exception ("MIT WITH EvilException") is not an SPDX
# expression this tool will assert; the cascade falls through to
# NOASSERTION instead of recording a fabricated license term.
_SPDX_EXCEPTIONS = {
    "389-exception",
    "Asterisk-exception",
    "Autoconf-exception-2.0",
    "Autoconf-exception-3.0",
    "Autoconf-exception-macro",
    "Bison-exception-1.24",
    "Bison-exception-2.2",
    "Bootloader-exception",
    "CLISP-exception-2.0",
    "Classpath-exception-2.0",
    "DigiRule-FOSS-exception",
    "FLTK-exception",
    "Fawkes-Runtime-exception",
    "Font-exception-2.0",
    "GCC-exception-2.0",
    "GCC-exception-2.0-note",
    "GPL-3.0-389-ds-base-exception",
    "GPL-3.0-autoconf-exception",
    "GPL-3.0-bison-exception",
    "GPL-3.0-interface-exception",
    "GPL-3.0-linking-exception",
    "GPL-3.0-linking-source-exception",
    "GPL-CC-1.0",
    "GStreamer-exception-2005",
    "GStreamer-exception-2018",
    "KiCad-libraries-exception",
    "LGPL-3.0-linking-exception",
    "LLVM-exception",
    "LZMA-exception",
    "Libtool-exception",
    "Linux-syscall-note",
    "Nokia-Qt-exception-1.1",
    "OCaml-LGPL-linking-exception",
    "OpenJDK-assembly-exception-1.0",
    "PS-or-PDF-font-exception-20170817",
    "QPL-GPL-INRIA-exception",
    "Qt-GPL-exception-1.0",
    "Qt-LGPL-exception-1.1",
    "Qwt-exception-1.0",
    "SHL-2.0",
    "SHL-2.1",
    "SWI-exception",
    "Swift-exception",
    "Universal-FOSS-exception-1.0",
    "WxWindows-exception-3.1",
    "cryptsetup-OpenSSL-exception",
    "eCos-exception-2.0",
    "freertos-exception-2.0",
    "mif-exception",
    "openvpn-openssl-exception",
    "u-boot-exception-2.0",
    "x11vnc-openssl-exception",
}

# Canonical manifest prose (BH20-20): verify requires these exact
# strings, so a re-bound manifest cannot upgrade the conditions or
# the SBOM notes into claims emit never made.
_CONDITIONS = (
    "two builds from independent copies of the same tree on one host, "
    "SOURCE_DATE_EPOCH-normalized (tools/release_build.py); "
    "cross-platform reproducibility is not claimed"
)
_SBOM_FORMAT = "CycloneDX 1.5"
_SBOM_NOTES = (
    "runtime closure of the wheel is empty (no Requires-Dist outside "
    "extras); dev closure is exactly pylock.toml; hf closure is "
    "derived from the declared hf deps, the hash-pinned dev-hf lock, "
    "and hash-truth requires_dist/licenses for CPython 3.12 on Linux "
    "x86_64 (other targets' components are not listed)"
)
# BH23-16: see artifact_census -- tarfile sparse pax parsing
# raises ValueError on hostile records.
_ARCHIVE_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    tarfile.TarError,
    EOFError,
    OSError,
    RuntimeError,
    ValueError,
    zlib.error,
)

_LICENSE_TEXT = {
    "Apache 2.0 License": "Apache-2.0",
    "Apache License 2.0": "Apache-2.0",
    "Apache License, Version 2.0": "Apache-2.0",
    "MIT License": "MIT",
    "The MIT License": "MIT",
    "ISC License": "ISC",
    "BSD 3-Clause License": "BSD-3-Clause",
    "BSD-2-Clause License": "BSD-2-Clause",
    "Mozilla Public License 2.0": "MPL-2.0",
}

_CLASSIFIER_LICENSES = {
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Zope Public License": "ZPL-2.1",
    # Deliberately absent: "License :: OSI Approved :: BSD License"
    # does not state which BSD variant applies.
}

_PACK_CEILINGS = (
    "MAX_BUNDLE_ZIP_BYTES",
    "MAX_BUNDLE_ENTRIES",
    "MAX_BUNDLE_FILE_BYTES",
    "MAX_BUNDLE_TOTAL_BYTES",
)

# Archive-reader ceilings for _member_digests, mirroring pack.py's
# RTI-02 producer ceilings (pinned equal by test): a member's
# uncompressed size, the member count, and the aggregate uncompressed
# size. A downloaded archive is hostile input to verify; reads are
# streamed under these ceilings and refuse by name over them instead
# of materialising members unboundedly in memory.
_MAX_MEMBER_BYTES = 64 * 1024 * 1024  # pack.MAX_BUNDLE_FILE_BYTES
_MAX_MEMBERS = 1024  # pack.MAX_BUNDLE_ENTRIES
_MAX_TOTAL_MEMBER_BYTES = 256 * 1024 * 1024  # pack.MAX_BUNDLE_TOTAL_BYTES


class ManifestFailure(Exception):
    """A manifest input or claim does not hold; the message names it."""


def _sha256_bytes(data: bytes) -> str:
    """Return the sha256 bytes."""
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    """Return the sha256 file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
            raise ManifestFailure(
                f"archive member exceeds the {_MAX_MEMBER_BYTES}-byte member ceiling: {name}"
            )
        digest.update(chunk)
    return digest.hexdigest(), size


def _member_digests(path: Path) -> dict[str, str]:
    """Per-member content digests of a wheel (zip) or sdist (tar.gz).

    Reads are ceiling-bound (see _MAX_MEMBER_BYTES and siblings):
    a member over the member ceiling, more members than the count
    ceiling, or an aggregate over the total ceiling refuses by name
    instead of reading unbounded content into memory. Hostile
    archives (bad CRC, truncation, lying sizes) raise
    ManifestFailure, never a raw archive traceback (BH20-21).
    """
    try:
        return _member_digests_read(path)
    except ManifestFailure:
        raise
    except _ARCHIVE_ERRORS as error:
        raise ManifestFailure(f"unreadable archive {path.name}: {error}") from error


def _member_digests_read(path: Path) -> dict[str, str]:
    """Member digests; archive errors propagate to the wrapper."""
    members: dict[str, str] = {}
    total = 0

    def add(name: str, digest: str, size: int) -> None:
        """Add."""
        nonlocal total
        if name in members:
            raise ManifestFailure(f"duplicate archive member {name}: {path.name}")
        members[name] = digest
        total += size
        if total > _MAX_TOTAL_MEMBER_BYTES:
            raise ManifestFailure(
                f"archive members exceed the {_MAX_TOTAL_MEMBER_BYTES}-byte "
                f"aggregate ceiling: {path.name}"
            )

    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as zip_archive:
            infos = zip_archive.infolist()
            if len(infos) > _MAX_MEMBERS:
                raise ManifestFailure(
                    f"{path.name}: {len(infos)} members exceeds the ceiling of {_MAX_MEMBERS}"
                )
            for info in infos:
                mode = info.external_attr >> 16
                if info.is_dir():
                    # A directory entry carrying bytes or a
                    # non-directory type is refused, never hashed
                    # as the empty digest (B22-5): the manifest
                    # member binding must cover every byte.
                    if info.file_size or info.CRC:
                        raise ManifestFailure(
                            f"directory archive member carries content {info.filename}: {path.name}"
                        )
                    if mode & 0o170000 and not stat.S_ISDIR(mode):
                        raise ManifestFailure(
                            f"non-regular archive member {info.filename}: {path.name}"
                        )
                    add(info.filename, _sha256_bytes(b""), 0)
                    continue
                if mode & 0o170000 and not stat.S_ISREG(mode):
                    raise ManifestFailure(
                        f"non-regular archive member {info.filename}: {path.name}"
                    )
                if info.file_size > _MAX_MEMBER_BYTES:
                    raise ManifestFailure(
                        f"archive member exceeds the {_MAX_MEMBER_BYTES}-byte "
                        f"member ceiling: {info.filename}"
                    )
                with zip_archive.open(info) as stream:
                    digest, size = _digest_stream(stream, info.filename)
                add(info.filename, digest, size)
    else:
        with tarfile.open(path, "r:gz") as tar_archive:
            tar_members = tar_archive.getmembers()
            if len(tar_members) > _MAX_MEMBERS:
                raise ManifestFailure(
                    f"{path.name}: {len(tar_members)} members exceeds the ceiling of {_MAX_MEMBERS}"
                )
            for member in tar_members:
                if member.isdir():
                    if member.size:
                        raise ManifestFailure(
                            f"directory archive member carries content {member.name}: {path.name}"
                        )
                    add(member.name, _sha256_bytes(b""), 0)
                    continue
                if not member.isfile():
                    raise ManifestFailure(f"non-regular archive member {member.name}: {path.name}")
                if member.size > _MAX_MEMBER_BYTES:
                    raise ManifestFailure(
                        f"archive member exceeds the {_MAX_MEMBER_BYTES}-byte "
                        f"member ceiling: {member.name}"
                    )
                extracted = tar_archive.extractfile(member)
                if extracted is None:
                    raise ManifestFailure(f"unreadable archive member {member.name}: {path.name}")
                with extracted:
                    digest, size = _digest_stream(extracted, member.name)
                add(member.name, digest, size)
    return members


def _metadata_fields(text: str) -> dict[str, str]:
    """Header fields via the census parser; identity dups refuse.

    One parser defines the header (B22-8): the previous reader
    skipped continuations, stripped key whitespace (``Name : a``
    accepted where census refuses), and first-won non-identity
    fields, so identity could diverge from the censused header.
    """
    parsed = artifact_census._parse_header(text)
    if parsed is None:
        raise ManifestFailure("metadata header is malformed")
    fields_list, _body = parsed
    fields: dict[str, str] = {}
    for key, value in fields_list:
        title = key.title()
        if title in ("Name", "Version", "Metadata-Version") and title in fields:
            raise ManifestFailure(f"duplicate metadata identity field: {title}")
        fields.setdefault(title, value)
    return fields


_METADATA_HEADER_LIMIT = 1 << 20


def _metadata_header_text(raw: bytes, label: str) -> str:
    """Decode a metadata header from a bounded member prefix.

    The identity fields live in the header block, which ends at
    the first blank line; materialising a whole member let a
    small wheel force hundreds of megabytes of RSS (movement
    review 2026-12-16). A header that does not terminate
    within the bound is refused, never read unbounded.
    """
    if len(raw) > _METADATA_HEADER_LIMIT and b"\n\n" not in raw[: _METADATA_HEADER_LIMIT + 1]:
        raise ManifestFailure(f"{label} header exceeds the bounded read")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ManifestFailure(f"{label} is not valid UTF-8") from error


def _wheel_identity(wheel: Path) -> tuple[str, str]:
    """(name, version) from the wheel's own METADATA."""
    try:
        return _wheel_identity_read(wheel)
    except ManifestFailure:
        raise
    except _ARCHIVE_ERRORS as error:
        raise ManifestFailure(f"unreadable wheel {wheel.name}: {error}") from error


def _wheel_identity_read(wheel: Path) -> tuple[str, str]:
    """Wheel identity; archive errors propagate to the wrapper."""
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ManifestFailure(f"wheel carries duplicate members: {wheel.name}")
        candidates = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(candidates) != 1:
            raise ManifestFailure(
                f"wheel carries {len(candidates)} dist-info METADATA members: {wheel.name}"
            )
        name = candidates[0]
        with archive.open(name) as member:
            raw = member.read(_METADATA_HEADER_LIMIT + 1)
        text = _metadata_header_text(raw, f"wheel METADATA: {name}")
        fields = _metadata_fields(text)
        dist_name, dist_version = fields.get("Name", ""), fields.get("Version", "")
        # The dist-info directory must be the canonical escaping of
        # the identity it declares; an evil-9.9.dist-info first in
        # namelist order is not an identity source (B22-8).
        expected = f"{re.sub(r'[-_.]+', '_', _normalize(dist_name))}-{dist_version}.dist-info"
        if name.split("/")[0] != expected or name.count("/") != 1:
            raise ManifestFailure(
                f"wheel dist-info {name} is not the canonical {expected}/METADATA"
            )
        return dist_name, dist_version


def _sdist_identity(sdist: Path) -> tuple[str, str]:
    """(name, version) from the sdist's top-level PKG-INFO."""
    try:
        return _sdist_identity_read(sdist)
    except ManifestFailure:
        raise
    except _ARCHIVE_ERRORS as error:
        raise ManifestFailure(f"unreadable sdist {sdist.name}: {error}") from error


def _sdist_identity_read(sdist: Path) -> tuple[str, str]:
    """Sdist identity; archive errors propagate to the wrapper."""
    with tarfile.open(sdist, "r:gz") as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)):
            raise ManifestFailure(f"sdist carries duplicate members: {sdist.name}")
        candidates = [
            member
            for member in members
            if member.isfile() and member.name.count("/") == 1 and member.name.endswith("/PKG-INFO")
        ]
        if len(candidates) != 1:
            raise ManifestFailure(
                f"sdist carries {len(candidates)} top-level PKG-INFO members: {sdist.name}"
            )
        member = candidates[0]
        extracted = archive.extractfile(member)
        if extracted is None:
            raise ManifestFailure(f"sdist PKG-INFO is unreadable: {sdist.name}")
        raw = extracted.read(_METADATA_HEADER_LIMIT + 1)
        text = _metadata_header_text(raw, f"sdist PKG-INFO: {member.name}")
        fields = _metadata_fields(text)
        dist_name, dist_version = fields.get("Name", ""), fields.get("Version", "")
        expected_top = f"{re.sub(r'[-_.]+', '_', _normalize(dist_name))}-{dist_version}"
        if member.name.split("/")[0] != expected_top:
            raise ManifestFailure(
                f"sdist top directory {member.name} is not the canonical {expected_top}"
            )
        return dist_name, dist_version


def _pinned_requirements(source: Path) -> dict[str, list[str]]:
    """The pinned builder requirements (name==version) per requirements file."""
    pinned: dict[str, list[str]] = {}
    for name in ("pip.txt", "pip-setuptools.txt", "build.txt"):
        path = source / "tools" / "requirements" / name
        specs: list[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip().rstrip("\\").strip()
            match = re.match(r"^([A-Za-z0-9._-]+)==([A-Za-z0-9._+!-]+)$", line)
            if match:
                specs.append(f"{match.group(1)}=={match.group(2)}")
        if not specs:
            raise ManifestFailure(f"builder requirements contain no pins: {name}")
        pinned[f"tools/requirements/{name}"] = sorted(specs)
    return pinned


def _const_value(node: ast.expr) -> int:
    """Evaluate an integer constant expression (literals, * and + only)."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _const_value(node.left) * _const_value(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _const_value(node.left) + _const_value(node.right)
    raise ManifestFailure("pack ceiling is not an integer constant expression")


def _pack_ceilings(source: Path) -> dict[str, int]:
    """The RTI-02 producer ceilings as shipped in model_protocol_lab/pack.py."""
    tree = ast.parse((source / "model_protocol_lab" / "pack.py").read_text(encoding="utf-8"))
    found: dict[str, int] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in _PACK_CEILINGS
        ):
            found[node.targets[0].id] = _const_value(node.value)
    missing = [name for name in _PACK_CEILINGS if name not in found]
    if missing:
        raise ManifestFailure(f"pack ceilings not found in pack.py: {', '.join(missing)}")
    if any(value <= 0 for value in found.values()):
        raise ManifestFailure("pack ceilings must be positive")
    return {name: found[name] for name in _PACK_CEILINGS}


def _is_spdx_expression(text: str) -> bool:
    """True when text parses as an SPDX expression over known identifiers.

    The grammar, parsed by recursive descent: an expression is one
    or more terms joined by ``AND``/``OR``; a term is a known
    license id (optionally ``+``-suffixed), a term followed by
    ``WITH <exception id>``, or a parenthesised expression.
    Operators cannot dangle, double, or stand alone — a token
    sequence that merely alternates plausible tokens is not an
    expression. Parenthesis nesting is depth-capped so hostile
    metadata fails the parse (and falls through the license cascade
    to NOASSERTION) instead of exhausting the call stack.
    """
    tokens = re.findall(r"\(|\)|[^\s()]+", text)
    if not tokens:
        return False
    pos = 0
    depth = 0

    def peek() -> str | None:
        """Peek."""
        return tokens[pos] if pos < len(tokens) else None

    def parse_term() -> bool:
        """Parse term."""
        nonlocal pos, depth
        current = peek()
        if current == "(":
            depth += 1
            if depth > 64:
                return False
            pos += 1
            if not parse_expression():
                return False
            if peek() != ")":
                return False
            pos += 1
            depth -= 1
            return True
        if current is None or current in ("AND", "OR", "WITH", ")"):
            return False
        base = current[:-1] if current.endswith("+") else current
        if base not in _SPDX_IDS and not re.fullmatch(
            r"LicenseRef-[A-Za-z0-9][A-Za-z0-9.-]*", base
        ):
            return False
        pos += 1
        if peek() == "WITH":
            pos += 1
            exception = peek()
            if exception not in _SPDX_EXCEPTIONS:
                return False
            pos += 1
        return True

    def parse_expression() -> bool:
        """Parse expression."""
        nonlocal pos
        if not parse_term():
            return False
        while peek() in ("AND", "OR"):
            pos += 1
            if not parse_term():
                return False
        return True

    return parse_expression() and pos == len(tokens)


def _resolve_license(info: dict[str, Any]) -> tuple[str | None, str]:
    """Resolve (license, source) from PyPI JSON info via the documented cascade."""
    expression = info.get("license_expression")
    if type(expression) is str and expression.strip() and _is_spdx_expression(expression.strip()):
        return expression.strip(), "pypi:license_expression"
    text = info.get("license")
    if type(text) is str and text.strip():
        candidate = text.strip()
        if candidate in _LICENSE_TEXT:
            return _LICENSE_TEXT[candidate], "pypi:license"
        if _is_spdx_expression(candidate):
            return candidate, "pypi:license"
    classifiers = info.get("classifiers")
    for classifier in classifiers if isinstance(classifiers, list) else []:
        if isinstance(classifier, str) and classifier in _CLASSIFIER_LICENSES:
            return _CLASSIFIER_LICENSES[classifier], "pypi:classifier"
    return None, "unresolved"


def _normalize(name: str) -> str:
    """Return the normalize."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _checked_name(name: str) -> str:
    """Validate a distribution name before it enters a PyPI URL."""
    normalized = _normalize(name)
    if not re.fullmatch(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?", normalized):
        raise ManifestFailure(f"invalid distribution name: {name!r}")
    return normalized


def _requirement_name(requirement: str) -> str | None:
    """The distribution name of a requirement string, or None if unparsable."""
    match = re.match(r"^\s*([A-Za-z0-9._-]+)", requirement)
    return match.group(1) if match else None


def _license_entry(license_value: str | None) -> dict[str, Any]:
    """One CycloneDX license entry: id only for a single SPDX id.

    A compound/parenthesised/plus expression is an expression,
    never an id: {"id": "(MIT)"} is a shape verify refuses, so
    emit must not produce it (emit/verify symmetry, root included).
    """
    if license_value is None:
        return {"license": {"name": "NOASSERTION"}}
    if license_value not in _SPDX_IDS:
        return {"expression": license_value}
    return {"license": {"id": license_value}}


def _component(
    name: str,
    version: str,
    closure: str,
    scope: str,
    license_value: str | None,
    license_source: str,
) -> dict[str, Any]:
    """One CycloneDX component with its license and provenance properties."""
    licenses = [_license_entry(license_value)]
    return {
        "type": "library",
        "name": name,
        "version": version,
        "scope": scope,
        "licenses": licenses,
        "purl": f"pkg:pypi/{_normalize(name)}@{version}",
        "properties": [
            {"name": "mpl:closure", "value": closure},
            {"name": "mpl:license-source", "value": license_source},
        ],
    }


# --- SBOM source derivation (BH22-10) -------------------------------------
# The hf closure and every license are derived from committed source
# state, never enumerated from PyPI at emit time: direct hf deps from
# pyproject.toml, versions from the hash-pinned dev-hf lock,
# requires_dist edges and resolved licenses from
# tools/requirements/hash_truth.json (itself re-verified against PyPI
# by lock_hash_truth --check in CI). Verify+source recomputes the
# identical expected component set, so a rebound SBOM+manifest pair
# cannot invent a component, drop a transitive, move a version, or
# swap a license. The target environment is declared, matching
# pylock.toml's environment: CPython 3.12, Linux, x86_64. Components
# only other targets resolve (colorama on Windows, the <3.12
# networkx/numpy branches) are not in this SBOM -- stated in the
# manifest notes, not silently omitted.
_SBOM_ENV = {
    "python_version": "3.12",
    "python_full_version": "3.12.0",
    "implementation_name": "cpython",
    "platform_python_implementation": "CPython",
    "platform_system": "Linux",
    "sys_platform": "linux",
    "platform_machine": "x86_64",
    "os_name": "posix",
}


def _marker_tokens(marker: str) -> list[str]:
    return re.findall(
        r"\(|\)|\"[^\"]*\"|'[^']*'|===|==|!=|<=|>=|<|>|~=|[A-Za-z_][A-Za-z0-9_.]*", marker
    )


def _marker_eval(marker: str, extras: frozenset[str]) -> bool:
    """Evaluate a PEP 508 marker for the declared SBOM environment.

    Fail-closed: an unknown variable, operator, or shape raises
    ManifestFailure rather than guessing reachability. BH26-22:
    ``extra`` is a single string in packaging semantics, so the
    marker is evaluated once per requested extra (the empty
    string when none is requested) and the dependency is
    reachable when any single-extra evaluation holds. Comparing
    against the whole set at once made ``"" not in extra`` true
    at extra=hf (over-inclusion), refused ``extra in "hf"``, and
    let ``extra == "hf" and extra == "cpu"`` hold for a package
    requested with both extras, which no single assignment does.
    """
    # Evaluate every extra first: a refusal in any single-extra
    # evaluation must not be masked by an earlier True.
    results = [_marker_eval_one(marker, extra) for extra in (sorted(extras) if extras else [""])]
    return any(results)


def _marker_eval_one(marker: str, extra: str) -> bool:
    """Evaluate a marker with ``extra`` bound to one string."""
    if not marker.strip():
        return True
    tokens = _marker_tokens(marker)
    # BH28-16: whitespace outside a quoted literal is separator
    # noise; whitespace inside one is literal content packaging
    # evaluates (a tab in "3.12\t" included). Stripping every
    # whitespace character from the marker while keeping tabs
    # inside the joined tokens refused such markers wholesale.
    unquoted: list[str] = []
    quote: str | None = None
    for char in marker:
        if quote is not None:
            unquoted.append(char)
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
            unquoted.append(char)
        elif not char.isspace():
            unquoted.append(char)
    if "".join(tokens) != "".join(unquoted) or any(
        "\n" in token or "\r" in token for token in tokens
    ):
        # A newline inside a quoted literal is not a packaging
        # marker spelling; refuse it rather than evaluating a
        # literal packaging would reject outright.
        raise ManifestFailure(f"unparsable marker: {marker!r}")
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def take() -> str:
        nonlocal pos
        token = tokens[pos]
        pos += 1
        return token

    def compare(var: str, operator: str, value: str, flipped: bool = False) -> bool:
        if var == "extra":
            # BH26-22: packaging compares extras PEP 685-normalized
            # on both sides, equality for ==/!= and substring
            # containment for in/not in in written operand order
            # ("" in extra is True; extra in "hf" is True at hf).
            # Ordering has no string order: only the equality arm
            # of <=/>= holds, as for other string variables.
            actual_extra = _normalize(extra)
            wanted = _normalize(value)
            if operator == "==":
                return actual_extra == wanted
            if operator == "!=":
                return actual_extra != wanted
            if operator in ("in", "not in"):
                found = wanted in actual_extra if flipped else actual_extra in wanted
                return found if operator == "in" else not found
            if operator in ("<", ">"):
                return False
            if operator in ("<=", ">="):
                return actual_extra == wanted
            raise ManifestFailure(f"unsupported extra marker operator: {operator}")
        if var not in _SBOM_ENV:
            raise ManifestFailure(f"unknown marker variable: {var}")
        actual = _SBOM_ENV[var]
        # BH23-19: `in` is string containment in written operand
        # order ("lin" in sys_platform, python_version in "3.12").
        if operator in ("in", "not in"):
            found = value in actual if flipped else actual in value
            return found if operator == "in" else not found
        if var in ("python_version", "python_full_version"):
            # BH24-19/BH25-25: packaging semantics, measured
            # differentially. The comparison is a specifier test
            # whose candidate/specifier sides follow the written
            # operand order: a flipped ``==``/``~=`` swaps them
            # (``"3.12+local" == python_version`` matches, the
            # normal order does not; ``"3.11" ~= python_version``
            # does not), epoch/pre/local literals parse as
            # versions, and ``python_full_version ~= "3.11"``
            # keeps the compatible-release prefix at the
            # specifier's width. A flipped prefix literal never
            # matches; an unparsable literal matches nothing
            # (normal ``!=`` True, flipped ``!=`` False, ordering
            # False); ``~=`` needs a two-segment specifier or it
            # is undefined. Ordering operators arrive already
            # direction-normalised by the flipped-operand swap.
            if operator == "===":
                # B27-4: packaging strips the right operand of an
                # arbitrary-equality comparison, not the left:
                # python_version === "3.12 " holds, the flipped
                # spelling does not.
                return actual == (value if flipped else value.strip())
            if any(len(part) > 18 for part in re.findall(r"[0-9]+", value)):
                raise ManifestFailure(f"marker version literal too wide: {value[:40]!r}")
            stripped = value.strip()
            if stripped.endswith(".*"):
                if operator == "~=" and not flipped:
                    # B27-4: a prefix literal is not a compatible-
                    # release specifier; packaging refuses
                    # (UndefinedComparison), never silently False.
                    raise ManifestFailure(f"undefined marker comparison: {var} ~= {value!r}")
                if flipped or operator not in ("==", "!="):
                    return False
                if _version_key(stripped.removesuffix(".*")) is None:
                    return operator == "!="
                return _version_satisfies(actual, ((operator, stripped),))
            if _version_key(value) is None:
                if operator == "~=" and not flipped:
                    raise ManifestFailure(f"undefined marker comparison: {var} ~= {value!r}")
                return operator == "!=" and not flipped
            if operator == "~=":
                if not flipped and "+" in stripped:
                    # B27-4: a local segment is not a compatible-
                    # release specifier; packaging refuses.
                    raise ManifestFailure(f"undefined marker comparison: {var} ~= {value!r}")
                candidate, specifier = (value, actual) if flipped else (actual, value)
                # B27-4: judge the width on the normalized spelling
                # (v3.12, " 3.12 ", 3.12-1 are two-segment forms).
                normalized = _normalize_version_spelling(specifier) or specifier
                segments = normalized.split("!")[-1].split("+")[0]
                release = re.split(r"(?:a|b|c|rc|alpha|beta|pre|preview|\.post|\.dev)", segments)[0]
                if len(release.split(".")) < 2:
                    if flipped:
                        return False
                    raise ManifestFailure(f"undefined marker comparison: {var} ~= {value!r}")
                return _version_satisfies(candidate, (("~=", specifier),))
            if operator in ("==", "!=") and flipped:
                matched = _version_satisfies(value, (("==", actual),))
                return matched if operator == "==" else not matched
            if operator not in ("==", "!=", "<", "<=", ">", ">="):
                raise ManifestFailure(f"unsupported marker operator: {operator}")
            if operator in ("<", "<=", ">", ">="):
                # Ordering is a specifier test in written operand
                # order (BH25-25): ``"3.12a1" < python_version``
                # is the prerelease-boundary exclusion, and a
                # local segment on the specifier side never
                # matches an ordering comparison.
                written = (
                    {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[operator] if flipped else operator
                )
                candidate, specifier = (value, actual) if flipped else (actual, value)
                if "+" in specifier:
                    return False
                return _version_satisfies(candidate, ((written, specifier),))
            return _version_satisfies(actual, ((operator, value),))
        # BH25-25: string variables have no ordering in packaging
        # -- an ordering comparison is False except the equality
        # arm of <=/>=, never lexicographic (over-inclusion).
        if operator in ("~=", "==="):
            raise ManifestFailure(f"undefined marker comparison: {var} {operator} {value!r}")
        ops = {
            "==": actual == value,
            "!=": actual != value,
            "<": False,
            "<=": actual == value,
            ">": False,
            ">=": actual == value,
        }
        if operator not in ops:
            raise ManifestFailure(f"unsupported marker operator: {operator}")
        return ops[operator]

    def parse_atom(depth: int = 0) -> bool:
        symbol = peek()
        if symbol == "(":
            # BH24-19: hostile nesting refuses by name, never a
            # raw RecursionError out of the derivation.
            if depth >= 128:
                raise ManifestFailure(f"marker nesting too deep: {marker[:60]!r}")
            take()
            value = parse_or(depth + 1)
            if peek() != ")":
                raise ManifestFailure(f"unbalanced marker: {marker!r}")
            take()
            return value
        left = take()
        operator = take()
        if operator == "not":
            if take() != "in":
                raise ManifestFailure(f"unparsable marker: {marker!r}")
            operator = "not in"
        right = take()
        left_is_string = left[:1] in ("'", '"')
        right_is_string = right[:1] in ("'", '"')
        if left_is_string == right_is_string:
            raise ManifestFailure(f"unparsable marker comparison: {marker!r}")
        if left_is_string:
            flipped_op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(operator, operator)
            return compare(right, flipped_op, left[1:-1], flipped=True)
        return compare(left, operator, right[1:-1])

    def parse_and(depth: int = 0) -> bool:
        value = parse_atom(depth)
        while peek() == "and":
            take()
            value = parse_atom(depth) and value
        return value

    def parse_or(depth: int = 0) -> bool:
        value = parse_and(depth)
        while peek() == "or":
            take()
            value = parse_and(depth) or value
        return value

    try:
        result = parse_or()
    except IndexError as error:
        raise ManifestFailure(f"unparsable marker: {marker!r}") from error
    if pos != len(tokens):
        raise ManifestFailure(f"unparsable marker: {marker!r}")
    return result


def _lock_pins(source: Path) -> dict[str, tuple[str, str]]:
    """Selected dev-hf lock pins for the SBOM environment.

    ``{normalized: (recorded name, version)}``; marker branches for
    other targets are excluded by evaluating each pin's marker.
    Two selected pins for one name at different versions refuse.
    """
    path = source / "tools" / "requirements" / "dev-hf.txt"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ManifestFailure(f"dev-hf lock is unreadable: {error}") from error
    pins: dict[str, tuple[str, str]] = {}
    logical = ""
    statements: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        logical = f"{logical} {line}".strip() if logical else line
        if logical.endswith("\\"):
            logical = logical[:-1].rstrip()
            continue
        statements.append(logical)
        logical = ""
    for statement in statements:
        requirement = statement.split("--hash=")[0].strip()
        match = re.fullmatch(
            r"([A-Za-z0-9._-]+)(?:\[([^\]]*)\])?==([^\s;]+)\s*(?:;(.*))?", requirement
        )
        if match is None:
            raise ManifestFailure(f"dev-hf lock pin is not an exact pin: {requirement!r}")
        name, pin_extras, version, marker = match.groups()
        if pin_extras:
            # BH23-26: extras on a lock pin change the closure the
            # pin claims; the SBOM derivation must not ignore them.
            raise ManifestFailure(f"dev-hf lock pin carries extras: {requirement!r}")
        if marker and not _marker_eval(marker.strip(), frozenset()):
            continue
        key = _normalize(name)
        if key in pins and pins[key][1] != version:
            raise ManifestFailure(f"dev-hf lock selects two versions of {name}")
        pins[key] = (name, version)
    if not pins:
        raise ManifestFailure("dev-hf lock selects no pins for the SBOM environment")
    return pins


def _truth_records(source: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """hash_truth releases indexed by (normalized name, version)."""
    path = source / "tools" / "requirements" / "hash_truth.json"
    try:
        document = decode_json(path.read_bytes())
    except (OSError, ValueError, RecursionError) as error:
        raise ManifestFailure(f"hash truth manifest is unreadable: {error}") from error
    releases = document.get("releases") if isinstance(document, dict) else None
    if not isinstance(releases, dict) or not releases:
        raise ManifestFailure("hash truth manifest carries no releases")
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for key, record in releases.items():
        name, separator, version = str(key).partition("==")
        if not separator or not isinstance(record, dict):
            raise ManifestFailure(f"hash truth release key is malformed: {key!r}")
        key = (_normalize(name), version)
        if key in records:
            # BH23-26: a duplicate normalized key silently swapped
            # the recorded license (last wins).
            raise ManifestFailure(
                f"hash truth carries duplicate normalized release {key[0]}=={version}"
            )
        records[key] = record
    return records


def _record_license(
    records: dict[tuple[str, str], dict[str, Any]], name: str, version: str
) -> tuple[str | None, str]:
    """(license, source) recorded in hash truth for one release."""
    record = records.get((_normalize(name), version))
    if record is None:
        raise ManifestFailure(f"hash truth has no release {name}=={version}")
    license_record = record.get("license")
    if not isinstance(license_record, dict) or set(license_record) != {"value", "source"}:
        raise ManifestFailure(
            f"hash truth release {name}=={version} carries no recorded license; "
            "refresh it with lock_hash_truth before emitting an SBOM"
        )
    value, source_name = license_record["value"], license_record["source"]
    if value is not None and not (isinstance(value, str) and _is_spdx_expression(value)):
        raise ManifestFailure(f"hash truth license for {name}=={version} is not SPDX")
    if source_name not in (
        "pypi:license_expression",
        "pypi:license",
        "pypi:classifier",
        "unresolved",
    ) or (value is None) != (source_name == "unresolved"):
        raise ManifestFailure(f"hash truth license source for {name}=={version} is malformed")
    return value, str(source_name)


def _as_iterable(value: object) -> list[object]:
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    raise ManifestFailure(f"canonical requirement extras malformed: {value!r}")


def _as_specifiers(value: object) -> tuple[tuple[str, str], ...]:
    if isinstance(value, tuple) and all(
        isinstance(item, tuple) and len(item) == 2 for item in value
    ):
        return tuple((str(item[0]), str(item[1])) for item in value)
    raise ManifestFailure(f"canonical requirement specifiers malformed: {value!r}")


def _expected_components(
    source: Path,
) -> dict[str, tuple[str, str, str, str | None, str]]:
    """Expected SBOM components derived from source locks alone.

    ``{normalized: (name, version, closure, license, license_source)}``.
    Dev is exactly pylock.toml; hf is the requires_dist closure of
    the declared direct hf deps, versions from the dev-hf lock,
    edges/licenses from hash truth, markers evaluated for the
    declared environment with requested-extras propagation. A
    closure node that is also a dev component stays dev (one
    component, one closure) and its lock version must equal the
    pylock version. Every edge's specifier must be satisfied by
    the locked version; an un-locked closure node refuses.
    """
    records = _truth_records(source)
    pins = _lock_pins(source)
    with (source / "pylock.toml").open("rb") as handle:
        lock = tomllib.load(handle)
    packages = lock.get("packages")
    if not isinstance(packages, list) or not packages:
        raise ManifestFailure("pylock.toml contains no packages for the SBOM")
    expected: dict[str, tuple[str, str, str, str | None, str]] = {}
    for package in packages:
        if not isinstance(package, dict):
            raise ManifestFailure("pylock.toml package entry is malformed")
        name, version = str(package.get("name") or ""), str(package.get("version") or "")
        if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+!-]*", version):
            raise ManifestFailure("pylock.toml package identity is malformed")
        if _normalize(name) in expected:
            # BH23-26: duplicate [[packages]] silently last-won.
            raise ManifestFailure(f"pylock.toml carries duplicate package {name}")
        license_value, license_source = _record_license(records, name, version)
        expected[_normalize(name)] = (name, version, "dev", license_value, license_source)
    with (source / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    try:
        direct = project["project"]["optional-dependencies"]["hf"]
    except (KeyError, TypeError) as error:
        raise ManifestFailure("pyproject.toml has no hf optional dependencies") from error
    if not isinstance(direct, list) or not direct:
        raise ManifestFailure("pyproject.toml hf optional dependencies are empty")
    # BFS over (normalized name, requested extras). State is the
    # extras set already processed per package; new extras requeue.
    queue: list[tuple[str, frozenset[str], tuple[tuple[str, str], ...]]] = []
    for requirement in direct:
        canonical = (
            artifact_census._canonical_requirement(requirement)
            if isinstance(requirement, str)
            else None
        )
        if canonical is None:
            raise ManifestFailure(f"unparsable hf requirement: {requirement!r}")
        queue.append(
            (
                str(canonical[0]),
                frozenset(str(extra) for extra in _as_iterable(canonical[1])),
                _as_specifiers(canonical[2]),
            )
        )
    processed: dict[str, frozenset[str]] = {}
    closure: dict[str, tuple[str, str]] = {}
    while queue:
        if len(closure) > _MAX_WALK:
            raise ManifestFailure(f"hf closure walk exceeds {_MAX_WALK} packages")
        key, extras, specifiers = queue.pop(0)
        if key in pins:
            name, version = pins[key]
        elif key in expected:
            name, version = expected[key][0], expected[key][1]
        else:
            raise ManifestFailure(
                f"hf closure package {key} is not in the dev-hf lock; "
                "the SBOM closure must be lock-derived"
            )
        if specifiers and specifiers[0][0] != "@" and not _version_satisfies(version, specifiers):
            raise ManifestFailure(
                f"locked {name}=={version} does not satisfy declared {specifiers}"
            )
        closure[key] = (name, version)
        if extras <= processed.get(key, frozenset()) and key in processed:
            continue
        processed[key] = processed.get(key, frozenset()) | extras
        record = records.get((key, version))
        if record is None:
            raise ManifestFailure(f"hash truth has no release {name}=={version}")
        requires_dist = record.get("requires_dist")
        if not isinstance(requires_dist, list):
            raise ManifestFailure(f"hash truth requires_dist for {name} is malformed")
        for edge in requires_dist:
            if not isinstance(edge, dict) or set(edge) not in (
                {"name", "extras", "marker", "specifier"},
                {"name", "extras", "marker", "specifier", "url"},
            ):
                raise ManifestFailure(f"hash truth edge for {name} is malformed")
            if (
                not isinstance(edge["name"], str)
                or not isinstance(edge["marker"], str)
                or not isinstance(edge["specifier"], str)
                or not isinstance(edge["extras"], list)
                or not all(isinstance(extra, str) for extra in edge["extras"])
            ):
                # BH23-26: extras-as-string iterated per character.
                raise ManifestFailure(f"hash truth edge for {name} is malformed")
            if not _marker_eval(edge["marker"], processed[key]):
                continue
            if edge.get("url"):
                raise ManifestFailure(
                    f"hf closure edge {name} -> {edge['name']} is a direct "
                    "reference, not a lock-derived pin"
                )
            dep_specifiers = (
                artifact_census._canonical_specifiers(str(edge["specifier"]))
                if edge["specifier"]
                else ()
            )
            if dep_specifiers is None:
                raise ManifestFailure(f"hash truth specifier for {name} is malformed")
            queue.append(
                (
                    _normalize(edge["name"]),
                    frozenset(_normalize(extra) for extra in edge["extras"]),
                    dep_specifiers,
                )
            )
    for key, (name, version) in closure.items():
        if key in expected:
            if expected[key][1] != version:
                raise ManifestFailure(
                    f"{name} is {expected[key][1]} in pylock.toml but {version} "
                    "in the dev-hf lock; one component cannot carry both"
                )
            continue
        license_value, license_source = _record_license(records, name, version)
        expected[key] = (name, version, "hf", license_value, license_source)
    return expected


def build_sbom(
    source: Path,
    package_version: str,
) -> tuple[dict[str, Any], list[str]]:
    """Build the CycloneDX SBOM from source locks; no network fetch.

    Returns (sbom, unresolved license names). The component set is
    ``_expected_components(source)`` verbatim, so emit and
    verify+source derive the identical expectation (BH22-10).
    """
    expected = _expected_components(source)
    components = [
        _component(
            name,
            version,
            closure,
            "excluded" if closure == "dev" else "optional",
            license_value,
            license_source,
        )
        for name, version, closure, license_value, license_source in expected.values()
    ]
    components.sort(key=lambda c: str(c["name"]).lower())
    unresolved = sorted(
        name for name, _v, _c, license_value, _s in expected.values() if license_value is None
    )
    with (source / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    declared_license = project.get("project", {}).get("license")
    if not isinstance(declared_license, str) or not _is_spdx_expression(declared_license):
        raise ManifestFailure("pyproject.toml declares no SPDX license for the SBOM root component")
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "model-protocol-lab",
                "version": package_version,
                "licenses": [_license_entry(declared_license)],
                "purl": f"pkg:pypi/model-protocol-lab@{package_version}",
            }
        },
        "components": components,
    }
    return sbom, unresolved


# Exact producer shapes (tools/artifact_smoke.py report lines). The
# origin line also accepts the _read_result-normalized form stored in
# emitted manifests. Bare prefixes prove nothing (BH19-6); the legacy
# scratch-path origin shape is retired with the downgrade refusals.
_SMOKE_PATTERNS = (
    r"origin: (?:package, cli and mcp_server resolve in the isolated venv"
    r"|verified in the isolated artifact environment)",
    r"version: installed \S+ == wheel METADATA",
    r"help: top level plus [1-9][0-9]* subcommands render",
    r"catalog: [1-9][0-9]* bytes, byte-identical to the source tree",
    r"fixtures build \+ inspect: round-trip on external inputs",
    r"diff-reports: the sample report compares identical to its copy",
    r"pack \+ verify --bundle: the sealed sample report verifies",
    r"mcp: model-protocol-lab-mcp --self-test passes",
)
_SCOPE_LINE = re.compile(
    r"scope: ([0-9]+) of ([0-9]+) dev-layer modules "
    r"\(([0-9]+) checkout-only, ([0-9]+) hf-layer excluded by layer\)"
)
_EXECUTED_LINE = re.compile(r"run: executed ([0-9]+), skipped ([0-9]+)")


def _expected_scope(source: Path) -> tuple[int, int, int, int]:
    """(selected, dev, checkout-only, hf) recomputed from source declarations."""
    checkout = sdist_scope.parse_checkout_only(
        (source / "tests" / "CHECKOUT_ONLY").read_text(encoding="utf-8")
    )
    in_scope, hf = sdist_scope.layer_scope(
        (source / "tests" / "test_layers.json").read_text(encoding="utf-8")
    )
    excluded = {module for module, _reason in checkout} | set(hf)
    selected = [module for module in in_scope if module not in excluded]
    return len(selected), len(in_scope), len(checkout), len(hf)


def _component_properties(component: Any) -> dict[str, str] | None:
    """The component's mpl properties, or None if not exactly two.

    One reader for every claim (BH21-19): a duplicate ``mpl:closure``
    must not read last-wins for shape and first-wins for source.
    Exactly the producer's two properties, each once, exact keys,
    string values -- anything else is malformed, never resolved.
    """
    if not isinstance(component, dict):
        return None
    properties = component.get("properties")
    if not isinstance(properties, list) or len(properties) != 2:
        return None
    result: dict[str, str] = {}
    for entry in properties:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"name", "value"}
            or not isinstance(entry.get("name"), str)
            or not isinstance(entry.get("value"), str)
            or entry["name"] in result
        ):
            return None
        result[entry["name"]] = entry["value"]
    return result if set(result) == {"mpl:closure", "mpl:license-source"} else None


def _license_value(licenses: Any) -> str | None:
    """Canonical license string of an exact licenseChoice, or None.

    Exactly one entry, exactly one of ``license``/``expression``
    (both present is not valid CycloneDX), the license object
    exactly ``{"id": <SPDX>}`` or ``{"name": "NOASSERTION"}`` -- no
    extra keys a consumer might read instead (BH21-5/B21-5).
    """
    if not isinstance(licenses, list) or len(licenses) != 1 or not isinstance(licenses[0], dict):
        return None
    entry = licenses[0]
    if set(entry) == {"license"}:
        license_object = entry["license"]
        if license_object == {"name": "NOASSERTION"}:
            return "NOASSERTION"
        if (
            isinstance(license_object, dict)
            and set(license_object) == {"id"}
            and license_object.get("id") in _SPDX_IDS
        ):
            return str(license_object["id"])
        return None
    if set(entry) == {"expression"}:
        expression = entry["expression"]
        if isinstance(expression, str) and _is_spdx_expression(expression):
            return expression
    return None


_VERSION_PARTS = re.compile(
    r"(?:([0-9]+)!)?([0-9]+(?:\.[0-9]+)*)"
    r"(?:(a|b|c|rc|alpha|beta|pre|preview)([0-9]*))?"
    r"(?:\.post([0-9]*))?(?:\.dev([0-9]*))?"
    r"(?:\+([a-z0-9]+(?:\.[a-z0-9]+)*))?"
)

# B27-4: the full PEP 440 spelling grammar packaging accepts --
# surrounding whitespace, a leading v, [-_.] separators around
# pre/post/dev labels, the implicit post form (3.12-1), r/rev
# post labels, and [-_.] local separators. Recorded requires_dist
# markers reach _marker_eval verbatim (canonicalization preserves
# the literal), so the SBOM derivation must read these spellings
# as packaging does instead of treating them as unparsable.
_VERSION_SPELLING = re.compile(
    r"\s*v?(?:([0-9]+)!)?([0-9]+(?:\.[0-9]+)*)"
    r"(?:[-_.]?(alpha|a|beta|b|preview|pre|c|rc)[-_.]?([0-9]*))?"
    r"(?:-([0-9]+)|[-_.]?(?:post|rev|r)[-_.]?([0-9]*))?"
    r"(?:[-_.]?dev[-_.]?([0-9]*))?"
    r"(?:\+([a-z0-9]+(?:[-_.][a-z0-9]+)*))?"
    r"\s*"
)


def _normalize_version_spelling(version: str) -> str | None:
    """Canonical spelling of a PEP 440 version literal, or None.

    Rewrites every spelling packaging accepts to the plain form
    ``_VERSION_PARTS`` reads (``v3.12`` -> ``3.12``, ``3.12-1``
    -> ``3.12.post1``, ``3.12-a1`` -> ``3.12a1``); a spelling
    packaging rejects (``3.12_1``, ``v``) stays None.
    """
    match = _VERSION_SPELLING.fullmatch(version.lower())
    if match is None:
        return None
    epoch, release, pre_label, pre_num, implicit_post, post_num, dev_num, local = match.groups()
    parts = [f"{epoch}!" if epoch else "", release]
    if pre_label:
        parts.append(f"{pre_label}{pre_num or 0}")
    post = implicit_post if implicit_post is not None else post_num
    if post is not None:
        parts.append(f".post{post or 0}")
    if dev_num is not None:
        parts.append(f".dev{dev_num or 0}")
    if local:
        parts.append("+" + re.sub(r"[-_.]", ".", local))
    return "".join(parts)


def _version_key(version: str) -> tuple[Any, ...] | None:
    """PEP 440-lite ordering key, or None if not a release version.

    BH23-26: a dev-only release (``1.0.dev1``) sorts before any
    pre-release of the same release, and a local segment orders
    after the public version it qualifies.
    """
    normalized = _normalize_version_spelling(version)
    if normalized is None:
        return None
    match = _VERSION_PARTS.fullmatch(normalized)
    if match is None:
        return None
    # BH25-25: a hostile 5,000-digit segment must fail closed as
    # unparsable, never raise the int-conversion limit as a raw
    # ValueError. Segments past 18 digits are refused rather than
    # compared (no recorded version approaches that width).
    if any(len(part) > 18 for part in re.findall(r"[0-9]+", version)):
        return None
    epoch = int(match.group(1) or 0)
    release = tuple(int(part) for part in match.group(2).split("."))
    # BH24-19: trailing zeros carry no ordering content at any
    # segment count (1.0.0.0.0.0.0.0.0 == 1.0); a fixed pad width
    # made nine-segment releases compare greater than 1.0.
    while len(release) > 1 and release[-1] == 0:
        release = release[:-1]
    pre_label = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}.get(
        match.group(3) or "", match.group(3)
    )
    post = int(match.group(5) or 0) if match.group(5) is not None else -1
    dev = int(match.group(6) or 0) if match.group(6) is not None else 10**9
    if pre_label:
        pre = ({"a": 0, "b": 1, "rc": 2}[pre_label], int(match.group(4) or 0))
    elif post == -1 and match.group(6) is not None:
        pre = (-1, 0)
    else:
        pre = (3, 0)
    local = match.group(7)
    # BH25-25: PEP 440 local ordering puts alphanumeric segments
    # before numeric ones (1.0+abc < 1.0+1); the tags were inverted.
    local_key: tuple[tuple[int, Any], ...] = (
        tuple((1, int(part)) if part.isdigit() else (0, part) for part in local.split("."))
        if local
        else ()
    )
    return (epoch, release, pre, post, dev, local_key)


def _version_satisfies(version: str, specifiers: tuple[tuple[str, str], ...]) -> bool:
    """Whether a version satisfies a canonical specifier set.

    Fail-closed on unparsable versions/specifiers and on ``===``
    (arbitrary equality is not a version claim verify can bind).
    BH23-26: prefix matching compares release segments only
    (``1.0a1 ==1.0.*``), and ``==`` without a local segment in the
    specifier ignores the candidate's local segment while a
    specifier local segment must match exactly (PEP 440).
    """
    # B27-4: candidate and specifier spellings normalize the same
    # way _version_key reads them, so segment extraction below
    # sees the plain form (v3.12.*, " 3.12 ", 3.12-1).
    normalized_version = _normalize_version_spelling(version)
    if normalized_version is None:
        return False
    version = normalized_version
    key = _version_key(version)
    if key is None:
        return False
    for operator, wanted in specifiers:
        wanted_prefix = wanted.endswith(".*")
        normalized_wanted = _normalize_version_spelling(wanted.removesuffix(".*"))
        if normalized_wanted is None:
            return False
        wanted = normalized_wanted + (".*" if wanted_prefix else "")
        wanted_key = _version_key(wanted.removesuffix(".*"))
        if wanted_key is None:
            return False
        # BH25-25: a local segment in an ordering specifier is
        # not a packaging specifier shape; fail closed.
        if operator in ("<", "<=", ">", ">=", "~=") and wanted_key[5]:
            return False
        if operator in ("==", "!=") and wanted.endswith(".*"):
            # BH24-19: prefix matching binds the epoch too
            # (1!1.0 does not satisfy ==1.0.*) and compares the
            # candidate's own release segments, zero-padded to the
            # prefix width, never digit-filtered spellings.
            wanted_match = _VERSION_PARTS.fullmatch(wanted.removesuffix(".*").lower())
            candidate_match = _VERSION_PARTS.fullmatch(version.lower())
            if wanted_match is None or candidate_match is None:
                return False
            # BH28-16: a prefix carrying a pre/post/dev/local
            # segment never matches (packaging marker semantics:
            # == "3.12a1.*" is False for every candidate), so the
            # != form holds; returning False for both operators
            # under-included a dependency gated by !=.
            prefix = tuple(int(part) for part in wanted_match.group(2).split("."))
            candidate = tuple(int(part) for part in candidate_match.group(2).split("."))
            candidate += (0,) * max(0, len(prefix) - len(candidate))
            matched = (
                not any(wanted_match.group(group) for group in (3, 5, 6, 7))
                and key[0] == wanted_key[0]
                and candidate[: len(prefix)] == prefix
            )
            ok = matched if operator == "==" else not matched
        elif operator in ("==", "!="):
            matched = key == wanted_key if wanted_key[5] else key[:5] == wanted_key[:5]
            ok = matched if operator == "==" else not matched
        elif operator in (">=", "<="):
            # BH25-25: an inclusive bound without a local segment
            # ignores the candidate's local segment (1.0+abc
            # satisfies <=1.0, as packaging judges it).
            left = key if wanted_key[5] else key[:5]
            right = wanted_key if wanted_key[5] else wanted_key[:5]
            ok = left >= right if operator == ">=" else left <= right
        elif operator == ">":
            # BH24-19: exclusive bounds exclude the boundary's own
            # post/local forms (1.0.post1 and 1.0+abc are not >1.0).
            ok = key > wanted_key and not (
                wanted_key[2] == (3, 0)
                and wanted_key[3] == -1
                and key[0] == wanted_key[0]
                and key[1] == wanted_key[1]
                and (key[3] >= 0 or key[5])
            )
        elif operator == "<":
            # BH24-19: exclusive bounds exclude the boundary's own
            # pre/dev forms (2.0a1 is not <2.0).
            ok = key < wanted_key and not (
                wanted_key[2] == (3, 0)
                and wanted_key[3] == -1
                and key[0] == wanted_key[0]
                and key[1] == wanted_key[1]
                and key[2][0] < 3
            )
        elif operator == "~=":
            wanted_match = _VERSION_PARTS.fullmatch(wanted.lower())
            if wanted_match is None:
                return False
            segments = [int(part) for part in wanted_match.group(2).split(".")]
            if len(segments) < 2:
                return False
            upper_segments = [*segments[:-2], segments[-2] + 1]
            epoch_prefix = f"{wanted_match.group(1)}!" if wanted_match.group(1) else ""
            upper_key = _version_key(epoch_prefix + ".".join(str(part) for part in upper_segments))
            # BH25-25: the compatible-release upper bound excludes
            # its own pre/dev forms like ``<`` does (2.0a1 does
            # not satisfy ~=1.0); a candidate below the wanted
            # version's own pre forms is likewise excluded by the
            # lower comparison through the ordering key.
            ok = (
                upper_key is not None
                and wanted_key <= key < upper_key
                and not (key[0] == upper_key[0] and key[1] == upper_key[1] and key[2][0] < 3)
            )
        else:
            return False
        if not ok:
            return False
    return True


def _expected_subcommands(source: Path) -> int | None:
    """Top-level subcommand count from cli_parser.py, or None.

    Static census (BH22-23): ``sub.add_parser("<literal>")`` calls
    in ``model_protocol_lab/cli_parser.py`` -- the same set the
    smoke probe reads from ``action.choices``. Any non-literal
    registration on ``sub`` makes the count underivable (None,
    fail-closed at the caller), never a guess.
    """
    try:
        tree = ast.parse((source / "model_protocol_lab" / "cli_parser.py").read_text("utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return None
    count = 0
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "sub"
        ):
            continue
        if (
            not node.args
            or not isinstance(node.args[0], ast.Constant)
            or not isinstance(node.args[0].value, str)
        ):
            return None
        count += 1
    return count or None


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


def _expected_catalog_bytes(source: Path) -> int | None:
    """Catalog stdout length recomputed from the source tree.

    The smoke producer byte-compares the installed catalog against
    ``main(["catalog"])`` run from the source tree; emit and
    verify+source recompute the same quantity the same way
    (BH22-23), in a bounded subprocess with an allowlisted
    environment. Supplying ``--source`` therefore executes the
    source tree's catalog command -- stated, bounded (timeout,
    output cap), and the only honest derivation: the catalog is
    generated, not a committed file whose size could be read.
    """
    env = {key: os.environ[key] for key in ("PATH", "SystemRoot", "windir") if key in os.environ}
    # BH25-14 sibling: source-tree code runs with an isolated HOME
    # and forced opt-outs, never the operator's token file.
    # BH28-18/24: fresh home, isolated TMPDIR, PYTHONSAFEPATH.
    env["HOME"] = _fresh_isolated_home()
    env["USERPROFILE"] = env["HOME"]
    env["TMPDIR"] = os.path.join(env["HOME"], "tmp")
    env["TEMP"] = env["TMPDIR"]
    env["TMP"] = env["TMPDIR"]
    env["USER"] = "mpl-isolated"
    env["LOGNAME"] = "mpl-isolated"
    env.update(_EGRESS_OPT_OUTS)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONSAFEPATH"] = "1"
    env["PYTHONPATH"] = str(source)
    try:
        completed = subprocess.run(  # nosec B603 -- fixed argv, shell disabled
            [
                sys.executable,
                "-c",
                "from model_protocol_lab.cli import main; raise SystemExit(main(['catalog']))",
            ],
            cwd=source,
            env=env,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or len(completed.stdout) > 16 * 1024 * 1024:
        return None
    return len(completed.stdout)


def _expected_smoke(source: Path, version: str) -> dict[str, object] | None:
    """Source-derived smoke values, or None when underivable."""
    subcommands = _expected_subcommands(source)
    catalog = _expected_catalog_bytes(source)
    if subcommands is None or catalog is None:
        return None
    return {"version": version, "subcommands": subcommands, "catalog_bytes": catalog}


def _executed_cap(source: Path) -> int | None:
    """AST test-method census of the selected scope modules.

    The executed+skipped denominator bound (BH22-23): a scope
    receipt cannot have run more tests than the selected modules
    declare. Dynamic test generation would raise the true count
    above this census; the genuine scope run must be measured
    against it when this lands (see design), and any generator
    must join the census explicitly rather than widen the cap.
    """
    try:
        checkout = sdist_scope.parse_checkout_only(
            (source / "tests" / "CHECKOUT_ONLY").read_text(encoding="utf-8")
        )
        in_scope, hf = sdist_scope.layer_scope(
            (source / "tests" / "test_layers.json").read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, sdist_scope.ScopeFailure):
        return None
    excluded = {module for module, _reason in checkout} | set(hf)
    total = 0
    for module in in_scope:
        if module in excluded:
            continue
        try:
            tree = ast.parse((source / "tests" / module).read_text("utf-8"))
        except (OSError, UnicodeError, SyntaxError):
            return None
        total += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test")
        )
    return total or None


def _result_report_ok(
    tool: str,
    result: dict[str, Any],
    expected_scope: tuple[int, int, int, int] | None = None,
    expected_smoke: dict[str, object] | None = None,
    executed_cap: int | None = None,
) -> bool:
    """Whether a verification receipt proves its exercised denominator.

    Smoke lines must fullmatch the exact producer shapes, once each.
    A scope receipt must carry one scope line whose arithmetic holds
    (1 <= selected <= dev, dev-selected <= checkout-only), at least
    one executed test per selected module, and -- when the caller
    supplies the source-recomputed scope -- exactly that scope, so
    the sdist cannot declare its own denominator (BH19-6). Without
    ``expected_scope`` the check is shape+arithmetic only; that
    residual is disclosed in the claim vocabulary (BH19-10).
    """
    report = result.get("report")
    if (
        not isinstance(report, list)
        or not report
        or any(not isinstance(line, str) or not line.strip() for line in report)
    ):
        return False
    if tool == "artifact_smoke":
        # Exactly the producer's lines: an extra line is a claim
        # emit never made, not decoration (B21-9). Values bind when
        # the caller supplies source-derived expectations (BH22-23):
        # version always (wheel/manifest identity), subcommand count
        # and catalog bytes with source. Without expectations this
        # is shape-only and the claim vocabulary says so.
        if not (
            len(report) == len(_SMOKE_PATTERNS)
            and all(
                sum(re.fullmatch(pattern, line) is not None for line in report) == 1
                for pattern in _SMOKE_PATTERNS
            )
        ):
            return False
        if expected_smoke is None:
            return True
        version_line = next(line for line in report if line.startswith("version:"))
        if version_line != f"version: installed {expected_smoke['version']} == wheel METADATA":
            return False
        if "subcommands" in expected_smoke:
            help_line = next(line for line in report if line.startswith("help:"))
            if help_line != (
                f"help: top level plus {expected_smoke['subcommands']} subcommands render"
            ):
                return False
        if "catalog_bytes" in expected_smoke:
            catalog_line = next(line for line in report if line.startswith("catalog:"))
            if catalog_line != (
                f"catalog: {expected_smoke['catalog_bytes']} bytes, "
                "byte-identical to the source tree"
            ):
                return False
        return True
    if tool == "sdist_scope":
        if len(report) != 5:  # scope, origin, collection, executed, green
            return False
        scopes = [match for line in report if (match := _SCOPE_LINE.fullmatch(line))]
        executed = [match for line in report if (match := _EXECUTED_LINE.fullmatch(line))]
        if len(scopes) != 1 or len(executed) != 1:
            return False
        selected, dev, checkout, hf = (int(group) for group in scopes[0].groups())
        ran = int(executed[0].group(1))
        skipped = int(executed[0].group(2))
        return (
            "collection: zero errors" in report
            and (
                "origin: model_protocol_lab/__init__.py in the isolated venv site-packages"
                in report
                or "origin: verified in the isolated artifact environment" in report
            )
            and 1 <= selected <= dev
            and dev - selected <= checkout
            and ran >= selected
            and (executed_cap is None or ran + skipped <= executed_cap)
            and (expected_scope is None or (selected, dev, checkout, hf) == expected_scope)
            and _scope_tests_executed(result)
        )
    return False


def _scope_tests_executed(result: dict[str, Any]) -> bool:
    # A phase marker alone does not prove the suite ran green:
    # require the report's own "run: green" line in both shapes
    # (movement review 2026-12-16; local_ci already did).
    report = result.get("report")
    green = isinstance(report, list) and "run: green" in report
    if "phase" in result:
        return result["phase"] == "run" and green
    # Older result files recorded execution only in the report text.
    return green


def _read_result(
    path: Path,
    tool: str,
    artifact: Path,
    expected_scope: tuple[int, int, int, int] | None = None,
    expected_smoke: dict[str, object] | None = None,
    executed_cap: int | None = None,
) -> dict[str, Any]:
    """Load a verification tool's result JSON and check its artifact binding."""
    if not path.is_file():
        raise ManifestFailure(f"{tool} result is missing: {path}")
    try:
        data = _as_object(decode_json(path.read_bytes()))
    except (OSError, ValueError, RecursionError) as error:
        raise ManifestFailure(f"{tool} result is unreadable: {error}") from error
    if data.get("tool") != tool or data.get("result") != "passed":
        raise ManifestFailure(f"{tool} result does not record a pass: {path}")
    # Emit/verify symmetry (BH22-23): emit exact-key-checks the
    # receipt shape verify's document-shape claim requires, so emit
    # can never produce a manifest its own verify refuses.
    expected_keys = (
        {"tool", "artifact", "report", "result"}
        if tool == "artifact_smoke"
        else {"tool", "phase", "artifact", "report", "result"}
    )
    if set(data) != expected_keys or (tool == "sdist_scope" and data.get("phase") != "run"):
        raise ManifestFailure(f"{tool} result keys are not the producer shape: {path}")
    bound = _as_object(data.get("artifact"))
    if set(bound) != {"name", "sha256"}:
        raise ManifestFailure(f"{tool} result artifact keys are not the producer shape: {path}")
    if bound.get("name") != artifact.name or bound.get("sha256") != _sha256_file(artifact):
        raise ManifestFailure(
            f"{tool} result is bound to a different artifact than {artifact.name}"
        )
    if not _result_report_ok(tool, data, expected_scope, expected_smoke, executed_cap):
        raise ManifestFailure(f"{tool} result does not prove its exercised denominator")
    # Normalize only the exact producer origin lines (they name the
    # caller's isolated venv); any other origin line already failed
    # _result_report_ok above (legacy scratch-path shape retired).
    report = data.get("report")
    if isinstance(report, list):
        data["report"] = [
            "origin: verified in the isolated artifact environment"
            if line
            in (
                "origin: package, cli and mcp_server resolve in the isolated venv",
                "origin: model_protocol_lab/__init__.py in the isolated venv site-packages",
            )
            else line
            for line in report
        ]
    return data


def _dump(data: dict[str, Any]) -> bytes:
    """Deterministic JSON bytes (sorted keys, 2-space indent, final newline)."""
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _valid_epoch(value: object) -> bool:
    return type(value) is int and 0 <= value <= MAX_SOURCE_DATE_EPOCH


def _distributions(dist: Path) -> tuple[Path, Path]:
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ManifestFailure(f"dist must hold exactly one wheel and one sdist: {dist}")
    return wheels[0], sdists[0]


def _copy_distributions(wheel: Path, sdist: Path, work: Path) -> tuple[Path, Path]:
    wheel_copy, sdist_copy = work / wheel.name, work / sdist.name
    shutil.copyfile(wheel, wheel_copy)
    shutil.copyfile(sdist, sdist_copy)
    return wheel_copy, sdist_copy


def emit_manifest(
    *,
    dist: Path,
    source: Path,
    commit: str,
    epoch: int,
    build_record_path: Path,
    smoke_result_path: Path,
    scope_result_path: Path,
) -> Path:
    """Emit dist/artifact-manifest.json + dist/sbom.cdx.json; returns the manifest path.

    Parameters
    ----------
    dist
        Directory containing the built wheel and source distribution.
    source
        Checkout that supplied the artifacts and declared dependencies.
    commit
        Commit from which the distributions were built.
    epoch
        Recorded source-date epoch used for reproducibility.
    build_record_path
        Machine-readable build provenance.
    smoke_result_path
        Installed wheel smoke receipt.
    scope_result_path
        Executed source-distribution test-scope receipt.
    Returns
    -------
    Path
        The written manifest path. The SBOM is written beside it.

    Raises
    ------
    ManifestFailure
        A distribution or evidence receipt fails its binding checks.
    """
    wheel, sdist = _distributions(dist)
    with tempfile.TemporaryDirectory(prefix="mpl_manifest_inputs_") as directory:
        inputs = _copy_distributions(wheel, sdist, Path(directory))
        manifest, sbom_bytes = _manifest_documents(
            *inputs,
            source=source,
            commit=commit,
            epoch=epoch,
            build_record_path=build_record_path,
            smoke_result_path=smoke_result_path,
            scope_result_path=scope_result_path,
        )
    for artifact, entry in zip((wheel, sdist), manifest["artifacts"], strict=True):
        if _sha256_file(artifact) != entry["sha256"]:
            raise ManifestFailure(f"{artifact.name} changed during manifest generation")
    (dist / _SBOM_NAME).write_bytes(sbom_bytes)
    manifest_path = dist / "artifact-manifest.json"
    manifest_path.write_bytes(_dump(manifest))
    return manifest_path


def _manifest_documents(
    wheel: Path,
    sdist: Path,
    *,
    source: Path,
    commit: str,
    epoch: int,
    build_record_path: Path,
    smoke_result_path: Path,
    scope_result_path: Path,
) -> tuple[dict[str, Any], bytes]:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ManifestFailure("commit is not a full lowercase SHA")
    head = _git_head(source)
    if head is not None and head != commit:
        raise ManifestFailure("commit does not match the source checkout HEAD")
    wheel_name, wheel_version = _wheel_identity(wheel)
    sdist_name, sdist_version = _sdist_identity(sdist)
    with (source / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    tree_name, tree_version = str(project["name"]), str(project["version"])
    if not (wheel_version == sdist_version == tree_version):
        raise ManifestFailure(
            f"version disagreement: wheel {wheel_version}, sdist {sdist_version}, "
            f"tree {tree_version}"
        )
    if _normalize(wheel_name) != _normalize(tree_name) or _normalize(sdist_name) != _normalize(
        tree_name
    ):
        raise ManifestFailure(
            f"package name disagreement: wheel {wheel_name}, sdist {sdist_name}, tree {tree_name}"
        )
    try:
        record = decode_json(build_record_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestFailure(f"build record is unreadable: {error}") from error
    if not isinstance(record, dict):
        raise ManifestFailure("build record is not a JSON object")
    if set(record) != {
        "tool",
        "version",
        "epoch",
        "source_tree_digest",
        "sdist",
        "wheel",
        "census_findings",
        "verdict",
    } or any(
        set(_as_object(record.get(label))) != {"name", "sha256_run1", "sha256_run2"}
        for label in ("wheel", "sdist")
    ):
        raise ManifestFailure("build record keys are not the producer shape")
    if record.get("tool") != "release_build" or record.get("version") != tree_version:
        raise ManifestFailure("build record tool or package version does not match the source")
    record_epoch = record.get("epoch")
    if not (_valid_epoch(epoch) and _valid_epoch(record_epoch) and record_epoch == epoch):
        raise ManifestFailure("build record epoch does not match the manifest epoch")
    if record.get("verdict") != "identical":
        raise ManifestFailure(
            "build record does not record the reproducibility verdict 'identical'"
        )
    digests = {artifact.name: _sha256_file(artifact) for artifact in (wheel, sdist)}
    for label, artifact in (("wheel", wheel), ("sdist", sdist)):
        entry = _as_object(record.get(label))
        digest = digests[artifact.name]
        if (
            entry.get("name") != artifact.name
            or entry.get("sha256_run1") != digest
            or entry.get("sha256_run2") != digest
        ):
            raise ManifestFailure(
                f"build record's {label} hashes do not match the artifact in dist"
            )
    if record.get("census_findings") != []:
        raise ManifestFailure("build record census findings are not exactly []")
    if "source_tree_digest" not in record:
        raise ManifestFailure("legacy build record refused: no source_tree_digest")
    source_digest = _tree_digest(source)
    if record["source_tree_digest"] != source_digest:
        raise ManifestFailure("build record source tree digest does not match the source")
    expected_smoke = _expected_smoke(source, tree_version)
    if expected_smoke is None:
        raise ManifestFailure("smoke expectations are not derivable from the source tree")
    smoke = _read_result(smoke_result_path, "artifact_smoke", wheel, expected_smoke=expected_smoke)
    try:
        expected_scope = _expected_scope(source)
    except (OSError, UnicodeError, sdist_scope.ScopeFailure) as error:
        raise ManifestFailure(f"source scope declaration unreadable: {error}") from error
    cap = _executed_cap(source)
    if cap is None:
        raise ManifestFailure("executed-test denominator is not derivable from the source tree")
    scope = _read_result(scope_result_path, "sdist_scope", sdist, expected_scope, executed_cap=cap)
    findings = (
        artifact_census.check_source_tree(source)
        + artifact_census.check_wheel(wheel, source)
        + artifact_census.check_sdist(sdist, source)
    )
    if findings:
        raise ManifestFailure(f"artifact census failed: {'; '.join(findings)}")
    wheel_members = _member_digests(wheel)
    sdist_members = _member_digests(sdist)
    sbom, unresolved = build_sbom(source, tree_version)
    if _tree_digest(source) != source_digest:
        raise ManifestFailure("source tree changed during manifest generation")
    sbom_bytes = _dump(sbom)
    manifest = {
        "schema": _SCHEMA,
        "package": {"name": tree_name, "version": tree_version},
        "artifacts": [
            {
                "name": wheel.name,
                "sha256": digests[wheel.name],
                "size": wheel.stat().st_size,
                "media_type": "application/zip",
                "members": wheel_members,
            },
            {
                "name": sdist.name,
                "sha256": digests[sdist.name],
                "size": sdist.stat().st_size,
                "media_type": "application/gzip",
                "members": sdist_members,
            },
        ],
        "source": {
            "repository": _REPOSITORY,
            "commit": commit,
            "source_date_epoch": epoch,
            "tree_digest": source_digest,
            "tree_digest_version": DIGEST_VERSION,
        },
        "builder": {
            "tool": "tools/release_build.py",
            "tool_sha256": _sha256_file(source / "tools" / "release_build.py"),
            "interpreter": sys.version.split()[0],
            "pinned_requirements": _pinned_requirements(source),
        },
        "reproducibility": {
            "verdict": "identical",
            "epoch": epoch,
            "wheel_sha256": record["wheel"]["sha256_run1"],
            "sdist_sha256": record["sdist"]["sha256_run1"],
            "source_tree_digest": source_digest,
            "conditions": _CONDITIONS,
        },
        "verification": {
            "census": {
                "result": "passed",
                "unexpected": 0,
                "wheel_members": len(wheel_members),
                "sdist_members": len(sdist_members),
            },
            "origin_smoke": smoke,
            "sdist_scope": scope,
            "pack_ceilings": _pack_ceilings(source),
        },
        "sbom": {
            "file": _SBOM_NAME,
            "format": _SBOM_FORMAT,
            "sha256": _sha256_bytes(sbom_bytes),
            "unresolved_licenses": unresolved,
            # The hf closure and every license are enumerated at
            # emit time (the PyPI walk verify cannot replay); record
            # them in the manifest so verify binds the SBOM to the
            # emit-time enumeration instead of shape alone (B21-5).
            "hf_components": sorted(
                f"{component['name']}@{component['version']}"
                for component in sbom["components"]
                if (_component_properties(component) or {}).get("mpl:closure") == "hf"
            ),
            "licenses": {
                str(component["name"]): {
                    "license": _license_value(component.get("licenses")),
                    "source": (_component_properties(component) or {}).get("mpl:license-source"),
                }
                for component in sbom["components"]
            },
            "notes": _SBOM_NOTES,
        },
    }
    return manifest, sbom_bytes


def _as_object(value: object) -> dict[str, Any]:
    """The value as a JSON object, or an empty object if it is not one.

    Manifest and SBOM blocks are hostile-shaped input to verify: a
    block of the wrong type is not an exception, it is a failed
    claim, so every block is coerced through here before use.
    """
    return value if isinstance(value, dict) else {}


def _git_head(source: Path) -> str | None:
    """HEAD sha of a git checkout, read from .git files, or None."""
    git = source / ".git"
    try:
        if git.is_file():
            text = git.read_text(encoding="utf-8").strip()
            if not text.startswith("gitdir:"):
                return None
            git = (source / text.removeprefix("gitdir:").strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-f]{40}", head):
            return head
        if not head.startswith("ref:"):
            return None
        ref = head.removeprefix("ref:").strip()
        ref_file = git / ref
        if ref_file.is_file():
            value = ref_file.read_text(encoding="utf-8").strip()
            return value if re.fullmatch(r"[0-9a-f]{40}", value) else None
        packed = git / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                sha, _, name = line.partition(" ")
                if name.strip() == ref and re.fullmatch(r"[0-9a-f]{40}", sha):
                    return sha
    except OSError:
        return None
    return None


def _commit_binding(source: Path, commit: object) -> tuple[bool, bool]:
    """(ok, bound): commit vs supplied git HEAD when present.

    With a git checkout, a mismatched commit fails. Without one,
    the commit is unbound provenance -- ok for tree consistency,
    never presented as proven (BH22-10 residual, stated).
    """
    if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
        return False, False
    head = _git_head(source)
    if head is None:
        return True, False
    return head == commit, True


def verify_manifest(
    *,
    dist: Path,
    manifest_path: Path,
    source: Path | None = None,
) -> list[tuple[str, bool, str]]:
    """Re-check every manifest claim; returns (claim, ok, detail) rows.

    Parameters
    ----------
    dist
        Directory containing the distributions and SBOM.
    manifest_path
        Manifest whose claims should be checked.
    source
        Optional checkout for the source identity checks.

    Returns
    -------
    list[tuple[str, bool, str]]
        Ordered triples of claim name, pass flag, and explanatory detail.
    """
    claims: list[tuple[str, bool, str]] = []

    def claim(name: str, ok: bool, detail: str = "") -> None:
        """Claim."""
        claims.append((name, ok, detail))

    try:
        data = decode_json(manifest_path.read_bytes())
    except (OSError, ValueError, RecursionError) as error:
        return [("manifest-readable", False, str(error))]
    if not isinstance(data, dict):
        return [
            (
                "manifest-readable",
                False,
                f"manifest is a {type(data).__name__}, not a JSON object",
            )
        ]
    claim("manifest-readable", True)
    claim("schema", data.get("schema") == _SCHEMA, str(data.get("schema")))
    package = _as_object(data.get("package"))
    source_record = _as_object(data.get("source"))
    source_epoch = source_record.get("source_date_epoch")
    source_digest = source_record.get("tree_digest")
    # Downgrade refusal (BH19-10): absent (v1) and 2 both fail; only
    # the current digest version binds. Nothing published needs a
    # legacy manifest verified.
    digest_version = source_record.get("tree_digest_version")
    current = type(digest_version) is int and digest_version == DIGEST_VERSION
    raw_artifacts = data.get("artifacts")
    artifacts: dict[str, dict[str, Any]] = {}
    entries_malformed = not isinstance(raw_artifacts, list)
    if isinstance(raw_artifacts, list):
        for entry in raw_artifacts:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                entries_malformed = True
                continue
            if entry["name"] in artifacts:
                # A duplicate entry silently overwrote the first
                # (movement review 2026-12-16); duplicates are
                # malformed, never last-wins.
                entries_malformed = True
                continue
            artifacts[entry["name"]] = entry
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    present = (
        not entries_malformed
        and len(wheels) == 1
        and len(sdists) == 1
        and set(artifacts)
        == {
            wheels[0].name,
            sdists[0].name,
        }
    )
    claim("artifacts-present", present, ", ".join(sorted(artifacts)))
    builder_record = _as_object(data.get("builder"))
    reproducibility_record = _as_object(data.get("reproducibility"))
    verification_record = _as_object(data.get("verification"))
    sbom_record = _as_object(data.get("sbom"))
    dist_name = re.sub(r"[-_.]+", "_", _normalize(str(package.get("name") or "")))
    canonical_names = {
        f"{dist_name}-{package.get('version')}-py3-none-any.whl": "application/zip",
        f"{dist_name}-{package.get('version')}.tar.gz": "application/gzip",
    }
    shape_ok = bool(
        set(data)
        == {
            "schema",
            "package",
            "artifacts",
            "source",
            "builder",
            "reproducibility",
            "verification",
            "sbom",
        }
        and set(package) == {"name", "version"}
        and set(source_record)
        == {"repository", "commit", "source_date_epoch", "tree_digest", "tree_digest_version"}
        and set(builder_record) == {"tool", "tool_sha256", "interpreter", "pinned_requirements"}
        and isinstance(builder_record.get("interpreter"), str)
        and re.fullmatch(
            r"3\.(?:1[1-9]|2[0-9])\.[0-9]+(?:(?:a|b|rc)[0-9]+)?", builder_record["interpreter"]
        )
        and set(reproducibility_record)
        == {
            "verdict",
            "epoch",
            "wheel_sha256",
            "sdist_sha256",
            "source_tree_digest",
            "conditions",
        }
        and reproducibility_record.get("conditions") == _CONDITIONS
        and set(verification_record) == {"census", "origin_smoke", "sdist_scope", "pack_ceilings"}
        and set(sbom_record)
        == {"file", "format", "sha256", "unresolved_licenses", "hf_components", "licenses", "notes"}
        and isinstance(sbom_record.get("hf_components"), list)
        and all(isinstance(name, str) and name for name in sbom_record["hf_components"])
        and sbom_record["hf_components"] == sorted(set(sbom_record["hf_components"]))
        and isinstance(sbom_record.get("licenses"), dict)
        and sbom_record.get("format") == _SBOM_FORMAT
        and sbom_record.get("notes") == _SBOM_NOTES
        and set(artifacts) == set(canonical_names)
        and isinstance(raw_artifacts, list)
        and [entry.get("name") for entry in raw_artifacts if isinstance(entry, dict)]
        == list(canonical_names)
        and all(
            set(entry) == {"name", "sha256", "size", "media_type", "members"}
            and type(entry.get("size")) is int
            and entry.get("media_type") == canonical_names[name]
            for name, entry in artifacts.items()
        )
        and set(_as_object(verification_record.get("origin_smoke")))
        == {"tool", "artifact", "report", "result"}
        and set(_as_object(verification_record.get("sdist_scope")))
        == {"tool", "phase", "artifact", "report", "result"}
        and all(
            set(_as_object(_as_object(verification_record.get(block)).get("artifact")))
            == {"name", "sha256"}
            for block in ("origin_smoke", "sdist_scope")
        )
    )
    claim(
        "document-shape",
        shape_ok,
        "exact key sets, canonical artifact filenames/media types, "
        "builder interpreter shape, canonical conditions and SBOM notes",
    )
    if present:
        wheel, sdist = wheels[0], sdists[0]
        sizes_ok = all(
            (dist / name).stat().st_size == entry.get("size") for name, entry in artifacts.items()
        )
        claim("artifact-sizes", sizes_ok)
        hashes_ok = all(
            _sha256_file(dist / name) == entry.get("sha256") for name, entry in artifacts.items()
        )
        claim("artifact-hashes", hashes_ok)
        members_detail = ""
        try:
            members_ok = all(
                _member_digests(dist / name) == entry.get("members")
                for name, entry in artifacts.items()
            )
        except ManifestFailure as error:
            members_ok = False
            members_detail = str(error)
        claim("artifact-members", members_ok, members_detail)
        try:
            wheel_name, wheel_version = _wheel_identity(wheel)
            sdist_name, sdist_version = _sdist_identity(sdist)
            claim(
                "package-version",
                _normalize(str(package.get("name") or ""))
                == _normalize(wheel_name)
                == _normalize(sdist_name)
                and package.get("version") == wheel_version == sdist_version,
                f"manifest {package.get('version')}, wheel {wheel_version}, sdist {sdist_version}",
            )
        except ManifestFailure as error:
            claim("package-version", False, str(error))
        # The embedded verification results are re-validated, not
        # merely hash-bound: tool, pass status, artifact name and
        # hash must all hold, exactly as _read_result enforces at
        # emit — a manifest carrying a failed or foreign result
        # under a verified receipt fails this claim.
        verification = _as_object(data.get("verification"))
        census = _as_object(verification.get("census"))
        member_counts = {
            "wheel_members": len(_as_object(artifacts[wheel.name].get("members"))),
            "sdist_members": len(_as_object(artifacts[sdist.name].get("members"))),
            "unexpected": 0,
        }
        bindings_ok = (
            members_ok
            and census.get("result") == "passed"
            and all(
                type(census.get(key)) is int and census[key] == count
                for key, count in member_counts.items()
            )
        )
        scope_expectation: tuple[int, int, int, int] | None = None
        # Version binds even without source (manifest/wheel identity);
        # help/catalog/executed bind with source (BH22-23). Without
        # source those values are shape-only -- disclosed in the
        # claim detail, never silently upgraded.
        smoke_expectation: dict[str, object] = {"version": package.get("version")}
        cap_expectation: int | None = None
        if source is not None:
            try:
                scope_expectation = _expected_scope(source)
            except (OSError, UnicodeError, sdist_scope.ScopeFailure):
                bindings_ok = False
            derived = _expected_smoke(source, str(package.get("version") or ""))
            cap_expectation = _executed_cap(source)
            if derived is None or cap_expectation is None:
                bindings_ok = False
            else:
                smoke_expectation = derived
        for block, tool, artifact in (
            ("origin_smoke", "artifact_smoke", wheel),
            ("sdist_scope", "sdist_scope", sdist),
        ):
            block_data = _as_object(verification.get(block))
            bound = _as_object(block_data.get("artifact"))
            if (
                block_data.get("tool") != tool
                or block_data.get("result") != "passed"
                or bound.get("name") != artifact.name
                or bound.get("sha256") != artifacts[artifact.name].get("sha256")
                or not _result_report_ok(
                    tool,
                    block_data,
                    scope_expectation if tool == "sdist_scope" else None,
                    smoke_expectation if tool == "artifact_smoke" else None,
                    cap_expectation if tool == "sdist_scope" else None,
                )
            ):
                bindings_ok = False
        claim(
            "verification-bindings",
            bindings_ok,
            "receipt values source-derived"
            if source is not None
            else "version bound; help/catalog/executed shape-only without source",
        )
        reproducibility = _as_object(data.get("reproducibility"))
        built_epoch = reproducibility.get("epoch")
        source_bound = (
            current
            and isinstance(source_digest, str)
            and _TREE_DIGEST.fullmatch(source_digest) is not None
            and reproducibility.get("source_tree_digest") == source_digest
        )
        claim(
            "reproducibility-binding",
            reproducibility.get("verdict") == "identical"
            and _valid_epoch(source_epoch)
            and _valid_epoch(built_epoch)
            and source_epoch == built_epoch
            and source_bound
            and isinstance(source_record.get("commit"), str)
            and re.fullmatch(r"[0-9a-f]{40}", source_record["commit"]) is not None
            and reproducibility.get("wheel_sha256") == artifacts[wheel.name].get("sha256")
            and reproducibility.get("sdist_sha256") == artifacts[sdist.name].get("sha256"),
        )
    sbom_components: list[Any] = []
    sbom_root: dict[str, Any] = {}
    sbom_block = _as_object(data.get("sbom"))
    # The declared SBOM file must be the canonical dist-local
    # name: joining an unchecked path let "../outside.json" or
    # an absolute path attest a file outside dist (movement
    # review 2026-12-16).
    sbom_declared = sbom_block.get("file", _SBOM_NAME)
    sbom_path = dist / _SBOM_NAME
    if sbom_declared != _SBOM_NAME:
        claim("sbom-digest", False, "sbom file is not the canonical dist-local name")
    elif sbom_path.is_file():
        claim("sbom-digest", _sha256_file(sbom_path) == sbom_block.get("sha256"))
        try:
            sbom = decode_json(sbom_path.read_bytes())
            root = _as_object(_as_object(_as_object(sbom).get("metadata")).get("component"))
            sbom_root = root
            components = sbom.get("components") if isinstance(sbom, dict) else None
            sbom_components = components if isinstance(components, list) else []
            unresolved = sbom_block.get("unresolved_licenses")
            noassertion: list[str] = []
            # Shape binding (BH19-10): a shapeless SBOM with a re-bound
            # digest must not pass. The hf closure cannot be recomputed
            # offline (PyPI walk); shape + uniqueness only, disclosed
            # in the manifest sbom notes.
            components_ok = (
                isinstance(sbom, dict)
                and set(sbom) == {"bomFormat", "specVersion", "version", "metadata", "components"}
                and sbom.get("bomFormat") == "CycloneDX"
                and sbom.get("specVersion") == "1.5"
                and type(sbom.get("version")) is int
                and sbom.get("version") == 1
                and set(_as_object(sbom.get("metadata"))) == {"component"}
                and set(root) == {"type", "name", "version", "licenses", "purl"}
                and root.get("type") == "application"
                and _license_value(root.get("licenses")) is not None
                and _license_value(root.get("licenses")) != "NOASSERTION"
                and root.get("purl")
                == f"pkg:pypi/{_normalize(str(package.get('name') or ''))}@{package.get('version')}"
                and isinstance(components, list)
                and bool(components)
            )
            seen_components: set[str] = set()
            if components_ok and isinstance(components, list):
                names_in_order = [str(c.get("name")) for c in components if isinstance(c, dict)]
                if names_in_order != sorted(names_in_order, key=str.lower):
                    components_ok = False
                for component in components:
                    if not isinstance(component, dict):
                        components_ok = False
                        break
                    cname, cversion = component.get("name"), component.get("version")
                    licenses = component.get("licenses")
                    license_value = _license_value(licenses)
                    license_ok = license_value is not None
                    property_map = _component_properties(component) or {}
                    closure = property_map.get("mpl:closure")
                    license_source = property_map.get("mpl:license-source")
                    noassertion_license = licenses == [{"license": {"name": "NOASSERTION"}}]
                    if (
                        set(component)
                        != {"type", "name", "version", "scope", "licenses", "purl", "properties"}
                        or not isinstance(cname, str)
                        or re.fullmatch(
                            r"[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]", cname or ""
                        )
                        is None
                        or not isinstance(cversion, str)
                        or _version_key(cversion or "") is None
                        or component.get("type") != "library"
                        or closure not in ("dev", "hf")
                        or component.get("scope")
                        != ("excluded" if closure == "dev" else "optional")
                        or license_source
                        not in (
                            "pypi:license_expression",
                            "pypi:license",
                            "pypi:classifier",
                            "unresolved",
                        )
                        or noassertion_license != (license_source == "unresolved")
                        or _component_properties(component) is None
                        or component.get("purl") != f"pkg:pypi/{_normalize(cname)}@{cversion}"
                        or _normalize(cname) in seen_components
                        or not license_ok
                    ):
                        components_ok = False
                        break
                    seen_components.add(_normalize(cname))
                    if licenses == [{"license": {"name": "NOASSERTION"}}]:
                        noassertion.append(cname)
            # BH20-21: type-check before sort/set; [1, "a"] and [[1]]
            # are a failed claim, not a TypeError out of verify.
            unresolved_names = (
                sorted(unresolved)
                if isinstance(unresolved, list)
                and all(isinstance(name, str) and name for name in unresolved)
                else None
            )
            recorded_hf = sbom_block.get("hf_components")
            actual_hf = sorted(
                f"{c.get('name')}@{c.get('version')}"
                for c in sbom_components
                if isinstance(c, dict)
                and (_component_properties(c) or {}).get("mpl:closure") == "hf"
            )
            recorded_licenses = sbom_block.get("licenses")
            actual_licenses = {
                str(c.get("name")): {
                    "license": _license_value(c.get("licenses")),
                    "source": (_component_properties(c) or {}).get("mpl:license-source"),
                }
                for c in sbom_components
                if isinstance(c, dict)
            }
            claim(
                "sbom-package",
                root.get("name") == package.get("name")
                and root.get("version") == package.get("version")
                and components_ok
                and unresolved_names is not None
                and len(set(unresolved_names)) == len(unresolved_names)
                and unresolved_names == sorted(noassertion)
                and recorded_hf == actual_hf
                and recorded_licenses == actual_licenses,
            )
        except (OSError, ValueError, RecursionError) as error:
            claim("sbom-package", False, str(error))
    else:
        claim("sbom-digest", False, f"missing {sbom_path.name}")
    if source is not None:
        try:
            matches = current and source_digest == _tree_digest(source)
            builder = _as_object(data.get("builder"))
            verification = _as_object(data.get("verification"))
            census_findings = []
            if present:
                census_findings = (
                    artifact_census.check_source_tree(source)
                    + artifact_census.check_wheel(wheel, source)
                    + artifact_census.check_sdist(sdist, source)
                )
            # BH22-10: the whole component set -- dev and hf,
            # versions, closures, licenses -- is recomputed from
            # source locks and compared exactly. Enumeration in the
            # manifest (hf_components/licenses) binds only the
            # no-source mode; with source it adds nothing and is
            # not trusted.
            try:
                expected_components = _expected_components(source)
            except ManifestFailure:
                expected_components = {}
            actual_components: dict[str, tuple[str, str, str, str | None, str]] = {}
            components_wellformed = True
            for component in sbom_components:
                if not isinstance(component, dict):
                    components_wellformed = False
                    break
                properties = _component_properties(component) or {}
                key = _normalize(str(component.get("name") or ""))
                if key in actual_components:
                    components_wellformed = False
                    break
                actual_components[key] = (
                    str(component.get("name") or ""),
                    str(component.get("version") or ""),
                    str(properties.get("mpl:closure") or ""),
                    (
                        None
                        if _license_value(component.get("licenses")) == "NOASSERTION"
                        else _license_value(component.get("licenses"))
                    ),
                    str(properties.get("mpl:license-source") or ""),
                )
            components_ok_source = bool(
                expected_components
                and components_wellformed
                and actual_components == expected_components
            )
            root_license_ok = False
            try:
                with (source / "pyproject.toml").open("rb") as handle:
                    project_table = tomllib.load(handle).get("project") or {}
                declared_license = project_table.get("license")
                if isinstance(declared_license, str):
                    root_license_ok = sbom_root.get("licenses") == [
                        _license_entry(declared_license)
                    ]
            except (OSError, tomllib.TOMLDecodeError, AttributeError):
                root_license_ok = False
            # Commit binds only when a git checkout is supplied;
            # otherwise it is a provenance label the tree digest
            # does not prove, and the claim detail says so.
            commit_ok, commit_bound = _commit_binding(source, source_record.get("commit"))
            source_ok = bool(
                components_ok_source
                and root_license_ok
                and commit_ok
                and matches
                and not census_findings
                and builder.get("tool") == "tools/release_build.py"
                and builder.get("tool_sha256")
                == _sha256_file(source / "tools" / "release_build.py")
                and builder.get("pinned_requirements") == _pinned_requirements(source)
                and verification.get("pack_ceilings") == _pack_ceilings(source)
                and source_record.get("repository") == _REPOSITORY
                and isinstance(source_record.get("commit"), str)
                and re.fullmatch(r"[0-9a-f]{40}", source_record["commit"]) is not None
            )
        except (OSError, UnicodeError, ManifestFailure) as error:
            claim("source-tree", False, f"unreadable source: {error}")
        else:
            claim(
                "source-tree",
                source_ok,
                (
                    "consistency with supplied source only; unsigned manifest, "
                    "authenticity not established; commit "
                    + (
                        "bound to supplied git HEAD"
                        if commit_bound
                        else "UNBOUND (no git checkout supplied)"
                    )
                    + ". "
                    + "; ".join(census_findings)
                ),
            )
    return claims


def _build_wheel(package_dir: Path, out_dir: Path, epoch: int) -> Path:
    """Build the wheel from an extracted sdist tree (the pinned invocation).

    BH25-16: the extracted tree is foreign code (a shipped setup.py
    executes under the backend), so the child gets an allowlisted
    env with an isolated HOME -- never ambient credentials.
    """
    env = {
        key: os.environ[key]
        for key in ("PATH", "SystemRoot", "windir", "LANG", "LC_ALL", "TZ")
        if key in os.environ
    }
    home = out_dir / ".mpl-build-home"
    tmp = out_dir / ".mpl-build-tmp"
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
    # sys.executable -m build; paths from validated dist/source args.
    subprocess.run(  # nosec B603 -- fixed argv, shell disabled
        [
            sys.executable,
            "-m",
            "build",
            "--no-isolation",
            "--wheel",
            "--outdir",
            str(out_dir),
            str(package_dir),
        ],
        check=True,
        env=env,
        capture_output=True,
    )
    wheels = sorted(out_dir.glob("*.whl"))
    if len(wheels) != 1:
        raise ManifestFailure(f"from-sdist rebuild produced {len(wheels)} wheels")
    return wheels[0]


def _zip_timestamps(path: Path) -> dict[str, tuple[int, ...]]:
    """Zip entry timestamps per member of a wheel."""
    with zipfile.ZipFile(path) as archive:
        return {info.filename: info.date_time for info in archive.infolist()}


def rebuild_check(
    *,
    dist: Path,
    manifest_path: Path,
    epoch: int,
    work: Path | None = None,
    builder: Callable[[Path, Path, int], Path] = _build_wheel,
) -> list[str]:
    """Rebuild the wheel from the sdist under the declared conditions.

    Returns the report lines on byte-identity; raises ManifestFailure
    naming the differing members on a content mismatch, or carrying
    the metadata-only explanation when only archive metadata differs.

    Parameters
    ----------
    dist
        Directory containing the original wheel and source archive.
    manifest_path
        Manifest that binds the build epoch and artifact identities.
    epoch
        Source-date epoch supplied to the rebuild.
    work
        Optional scratch parent for extraction and rebuilding.
    builder
        Callback that builds one wheel from extracted sources.

    Returns
    -------
    list[str]
        Report lines describing the byte-identical rebuild.

    Raises
    ------
    ManifestFailure
        The evidence does not bind the rebuild, or the rebuilt wheel differs.
    """
    try:
        data = decode_json(manifest_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestFailure(f"manifest is unreadable: {error}") from error
    if not isinstance(data, dict):
        raise ManifestFailure("manifest is not a JSON object")
    source_epoch = _as_object(data.get("source")).get("source_date_epoch")
    built_epoch = _as_object(data.get("reproducibility")).get("epoch")
    if not (
        _valid_epoch(epoch)
        and _valid_epoch(source_epoch)
        and _valid_epoch(built_epoch)
        and epoch == source_epoch == built_epoch
    ):
        raise ManifestFailure("rebuild epoch does not match the manifest")
    entries: dict[str, dict[str, Any]] = {}
    raw_entries = data.get("artifacts")
    if isinstance(raw_entries, list):
        for entry in raw_entries:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                entries[entry["name"]] = entry
    wheel, sdist = _distributions(dist)
    if work is not None:
        work = work.resolve()
        work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mpl_rebuild_check_", dir=work) as directory:
        scratch = Path(directory)
        inputs = _copy_distributions(wheel, sdist, scratch)
        for artifact in inputs:
            entry = entries.get(artifact.name)
            if entry is None or entry.get("sha256") != _sha256_file(artifact):
                raise ManifestFailure(
                    f"{artifact.name} does not match the manifest; refusing to rebuild"
                )
        report = _rebuild_in_work(*inputs, entries[wheel.name], epoch, scratch, builder)
    for artifact in (wheel, sdist):
        if _sha256_file(artifact) != entries[artifact.name]["sha256"]:
            raise ManifestFailure(f"{artifact.name} changed during the rebuild check")
    return report


def _rebuild_in_work(
    wheel: Path,
    sdist: Path,
    entry: dict[str, Any],
    epoch: int,
    work: Path,
    builder: Callable[[Path, Path, int], Path],
) -> list[str]:
    extract = work / "extract"
    extract.mkdir()
    try:
        with tarfile.open(sdist, "r:gz") as archive:
            archive.extractall(extract, filter="data")
    except (tarfile.TarError, OSError, ValueError) as error:
        raise ManifestFailure(f"sdist extraction refused (data filter): {error}") from error
    roots = sorted(p for p in extract.iterdir() if p.is_dir())
    if len(roots) != 1:
        raise ManifestFailure("sdist does not hold exactly one top-level directory")
    package_dir = roots[0]
    for root, dirs, files in os.walk(package_dir):
        for name in dirs + files:
            os.utime(Path(root) / name, (epoch, epoch))
    os.utime(package_dir, (epoch, epoch))
    out_dir = work / "out"
    out_dir.mkdir()
    rebuilt = builder(package_dir, out_dir, epoch)
    raw_members = entry.get("members")
    expected_members = raw_members if isinstance(raw_members, dict) else {}
    rebuilt_members = _member_digests(rebuilt)
    differing = sorted(
        name
        for name in set(expected_members) | set(rebuilt_members)
        if expected_members.get(name) != rebuilt_members.get(name)
    )
    if differing:
        raise ManifestFailure(f"from-sdist rebuild content mismatch: {', '.join(differing)}")
    if _sha256_file(rebuilt) == entry.get("sha256"):
        return [
            "from-sdist rebuild: byte-identical to the manifest wheel "
            "under the declared conditions (tarfile data-filter extraction, "
            "mtimes normalized to SOURCE_DATE_EPOCH, epoch-stamped build)"
        ]
    reference_times = _zip_timestamps(wheel)
    rebuilt_times = _zip_timestamps(rebuilt)
    restamped = sorted(
        name for name in reference_times if reference_times.get(name) != rebuilt_times.get(name)
    )
    raise ManifestFailure(
        "from-sdist rebuild is not byte-identical, but every member's content "
        "digest matches the manifest: the delta is metadata-only (zip entry "
        f"timestamps differ on {len(restamped)} member(s): {', '.join(restamped)})"
    )


def main(argv: list[str] | None = None) -> int:
    """Emit or check artifact provenance.

    Parameters
    ----------
    argv
        Command-line arguments, or None to read the process arguments.

    Returns
    -------
    int
        Process status for emitting, verifying, or rebuilding the manifest-bound
        artifacts.

    Raises
    ------
    SystemExit
        Argparse handles help or a usage error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    emit = sub.add_parser("emit", help="emit the manifest + SBOM into --dist")
    emit.add_argument("--dist", type=Path, required=True)
    emit.add_argument("--source", type=Path, default=Path("."))
    emit.add_argument("--commit", required=True, help="commit SHA the artifacts were built from")
    emit.add_argument("--epoch", type=int, required=True, help="SOURCE_DATE_EPOCH the build used")
    emit.add_argument("--build-record", type=Path, required=True)
    emit.add_argument("--smoke-result", type=Path, required=True)
    emit.add_argument("--scope-result", type=Path, required=True)
    verify = sub.add_parser("verify", help="re-check every claim of a manifest")
    verify.add_argument("--dist", type=Path, required=True)
    verify.add_argument("--manifest", type=Path, default=None)
    verify.add_argument("--source", type=Path, default=None)
    rebuild = sub.add_parser(
        "rebuild-check", help="rebuild the wheel from the sdist under the declared conditions"
    )
    rebuild.add_argument("--dist", type=Path, required=True)
    rebuild.add_argument("--manifest", type=Path, default=None)
    rebuild.add_argument(
        "--epoch", type=int, required=True, help="SOURCE_DATE_EPOCH of the release"
    )
    args = parser.parse_args(argv)
    if args.command == "emit":
        try:
            path = emit_manifest(
                dist=args.dist,
                source=args.source,
                commit=args.commit,
                epoch=args.epoch,
                build_record_path=args.build_record,
                smoke_result_path=args.smoke_result,
                scope_result_path=args.scope_result,
            )
        except (ManifestFailure, OSError, UnicodeError) as error:
            print(f"artifact manifest refused: {error}", file=sys.stderr)
            return 2
        print(f"{_sha256_file(path)}  {path}")
        sbom_path = args.dist / _SBOM_NAME
        print(f"{_sha256_file(sbom_path)}  {sbom_path}")
        print("artifact manifest: emitted")
        return 0
    if args.command == "rebuild-check":
        try:
            lines = rebuild_check(
                dist=args.dist,
                manifest_path=args.manifest or (args.dist / "artifact-manifest.json"),
                epoch=args.epoch,
            )
        except ManifestFailure as error:
            print(f"rebuild check FAILED: {error}", file=sys.stderr)
            return 2
        for line in lines:
            print(f"  {line}")
        print("rebuild check: OK")
        return 0
    manifest_path = args.manifest or (args.dist / "artifact-manifest.json")
    claims = verify_manifest(dist=args.dist, manifest_path=manifest_path, source=args.source)
    failed = 0
    for name, ok, detail in claims:
        print(f"  claim {name}: {'ok' if ok else 'FAILED'} {detail}".rstrip())
        failed += 0 if ok else 1
    if failed:
        print(f"artifact manifest: {failed} claim(s) FAILED", file=sys.stderr)
        return 1
    print(
        "artifact manifest: all consistency claims verified; "
        "unsigned manifest -- authenticity not established"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
