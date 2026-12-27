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
import urllib.request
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
    "extras); dev closure is exactly pylock.toml; hf inventory is "
    "enumerated from PyPI JSON at generation time and each hf "
    "component's version is the release whose metadata was read"
)
_ARCHIVE_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    tarfile.TarError,
    EOFError,
    OSError,
    RuntimeError,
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
    """Header fields; folded continuations unfold, identity dups refuse."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            break
        if line[:1] in (" ", "\t"):
            continue  # RFC 822 continuation of the previous field
        if ":" in line:
            key, value = line.split(":", 1)
            key = key.strip().title()
            if key in ("Name", "Version", "Metadata-Version") and key in fields:
                raise ManifestFailure(f"duplicate metadata identity field: {key}")
            fields.setdefault(key, value.strip())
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
        for name in archive.namelist():
            if name.endswith(".dist-info/METADATA"):
                with archive.open(name) as member:
                    raw = member.read(_METADATA_HEADER_LIMIT + 1)
                text = _metadata_header_text(raw, f"wheel METADATA: {name}")
                fields = _metadata_fields(text)
                return fields.get("Name", ""), fields.get("Version", "")
    raise ManifestFailure(f"wheel carries no dist-info METADATA: {wheel.name}")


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
        for member in archive.getmembers():
            if (
                member.isfile()
                and member.name.count("/") == 1
                and member.name.endswith("/PKG-INFO")
            ):
                extracted = archive.extractfile(member)
                if extracted is not None:
                    raw = extracted.read(_METADATA_HEADER_LIMIT + 1)
                    text = _metadata_header_text(raw, f"sdist PKG-INFO: {member.name}")
                    fields = _metadata_fields(text)
                    return fields.get("Name", ""), fields.get("Version", "")
    raise ManifestFailure(f"sdist carries no top-level PKG-INFO: {sdist.name}")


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
        if base not in _SPDX_IDS:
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
    for classifier in info.get("classifiers") or []:
        if classifier in _CLASSIFIER_LICENSES:
            return _CLASSIFIER_LICENSES[classifier], "pypi:classifier"
    return None, "unresolved"


def _pypi_fetch(url: str) -> dict[str, Any]:
    """Fetch and parse a PyPI JSON document."""
    # S310: every URL this tool opens is built from the fixed https
    # PyPI base plus a package name validated by _checked_name, so no
    # other scheme or host can reach urlopen here. The startswith
    # guard keeps that true if the construction ever changes.
    if not url.startswith("https://pypi.org/"):
        raise ManifestFailure("PyPI URL left the fixed PyPI host")
    request = urllib.request.Request(url, headers={"User-Agent": "model-protocol-lab-manifest"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310  # nosec B310 -- URL asserted to the fixed https PyPI host above
        data = decode_json(response.read())
    if not isinstance(data, dict):
        raise ManifestFailure(f"PyPI returned a non-object document: {url}")
    return data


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


def _component(
    name: str,
    version: str,
    closure: str,
    scope: str,
    license_value: str | None,
    license_source: str,
) -> dict[str, Any]:
    """One CycloneDX component with its license and provenance properties."""
    if license_value is None:
        licenses: list[dict[str, Any]] = [{"license": {"name": "NOASSERTION"}}]
    elif " AND " in license_value or " OR " in license_value or " WITH " in license_value:
        licenses = [{"expression": license_value}]
    else:
        licenses = [{"license": {"id": license_value}}]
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


def build_sbom(
    source: Path,
    package_version: str,
    fetch: Callable[[str], dict[str, Any]],
) -> tuple[dict[str, Any], list[str]]:
    """Build the CycloneDX SBOM; returns (sbom, unresolved license names).

    Parameters
    ----------
    source
        Checkout containing the project metadata and dependency lock.
    package_version
        Package version declared by the artifacts.
    fetch
        Metadata callback for a package-index URL.

    Returns
    -------
    tuple[dict, list[str]]
        The CycloneDX document and the names of components whose licenses could not be
        resolved.
    """
    unresolved: list[str] = []
    components: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(name: str, version: str, closure: str, scope: str, info: dict[str, Any]) -> None:
        """Add."""
        license_value, license_source = _resolve_license(info)
        if license_value is None:
            unresolved.append(name)
        components.append(_component(name, version, closure, scope, license_value, license_source))
        seen.add(_normalize(name))

    # Dev closure: exactly pylock.toml's package set, at locked versions.
    with (source / "pylock.toml").open("rb") as handle:
        lock = tomllib.load(handle)
    packages = lock.get("packages")
    if not isinstance(packages, list) or not packages:
        raise ManifestFailure("pylock.toml contains no packages for the SBOM")
    for package in packages:
        if not isinstance(package, dict):
            raise ManifestFailure("pylock.toml package entry is malformed")
        name, version = str(package.get("name") or ""), str(package.get("version") or "")
        if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+!-]*", version):
            raise ManifestFailure("pylock.toml package identity is malformed")
        payload = fetch(f"{_PYPI_BASE}/pypi/{_checked_name(name)}/{version}/json")
        info = payload.get("info") if isinstance(payload, dict) else None
        if not isinstance(info, dict):
            raise ManifestFailure(f"PyPI metadata for {name} is malformed")
        add(name, version, "dev", "excluded", info)

    # Hf closure: direct deps from pyproject, then a requires_dist walk.
    with (source / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    try:
        direct = project["project"]["optional-dependencies"]["hf"]
    except (KeyError, TypeError) as error:
        raise ManifestFailure("pyproject.toml has no hf optional dependencies") from error
    if not isinstance(direct, list) or not direct:
        raise ManifestFailure("pyproject.toml hf optional dependencies are empty")
    queue: list[str] = []
    for requirement in direct:
        checked_name = _requirement_name(requirement) if isinstance(requirement, str) else None
        if checked_name is None:
            raise ManifestFailure(f"unparsable hf requirement: {requirement!r}")
        queue.append(checked_name)
    while queue:
        if len(seen) >= _MAX_WALK:
            raise ManifestFailure(f"hf closure walk exceeds {_MAX_WALK} packages")
        name = queue.pop(0)
        if _normalize(name) in seen:
            continue
        payload = fetch(f"{_PYPI_BASE}/pypi/{_checked_name(name)}/json")
        info = payload.get("info") if isinstance(payload, dict) else None
        if not isinstance(info, dict):
            raise ManifestFailure(f"PyPI metadata for {name} is malformed")
        version = str(info.get("version") or "")
        if not version:
            raise ManifestFailure(f"PyPI metadata for {name} has no version")
        add(str(info.get("name") or name), version, "hf", "optional", info)
        requires_dist = info.get("requires_dist") or []
        if not isinstance(requires_dist, list):
            raise ManifestFailure(f"PyPI metadata for {name} has malformed requires_dist")
        for requirement in requires_dist:
            if not isinstance(requirement, str):
                raise ManifestFailure(f"PyPI metadata for {name} has malformed requires_dist")
            marker = requirement.partition(";")[2]
            if re.search(r"extra\s*==", marker):
                continue
            dep = _requirement_name(requirement)
            if dep is None:
                raise ManifestFailure(f"unparsable requirement from {name}: {requirement!r}")
            if _normalize(dep) not in seen:
                queue.append(dep)

    components.sort(key=lambda c: str(c["name"]).lower())
    declared_license = project.get("project", {}).get("license")
    root_license = declared_license if isinstance(declared_license, str) else "MIT"
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "model-protocol-lab",
                "version": package_version,
                "licenses": [{"license": {"id": root_license}}],
                "purl": f"pkg:pypi/model-protocol-lab@{package_version}",
            }
        },
        "components": components,
    }
    return sbom, sorted(unresolved)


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


def _version_key(version: str) -> tuple[Any, ...] | None:
    """PEP 440-lite ordering key, or None if not a release version."""
    match = _VERSION_PARTS.fullmatch(version.lower())
    if match is None:
        return None
    epoch = int(match.group(1) or 0)
    release = tuple(int(part) for part in match.group(2).split("."))
    release += (0,) * (8 - len(release)) if len(release) < 8 else ()
    pre_label = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}.get(
        match.group(3) or "", match.group(3)
    )
    pre = (pre_label, int(match.group(4) or 0)) if pre_label else ("z", 0)
    post = int(match.group(5)) if match.group(5) is not None else -1
    dev = int(match.group(6)) if match.group(6) is not None else 10**9
    return (epoch, release, pre, post, dev)


def _version_satisfies(version: str, specifiers: tuple[tuple[str, str], ...]) -> bool:
    """Whether a version satisfies a canonical specifier set.

    Fail-closed on unparsable versions/specifiers and on ``===``
    (arbitrary equality is not a version claim verify can bind).
    """
    key = _version_key(version)
    if key is None:
        return False
    for operator, wanted in specifiers:
        wanted_key = _version_key(wanted.rstrip(".*"))
        if wanted_key is None:
            return False
        if operator == "==" and wanted.endswith(".*"):
            prefix = wanted[:-2].split(".")
            ok = version.split(".")[: len(prefix)] == prefix
        elif operator == "!=" and wanted.endswith(".*"):
            prefix = wanted[:-2].split(".")
            ok = version.split(".")[: len(prefix)] != prefix
        elif operator == "==":
            ok = key == wanted_key
        elif operator == "!=":
            ok = key != wanted_key
        elif operator == ">=":
            ok = key >= wanted_key
        elif operator == "<=":
            ok = key <= wanted_key
        elif operator == ">":
            ok = key > wanted_key
        elif operator == "<":
            ok = key < wanted_key
        elif operator == "~=":
            parts = wanted.split(".")
            upper = ".".join([*parts[:-2], str(int(parts[-2]) + 1)]) if len(parts) >= 2 else None
            upper_key = _version_key(upper) if upper else None
            ok = upper_key is not None and wanted_key <= key < upper_key
        else:
            return False
        if not ok:
            return False
    return True


def _result_report_ok(
    tool: str,
    result: dict[str, Any],
    expected_scope: tuple[int, int, int, int] | None = None,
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
        # emit never made, not decoration (B21-9).
        return len(report) == len(_SMOKE_PATTERNS) and all(
            sum(re.fullmatch(pattern, line) is not None for line in report) == 1
            for pattern in _SMOKE_PATTERNS
        )
    if tool == "sdist_scope":
        if len(report) != 5:  # scope, origin, collection, executed, green
            return False
        scopes = [match for line in report if (match := _SCOPE_LINE.fullmatch(line))]
        executed = [match for line in report if (match := _EXECUTED_LINE.fullmatch(line))]
        if len(scopes) != 1 or len(executed) != 1:
            return False
        selected, dev, checkout, hf = (int(group) for group in scopes[0].groups())
        ran = int(executed[0].group(1))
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
    bound = _as_object(data.get("artifact"))
    if bound.get("name") != artifact.name or bound.get("sha256") != _sha256_file(artifact):
        raise ManifestFailure(
            f"{tool} result is bound to a different artifact than {artifact.name}"
        )
    if not _result_report_ok(tool, data, expected_scope):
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
    fetch: Callable[[str], dict[str, Any]],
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
    fetch
        Metadata callback used to assemble the SBOM.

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
            fetch=fetch,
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
    fetch: Callable[[str], dict[str, Any]],
) -> tuple[dict[str, Any], bytes]:
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ManifestFailure("commit is not a full lowercase SHA")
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
    smoke = _read_result(smoke_result_path, "artifact_smoke", wheel)
    try:
        expected_scope = _expected_scope(source)
    except (OSError, UnicodeError, sdist_scope.ScopeFailure) as error:
        raise ManifestFailure(f"source scope declaration unreadable: {error}") from error
    scope = _read_result(scope_result_path, "sdist_scope", sdist, expected_scope)
    findings = (
        artifact_census.check_source_tree(source)
        + artifact_census.check_wheel(wheel, source)
        + artifact_census.check_sdist(sdist, source)
    )
    if findings:
        raise ManifestFailure(f"artifact census failed: {'; '.join(findings)}")
    wheel_members = _member_digests(wheel)
    sdist_members = _member_digests(sdist)
    sbom, unresolved = build_sbom(source, tree_version, fetch)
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
        if source is not None:
            try:
                scope_expectation = _expected_scope(source)
            except (OSError, UnicodeError, sdist_scope.ScopeFailure):
                bindings_ok = False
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
                )
            ):
                bindings_ok = False
        claim("verification-bindings", bindings_ok)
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
            dev_expected: set[tuple[str, str]] = set()
            try:
                with (source / "pylock.toml").open("rb") as handle:
                    dev_expected = {
                        (str(pkg.get("name") or ""), str(pkg.get("version") or ""))
                        for pkg in tomllib.load(handle).get("packages", [])
                        if isinstance(pkg, dict)
                    }
            except (OSError, tomllib.TOMLDecodeError):
                dev_expected = set()

            def closure_of(component: Any) -> str | None:
                """The component's mpl:closure, via the one exact reader."""
                properties = _component_properties(component)
                return properties["mpl:closure"] if properties else None

            # Exact (name, version): the producer copies pylock names
            # verbatim, so a case respelling is a divergence.
            dev_actual = {
                (str(c.get("name") or ""), str(c.get("version") or ""))
                for c in sbom_components
                if isinstance(c, dict) and closure_of(c) == "dev"
            }
            hf_actual = {
                _normalize(str(c.get("name") or ""))
                for c in sbom_components
                if isinstance(c, dict) and closure_of(c) == "hf"
            }
            hf_versions = {
                _normalize(str(c.get("name") or "")): str(c.get("version") or "")
                for c in sbom_components
                if isinstance(c, dict) and closure_of(c) == "hf"
            }
            # BH20-11: the hf closure cannot be recomputed offline,
            # but its direct dependencies are declared in pyproject
            # and must be present; a vanished hf closure fails here.
            hf_direct: set[str] = set()
            root_license_ok = True
            try:
                with (source / "pyproject.toml").open("rb") as handle:
                    project_table = tomllib.load(handle).get("project") or {}
                optional = project_table.get("optional-dependencies") or {}
                for requirement in optional.get("hf") or []:
                    dep = _requirement_name(requirement) if isinstance(requirement, str) else None
                    canonical = (
                        artifact_census._canonical_requirement(requirement)
                        if isinstance(requirement, str)
                        else None
                    )
                    if dep is None or canonical is None:
                        hf_direct = set()
                        break
                    hf_direct.add(_normalize(dep))
                    # The recorded hf version must satisfy the
                    # declared specifiers (torch 9999 refuses; a
                    # range-admitted version is the walk's record,
                    # bound by hf_components above).
                    specifiers = canonical[2]
                    if (
                        isinstance(specifiers, tuple)
                        and specifiers
                        and specifiers[0][0] != "@"
                        and not _version_satisfies(hf_versions.get(_normalize(dep), ""), specifiers)
                    ):
                        hf_direct = set()
                        break
                declared_license = project_table.get("license")
                if isinstance(declared_license, str):
                    root_licenses = sbom_root.get("licenses")
                    root_license_ok = root_licenses == [{"license": {"id": declared_license}}]
            except (OSError, tomllib.TOMLDecodeError, AttributeError):
                hf_direct = set()
                root_license_ok = False
            source_ok = bool(
                dev_expected
                and dev_actual == dev_expected
                and bool(hf_direct)
                and hf_direct <= hf_actual
                and root_license_ok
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
                    "authenticity not established. " + "; ".join(census_findings)
                ),
            )
    return claims


def _build_wheel(package_dir: Path, out_dir: Path, epoch: int) -> Path:
    """Build the wheel from an extracted sdist tree (the pinned invocation)."""
    env = dict(os.environ)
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
    except (tarfile.TarError, OSError) as error:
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
                fetch=_pypi_fetch,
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
