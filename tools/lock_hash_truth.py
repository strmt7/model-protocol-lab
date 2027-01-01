"""Recorded hash truth for the hash-pinned requirement locks.

The lock guards in the test suite compare locks against each
other (counts, cross-file equality) but never against PyPI, so a
stale-but-well-formed hash set -- a version bump carrying the
previous release's hashes, the December 2025 playwright shape --
passed every automated check. This tool closes that hole at
landing time: it fetches each pinned release's PyPI metadata,
verifies that every lock's hash set for the release equals the
release's full distribution-file digest set, and records the
verified truth (per-file digests, yanked files, Requires-Python,
Requires-Dist) in ``tools/requirements/hash_truth.json``. The
test suite then compares every lock against that recorded truth
offline, so the playwright shape fails the suite mechanically
instead of waiting for a human to notice.

The recorded manifest is itself only as honest as its last
verification: a consistent lock+manifest forgery satisfies every
offline guard (wave-17 BH17-33). ``--check`` therefore runs in
CI's networked security job and in the local-CI security lane,
re-verifying locks and manifest against PyPI on every push.

Landing flow for a lock bump:

1. Regenerate or edit the lock.
2. Run ``python tools/lock_hash_truth.py`` -- it refuses to
   record truth for a lock whose hashes do not match PyPI.
3. Commit the lock and the refreshed manifest together.

``--check`` re-verifies the recorded manifest against PyPI
without rewriting it (drift in either direction fails).
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

if __package__:
    from tools.artifact_manifest import _is_spdx_expression, _resolve_license
else:  # script invocation from tools/
    from artifact_manifest import (  # type: ignore[import-not-found,no-redef]
        _is_spdx_expression,
        _resolve_license,
    )

from packaging.markers import InvalidMarker, Marker
from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, Specifier
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parent.parent
REQ_DIR = ROOT / "tools" / "requirements"
MANIFEST_PATH = REQ_DIR / "hash_truth.json"
MANIFEST_SCHEMA = "lock-hash-truth-3"
# The lock roster is pinned (BH17-35): a lock file added to the
# tree without joining this roster would escape every truth
# guard, and a roster entry whose file vanished would silently
# shrink the verified set. Both directions refuse.
EXPECTED_LOCK_FILES = (
    "requirements-docs.txt",
    "tools/requirements/audit.txt",
    "tools/requirements/build.txt",
    "tools/requirements/cocoindex.txt",
    "tools/requirements/crawl4ai.txt",
    "tools/requirements/dev-hf.txt",
    "tools/requirements/dev.txt",
    "tools/requirements/fuzz.txt",
    "tools/requirements/pip-setuptools.txt",
    "tools/requirements/pip.txt",
    "tools/requirements/zizmor.txt",
)
LOCK_FILES = [ROOT / relative for relative in EXPECTED_LOCK_FILES]
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> None:
        # urllib reports the redirect as an HTTP error to the caller.
        return None


_HASH_TOKEN_RE = re.compile(r"sha256:([0-9a-f]{64})")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _check_roster() -> None:
    """Refuse when the on-disk lock set drifts from the roster."""
    on_disk = {f"tools/requirements/{path.name}" for path in REQ_DIR.glob("*.txt")}
    if (ROOT / "requirements-docs.txt").is_file():
        on_disk.add("requirements-docs.txt")
    if on_disk != set(EXPECTED_LOCK_FILES):
        raise ValueError(
            f"lock roster drift: on disk {sorted(on_disk)} != roster {sorted(EXPECTED_LOCK_FILES)}"
        )


def parse_lock(path: Path) -> list[dict[str, Any]]:
    """Parse one hashed requirements file into pin records.

    Strict by construction: every non-comment line must open an
    exact ``name[extras]==version`` pin (optionally marker-gated)
    or continue the open pin with well-formed hash lines. Hash
    tokens must match the full ``sha256:<64 hex>`` grammar with
    nothing trailing (BH17-37: ``--hash=sha256:<digest>junk
    --extra-index-url ...`` previously parsed, smuggling an
    index option past every guard), wildcard and unparsable
    versions refuse, and a lock with zero pins refuses rather
    than verifying vacuously (BH17-36).
    """
    pins: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    logical = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        logical = f"{logical} {line}".strip() if logical else line
        if logical.endswith("\\"):
            logical = logical[:-1].rstrip()
            continue
        statement, logical = logical, ""
        if statement.startswith("--hash="):
            if current is None:
                raise ValueError(f"{path.name}: hash line before any pin")
            match = _HASH_TOKEN_RE.fullmatch(statement.removeprefix("--hash="))
            if match is None:
                raise ValueError(f"{path.name}: malformed hash line: {statement!r}")
            current["hashes"].append(match.group(1))
            continue
        requirement_text, *hash_tokens = statement.split("--hash=")
        hashes: list[str] = []
        for token in hash_tokens:
            match = _HASH_TOKEN_RE.fullmatch(token.strip())
            if match is None:
                raise ValueError(f"{path.name}: malformed hash in: {statement!r}")
            hashes.append(match.group(1))
        try:
            requirement = Requirement(requirement_text.strip())
        except Exception as exc:
            raise ValueError(f"{path.name}: unparsable requirement: {statement!r}") from exc
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==" or requirement.url:
            raise ValueError(f"{path.name}: pin is not an exact == pin: {statement!r}")
        version = specifiers[0].version
        if "*" in version:
            raise ValueError(f"{path.name}: wildcard pin is not exact: {statement!r}")
        try:
            Version(version)
        except InvalidVersion as exc:
            raise ValueError(f"{path.name}: unparsable version: {statement!r}") from exc
        current = {
            "name": canonicalize_name(requirement.name),
            "version": version,
            # BH24-21: extras record lower-cased (PEP 685 compares
            # them case-insensitively); the manifest reader refuses
            # a non-lowercase spelling as a manifest-only edit.
            "extras": sorted(extra.lower() for extra in requirement.extras),
            "marker": str(requirement.marker) if requirement.marker else "",
            "hashes": hashes,
        }
        pins.append(current)
    if logical:
        raise ValueError(f"{path.name}: unterminated continuation line")
    if not pins:
        raise ValueError(f"{path.name}: lock contains no pins")
    for pin in pins:
        if not pin["hashes"]:
            raise ValueError(f"{path.name}: pin without hashes: {pin['name']}=={pin['version']}")
        if len(set(pin["hashes"])) != len(pin["hashes"]):
            raise ValueError(f"{path.name}: duplicate hash for {pin['name']}=={pin['version']}")
    seen: set[tuple[str, str]] = set()
    for pin in pins:
        key = (pin["name"], pin["marker"])
        if key in seen:
            raise ValueError(
                f"{path.name}: duplicate pin for {pin['name']} marker {pin['marker']!r}"
            )
        seen.add(key)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for pin in pins:
        by_name.setdefault(pin["name"], []).append(pin)
    for name, group in by_name.items():
        if len(group) < 2:
            continue
        # Semantic duplicates refuse unless markers are provably
        # disjoint python_version intervals (the only legit shape
        # in-tree: >=X / <X). BH20-32: the old grid ended at 3.99,
        # so overlaps at >=3.100 parsed. Evaluate at every bound
        # the markers mention (plus neighbours and far sentinels):
        # interval/excluded-point sets over (major, minor) change
        # membership only at their bounds, so bound-centred
        # candidates decide overlap at any version.
        bounds: set[tuple[int, int]] = {(2, 7), (3, 0), (3, 99), (4, 0)}
        for pin in group:
            match = re.fullmatch(
                r'python_version\s*(?:<|<=|>|>=|==|!=)\s*"([0-9]+)\.([0-9]+)"', pin["marker"]
            )
            if match is None:
                raise ValueError(
                    f"{path.name}: duplicate {name} pins with unprovable marker {pin['marker']!r}"
                )
            major, minor = int(match.group(1)), int(match.group(2))
            for delta in (-2, -1, 0, 1, 2):
                if minor + delta >= 0:
                    bounds.add((major, minor + delta))
            bounds.add((major - 1, 0))
            bounds.add((major + 1, 0))
        for major, minor in sorted(bounds):
            env = {
                "python_version": f"{major}.{minor}",
                "python_full_version": f"{major}.{minor}.0",
            }
            hits = [pin for pin in group if Marker(pin["marker"]).evaluate(env)]
            if len(hits) > 1:
                raise ValueError(
                    f"{path.name}: overlapping duplicate pins for {name} "
                    f"at python_version {major}.{minor}"
                )
    return pins


def fetch_release(name: str, version: str) -> dict[str, Any]:
    """Fetch one release's PyPI metadata and normalize the truth record.

    The payload must name the requested release (canonical name
    and version equality): metadata for a different release is
    not truth for this pin, however well-formed. Per-file
    digests are recorded by filename so wheel identity binds
    filename-to-digest (BH17-38), and yanked files are recorded
    for visibility (pip still accepts hash-pinned yanked files,
    so they stay in the digest set).
    """
    url = PYPI_JSON.format(name=name, version=version)
    # The endpoint is a fixed https PyPI URL built from a lock
    # pin's name/version; refuse anything that is not exactly
    # that shape before opening it.
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "pypi.org":
        raise ValueError(f"refusing non-PyPI URL: {url!r}")
    # S310/B310: scheme and host validated above; fixed endpoint.
    request = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": "model-protocol-lab lock audit"}
    )
    # BH26-27: fixed endpoint, no ambient proxy routing.
    # BH27 D-5: no redirects either -- a redirected payload's
    # digests would be attacker-chosen hash truth (sibling
    # openers all refuse redirects; this was the exception).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects)
    with opener.open(request, timeout=60) as response:
        try:
            payload = json.load(response, object_pairs_hook=_unique_object)
        except ValueError as exc:
            raise ValueError(f"PyPI metadata for {name}=={version} is invalid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("info"), dict):
        raise ValueError(f"PyPI metadata for {name}=={version} is malformed")
    info = payload["info"]
    if canonicalize_name(str(info.get("name", ""))) != canonicalize_name(name) or Version(
        str(info.get("version", ""))
    ) != Version(version):
        raise ValueError(
            f"PyPI metadata identity mismatch for {name}=={version}: "
            f"payload names {info.get('name')!r}=={info.get('version')!r}"
        )
    urls = payload.get("urls")
    if not isinstance(urls, list):
        raise ValueError(f"PyPI metadata for {name}=={version} has no file list")
    files: dict[str, str] = {}
    yanked_files: list[str] = []
    for entry in urls:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("filename"), str)
            or not entry["filename"]
            or not isinstance(entry.get("digests"), dict)
            or not isinstance(entry["digests"].get("sha256"), str)
            or _DIGEST_RE.fullmatch(entry["digests"]["sha256"]) is None
            or ("yanked" in entry and type(entry["yanked"]) is not bool)
        ):
            raise ValueError(f"PyPI metadata for {name}=={version} has a malformed file")
        filename = entry["filename"]
        # BH19-31: filename must be this release's artifact.
        stem = filename
        for suffix in (".whl", ".tar.gz", ".zip", ".tar.bz2", ".tar.xz"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        else:
            raise ValueError(f"{name}=={version}: unknown artifact type: {filename}")
        parts = stem.split("-")
        if filename.endswith(".whl"):
            # {dist}-{version}(-{build})?-{py}-{abi}-{plat}; dist is
            # escaped (no hyphens) per PEP 491.
            if len(parts) not in (5, 6):
                raise ValueError(f"{name}=={version}: malformed wheel name: {filename}")
            # BH20-32: tag fields must be present and well-formed;
            # "pkg-1.0---.whl" (empty py/abi/platform) is not a wheel.
            tags = parts[2:] if len(parts) == 5 else parts[3:]
            build_tag = parts[2] if len(parts) == 6 else None
            if any(re.fullmatch(r"[A-Za-z0-9_.]+", tag) is None for tag in tags) or (
                build_tag is not None and re.fullmatch(r"[0-9][A-Za-z0-9_.]*", build_tag) is None
            ):
                raise ValueError(f"{name}=={version}: malformed wheel tags: {filename}")
            file_name, file_version = parts[0], parts[1]
        else:
            if len(parts) < 2:
                raise ValueError(f"{name}=={version}: malformed sdist name: {filename}")
            file_name, file_version = "-".join(parts[:-1]), parts[-1]
        if canonicalize_name(file_name) != canonicalize_name(name) or Version(
            file_version.replace("_", ".")
        ) != Version(version):
            raise ValueError(f"{name}=={version}: file {filename} is not this release's artifact")
        digest = entry["digests"]["sha256"]
        if filename in files:
            raise ValueError(f"{name}=={version}: duplicate file in PyPI metadata: {filename}")
        files[filename] = digest
        if entry.get("yanked"):
            yanked_files.append(filename)
    if not files:
        raise ValueError(f"{name}=={version}: PyPI metadata lists no distribution files")
    raw_requires = info.get("requires_dist") or []
    if not isinstance(raw_requires, list) or any(
        not isinstance(text, str) for text in raw_requires
    ):
        raise ValueError(f"PyPI metadata for {name}=={version} has malformed requires_dist")
    requires_dist = []
    for text in raw_requires:
        try:
            requirement = Requirement(text)
        except Exception as exc:
            raise ValueError(
                f"PyPI metadata for {name}=={version} has malformed requires_dist"
            ) from exc
        requires_dist.append(
            {
                "name": canonicalize_name(requirement.name),
                "extras": sorted(extra.lower() for extra in requirement.extras),
                "specifier": str(requirement.specifier),
                "marker": str(requirement.marker) if requirement.marker else "",
                # Direct-reference URL (BH20-32 lead): recorded, so
                # a URL dependency cannot masquerade as a bare name
                # in the truth manifest.
                "url": requirement.url or "",
            }
        )
    # BH22-10: the resolved license is recorded truth, refreshed
    # and --check-verified against PyPI like the hashes, so the
    # SBOM license inventory derives from committed source state
    # instead of an emit-time enumeration verify cannot replay.
    license_value, license_source = _resolve_license(info)
    return {
        "files": dict(sorted(files.items())),
        "yanked_files": sorted(yanked_files),
        "requires_python": info.get("requires_python") or "",
        "requires_dist": requires_dist,
        "license": {"value": license_value, "source": license_source},
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object hook refusing duplicate keys at every level."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"hash truth manifest: duplicate JSON key {key!r}")
        result[key] = value
    return result


_EXTRA_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def _extras_canonical(extras: object) -> bool:
    """Recorded extras are sorted, unique, lower-case (BH24-21)."""
    return (
        type(extras) is list
        and extras == sorted(set(extras))
        and all(type(extra) is str and _EXTRA_RE.fullmatch(extra) for extra in extras)
    )


def _specifier_canonical(text: str) -> bool:
    """Each specifier clause in canonical spelling (BH24-21).

    Clause order is PyPI's own and stays unbound; spacing inside a
    clause is the recorder's ``str(Specifier)`` form, so
    ``">= 2.7"`` in the manifest is a manifest-only edit.
    """
    if not text:
        return True
    for clause in text.split(","):
        clause = clause.strip()
        if not clause:
            return False
        try:
            if str(Specifier(clause)) != clause:
                return False
        except InvalidSpecifier:
            return False
    return True


def _marker_canonical(text: str) -> bool:
    """Recorded markers are ``str(Marker)`` canonical (BH24-21).

    BH25-27: a deeply parenthesised marker exhausts packaging's
    recursive parser; refuse by shape, never leak RecursionError
    out of ``load_manifest``'s fixed ValueError vocabulary.
    """
    if not text:
        return True
    if text.count("(") > 100:
        return False
    try:
        return str(Marker(text)) == text
    except (InvalidMarker, RecursionError):
        return False


def _filename_belongs(name: str, version: str, filename: str) -> bool:
    """True when filename is this release's artifact (BH24-21).

    The same identity ``fetch_release`` enforces against PyPI,
    applied offline: a manifest-only filename forgery carrying a
    genuine digest no longer loads.
    """
    stem = filename
    for suffix in (".whl", ".tar.gz", ".zip", ".tar.bz2", ".tar.xz"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    else:
        return False
    parts = stem.split("-")
    if filename.endswith(".whl"):
        if len(parts) not in (5, 6):
            return False
        tags = parts[2:] if len(parts) == 5 else parts[3:]
        build_tag = parts[2] if len(parts) == 6 else None
        if any(re.fullmatch(r"[A-Za-z0-9_.]+", tag) is None for tag in tags) or (
            build_tag is not None and re.fullmatch(r"[0-9][A-Za-z0-9_.]*", build_tag) is None
        ):
            return False
        file_name, file_version = parts[0], parts[1]
    else:
        if len(parts) < 2:
            return False
        file_name, file_version = "-".join(parts[:-1]), parts[-1]
    # BH25-27: the filename's own spelling binds, not only its
    # semantic identity -- a respelled version (``01.0``) or a
    # case-respelled distribution is a manifest-only edit the
    # recorder never writes (genuine recorded filenames are
    # lower-case with the exact version string; measured over the
    # full manifest). A build tag's shape stays PEP 427's.
    if file_version != version or file_name != file_name.lower():
        return False
    try:
        return canonicalize_name(file_name) == canonicalize_name(name) and Version(
            file_version.replace("_", ".")
        ) == Version(version)
    except InvalidVersion:
        return False


def load_manifest(path: Path) -> dict[str, Any]:
    """Load and strictly validate the recorded truth manifest.

    Duplicate JSON keys refuse (BH17-34: a shadowed record
    previously loaded last-wins, so the guards verified a
    different manifest than the bytes suggested), the shape is
    exact, and an empty release set refuses rather than
    verifying vacuously (BH17-36). Every failure is a
    ``ValueError`` with a fixed message, never a traceback
    vocabulary leak.
    """
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"hash truth manifest unreadable: {type(exc).__name__}") from exc
    if type(manifest) is not dict or set(manifest) != {
        "schema",
        "source",
        "releases",
        "lock_pins",
    }:
        raise ValueError(
            "hash truth manifest: top-level keys must be schema/source/releases/lock_pins"
        )
    if manifest["schema"] != MANIFEST_SCHEMA:
        raise ValueError(f"hash truth manifest: schema must be {MANIFEST_SCHEMA!r}")
    if manifest["source"] != "https://pypi.org/pypi/<name>/<version>/json":
        raise ValueError("hash truth manifest: source must be a non-empty string")
    releases = manifest["releases"]
    if type(releases) is not dict or not releases:
        raise ValueError("hash truth manifest: releases must be a non-empty object")
    # BH25-27: semantic duplicate releases (``name==1.0`` beside
    # ``name==1.0.0``/``name==0!1.0``) coexist under exact-string
    # lookups with divergent recorded fields; the recorder writes
    # one canonical version spelling per release.
    seen_releases: set[tuple[str, Version]] = set()
    for key, record in releases.items():
        name, separator, version = key.partition("==")
        if (
            not separator
            or not name
            or canonicalize_name(name) != name
            or not version
            or "*" in version
        ):
            raise ValueError(f"hash truth manifest: malformed release key {key!r}")
        try:
            canonical_version = str(Version(version))
        except InvalidVersion as exc:
            raise ValueError(f"hash truth manifest: malformed release key {key!r}") from exc
        if canonical_version != version or (name, Version(version)) in seen_releases:
            raise ValueError(f"hash truth manifest: malformed release key {key!r}")
        seen_releases.add((name, Version(version)))
        if type(record) is not dict or set(record) != {
            "files",
            "yanked_files",
            "requires_python",
            "requires_dist",
            "license",
        }:
            raise ValueError(f"hash truth manifest: {key} record keys are not exact")
        # On disk, files is a list of filename/sha256 objects:
        # a filename-keyed object puts credential-shaped package
        # names (tiktoken, secretstorage) on the same line as a
        # digest value, which secret scanners read as a generic
        # API key. The list form keeps name and digest on
        # separate lines; load normalizes it back to a dict.
        raw_files = record["files"]
        if type(raw_files) is not list or not raw_files:
            raise ValueError(f"hash truth manifest: {key} files must be a non-empty list")
        files: dict[str, str] = {}
        for entry in raw_files:
            if type(entry) is not dict or set(entry) != {"filename", "sha256"}:
                raise ValueError(f"hash truth manifest: {key} file entry malformed")
            filename, digest = entry["filename"], entry["sha256"]
            if type(filename) is not str or not filename:
                raise ValueError(f"hash truth manifest: {key} has a malformed filename")
            if type(digest) is not str or _DIGEST_RE.fullmatch(digest) is None:
                raise ValueError(f"hash truth manifest: {key} file {filename} digest malformed")
            if filename in files:
                raise ValueError(f"hash truth manifest: {key} duplicate file {filename}")
            if not _filename_belongs(name, version, filename):
                raise ValueError(
                    f"hash truth manifest: {key} file {filename} is not this release's artifact"
                )
            files[filename] = digest
        if list(files) != sorted(files):
            raise ValueError(f"hash truth manifest: {key} files are not sorted")
        record["files"] = files
        yanked = record["yanked_files"]
        if (
            type(yanked) is not list
            or yanked != sorted(set(yanked))
            or any(type(item) is not str or item not in files for item in yanked)
        ):
            raise ValueError(f"hash truth manifest: {key} yanked_files malformed")
        if type(record["requires_python"]) is not str or not _specifier_canonical(
            record["requires_python"]
        ):
            raise ValueError(f"hash truth manifest: {key} requires_python malformed")
        license_record = record["license"]
        if (
            type(license_record) is not dict
            or set(license_record) != {"value", "source"}
            or license_record["source"]
            not in ("pypi:license_expression", "pypi:license", "pypi:classifier", "unresolved")
            or (license_record["value"] is None) != (license_record["source"] == "unresolved")
            or (license_record["value"] is not None and type(license_record["value"]) is not str)
            or (
                license_record["value"] is not None
                and not _is_spdx_expression(license_record["value"])
            )
        ):
            raise ValueError(f"hash truth manifest: {key} license malformed")
        requires_dist = record["requires_dist"]
        if type(requires_dist) is not list:
            raise ValueError(f"hash truth manifest: {key} requires_dist malformed")
        for dep in requires_dist:
            if type(dep) is not dict or set(dep) not in (
                {"name", "extras", "specifier", "marker"},
                {"name", "extras", "specifier", "marker", "url"},
            ):
                raise ValueError(f"hash truth manifest: {key} requires_dist entry malformed")
            if (
                type(dep["name"]) is not str
                or canonicalize_name(dep["name"]) != dep["name"]
                or type(dep["specifier"]) is not str
                or type(dep["marker"]) is not str
                or type(dep.get("url", "")) is not str
                or not _extras_canonical(dep["extras"])
                or not _specifier_canonical(dep["specifier"])
                or not _marker_canonical(dep["marker"])
            ):
                raise ValueError(f"hash truth manifest: {key} requires_dist entry malformed")
            # Recorded manifests predate the url field; normalize
            # absence to "" so --check flags any real direct
            # reference as drift instead of silently dropping it.
            dep.setdefault("url", "")
            # BH25-27: a direct reference carrying a specifier too
            # is not a shape Requirement can represent (the
            # construction below would silently drop one side),
            # and a non-https url is not a PyPI-recorded shape.
            if dep["url"] and (dep["specifier"] or not dep["url"].startswith("https://")):
                raise ValueError(f"hash truth manifest: {key} requires_dist entry malformed")
            try:
                Requirement(
                    dep["name"]
                    + (f"[{','.join(dep['extras'])}]" if dep["extras"] else "")
                    + (f" @ {dep['url']}" if dep["url"] else dep["specifier"])
                    + (f"; {dep['marker']}" if dep["marker"] else "")
                )
            except Exception as exc:
                raise ValueError(
                    f"hash truth manifest: {key} requires_dist entry malformed"
                ) from exc
    # BH22-6: the recorded pin identity (name/extras/version/marker
    # per lock file) binds marker appends that hash equality cannot
    # see -- a marker-gated pin is silently skipped by pip while its
    # hashes still match PyPI.
    lock_pins = manifest["lock_pins"]
    if type(lock_pins) is not dict or set(lock_pins) != {
        Path(relative).name for relative in EXPECTED_LOCK_FILES
    }:
        raise ValueError("hash truth manifest: lock_pins roster malformed")
    for filename, pins in lock_pins.items():
        if type(pins) is not list or not pins:
            raise ValueError(f"hash truth manifest: {filename} lock_pins malformed")
        seen: set[tuple[str, str, str]] = set()
        for pin in pins:
            if type(pin) is not dict or set(pin) != {"name", "version", "extras", "marker"}:
                raise ValueError(f"hash truth manifest: {filename} lock pin malformed")
            if (
                type(pin["name"]) is not str
                or canonicalize_name(pin["name"]) != pin["name"]
                or type(pin["version"]) is not str
                or not pin["version"]
                or type(pin["marker"]) is not str
                or not _extras_canonical(pin["extras"])
                or not _marker_canonical(pin["marker"])
                or "*" in pin["version"]
            ):
                raise ValueError(f"hash truth manifest: {filename} lock pin malformed")
            identity = (pin["name"], pin["version"], pin["marker"])
            if identity in seen:
                raise ValueError(f"hash truth manifest: {filename} duplicate lock pin")
            seen.add(identity)
            try:
                canonical_pin = str(Version(pin["version"]))
                if pin["marker"]:
                    Marker(pin["marker"])
            except Exception as exc:
                raise ValueError(f"hash truth manifest: {filename} lock pin malformed") from exc
            # BH25-27: pin versions are canonical spellings and
            # every recorded pin names a recorded release -- a
            # ghost pin is inert offline only because nothing
            # joined the two maps.
            if (
                canonical_pin != pin["version"]
                or f"{pin['name']}=={pin['version']}" not in releases
            ):
                raise ValueError(f"hash truth manifest: {filename} lock pin malformed")
    return manifest


def _serialize_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """The on-disk manifest form: files as filename/sha256 objects."""
    releases = {}
    for key, record in manifest["releases"].items():
        releases[key] = {
            **record,
            "files": [
                {"filename": filename, "sha256": digest}
                for filename, digest in sorted(record["files"].items())
            ],
        }
    return {**manifest, "releases": releases}


def collect_truth() -> dict[str, Any]:
    """Verify every lock against PyPI and build the truth manifest."""
    _check_roster()
    releases: dict[str, dict[str, Any]] = {}
    lock_pins: dict[str, list[dict[str, Any]]] = {}
    for path in LOCK_FILES:
        lock_pins[path.name] = parse_lock(path)
    wanted = {(pin["name"], pin["version"]) for pins in lock_pins.values() for pin in pins}
    if not wanted:
        raise ValueError("no lock pins to verify")
    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = dict(
            zip(
                sorted(wanted),
                pool.map(lambda item: fetch_release(*item), sorted(wanted)),
                strict=True,
            )
        )
    problems: list[str] = []
    for filename, pins in lock_pins.items():
        for pin in pins:
            key = f"{pin['name']}=={pin['version']}"
            truth = fetched[(pin["name"], pin["version"])]
            releases[key] = truth
            if sorted(pin["hashes"]) != sorted(set(truth["files"].values())):
                problems.append(
                    f"{filename}: {key} lock hashes do not equal the PyPI "
                    f"release digest set (lock {len(pin['hashes'])}, "
                    f"PyPI {len(set(truth['files'].values()))})"
                )
    if problems:
        for problem in problems:
            print(f"lock_hash_truth: {problem}", file=sys.stderr)
        raise SystemExit(1)
    return {
        "schema": MANIFEST_SCHEMA,
        "source": "https://pypi.org/pypi/<name>/<version>/json",
        "releases": dict(sorted(releases.items())),
        "lock_pins": {
            filename: [
                {key: pin[key] for key in ("name", "version", "extras", "marker")} for pin in pins
            ]
            for filename, pins in sorted(lock_pins.items())
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Verify locks against PyPI; record or check the truth manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the recorded manifest against PyPI without rewriting it",
    )
    args = parser.parse_args(argv)
    try:
        manifest = collect_truth()
        if args.check:
            recorded = load_manifest(MANIFEST_PATH)
            if recorded != manifest:
                print(
                    "lock_hash_truth: recorded manifest drifts from PyPI truth",
                    file=sys.stderr,
                )
                return 1
            print(f"lock_hash_truth: {len(manifest['releases'])} releases verified against PyPI")
            return 0
    except ValueError as exc:
        print(f"lock_hash_truth: {exc}", file=sys.stderr)
        return 1
    MANIFEST_PATH.write_text(
        json.dumps(_serialize_manifest(manifest), indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"lock_hash_truth: recorded {len(manifest['releases'])} releases in {MANIFEST_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
