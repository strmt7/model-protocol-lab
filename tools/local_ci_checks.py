"""Verify the machine-readable inputs and outputs of the local readiness gates."""

from __future__ import annotations

import hashlib
import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

if TYPE_CHECKING or __package__:
    from tools import deepsource_inventory
    from tools.json_input import decode_json
else:
    import deepsource_inventory
    from json_input import decode_json


class EvidenceError(ValueError):
    """A check did not produce the evidence required for a passing verdict."""


def sha256(path: Path) -> str:
    """Hash a local evidence input or output."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_object(raw: bytes) -> dict[str, Any]:
    """Load strict JSON evidence with an object at the root."""
    value = decode_json(raw)
    if not isinstance(value, dict):
        raise EvidenceError("expected a JSON object")
    return value


def unittest_counts(output: bytes) -> dict[str, int]:
    """Read the outer unittest verdict and reject an empty or all-skipped run."""
    match = re.search(
        rb"^Ran (\d+) tests? in [0-9.]+s\r?\n\r?\nOK(?: \(skipped=(\d+)\))?\s*\Z",
        output,
        re.MULTILINE,
    )
    if match is None:
        raise EvidenceError("unittest did not report a successful run")
    tests, skips = int(match[1]), int(match[2] or 0)
    if tests <= skips:
        raise EvidenceError("unittest did not execute a passing test")
    return {"tests": tests, "skipped": skips}


def pytest_counts(output: bytes) -> dict[str, int]:
    """Read the final pytest summary without counting subtests as test cases."""
    summary = output.rstrip().split(b"\n")[-1]
    match = re.match(rb"^(?:=+ )?([1-9]\d*) passed\b", summary)
    if match is None:
        raise EvidenceError("pytest did not report an executed passing test")
    if re.search(rb"\b[1-9]\d* deselected\b", summary):
        raise EvidenceError("pytest deselected part of the full suite")
    if re.search(rb"\b[1-9]\d* (?:failed|errors?|xpassed)\b", summary):
        raise EvidenceError("pytest summary carries a failure outcome")
    skips = re.search(rb"\b(\d+) skipped\b", summary)
    return {"passed": int(match[1]), "skipped": int(skips[1]) if skips else 0}


def _pin(requirement: Requirement) -> tuple[str, str] | None:
    specs = list(requirement.specifier)
    if len(specs) == 1 and specs[0].operator == "==" and "*" not in specs[0].version:
        return canonicalize_name(requirement.name), str(Version(specs[0].version))
    return None


def requirements_lock(path: Path) -> list[Requirement]:
    """Read this repository's hash-pinned requirements format."""
    requirements = []
    parts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fragment = line.partition("#")[0].strip()
        if not fragment:
            continue
        parts.append(fragment.removesuffix("\\").rstrip())
        if fragment.endswith("\\"):
            continue
        requirement, *hashes = " ".join(parts).split(" --hash=")
        parts.clear()
        parsed = Requirement(requirement)
        if (
            parsed.url
            or parsed.extras
            or _pin(parsed) is None
            or not hashes
            or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", digest.strip()) for digest in hashes)
        ):
            raise EvidenceError(f"{path.name} contains an unpinned requirement")
        requirements.append(parsed)
    if parts or not requirements:
        raise EvidenceError(f"{path.name} is empty or incomplete")
    return requirements


def installed_pins(paths: list[Path], probe: dict[str, Any]) -> dict[str, str]:
    """Compare installed distribution versions with the target interpreter's pins."""
    expected: dict[str, str] = {}
    for path in paths:
        for requirement in requirements_lock(path):
            if requirement.marker and not requirement.marker.evaluate(probe["markers"]):
                continue
            pin = _pin(requirement)
            if pin is None:
                raise EvidenceError(f"{path.name} contains an unpinned requirement")
            name, version = pin
            if name in expected and expected[name] != version:
                raise EvidenceError(f"selected locks conflict for {name}")
            expected[name] = version
    if not expected:
        raise EvidenceError("selected locks contain no pins for the target interpreter")
    return expected


def dependency_inventory(source: Path) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    """Project all declared version pins, including pins for other platforms."""
    inventory = []
    combined: set[tuple[str, str]] = set()

    def add(path: Path, pins: set[tuple[str, str]]) -> None:
        combined.update(pins)
        inventory.append(
            {"path": path.relative_to(source).as_posix(), "sha256": sha256(path), "pins": len(pins)}
        )

    locks = sorted(source.glob("requirements*.txt")) + sorted(
        source.glob("tools/requirements/*.txt")
    )
    if not locks:
        raise EvidenceError("no requirements locks were found")
    for lock in locks:
        add(lock, {pin for req in requirements_lock(lock) if (pin := _pin(req)) is not None})

    pylock = source / "pylock.toml"
    packages = tomllib.loads(pylock.read_text(encoding="utf-8"))["packages"]
    if not packages:
        raise EvidenceError("pylock.toml has no packages")
    add(
        pylock,
        {
            (canonicalize_name(p["name"], validate=True), str(Version(p["version"])))
            for p in packages
        },
    )

    pyproject = source / "pyproject.toml"
    document = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = document["project"]
    declared = [
        *document["build-system"]["requires"],
        *project["dependencies"],
        *(req for group in project["optional-dependencies"].values() for req in group),
    ]
    direct = set()
    for text in declared:
        requirement = Requirement(text)
        pin = _pin(requirement)
        if pin is not None:
            direct.add(pin)
        elif not any(
            name == canonicalize_name(requirement.name) and version in requirement.specifier
            for name, version in combined
        ):
            raise EvidenceError(f"no locked version covers {requirement.name} in pyproject.toml")
    add(pyproject, direct)
    return inventory, combined


def audit_findings(raw: bytes, expected: set[tuple[str, str]]) -> list[dict[str, Any]]:
    """Verify that pip-audit returned a result for each requested version."""
    if not expected:
        raise EvidenceError("pip-audit expected inventory is empty")
    data = json_object(raw)
    dependencies = data.get("dependencies")
    if not isinstance(dependencies, list):
        raise EvidenceError("pip-audit returned no dependency inventory")
    observed = set()
    findings = []
    for entry in dependencies:
        if (
            not isinstance(entry, dict)
            or "skip_reason" in entry
            or not isinstance(entry.get("name"), str)
            or not isinstance(entry.get("version"), str)
            or not isinstance(entry.get("vulns"), list)
        ):
            raise EvidenceError("pip-audit skipped or omitted dependency evidence")
        pin = canonicalize_name(entry["name"]), str(Version(entry["version"]))
        if pin in observed:
            raise EvidenceError("pip-audit returned duplicate dependency evidence")
        observed.add(pin)
        if entry["vulns"]:
            ids: list[str] = []
            for item in entry["vulns"]:
                advisory = item.get("id") if isinstance(item, dict) else None
                if not isinstance(advisory, str) or not advisory:
                    raise EvidenceError("pip-audit returned a malformed vulnerability")
                ids.append(advisory)
            findings.append({"name": pin[0], "version": pin[1], "advisories": sorted(ids)})
    if observed != expected:
        raise EvidenceError("pip-audit dependency inventory does not match the requested versions")
    return findings


def read_deepsource_capture(
    directory: Path, work: Path, repository: str, commit: str
) -> dict[str, Any]:
    """Recheck a locally retained native inventory without contacting the provider."""
    raw = _read_inventory_file(directory / "manifest.json")
    manifest = json_object(raw)
    if (
        manifest.get("schema_version") != 1
        or manifest.get("requested_repository") != repository
        or manifest.get("requested_commit") != commit
        or manifest.get("complete") is not True
        or manifest.get("query_sha256")
        != hashlib.sha256(deepsource_inventory.QUERY.encode()).hexdigest()
    ):
        raise EvidenceError("DeepSource capture is incomplete or bound to another source or query")
    pages = manifest.get("pages")
    if not isinstance(pages, list) or not 1 <= len(pages) <= 1000:
        raise EvidenceError("DeepSource capture has an invalid page count")

    def read(_variables: dict[str, object], path: Path) -> bytes:
        return _read_inventory_file(directory / path.name)

    work.mkdir()
    replay = deepsource_inventory.collect_pages(read, repository, commit, work, len(pages))
    if any(manifest.get(key) != value for key, value in replay.items() if key != "findings_sha256"):
        raise EvidenceError("DeepSource capture does not match its retained pages")
    original = directory / "findings.json"
    generated = work / original.name
    expected_hash = manifest.get("findings_sha256")
    expected_size = generated.stat().st_size
    if expected_hash != replay["findings_sha256"]:
        # Older Windows captures hashed the same JSON with translated newlines.
        legacy_hash = hashlib.sha256()
        expected_size = 0
        with generated.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                encoded = block.replace(b"\n", b"\r\n")
                legacy_hash.update(encoded)
                expected_size += len(encoded)
        if expected_hash != legacy_hash.hexdigest():
            raise EvidenceError("DeepSource capture does not match its retained pages")
    if not original.is_file() or original.stat().st_size != expected_size:
        raise EvidenceError("DeepSource finding inventory is missing or has the wrong size")
    if sha256(original) != expected_hash:
        raise EvidenceError("DeepSource finding inventory hash differs from its capture")
    replay_repository = replay["repository"]
    analysis = replay_repository.get("analysis") if isinstance(replay_repository, dict) else None
    status = analysis.get("status") if isinstance(analysis, dict) else None
    if not isinstance(status, str):
        raise EvidenceError("DeepSource capture does not match its retained pages")
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "findings_sha256": expected_hash,
        "total_count": replay["total_count"],
        "analysis_status": status,
    }


def _read_inventory_file(path: Path) -> bytes:
    if not path.is_file():
        raise EvidenceError(f"DeepSource capture lacks {path.name}")
    maximum = deepsource_inventory.MAX_PAGE_BYTES
    with path.open("rb") as stream:
        payload = stream.read(maximum + 1)
    if len(payload) > maximum:
        raise EvidenceError(f"DeepSource capture {path.name} exceeds the page size limit")
    return payload
