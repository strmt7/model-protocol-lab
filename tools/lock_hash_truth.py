"""Recorded hash truth for the hash-pinned requirement locks.

The lock guards in the test suite compare locks against each
other (counts, cross-file equality) but never against PyPI, so a
stale-but-well-formed hash set -- a version bump carrying the
previous release's hashes, the December 2025 playwright shape --
passed every automated check. This tool closes that hole at
landing time: it fetches each pinned release's PyPI metadata,
verifies that every lock's hash set for the release equals the
release's full distribution-file digest set, and records the
verified truth (hashes, Requires-Python, Requires-Dist) in
``tools/requirements/hash_truth.json``. The test suite then
compares every lock against that recorded truth offline, so the
playwright shape fails the suite mechanically instead of waiting
for a human to notice.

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
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
REQ_DIR = ROOT / "tools" / "requirements"
MANIFEST_PATH = REQ_DIR / "hash_truth.json"
LOCK_FILES = sorted(REQ_DIR.glob("*.txt")) + [ROOT / "requirements-docs.txt"]
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"
_HASH_RE = re.compile(r"--hash=sha256:([0-9a-f]{64})(?![0-9a-fA-F])")


def parse_lock(path: Path) -> list[dict[str, Any]]:
    """Parse one hashed requirements file into pin records.

    Strict by construction: every non-comment line must open an
    exact ``name[extras]==version`` pin (optionally marker-gated)
    or continue the open pin with well-formed hash lines.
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
            match = _HASH_RE.fullmatch(statement)
            if match is None:
                raise ValueError(f"{path.name}: malformed hash line: {statement!r}")
            current["hashes"].append(match.group(1))
            continue
        requirement_text = statement.split("--hash=")[0].strip()
        hashes = _HASH_RE.findall(statement)
        if statement.count("--hash=") != len(hashes):
            raise ValueError(f"{path.name}: malformed hash in: {statement!r}")
        try:
            requirement = Requirement(requirement_text)
        except Exception as exc:
            raise ValueError(f"{path.name}: unparsable requirement: {statement!r}") from exc
        specifiers = list(requirement.specifier)
        if len(specifiers) != 1 or specifiers[0].operator != "==" or requirement.url:
            raise ValueError(f"{path.name}: pin is not an exact == pin: {statement!r}")
        current = {
            "name": canonicalize_name(requirement.name),
            "version": specifiers[0].version,
            "extras": sorted(requirement.extras),
            "marker": str(requirement.marker) if requirement.marker else "",
            "hashes": list(hashes),
        }
        pins.append(current)
    if logical:
        raise ValueError(f"{path.name}: unterminated continuation line")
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
    return pins


def fetch_release(name: str, version: str) -> dict[str, Any]:
    """Fetch one release's PyPI metadata and normalize the truth record."""
    url = PYPI_JSON.format(name=name, version=version)
    # The endpoint is a fixed https PyPI URL built from a lock
    # pin's name/version; refuse anything that is not exactly
    # that shape before opening it.
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "pypi.org":
        raise ValueError(f"refusing non-PyPI URL: {url!r}")
    # S310/B310: scheme and host validated above; fixed endpoint.
    request = urllib.request.Request(  # noqa: S310 # nosec B310
        url, headers={"User-Agent": "model-protocol-lab lock audit"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 # nosec B310
        payload = json.load(response)
    digests = sorted({entry["digests"]["sha256"] for entry in payload["urls"]})
    requires_dist = []
    for text in payload["info"].get("requires_dist") or []:
        requirement = Requirement(text)
        requires_dist.append(
            {
                "name": canonicalize_name(requirement.name),
                "extras": sorted(requirement.extras),
                "specifier": str(requirement.specifier),
                "marker": str(requirement.marker) if requirement.marker else "",
            }
        )
    return {
        "hashes": digests,
        "requires_python": payload["info"].get("requires_python") or "",
        "requires_dist": requires_dist,
    }


def collect_truth() -> dict[str, Any]:
    """Verify every lock against PyPI and build the truth manifest."""
    releases: dict[str, dict[str, Any]] = {}
    lock_pins: dict[str, list[dict[str, Any]]] = {}
    for path in LOCK_FILES:
        lock_pins[path.name] = parse_lock(path)
    wanted = {(pin["name"], pin["version"]) for pins in lock_pins.values() for pin in pins}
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
            if sorted(pin["hashes"]) != truth["hashes"]:
                problems.append(
                    f"{filename}: {key} lock hashes do not equal the PyPI "
                    f"release digest set (lock {len(pin['hashes'])}, "
                    f"PyPI {len(truth['hashes'])})"
                )
    if problems:
        for problem in problems:
            print(f"lock_hash_truth: {problem}", file=sys.stderr)
        raise SystemExit(1)
    return {
        "schema": "lock-hash-truth-1",
        "source": "https://pypi.org/pypi/<name>/<version>/json",
        "releases": dict(sorted(releases.items())),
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
    manifest = collect_truth()
    if args.check:
        recorded = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if recorded != manifest:
            print("lock_hash_truth: recorded manifest drifts from PyPI truth", file=sys.stderr)
            return 1
        print(f"lock_hash_truth: {len(manifest['releases'])} releases verified against PyPI")
        return 0
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"lock_hash_truth: recorded {len(manifest['releases'])} releases in {MANIFEST_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
