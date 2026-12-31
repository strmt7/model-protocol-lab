"""Cycle 252 — lock hash-truth enforcement (wave-17 BH17-33..39).

The recorded manifest only guards the locks if something checks
it against PyPI, its parser rejects shadowed records, the lock
roster itself is pinned, no denominator can be zero, every lock
parser shares one hash grammar, pylock wheel identity is bound
filename-to-digest, and the split-branch sweep samples the
patch points markers actually name. Each test cites the finding
whose plant it kills.
"""

from __future__ import annotations

import json
import re
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._test_conventions import nonempty_glob
from tools.lock_hash_truth import (
    EXPECTED_LOCK_FILES,
    LOCK_FILES,
    fetch_release,
    load_manifest,
    parse_lock,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REQ_DIR = REPO_ROOT / "tools" / "requirements"
HASH = "a" * 64
HASH2 = "b" * 64


def _lock(tmp: Path, body: str) -> Path:
    path = tmp / "x.txt"
    path.write_text(body, encoding="utf-8")
    return path


class ParseLockGrammarTests(unittest.TestCase):
    """BH17-37/36: one strict hash grammar; zero denominator refused."""

    def test_smuggled_option_after_hash_rejected(self) -> None:
        """BH17-37 plant P40c: junk after the digest must not parse."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(
                Path(tmp),
                f"name==1.0 --hash=sha256:{HASH}junk --extra-index-url https://evil.example\n",
            )
            with self.assertRaises(ValueError):
                parse_lock(path)

    def test_trailing_token_after_hash_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(Path(tmp), f"name==1.0 --hash=sha256:{HASH} --no-binary :all:\n")
            with self.assertRaises(ValueError):
                parse_lock(path)

    def test_wildcard_pin_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(Path(tmp), f"name==1.0.* \\\n    --hash=sha256:{HASH}\n")
            with self.assertRaises(ValueError):
                parse_lock(path)

    def test_unparsable_version_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(Path(tmp), f"name==abc \\\n    --hash=sha256:{HASH}\n")
            with self.assertRaises(ValueError):
                parse_lock(path)

    def test_zero_pin_lock_rejected(self) -> None:
        """BH17-36 plant P32: a comment-only lock verifies nothing."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(Path(tmp), "# nothing here\n")
            with self.assertRaises(ValueError):
                parse_lock(path)

    def test_well_formed_lock_parses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(
                Path(tmp),
                f'name==1.0; python_version >= "3.12" \\\n'
                f"    --hash=sha256:{HASH} \\\n"
                f"    --hash=sha256:{HASH2}\n",
            )
            pins = parse_lock(path)
            self.assertEqual(pins[0]["hashes"], [HASH, HASH2])

    def test_cross_parser_agreement_on_smuggled_option(self) -> None:
        """BH17-37: all three lock parsers reject the P40c shape."""
        from tests.test_cycle228_tooling_locks import _entries
        from tools.local_ci_checks import EvidenceError, requirements_lock

        body = f"name==1.0 --hash=sha256:{HASH}junk --extra-index-url https://evil.example\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = _lock(Path(tmp), body)
            with self.assertRaises(ValueError):
                parse_lock(path)
            with self.assertRaises(EvidenceError):
                requirements_lock(path)
            with self.assertRaises(AssertionError):
                _entries(path)


def _manifest_doc() -> dict:
    # Schema 3 (BH22-10): each release records its resolved license
    # and the manifest records every lock file's pin identity.
    return {
        "schema": "lock-hash-truth-3",
        "source": "https://pypi.org/pypi/<name>/<version>/json",
        "releases": {
            "name==1.0": {
                "files": [{"filename": "name-1.0-py3-none-any.whl", "sha256": HASH}],
                "yanked_files": [],
                "requires_python": ">=3.11",
                "requires_dist": [],
                "license": {"value": "MIT", "source": "pypi:license_expression"},
            }
        },
        "lock_pins": {
            Path(relative).name: [{"name": "name", "version": "1.0", "extras": [], "marker": ""}]
            for relative in EXPECTED_LOCK_FILES
        },
    }


class ManifestReaderTests(unittest.TestCase):
    """BH17-34/36: duplicate keys and vacuous manifests are refused."""

    def _write(self, tmp: str, text: str) -> Path:
        path = Path(tmp) / "hash_truth.json"
        path.write_text(text, encoding="utf-8")
        return path

    def test_duplicate_key_rejected(self) -> None:
        """BH17-34 plant P14: a shadowed record must not load."""
        doc = json.dumps(_manifest_doc())
        doc = doc.replace(
            '"schema": "lock-hash-truth-3"',
            '"schema": "lock-hash-truth-3", "schema": "lock-hash-truth-3"',
            1,
        )
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            load_manifest(self._write(tmp, doc))

    def test_duplicate_nested_key_rejected(self) -> None:
        doc = json.dumps(_manifest_doc())
        doc = doc.replace(
            '"sha256": "' + HASH + '"',
            '"sha256": "' + HASH2 + '", "sha256": "' + HASH + '"',
            1,
        )
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            load_manifest(self._write(tmp, doc))

    def test_empty_releases_rejected(self) -> None:
        """BH17-36: an empty manifest is a zero denominator."""
        doc = _manifest_doc()
        doc["releases"] = {}
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            load_manifest(self._write(tmp, json.dumps(doc)))

    def test_wrong_schema_and_extra_keys_rejected(self) -> None:
        for mutate in (
            lambda d: d.update(schema="lock-hash-truth-1"),
            lambda d: d.update(extra=1),
            lambda d: d["releases"]["name==1.0"].update(hashes=[HASH]),
            lambda d: d["releases"]["name==1.0"].update(files=[]),
            lambda d: d["releases"]["name==1.0"].update(
                files=[{"filename": "name-1.0-py3-none-any.whl", "sha256": "not-a-digest"}]
            ),
            lambda d: d["releases"]["name==1.0"].update(
                files=[
                    {"filename": "name-1.0-py3-none-any.whl", "sha256": HASH},
                    {"filename": "name-1.0-py3-none-any.whl", "sha256": HASH2},
                ]
            ),
            lambda d: d["releases"]["name==1.0"].update(yanked_files=["absent.whl"]),
            # BH22-10: the recorded license and pin identity are
            # exact-shape too -- a dropped or respelled record must
            # not load as truth.
            lambda d: d["releases"]["name==1.0"].pop("license"),
            lambda d: d["releases"]["name==1.0"].update(
                license={"value": "MIT", "source": "guessed"}
            ),
            lambda d: d["releases"]["name==1.0"].update(
                license={"value": None, "source": "pypi:license"}
            ),
            lambda d: d.pop("lock_pins"),
            lambda d: d["lock_pins"].pop("dev-hf.txt"),
            lambda d: d["lock_pins"].update(extra=[]),
        ):
            doc = _manifest_doc()
            mutate(doc)
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                load_manifest(self._write(tmp, json.dumps(doc)))

    def test_well_formed_manifest_loads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            loaded = load_manifest(self._write(tmp, json.dumps(_manifest_doc())))
            self.assertEqual(loaded["schema"], "lock-hash-truth-3")
            self.assertEqual(
                loaded["releases"]["name==1.0"]["files"],
                {"name-1.0-py3-none-any.whl": HASH},
            )
            self.assertEqual(
                loaded["releases"]["name==1.0"]["license"],
                {"value": "MIT", "source": "pypi:license_expression"},
            )
            self.assertEqual(
                set(loaded["lock_pins"]),
                {Path(relative).name for relative in EXPECTED_LOCK_FILES},
            )


class RosterAndCoverageTests(unittest.TestCase):
    """BH17-35/36: the roster is pinned; manifest covers exactly the pins."""

    def test_lock_roster_is_exact(self) -> None:
        """BH17-35 plant P35: an added lock file breaks the roster."""
        on_disk = {f"tools/requirements/{p.name}" for p in nonempty_glob(REQ_DIR, "*.txt")}
        on_disk.add("requirements-docs.txt")
        self.assertEqual(set(EXPECTED_LOCK_FILES), on_disk)
        self.assertEqual(
            {p.relative_to(REPO_ROOT).as_posix() for p in LOCK_FILES},
            set(EXPECTED_LOCK_FILES),
        )

    def test_manifest_releases_equal_pin_set(self) -> None:
        manifest = load_manifest(REQ_DIR / "hash_truth.json")
        pins = {
            f"{pin['name']}=={pin['version']}" for path in LOCK_FILES for pin in parse_lock(path)
        }
        self.assertTrue(pins)
        self.assertEqual(set(manifest["releases"]), pins)

    def test_every_lock_has_pins(self) -> None:
        for path in LOCK_FILES:
            self.assertTrue(parse_lock(path), path.name)


class _FakeOpener:
    """BH26-27: fetch routes through a proxy-free opener."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def open(self, request: object, timeout: int = 0) -> object:
        import io

        return io.BytesIO(self._payload)


class FetchIdentityTests(unittest.TestCase):
    """BH17-38 lead: fetched metadata must name the requested release."""

    def _payload(self, name: str, version: str) -> bytes:
        return json.dumps(
            {
                "info": {
                    "name": name,
                    "version": version,
                    "requires_python": "",
                    "requires_dist": [],
                    "license_expression": "MIT",
                    "license": None,
                    "classifiers": [],
                },
                "urls": [
                    {
                        "filename": "name-1.0-py3-none-any.whl",
                        "digests": {"sha256": HASH},
                        "yanked": False,
                    },
                    {
                        "filename": "name-1.0.tar.gz",
                        "digests": {"sha256": HASH2},
                        "yanked": True,
                    },
                ],
            }
        ).encode("utf-8")

    def test_identity_mismatch_rejected(self) -> None:

        for name, version in (("other", "1.0"), ("name", "2.0")):
            with (
                patch(
                    "tools.lock_hash_truth.urllib.request.build_opener",
                    return_value=_FakeOpener(self._payload(name, version)),
                ),
                self.assertRaises(ValueError),
            ):
                fetch_release("name", "1.0")

    def test_files_and_yanked_recorded(self) -> None:

        with patch(
            "tools.lock_hash_truth.urllib.request.build_opener",
            return_value=_FakeOpener(self._payload("Name", "1.0")),
        ):
            record = fetch_release("name", "1.0")
        self.assertEqual(
            record["files"],
            {"name-1.0-py3-none-any.whl": HASH, "name-1.0.tar.gz": HASH2},
        )
        self.assertEqual(record["yanked_files"], ["name-1.0.tar.gz"])
        # BH22-10: the resolved license is recorded truth.
        self.assertEqual(record["license"], {"value": "MIT", "source": "pypi:license_expression"})


def _wheel_tag_compatible(filename: str) -> bool:
    """CPython 3.12 / Linux x86_64 compatibility, hand-rolled.

    The pylock declares exactly that environment; the host's own
    tag set must not be consulted (CI legs run 3.11/3.13 too).
    """
    from packaging.utils import parse_wheel_filename

    _name, _version, _build, tags = parse_wheel_filename(filename)
    for tag in tags:
        platform_ok = (
            tag.platform == "any"
            or tag.platform == "linux_x86_64"
            or (
                tag.platform.startswith(("manylinux", "musllinux"))
                and tag.platform.endswith("x86_64")
            )
        )
        if not platform_ok:
            continue
        interp = tag.interpreter
        if interp == "cp312":
            return True
        match = re.fullmatch(r"cp3(\d+)", interp)
        if match and tag.abi == "abi3" and int(match.group(1)) <= 12:
            return True
        match = re.fullmatch(r"py3(\d*)", interp)
        if match and tag.abi in ("none", "abi3"):
            minor = match.group(1)
            if not minor or int(minor) <= 12:
                return True
    return False


class PylockIdentityTests(unittest.TestCase):
    """BH17-38 plant P27: wheel filename binds to its recorded digest."""

    def test_pylock_wheels_bind_filename_to_digest(self) -> None:
        manifest = load_manifest(REQ_DIR / "hash_truth.json")
        lock = tomllib.loads((REPO_ROOT / "pylock.toml").read_text(encoding="utf-8"))
        self.assertTrue(lock["packages"])
        for package in lock["packages"]:
            from packaging.utils import canonicalize_name

            key = f"{canonicalize_name(package['name'])}=={package['version']}"
            self.assertIn(key, manifest["releases"], key)
            files = manifest["releases"][key]["files"]
            for wheel in package.get("wheels", []):
                self.assertIn(wheel["name"], files, f"{key}: {wheel['name']}")
                self.assertEqual(
                    wheel["hashes"]["sha256"],
                    files[wheel["name"]],
                    f"{key}: {wheel['name']} digest is not the recorded file digest",
                )
                self.assertTrue(
                    _wheel_tag_compatible(wheel["name"]),
                    f"{key}: {wheel['name']} is not a CPython 3.12/Linux x86_64 wheel",
                )

    def test_renamed_wheel_would_not_bind(self) -> None:
        """The P27 shape: manylinux renamed to win_amd64, digest kept.

        The renamed file exists in the release, so set-membership
        passed it; filename-to-digest binding and the tag check
        both refuse it.
        """
        manifest = load_manifest(REQ_DIR / "hash_truth.json")
        files = manifest["releases"]["coverage==7.18.0"]["files"]
        linux_wheel = (
            "coverage-7.18.0-cp312-cp312-manylinux1_x86_64"
            ".manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl"
        )
        renamed = "coverage-7.18.0-cp312-cp312-win_amd64.whl"
        self.assertIn(renamed, files)
        self.assertNotEqual(files[linux_wheel], files[renamed])
        self.assertFalse(_wheel_tag_compatible(renamed))


class SplitBranchGridTests(unittest.TestCase):
    """BH17-39 plant P41: patch-level marker points are sampled."""

    def test_patch_point_overlap_is_sampled(self) -> None:
        from packaging.markers import Marker

        from tests.test_cycle228_tooling_locks import _target_environments

        # Only 3.12.1 satisfies both branches: the base {0, 39}
        # patch samples cannot see this overlap, so the sampled
        # environment must come from the marker literals.
        markers = ['python_full_version >= "3.12.1"', 'python_full_version < "3.12.2"']
        envs = _target_environments(markers)
        overlapping = [
            env for env in envs if all(Marker(marker).evaluate(env) for marker in markers)
        ]
        self.assertTrue(
            overlapping,
            "no sampled environment exposes the >=3.12.1 / <3.12.2 overlap",
        )
        self.assertTrue(
            all(env["python_full_version"] == "3.12.1" for env in overlapping),
            overlapping,
        )


class CiWiringTests(unittest.TestCase):
    """BH17-33: the manifest-vs-PyPI check runs where the network leg is."""

    def test_ci_security_job_checks_hash_truth(self) -> None:
        ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        security = ci.split("\n  security:", 1)[1].split("\n  package:", 1)[0]
        self.assertIn("python tools/lock_hash_truth.py --check", security)

    def test_local_ci_security_lane_checks_hash_truth(self) -> None:
        source = (REPO_ROOT / "tools" / "local_ci.py").read_text(encoding="utf-8")
        audit = source.split("def _audit(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("lock_hash_truth.py", audit)
        self.assertIn('"--check"', audit)


if __name__ == "__main__":
    unittest.main()
