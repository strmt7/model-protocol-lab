"""W7-4 marker census gate (RR-17): scanner exclusions are pinned.

The repo's scanner-exclusion policy — every exclusion marker
(noqa / nosec / type: ignore / pragma: no cover) is deliberate,
reason-carrying, and enumerated; the withdrawn DeepSource marker
class stays at zero everywhere, permanently — was, before this
test, a convention audited by hand. This gate makes it mechanical:
it recounts every marker occurrence in the five source trees with
the W1 inventory method and compares against the pinned census in
``tests/marker_census.json`` (per-tree totals for all trees, plus
a per-file map for the package, where the scanners' product-code
surface lives). Any addition, removal, or redistribution inside
the package fails here until the census is regenerated and the
change reviewed — the census update is the deliberate act the
policy requires.

The census also counts ruff's file-level directives
(``# ruff: noqa`` / ``# flake8: noqa``, bare and coded): one such
line suppresses findings across a whole file while matching no
per-line marker pattern, so without its own classes it would be
an exclusion the gate cannot see (wave-15 BH15-4).

BH22-26: counting is tokenized-comment based, so this file is
counted like every other (its pattern literals are strings, not
comments); honored case variants and mypy file directives are
classes; per-file maps cover every tree.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from tests._test_conventions import nonempty_rglob

ROOT = Path(__file__).resolve().parent.parent
SELF = "tests/test_w7_marker_census.py"
TREES = ["model_protocol_lab", "tests", "examples", "tools", "fuzz"]
# BH22-26: case-insensitive — ruff honors uppercase NOQA
# (executed); uppercase NOSEC / TYPE-IGNORE / RUFF-NOQA are
# not honored (executed) but counted so form cannot drift.
_I = re.IGNORECASE
PATTERNS = {
    "noqa": re.compile(r"#\s*noqa\b", _I),
    "nosec": re.compile(r"#\s*nosec\b", _I),
    "type_ignore": re.compile(r"#\s*type:\s*ignore", _I),
    "pragma_no_cover": re.compile(r"#\s*pragma:\s*no cover", _I),
    "skipcq": re.compile(r"skip" + "cq", _I),
    # File-level directives: the bare class excludes the coded
    # form (a colon after noqa), the coded class requires it.
    "file_noqa_ruff": re.compile(r"#\s*ruff:\s*noqa\b(?!\s*:)", _I),
    "file_noqa_ruff_coded": re.compile(r"#\s*ruff:\s*noqa\s*:\s*[A-Z]", _I),
    "file_noqa_flake8": re.compile(r"#\s*flake8:\s*noqa\b(?!\s*:)", _I),
    "file_noqa_flake8_coded": re.compile(r"#\s*flake8:\s*noqa\s*:\s*[A-Z]", _I),
    # mypy whole-file directives (honored, executed BH22-26).
    "mypy_ignore_errors": re.compile(r"#\s*mypy:\s*ignore-errors\b", _I),
    "mypy_disable_error_code": re.compile(r"#\s*mypy:\s*disable-error-code\b", _I),
}


def _count_text(text: str) -> dict[str, int]:
    """Count marker occurrences in comments only (BH22-26).

    Tokenized, so marker text inside string literals (plants,
    pattern definitions in this file) is not counted and SELF
    needs no exclusion. Unparseable text falls back to line
    counting (conservative overcount, never silent zero).
    """
    import io
    import tokenize

    counts = dict.fromkeys(PATTERNS, 0)
    try:
        comments = [
            token.string
            for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type == tokenize.COMMENT
        ]
    except (tokenize.TokenError, SyntaxError, IndentationError):
        comments = text.splitlines()
    for comment in comments:
        for name, pat in PATTERNS.items():
            counts[name] += len(pat.findall(comment))
    return counts


def _count_tree(tree: str) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    """Count marker occurrences in one tree (the W1 method)."""
    totals = dict.fromkeys(PATTERNS, 0)
    per_file: dict[str, dict[str, int]] = {}
    base = ROOT / tree
    for path in sorted(nonempty_rglob(base, "*.py", "*.pyi", "*.pyw")):  # BH30-15
        if "__pycache__" in path.parts:
            continue
        # as_posix: the pinned census keys are POSIX paths, and the
        # SELF exclusion must match on every platform — with str()
        # a Windows run keyed files by backslash paths, matched
        # nothing, and counted this file's own pattern literals
        # (RR-18 follow-up).
        rel = path.relative_to(ROOT).as_posix()
        counts = _count_text(path.read_text(encoding="utf-8", errors="replace"))
        if any(counts.values()):
            per_file[rel] = counts
        for name in PATTERNS:
            totals[name] += counts[name]
    return totals, per_file


class MarkerCensusTests(unittest.TestCase):
    """The live marker census equals the pinned census."""

    def test_census_matches_pinned(self):
        """Recount every tree and compare totals + package per-file."""
        pinned = json.loads((ROOT / "tests" / "marker_census.json").read_text())
        for tree in TREES:
            totals, per_file = _count_tree(tree)
            with self.subTest(tree=tree):
                self.assertEqual(
                    totals,
                    pinned["totals"][tree],
                    f"{tree}: marker totals drifted from the pinned census; "
                    "regenerate tests/marker_census.json in the same commit "
                    "that deliberately adds or removes an exclusion",
                )
                # BH22-26: per-file for every tree; redistribution
                # inside tests/examples/fuzz is no longer invisible.
                self.assertEqual(
                    per_file,
                    pinned["per_file"][tree],
                    f"{tree} marker distribution drifted from the "
                    "pinned census (see tests/marker_census.json)",
                )

    def test_withdrawn_marker_class_is_zero_everywhere(self):
        """The withdrawn DeepSource marker class stays at zero."""
        for tree in TREES:
            totals, _per_file = _count_tree(tree)
            with self.subTest(tree=tree):
                self.assertEqual(totals["skipcq"], 0)


class FileLevelDirectiveCensusTests(unittest.TestCase):
    """Planted file-level noqa directives are counted (BH15-4).

    Negative control for the census itself: every spelling ruff
    honors as a file-level directive (executed against real ruff
    in the wave-15 hunt: bare at the top, mid-file, and after a
    docstring; the flake8 spelling; the coded form) must land in
    its census class, and in no other — in particular not in the
    per-line ``noqa`` class, whose pattern it evaded before.
    """

    SPELLINGS = {
        "# mypy: ignore-errors\n": "mypy_ignore_errors",
        "# mypy: disable-error-code=assignment\n": "mypy_disable_error_code",
        "# ruff: noqa\n": "file_noqa_ruff",
        "import os\n# ruff: noqa\n": "file_noqa_ruff",
        '"""Doc."""\n# ruff: noqa\n': "file_noqa_ruff",
        "# flake8: noqa\n": "file_noqa_flake8",
        "# ruff: noqa: F401\n": "file_noqa_ruff_coded",
        "# flake8: noqa: F401\n": "file_noqa_flake8_coded",
    }

    def test_each_spelling_counts_in_its_own_class(self):
        """Every honored spelling is visible to the census."""
        file_classes = [
            name for name in PATTERNS if name.startswith("file_noqa") or name.startswith("mypy_")
        ]
        for text, expected in self.SPELLINGS.items():
            with self.subTest(spelling=text):
                counts = _count_text(text)
                self.assertEqual(counts[expected], 1)
                self.assertEqual(counts["noqa"], 0)
                for name in file_classes:
                    if name != expected:
                        self.assertEqual(counts[name], 0, name)

    def test_plain_noqa_comment_is_not_a_file_directive(self):
        """The per-line marker does not leak into the new classes."""
        counts = _count_text("import os  # noqa: F401\n")
        self.assertEqual(counts["noqa"], 1)
        for name in PATTERNS:
            if name.startswith("file_noqa"):
                self.assertEqual(counts[name], 0, name)


_NOSEC_FORM = re.compile(r"#\s*nosec\s+B\d+(?:\s*,\s*B\d+)*")
_NOSEC_REASON = re.compile(r"#\s*nosec\s+B\d+(?:\s*,\s*B\d+)*\s+--\s+\S")


def _nosec_form_violations(tree: str, text: str) -> list[str]:
    """Bare/lowercase/reasonless nosec comments (BH20-37).

    Bandit accepts a bare ``# nosec`` and lowercase codes, both
    suppressing without naming a check; the census counted them
    without judging form. Comments are tokenized so string
    literals carrying marker text (plants) are not judged. Tools
    markers must also carry an inline ``-- reason``; package
    markers carry their justification in the preceding comment
    block by convention, so only the code form is pinned there.
    """
    import io
    import tokenize

    violations: list[str] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        comments = [token for token in tokens if token.type == tokenize.COMMENT]
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return ["unparseable source"]
    for token in comments:
        if not re.search(r"#\s*nosec\b", token.string, re.IGNORECASE):
            continue
        if not _NOSEC_FORM.search(token.string):
            violations.append(f"line {token.start[0]}: bare/lowercase nosec")
        elif tree == "tools" and not _NOSEC_REASON.search(token.string):
            violations.append(f"line {token.start[0]}: nosec without -- reason")
    return violations


class NosecFormTests(unittest.TestCase):
    """Every nosec names its check; tools nosec carries a reason."""

    def test_nosec_form_across_trees(self):
        for tree in ("model_protocol_lab", "tools", "tests"):
            base = ROOT / tree
            for path in sorted(nonempty_rglob(base, "*.py", "*.pyi", "*.pyw")):  # BH30-15
                if "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(ROOT).as_posix()
                violations = _nosec_form_violations(
                    tree, path.read_text(encoding="utf-8", errors="replace")
                )
                self.assertEqual(violations, [], f"{rel}: {violations}")

    def test_nosec_form_detects_plants(self):
        plants = {
            "bare": "x = 1  # nosec\n",
            "lowercase": "x = 1  # nosec b603\n",
            "reasonless tools": "x = 1  # nosec B603\n",
        }
        for label, plant in plants.items():
            with self.subTest(plant=label):
                self.assertNotEqual(_nosec_form_violations("tools", plant), [], label)
        self.assertEqual(_nosec_form_violations("tools", "x = 1  # nosec B603 -- fixed argv\n"), [])
        # String literals are not comments.
        self.assertEqual(_nosec_form_violations("tools", "s = '# nosec'\n"), [])


if __name__ == "__main__":
    unittest.main()
