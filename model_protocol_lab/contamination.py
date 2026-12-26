"""Search/held-out contamination detection (pure, no model, no I/O).

The lab's central methodological claim is strict search/held-out
separation. :class:`core.Split` already rejects *byte-identical* message
inputs across the split, but a held-out fixture that is a near-duplicate
or paraphrase of a search fixture slips through and silently inflates
held-out pass rates. This module measures that gap mechanically.

Two complementary deterministic metrics are computed over a normalized
representation of each fixture (lowercased, whitespace-collapsed,
NFKC-normalized concatenation of user message contents plus the expected
answer):

* character-level normalized similarity via
  :class:`difflib.SequenceMatcher` with ``autojunk=False`` (deterministic),
  computed under a wall-clock budget -- the loader's caps (100 fixtures
  per split, 16,384-char fields) admit inputs whose all-pairs cost is
  minutes, so the sweep is deadline-bound rather than assumed small
  (see :func:`contamination_report`),
* token-3-gram Jaccard over the same normalized text.

Tiers are advisory -- they warn, never fail a run:

* ``duplicate``: ratio >= 0.98
* ``near_duplicate``: ratio >= 0.90
* ``paraphrase_suspect``: ratio >= 0.80 or Jaccard >= 0.85
* ``clean``: anything below, over at least one evaluated pair
* ``unavailable``: zero pairs evaluated (empty or invalid input,
  or the budget died before the first held-out fixture) -- a
  zero-denominator sweep is never ``clean`` (BH20-39)

Unicode confusables must not evade detection: normalization applies NFKC
and strips format characters (category Cf: zero-width space, word
joiner, ...) before comparing, mirroring the sanitizer philosophy used
for terminal display. Thresholds are heuristic by nature and heavy
paraphrases will still evade; the report is a hygiene gate, not a proof.
"""

from __future__ import annotations

import time
import unicodedata
from difflib import SequenceMatcher
from typing import Any

DUPLICATE_RATIO = 0.98
NEAR_DUPLICATE_RATIO = 0.90
PARAPHRASE_RATIO = 0.80
PARAPHRASE_JACCARD = 0.85

_TIERS = ("clean", "paraphrase_suspect", "near_duplicate", "duplicate")


def _normalize_text(text: str) -> str:
    """Apply NFKC to ``text``, strip format controls, lowercase, and collapse whitespace."""
    folded = unicodedata.normalize("NFKC", text)
    stripped = "".join(char for char in folded if unicodedata.category(char) != "Cf")
    return " ".join(stripped.lower().split())


def fixture_signature(fixture: Any) -> str:
    """Normalize user messages and the expected answer for one fixture.

    Parameters
    ----------
    fixture
        Object exposing a message sequence and optionally an expected answer.
        User message content and the answer are included when they are strings.

    Returns
    -------
    str
        NFKC-normalized lowercase text with format controls removed and
        whitespace collapsed.
    """
    parts = [
        message.content for message in fixture.messages if getattr(message, "role", None) == "user"
    ]
    parts.append(getattr(fixture, "expected", ""))
    return _normalize_text("\n".join(part for part in parts if type(part) is str))


def _trigrams(text: str) -> set[tuple[str, ...]]:
    """Return the trigrams."""
    tokens = text.split()
    if len(tokens) < 3:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)}


def similarity_scores(left: str, right: str) -> tuple[float, float]:
    """Compute character and word-trigram similarity for normalized texts.

    Parameters
    ----------
    left
        First normalized comparison string.
    right
        Second normalized comparison string, in the chosen comparison order.

    Returns
    -------
    tuple[float, float]
        SequenceMatcher ratio with its popular-element heuristic disabled,
        followed by token-trigram Jaccard similarity. Both range from zero to
        one. A string of one or two tokens contributes a single shorter gram.
        Two texts with empty trigram sets have Jaccard similarity one.
    """
    ratio = SequenceMatcher(None, left, right, autojunk=False).ratio()
    grams_left, grams_right = _trigrams(left), _trigrams(right)
    union = grams_left | grams_right
    jaccard = len(grams_left & grams_right) / len(union) if union else 1.0
    return ratio, jaccard


def _bounded_ratio(left: str, right: str, deadline: float) -> float | None:
    """SequenceMatcher ratio under a wall-clock deadline, or None.

    Replicates difflib's matching-blocks queue with the clock checked
    between ``find_longest_match`` calls -- the construction
    ``core.template_diff`` established -- so a completed result is
    exactly ``SequenceMatcher(None, left, right, autojunk=False).ratio()``.
    Returns None when the deadline passes mid-computation; the caller
    treats the pair, and the sweep, as unevaluated rather than guessing
    a score from a partial match count.
    """
    total = len(left) + len(right)
    if total == 0:
        return 1.0
    queue: list[tuple[int, int, int, int]] = [(0, len(left), 0, len(right))]
    matches = 0
    while queue:
        if time.monotonic() > deadline:
            return None
        alo, ahi, blo, bhi = queue.pop()
        found = _find_longest_match(left, right, alo, ahi, blo, bhi, deadline)
        if found is None:
            return None
        i, j, size = found
        if size:
            matches += size
            if alo < i and blo < j:
                queue.append((alo, i, blo, j))
            if i + size < ahi and j + size < bhi:
                queue.append((i + size, ahi, j + size, bhi))
    return 2.0 * matches / total


def _find_longest_match(
    a: str,
    b: str,
    alo: int,
    ahi: int,
    blo: int,
    bhi: int,
    deadline: float,
) -> tuple[int, int, int] | None:
    """difflib's longest-match search with the deadline inside the loop.

    A single ``find_longest_match`` call on a repetitive pair is
    uninterruptible and measured 17-208 s against a 0.5-10 s
    deadline (wave 16, BH16-17). This is CPython difflib's
    algorithm (autojunk off, no junk predicate, so the junk
    extensions do not apply) with a clock check every few
    thousand inner iterations; a completed search returns
    exactly what ``matcher.find_longest_match`` returns.
    """
    # difflib's b2j with autojunk off is the full char index.
    b2j: dict[str, list[int]] = {}
    for j, char in enumerate(b):
        b2j.setdefault(char, []).append(j)
    besti, bestj, bestsize = alo, blo, 0
    j2len: dict[int, int] = {}
    steps = 0
    for i in range(alo, ahi):
        newj2len: dict[int, int] = {}
        for j in b2j.get(a[i], ()):
            steps += 1
            if steps % 8192 == 0 and time.monotonic() > deadline:
                return None
            if j < blo:
                continue
            if j >= bhi:
                break
            k = newj2len[j] = j2len.get(j - 1, 0) + 1
            if k > bestsize:
                besti, bestj, bestsize = i - k + 1, j - k + 1, k
        j2len = newj2len
    return besti, bestj, bestsize


def classify_pair(ratio: float, jaccard: float) -> str:
    """Assign one advisory similarity tier to a fixture pair.

    Parameters
    ----------
    ratio
        Character similarity from zero to one.
    jaccard
        Word-trigram Jaccard similarity from zero to one.

    Returns
    -------
    str
        The most severe applicable tier among ``duplicate``, ``near_duplicate``,
        ``paraphrase_suspect``, and ``clean``.
    """
    if ratio >= DUPLICATE_RATIO:
        return "duplicate"
    if ratio >= NEAR_DUPLICATE_RATIO:
        return "near_duplicate"
    if ratio >= PARAPHRASE_RATIO or jaccard >= PARAPHRASE_JACCARD:
        return "paraphrase_suspect"
    return "clean"


def contamination_report(
    search: Any, held_out: Any, *, _deadline_s: float = 10.0
) -> dict[str, Any]:
    """Compare held-out fixtures with their closest search fixtures.

    Parameters
    ----------
    search
        Iterable of search fixtures. Each fixture supplies an ID and messages.
    held_out
        Iterable of held-out fixtures in evaluation order.
    _deadline_s
        Wall-clock allowance in seconds for the similarity sweep. The default
        is ten seconds. Deadline checks occur between matching steps and pairs.

    Returns
    -------
    dict[str, Any]
        Advisory report with ``worst_tier`` and ``pairs``. Each completed
        held-out fixture contributes its best match at or above the suspected
        paraphrase tier. Ties on tier and ratio retain the first search fixture.
        Pairs sort by severity, descending character similarity, and IDs.
        ``budget_exhausted`` appears when the report covers a completed prefix
        of the held-out fixtures. Zero evaluated pairs -- empty input on
        either side, missing fixture attributes, invalid iterable types, or
        a budget exhausted before the first held-out fixture completes --
        yields ``worst_tier`` ``unavailable`` with an ``evaluated`` count
        block, never ``clean`` (BH20-39).
    """
    try:
        search_sigs = [(str(fixture.id), fixture_signature(fixture)) for fixture in search or ()]
        held_sigs = [(str(fixture.id), fixture_signature(fixture)) for fixture in held_out or ()]
    except (TypeError, AttributeError):
        return {
            "worst_tier": "unavailable",
            "pairs": [],
            "evaluated": {"search": 0, "held_out": 0},
        }
    if not search_sigs or not held_sigs:
        return {
            "worst_tier": "unavailable",
            "pairs": [],
            "evaluated": {"search": len(search_sigs), "held_out": len(held_sigs)},
        }
    deadline = time.monotonic() + _deadline_s
    search_grams = [_trigrams(sig) for _sig_id, sig in search_sigs]
    pairs: list[dict[str, Any]] = []
    # A non-positive budget is exhausted by definition: deciding
    # it by the strict-> clock checks below makes a zero budget a
    # race against the platform's clock granularity (on Windows
    # a pair completed under _deadline_s=0 — RR-18 follow-up).
    exhausted = _deadline_s <= 0
    completed = 0
    for held_id, held_sig in held_sigs:
        if exhausted:
            break
        held_grams = _trigrams(held_sig)
        best: tuple[float, float, str, str] | None = None
        for (search_id, search_sig), grams in zip(search_sigs, search_grams, strict=True):
            if time.monotonic() > deadline:
                exhausted = True
                break
            ratio = _bounded_ratio(held_sig, search_sig, deadline)
            if ratio is None:
                exhausted = True
                break
            union = held_grams | grams
            jaccard = len(held_grams & grams) / len(union) if union else 1.0
            tier = classify_pair(ratio, jaccard)
            if best is None or (_TIERS.index(tier), ratio) > (
                _TIERS.index(best[3]),
                best[0],
            ):
                best = (ratio, jaccard, search_id, tier)
        if exhausted:
            break
        completed += 1
        if best is not None and _TIERS.index(best[3]) >= _TIERS.index("paraphrase_suspect"):
            ratio, jaccard, search_id, tier = best
            pairs.append(
                {
                    "held_out": held_id,
                    "search": search_id,
                    "ratio": round(ratio, 4),
                    "jaccard": round(jaccard, 4),
                    "tier": tier,
                }
            )
    pairs.sort(
        key=lambda pair: (
            -_TIERS.index(pair["tier"]),
            -pair["ratio"],
            pair["held_out"],
            pair["search"],
        )
    )
    worst = max((_TIERS.index(pair["tier"]) for pair in pairs), default=0)
    report: dict[str, Any] = {"worst_tier": _TIERS[worst], "pairs": pairs}
    if completed == 0:
        # The budget died before any pair was evaluated: the
        # denominator is zero, so no tier was earned (BH20-39).
        report["worst_tier"] = "unavailable"
        report["evaluated"] = {"search": len(search_sigs), "held_out": 0}
    if exhausted:
        report["budget_exhausted"] = True
    return report
