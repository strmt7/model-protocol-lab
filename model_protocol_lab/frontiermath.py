"""Budget-frontier mathematics shared by reporting and diff reports.

Leaf module: imports nothing internal. The frontier series validation,
the safe budget floor, and the margin trajectory live here so the
reporting families and the diff families can both use them without a
cross-family import edge (cycle 247, SCC break).
"""

import heapq
from typing import Any, TypeGuard

MAX_FRONTIER_STEP_POINTS = 100_000

# Producer bound (experiments.budget_frontier): the sweep maximum is
# an output allowance of 1..4096 tokens. A larger recorded maximum is
# not a producer payload; bounding it also keeps every rendered
# budget string short (BH17-10).
MAX_FRONTIER_TOKENS = 4096

# Validity bound for a recorded sweep maximum: positive and
# str/float-safe (at most 63 bits). The producer sweep caps at
# MAX_FRONTIER_TOKENS, but foreign frontiers above it still
# diff and render exactly; only digit-unsafe magnitudes
# (BH17-10) are refused.
_MAX_TOKENS_BITS = 63


def _valid_max_tokens(value: Any) -> TypeGuard[int]:
    """Whether a recorded sweep maximum is usable."""
    return type(value) is int and value >= 1 and value.bit_length() <= _MAX_TOKENS_BITS


_SAFE_FLOOR_ABSENT: Any = object()


def _fixture_total(data: dict[str, Any]) -> int:
    """Number of distinct fixture ids recorded for a frontier candidate.

    Only distinct string ids count: a duplicated or non-string id
    cannot inflate the pass-count denominator (BH17-5). Malformed
    ``fixture_ids`` (anything but a list) count as zero so a hostile
    payload can never crash the report through ``len()``.
    """
    ids = data.get("fixture_ids")
    if type(ids) is not list:
        return 0
    return len({item for item in ids if type(item) is str})


def _valid_point(point: Any, max_tokens: int, total: int) -> bool:
    """Whether a pass-step point is producer-shaped (BH17-2/5).

    One rule shared by the series validation, the margin trajectory,
    the winner table, and the diff validator: a two-element list of
    exact ints, budget inside the sweep, pass count inside the
    fixture total.
    """
    return (
        type(point) is list
        and len(point) == 2
        and type(point[0]) is int
        and type(point[1]) is int
        and 1 <= point[0] <= max_tokens
        and 0 <= point[1] <= total
    )


def _sorted_str_keys(candidates: dict[str, Any]) -> list[str]:
    """Sorted string keys of a candidate mapping; non-string keys skipped.

    ``sorted()`` on mixed-type keys raises ``TypeError`` -- a hostile
    payload must degrade to skipped entries, never a crash.
    """
    return sorted(key for key in candidates if type(key) is str)


def _frontier_series(frontier: dict[str, Any]) -> tuple[list[str], int] | None:
    """Validated frontier series: (sorted candidate names, max_new_tokens).

    Shared validation for the frontier chart and the margin trajectory:
    candidates must be a nonempty dict, ``max_new_tokens`` a positive int,
    and each candidate must carry at least one well-typed ``pass_steps``
    point inside the budget range with a nonzero fixture total. The total
    validated point count is capped at :data:`MAX_FRONTIER_STEP_POINTS`
    (hostile-payload guard -- see the constant). Malformed entries are
    skipped; returns None when nothing chartable remains.
    """
    if type(frontier) is not dict:
        return None
    candidates = frontier.get("candidates")
    if type(candidates) is not dict or not candidates:
        return None
    max_tokens = frontier.get("max_new_tokens")
    if not _valid_max_tokens(max_tokens):
        return None
    names: list[str] = []
    total_points = 0
    for name in _sorted_str_keys(candidates):
        data = candidates[name]
        if type(data) is not dict:
            continue
        total = _fixture_total(data)
        if total <= 0:
            continue
        points = 0
        steps = data.get("pass_steps")
        for point in steps if type(steps) is list else ():
            if _valid_point(point, max_tokens, total):
                points += 1
        if not points:
            continue
        total_points += points
        if total_points > MAX_FRONTIER_STEP_POINTS:
            return None
        names.append(name)
    if not names:
        return None
    return (names, max_tokens)


def _evaluable_spans(frontier: Any) -> list[list[int]] | None:
    """Merged flip spans the floor derivation can trust, or None.

    The derivation is unavailable (None) when the sweep maximum is
    not a producer-bounded int, ``flip_ranges`` is absent or not a
    list, the raw span count exceeds the step-point cap, or any span
    is malformed. An evaluable span is a two-element list of exact
    ints with ``1 <= lo <= hi <= max_new_tokens``: producer spans
    always satisfy this, so an out-of-range span is malformed data,
    never clipped into a measurement (BH17-3). An empty list is
    evaluable and merges to no spans.
    """
    if type(frontier) is not dict:
        return None
    max_tokens = frontier.get("max_new_tokens")
    if not _valid_max_tokens(max_tokens):
        return None
    flip_ranges = frontier.get("flip_ranges")
    if type(flip_ranges) is not list or len(flip_ranges) > MAX_FRONTIER_STEP_POINTS:
        return None
    spans: list[list[int]] = []
    for span in flip_ranges:
        if type(span) is not list or len(span) != 2:
            return None
        lo, hi = span
        if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi <= max_tokens:
            return None
        spans.append([lo, hi])
    spans.sort()
    merged: list[list[int]] = []
    for lo, hi in spans:
        if merged and merged[-1][1] >= lo - 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def budget_floor_state(frontier: Any) -> tuple[str, int | None]:
    """The derived safe-floor state: floor, no_floor, or unavailable.

    ``("floor", n)`` when the native decision holds from budget n
    through the sweep maximum, ``("no_floor", None)`` when a flip
    span reaches the maximum, and ``("unavailable", None)`` when the
    recorded spans cannot support a derivation (BH17-1/3). The state
    is derived from the spans alone; a stored floor never enters it.
    """
    spans = _evaluable_spans(frontier)
    if spans is None:
        return ("unavailable", None)
    if not spans:
        return ("floor", 1)
    max_tokens = frontier["max_new_tokens"]
    last_hi = spans[-1][1]
    if last_hi < max_tokens:
        return ("floor", last_hi + 1)
    return ("no_floor", None)


def frontier_robust(frontier: Any) -> bool | None:
    """Whether the decision is budget-robust, derived from the spans.

    True exactly when the evaluable flip spans are empty, False when
    any span exists, None when the derivation is unavailable. The
    stored ``budget_robust`` flag is never read (BH17-4).
    """
    spans = _evaluable_spans(frontier)
    if spans is None:
        return None
    return not spans


def safe_budget_floor(frontier: Any) -> int | None:
    """The first budget that preserves the native decision, recomputed.

    Parameters
    ----------
    frontier : Any
        Recorded token-budget frontier.

    Returns
    -------
    int or None
        The derived floor when the recorded flip spans support a
        derivation. When they do not (absent or malformed spans), a
        stored floor inside the sweep is the bounded fallback for
        older reports; a stored value outside the sweep, of the
        wrong type, or contradicted by an available derivation is
        never trusted (BH17-1). ``None`` covers both "no floor in
        the sweep" and "no usable derivation"; callers that must
        distinguish them use :func:`budget_floor_state`.
    """
    state, floor = budget_floor_state(frontier)
    if state == "floor":
        return floor
    if state == "no_floor":
        return None
    if type(frontier) is not dict:
        return None
    recorded = frontier.get("safe_budget_floor", _SAFE_FLOOR_ABSENT)
    max_tokens = frontier.get("max_new_tokens")
    if recorded is None:
        return None
    if (
        type(recorded) is int
        and type(max_tokens) is int
        and 1 <= recorded <= max_tokens
        and _valid_max_tokens(max_tokens)
    ):
        return recorded
    return None


def margin_trajectory(frontier: dict[str, Any]) -> list[tuple[int, str | None, int]]:
    """Measure the leading candidate and margin across token budgets.

    Parameters
    ----------
    frontier : dict[str, Any]
        Recorded ``budget_frontier`` with the sweep maximum and each candidate's
        sorted pass-count steps.

    Returns
    -------
    list[tuple[int, str or None, int]]
        Budget, unique leader and lead in passed fixtures at each change, sorted
        by budget. The value holds until the next change or the sweep maximum.
        A tied lead has no leader and a zero margin. A lone candidate has a zero
        margin. Unusable frontier data yields an empty list.

    Notes
    -----
    The event sweep maintains the leading counts incrementally. For E recorded
    step points, B distinct budget boundaries and C candidates, work is
    O((E + B) log(E + C)).
    """
    validated = _frontier_series(frontier)
    if validated is None:
        return []
    names, max_tokens = validated
    candidates = frontier["candidates"]
    events: dict[int, list[tuple[str, int]]] = {}
    for name in names:
        data = candidates[name]
        by_budget: dict[int, int] = {}
        steps = data.get("pass_steps")
        total = _fixture_total(data)
        for point in steps if type(steps) is list else ():
            if _valid_point(point, max_tokens, total):
                # First recorded point wins on a duplicated budget,
                # matching the diff decision-point rule (BH17-5).
                by_budget.setdefault(point[0], point[1])
        for budget, count in by_budget.items():
            events.setdefault(budget, []).append((name, count))
    if not events:
        return []
    current = dict.fromkeys(names, 0)
    # (-count, name): max-heap by count. Entries go stale when a later
    # event moves the candidate; the sweeper below skips them lazily, so
    # each recorded step point costs O(log heap) amortized.
    heap: list[tuple[int, str]] = [(0, name) for name in names]
    heapq.heapify(heap)

    def _top_valid(exclude: str | None = None) -> tuple[int, str] | None:
        # Highest-count valid entry, optionally skipping one candidate.
        # Stale entries (a later event moved the candidate) are discarded
        # lazily; entries for an excluded candidate are discarded too --
        # a count revisit (e.g. 4 -> 2 -> 4) leaves duplicate valid entries
        # for one candidate, which the second-place lookup must not
        # misread as a tied lead.
        """Return the top valid."""
        while heap:
            neg, name = heap[0]
            if name != exclude and -neg == current[name]:
                return (-neg, name)
            heapq.heappop(heap)
        return None

    points: list[tuple[int, str | None, int]] = []
    for budget in sorted(events):
        for name, count in events[budget]:
            if count == current[name]:
                # No-op event: pushing it would accumulate duplicate valid
                # heap entries for one candidate.
                continue
            current[name] = count
            heapq.heappush(heap, (-count, name))
        top = _top_valid()
        if top is None:
            # Unreachable: every candidate keeps at least one valid heap
            # entry, so the leader lookup cannot fail. Fail-closed.
            continue
        top_count, top_name = top
        second = _top_valid(exclude=top_name)
        # The exclusion scan consumed the leader's heap entries; restore one.
        heapq.heappush(heap, (-top_count, top_name))
        if second is None:
            leader: str | None = top_name
            margin = 0
        elif second[0] == top_count:
            leader = None
            margin = 0
        else:
            leader = top_name
            margin = top_count - second[0]
        if points and points[-1][1] == leader and points[-1][2] == margin:
            continue
        points.append((budget, leader, margin))
    return points
