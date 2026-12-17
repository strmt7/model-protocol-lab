"""Budget-frontier mathematics shared by reporting and diff reports.

Leaf module: imports nothing internal. The frontier series validation,
the safe budget floor, and the margin trajectory live here so the
reporting families and the diff families can both use them without a
cross-family import edge (cycle 247, SCC break).
"""

import heapq
from typing import Any

MAX_FRONTIER_STEP_POINTS = 100_000


_SAFE_FLOOR_ABSENT: Any = object()


def _fixture_total(data: dict[str, Any]) -> int:
    """Number of fixture ids recorded for a frontier candidate.

    Malformed ``fixture_ids`` (anything but a list) count as zero so a
    hostile payload can never crash the report through ``len()``.
    """
    ids = data.get("fixture_ids")
    return len(ids) if type(ids) is list else 0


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
    if type(max_tokens) is not int or max_tokens <= 0:
        return None
    names: list[str] = []
    total_points = 0
    for name in _sorted_str_keys(candidates):
        data = candidates[name]
        if type(data) is not dict:
            continue
        if _fixture_total(data) <= 0:
            continue
        points = 0
        steps = data.get("pass_steps")
        for point in steps if type(steps) is list else ():
            if (
                type(point) is list
                and len(point) == 2
                and type(point[0]) is int
                and type(point[1]) is int
                and 1 <= point[0] <= max_tokens
            ):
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


def safe_budget_floor(frontier: Any) -> int | None:
    """Read or derive the first budget that preserves the native decision.

    Parameters
    ----------
    frontier : Any
        Recorded token-budget frontier. A valid stored floor takes precedence.
        For older reports, derive the floor from integer flip spans clipped to
        the recorded sweep.

    Returns
    -------
    int or None
        One when no budget flips. The budget after the final flip otherwise,
        when it lies inside the sweep. Returns ``None`` for a stored null floor,
        a flip at the sweep maximum or an unusable sweep.
    """
    if type(frontier) is not dict:
        return None
    recorded = frontier.get("safe_budget_floor", _SAFE_FLOOR_ABSENT)
    if recorded is not _SAFE_FLOOR_ABSENT and (
        recorded is None or (type(recorded) is int and recorded >= 1)
    ):
        return recorded
    max_tokens = frontier.get("max_new_tokens")
    if type(max_tokens) is not int or max_tokens <= 0:
        return None
    spans: list[list[int]] = []
    # Shape before consumption (RR-02): a non-list flip_ranges is
    # treated as absent -- the "never raises" contract above covers
    # truthy scalars too, which the `or []` idiom iterated or raised on.
    flip_ranges = frontier.get("flip_ranges")
    for span in flip_ranges if type(flip_ranges) is list else ():
        if type(span) is not list or len(span) != 2:
            continue
        lo, hi = span
        if type(lo) is not int or type(hi) is not int:
            continue
        lo = max(1, lo)
        hi = min(max_tokens, hi)
        if lo > hi:
            continue
        spans.append([lo, hi])
    spans.sort()
    merged: list[list[int]] = []
    for lo, hi in spans:
        if merged and merged[-1][1] >= lo - 1:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    if not merged:
        return 1
    last_hi = merged[-1][1]
    return last_hi + 1 if last_hi < max_tokens else None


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
        for point in steps if type(steps) is list else ():
            if (
                type(point) is list
                and len(point) == 2
                and type(point[0]) is int
                and type(point[1]) is int
                and 1 <= point[0] <= max_tokens
                and 0 <= point[1] <= _fixture_total(data)
            ):
                by_budget[point[0]] = point[1]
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
