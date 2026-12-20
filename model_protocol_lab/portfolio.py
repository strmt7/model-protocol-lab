"""Compare stored search coverage across prompt protocols.

A recorded fixture passes when the candidate produced an exact answer
and the explicit boundary. The per-fixture oracle counts a fixture
when any candidate passes it. The gap compares that fraction with the
selected candidate's fraction when search produced a winner.

The greedy portfolio covers the same solvable fixtures and resolves
ties by candidate name. It is an approximation of minimum set cover.
All calculations use the stored verdicts and require no new inference.
"""

from __future__ import annotations

from functools import partial

from .core import InvalidInputError, ProtocolViolationError

#: Passed fixture ids per candidate, as validated by
#: :func:`validate_passing`: candidate name -> sorted tuple of fixture
#: ids the candidate passes (exact answer AND explicit boundary).
PassingMap = dict[str, tuple[str, ...]]


def validate_fixture_ids(fixture_ids: object) -> tuple[str, ...]:
    """Validate the ordered fixture-ID tuple used by portfolio analysis.

    Parameters
    ----------
    fixture_ids
        Proposed nonempty tuple of unique nonempty strings.

    Returns
    -------
    tuple[str, ...]
        Validated fixture IDs in their original order.

    Raises
    ------
    ValueError
        Input is not a nonempty tuple of nonempty strings or contains a
        duplicate ID.
    """
    if type(fixture_ids) is not tuple or not fixture_ids:
        raise InvalidInputError("fixture_ids must be a nonempty tuple")
    for fixture_id in fixture_ids:
        if type(fixture_id) is not str or not fixture_id:
            raise InvalidInputError("fixture ids must be nonblank strings")
    if len(set(fixture_ids)) != len(fixture_ids):
        raise InvalidInputError("fixture ids must be unique")
    return fixture_ids


def validate_passing(passing: object, fixture_ids: tuple[str, ...]) -> PassingMap:
    """Normalize the passed fixture IDs for every candidate.

    Parameters
    ----------
    passing
        Nonempty mapping from candidate names to tuples of passed fixture IDs.
    fixture_ids
        Ordered tuple of valid fixture IDs.

    Returns
    -------
    PassingMap
        Candidate map with deduplicated fixture IDs in sorted order.

    Raises
    ------
    ValueError
        A candidate name, fixture ID, or container violates its contract.
    """
    fixture_ids = validate_fixture_ids(fixture_ids)
    if type(passing) is not dict or not passing:
        raise InvalidInputError("passing must be a nonempty dict")
    known = set(fixture_ids)
    normalized: PassingMap = {}
    for name, passed in passing.items():
        if type(name) is not str or not name:
            raise InvalidInputError("candidate names must be nonblank strings")
        if type(passed) is not tuple:
            raise InvalidInputError(f"candidate {name!r}: passed fixtures must be a tuple")
        for fixture_id in passed:
            if type(fixture_id) is not str or not fixture_id:
                raise InvalidInputError(f"candidate {name!r}: fixture ids must be nonblank strings")
            if fixture_id not in known:
                raise ProtocolViolationError(
                    f"candidate {name!r}: unknown fixture id {fixture_id!r}"
                )
        normalized[name] = tuple(sorted(set(passed)))
    return normalized


def per_fixture_oracle_winners(
    passing: PassingMap, fixture_ids: tuple[str, ...]
) -> dict[str, list[str]]:
    """Return the passing candidates for every solvable fixture.

    Parameters
    ----------
    passing
        Recorded passed fixture IDs grouped by candidate.
    fixture_ids
        Ordered tuple of fixtures considered by the oracle.

    Returns
    -------
    dict[str, list[str]]
        Solvable fixture IDs in input order mapped to sorted candidate names.

    Raises
    ------
    ValueError
        The fixture IDs or pass mapping are invalid.
    """
    passing = validate_passing(passing, fixture_ids)
    winners: dict[str, list[str]] = {}
    for fixture_id in fixture_ids:
        names = sorted(name for name, passed in passing.items() if fixture_id in passed)
        if names:
            winners[fixture_id] = names
    return winners


def oracle_rates(
    passing: PassingMap,
    fixture_ids: tuple[str, ...],
    winner: str | None,
) -> dict[str, object]:
    """Compute fixture coverage and the gap to the selected candidate.

    Parameters
    ----------
    passing
        Recorded passed fixture IDs grouped by candidate.
    fixture_ids
        Ordered fixture IDs defining the common denominator.
    winner
        Selected candidate name, or None when search abstained.

    Returns
    -------
    dict[str, object]
        Solvable and unsolvable fixture lists and counts, the fraction solved
        by any candidate, the winner's fraction, and their difference. When
        there is no winner, its fraction is None and the gap is the oracle rate.

    Raises
    ------
    ValueError
        The fixture IDs or pass mapping are invalid, or the winner is unknown.
    """
    passing = validate_passing(passing, fixture_ids)
    if winner is not None:
        if type(winner) is not str or not winner:
            raise InvalidInputError("winner must be a nonblank string or None")
        if winner not in passing:
            raise ProtocolViolationError(f"unknown winner {winner!r}")
    solvable = [fid for fid in fixture_ids if any(fid in passed for passed in passing.values())]
    n = len(fixture_ids)
    oracle_rate = len(solvable) / n
    if winner is None:
        winner_rate: float | None = None
        gap = oracle_rate
    else:
        winner_rate = len(passing[winner]) / n
        gap = oracle_rate - winner_rate
    return {
        "n_fixtures": n,
        "n_solvable": len(solvable),
        "solvable_fixture_ids": list(solvable),
        "unsolvable_fixture_ids": [fid for fid in fixture_ids if fid not in solvable],
        "oracle_pass_rate": oracle_rate,
        "winner_pass_rate": winner_rate,
        "gap": gap,
    }


def _coverage_size(passing: PassingMap, uncovered: set[str], name: str) -> int:
    """Count ``uncovered`` fixtures that candidate ``name`` passes in ``passing``."""
    return len(set(passing[name]) & uncovered)


def greedy_cover(passing: PassingMap, fixture_ids: tuple[str, ...]) -> list[str]:
    """Build a deterministic greedy cover of the solvable fixtures.

    Parameters
    ----------
    passing
        Recorded passed fixture IDs grouped by candidate.
    fixture_ids
        Ordered tuple of fixtures eligible for the coverage calculation.

    Returns
    -------
    list[str]
        Candidate names in greedy pick order, or an empty list when no fixture
        passes. Each choice covers the most remaining targets, with ties broken
        by candidate name. The result approximates a minimum cover.

    Raises
    ------
    ValueError
        The fixture IDs or pass mapping are invalid.
    """
    passing = validate_passing(passing, fixture_ids)
    target = {fid for fid in fixture_ids if any(fid in passed for passed in passing.values())}
    covered: set[str] = set()
    portfolio: list[str] = []
    # Bounded by the candidate count: no infinite loop is possible, and
    # no unreachable guard is needed. ``target`` is solvable by
    # construction, so every iteration with uncovered fixtures finds a
    # candidate covering at least one of them; ``max`` over the
    # name-sorted candidates returns the lexicographically smallest
    # name among equal coverages (first maximal element wins), which is
    # the deterministic tie-break.
    for _ in range(len(passing)):
        uncovered = target - covered
        if not uncovered:
            break
        best = max(
            sorted(passing),
            key=partial(_coverage_size, passing, uncovered),
        )
        portfolio.append(best)
        covered |= set(passing[best])
    return portfolio
