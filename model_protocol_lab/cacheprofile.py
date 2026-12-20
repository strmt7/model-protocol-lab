"""Prefix-cache sharability per template family (research wave-6 idea 2).

The question: when two templates tie on accuracy, which one's prompts
share more exact token prefixes -- i.e. which one would let a serving
stack's exact-prefix KV cache (vLLM automatic prefix caching) skip more
prefill work? The lab already records exact ``input_ids`` per
observation, so the measurement is purely post-hoc: zero model calls,
no backend, no timing (sharability is not latency; see scope below).

Definitions (pinned; red-team reviewed, cycle 168). Let P be one
candidate's evaluable prompts (see :func:`is_evaluable_prompt`).

- A *shared prefix* is a token sequence that is a prefix of at least
  two prompts in P. Token position k of a prompt is *cacheable* when
  the prompt's prefix of length k+1 is shared.
- ``potential`` counts cacheable tokens: an upper bound on realizable
  prefix-cache hits (every realizable hit's prefix was seen in an
  earlier request, hence is shared). The bound is eviction-robust (LRU
  only removes hits) but loose by exactly one first occurrence per
  shared prefix.
- ``achievable`` is exact, not a bound. For each shared prefix v with
  k_v sharing prompts, *every* request order (a permutation of P, each
  prompt served once, cold infinite dedicated cache) yields exactly
  k_v - 1 hits and 1 miss at v: the earliest sharer cannot have seen
  the prefix; every later sharer has. Summing over shared prefixes,
  hits = potential - (#shared prefixes), order-free. Red-team A found
  this after showing "potential" alone *misranks* templates against
  every realizable order (fragmented sharing inflates potential more);
  red-team B failed to break the formula (300 random prompt sets, all
  orders, zero mismatches).
- Block level models vLLM-style APC: blocks of ``block_size`` tokens
  (lab default ``DEFAULT_BLOCK_SIZE``, recorded with the result) with chained content hashes --
  block b of a prompt is
  reusable iff the whole prefix through block b was seen before, i.e.
  iff that block-length prefix is shared. Partial trailing blocks are
  never cached (vLLM design doc: "We only cache full blocks"), so they
  never count. The same per-identity argument gives exact achievable
  block hits = block occurrences - (#distinct shared block prefixes).

Pre-registered claims (falsifiable):

1. Sharability differs across candidates: the max-minus-min
   ``sharability_gap`` on the achievable block fraction is either
   exactly 0 (uniform -- the null hypothesis, reported, never
   asserted) or measurably positive, i.e. the template, not the model
   or the fixture set, decides how much prefill a prefix cache could
   skip.
2. The block-quantized number is the headline; the token-level number
   is a diagnostic that ignores block quantization and is always >=
   the block number at both levels (potential and achievable).

Scope limits (stated, not hidden): this measures prefix *sharability*,
a cost input -- not latency, not TTFT, not a production cost verdict
(absolute token counts, batching, HBM pressure, and decode length are
not modeled). The closed-world reading of "achievable" is a
permutation of the recorded prompts, each served once, into a cold,
infinite, dedicated cache; production interleaving, cross-workload
warming, repeated requests, and eviction can move real hits either
way relative to it (warming/repeats can exceed even "potential").
Model assumptions (vLLM fidelity): real block hashes also fold in
adapter ids, multimodal input hashes, and optional cache salts -- the
pure-token identity holds for single-model, no-adapter, unsalted
deployments; hash collisions are ignored; sliding-window-attention
models bound reusable prefix length (out of scope); and vLLM caps a
fully-cached prompt's hits at prompt_length - 1 (logits recomputation),
which with block-aligned allocation can cost one whole final block on
an exactly-duplicated block-aligned prompt -- so real hits are at most
the model's, by up to one block in that case only. Informational only:
never touches winner selection.
"""

from __future__ import annotations

from typing import Any, cast

from .core import InvalidInputError
from .report_schema import _float_convertible, _recomputed_equal

#: Lab default for the full-block estimate, recorded with the result.
DEFAULT_BLOCK_SIZE = 16


def is_evaluable_prompt(value: object) -> bool:
    """Check whether a prompt token sequence can enter cache profiling.

    Parameters
    ----------
    value
        Candidate input IDs from a report or in-memory observation.

    Returns
    -------
    bool
        Whether the value is a nonempty list or tuple of exact nonnegative
        integers. Bools, malformed and empty values are excluded without
        coercion.
    """
    sequence: Any = value
    if type(sequence) not in (list, tuple) or len(sequence) == 0:
        return False
    return all(type(token) is int and token >= 0 for token in sequence)


class _TrieNode:
    """One distinct prefix: passing-prompt count and token children."""

    __slots__ = ("children", "count")

    def __init__(self) -> None:
        """Init."""
        self.count = 0
        self.children: dict[int, _TrieNode] = {}


def _prefix_trie(prompts: list[tuple[int, ...]]) -> tuple[_TrieNode, int]:
    """Build the token trie over ``prompts``; return (root, node count).

    One node per distinct prefix, each storing a single token edge:
    total storage is O(distinct prefixes). This replaces the
    dict-of-prefix-tuples whose keys retained the sum of all prefix
    lengths -- quadratic storage (SCI-B-04: 550 input tokens became
    20,100 stored key tokens). A node's ``count`` is the number of
    prompts having that prefix, exactly the pre-swap dict's value
    for the same prefix, so every consumer's numbers are unchanged.
    The node count excludes the root (the empty prefix, which the
    pre-swap dict never held either).
    """
    root = _TrieNode()
    node_count = 0
    for prompt in prompts:
        node = root
        for token in prompt:
            child = node.children.get(token)
            if child is None:
                child = _TrieNode()
                node.children[token] = child
                node_count += 1
            child.count += 1
            node = child
    return root, node_count


def _trie_aggregates(root: _TrieNode, block_size: int) -> tuple[int, int, int, int]:
    """Count cacheable positions and distinct prefixes at both granularities.

    A shared node represents one cacheable position in each prompt
    passing through it. Its depth determines whether it also ends a
    full block.
    """
    cacheable_tokens = 0
    shared_prefixes = 0
    block_cacheable_blocks = 0
    distinct_block_prefixes = 0
    stack = [(child, 1) for child in root.children.values()]
    while stack:
        node, depth = stack.pop()
        count = node.count
        if count >= 2:
            cacheable_tokens += count
            shared_prefixes += 1
            if depth % block_size == 0:
                distinct_block_prefixes += 1
                block_cacheable_blocks += count
        stack.extend((child, depth + 1) for child in node.children.values())
    return cacheable_tokens, shared_prefixes, block_cacheable_blocks, distinct_block_prefixes


def _cache_profile_cell_valid(entry: Any, block_size: int | None = None) -> bool:
    """Check the counts and fractions of one cache-profile candidate.

    With a validated block size, also check the two block ratios. The
    count conversion checks keep the recomputed ratios in range for
    both the live stage and the stored report reader.
    """
    if type(entry) is not dict:
        return False
    for key in (
        "n",
        "n_evaluable",
        "total_tokens",
        "cacheable_tokens",
        "shared_prefixes",
        "achievable_tokens",
        "block_cacheable_blocks",
        "distinct_block_prefixes",
        "achievable_blocks",
        "n_duplicate_prompts",
    ):
        value = entry.get(key)
        if type(value) is not int or value < 0 or not _float_convertible(value):
            return False
    evaluable = entry["n_evaluable"]
    total = entry["total_tokens"]
    # Producer count invariants (movement review 2026-12-16): each
    # evaluable prompt carries at least one token; every shared
    # prefix node has passing count >= 2, so cacheable tokens sum
    # to at least twice the shared count and block-cacheable
    # blocks to at least twice the distinct block count, with
    # distinct block prefixes a subset of the shared prefixes;
    # duplicate multiplicities are >= 2, so the duplicate count
    # is never one and duplicates imply sharing.
    if (
        evaluable > entry["n"]
        or total < evaluable
        or entry["n_duplicate_prompts"] > evaluable
        or entry["n_duplicate_prompts"] == 1
        or (entry["n_duplicate_prompts"] > 0 and entry["shared_prefixes"] == 0)
        or entry["cacheable_tokens"] > total
        or entry["cacheable_tokens"] < 2 * entry["shared_prefixes"]
        or entry["distinct_block_prefixes"] > entry["shared_prefixes"]
        or entry["block_cacheable_blocks"] < 2 * entry["distinct_block_prefixes"]
        or entry["achievable_tokens"] != entry["cacheable_tokens"] - entry["shared_prefixes"]
        or entry["achievable_blocks"]
        != entry["block_cacheable_blocks"] - entry["distinct_block_prefixes"]
    ):
        return False

    mean = entry.get("mean_prompt_tokens")
    potential_token = entry.get("potential_token_fraction")
    achievable_token = entry.get("achievable_token_fraction")
    potential_block = entry.get("potential_block_fraction")
    achievable_block = entry.get("achievable_block_fraction")
    fractions = (potential_token, achievable_token, potential_block, achievable_block)
    if evaluable == 0:
        return (
            mean is None
            and all(value is None for value in fractions)
            and total == 0
            and entry["cacheable_tokens"] == 0
            and entry["shared_prefixes"] == 0
            and entry["achievable_tokens"] == 0
            and entry["block_cacheable_blocks"] == 0
            and entry["distinct_block_prefixes"] == 0
            and entry["achievable_blocks"] == 0
            and entry["n_duplicate_prompts"] == 0
        )
    if (
        total == 0
        or type(mean) not in (int, float)
        or not isinstance(mean, (int, float))
        or mean <= 0
    ):
        return False
    if not all(
        type(value) in (int, float) and isinstance(value, (int, float)) and 0 <= value <= 1
        for value in fractions
    ):
        return False
    potential_token, achievable_token, potential_block, achievable_block = cast(
        tuple[float, float, float, float], fractions
    )
    if (
        mean != total / evaluable
        or potential_token != entry["cacheable_tokens"] / total
        or achievable_token != entry["achievable_tokens"] / total
    ):
        return False
    if block_size is not None:
        potential_positions = block_size * entry["block_cacheable_blocks"]
        achievable_positions = block_size * entry["achievable_blocks"]
        if (
            not _float_convertible(potential_positions)
            or not _float_convertible(achievable_positions)
            or potential_block != potential_positions / total
            or achievable_block != achievable_positions / total
        ):
            return False
    return (
        achievable_block <= achievable_token <= potential_token
        and achievable_block <= potential_block <= potential_token
    )


def _valid_cache_profile(payload: Any) -> bool:
    """Validate the cache-profile rows and recompute their summary."""
    if type(payload) is not dict or payload.get("available") is not True:
        return False
    # Closed shape (wave 16, BH16-35): the producer emits exactly
    # these keys; extra top-level keys previously validated.
    if set(payload) != {
        "available",
        "block_size",
        "n_observations",
        "per_candidate",
        "most_sharable",
        "least_sharable",
        "sharability_gap",
        "uniform",
        "excluded_candidates",
        "evaluable_mismatch",
    }:
        return False
    block_size = payload.get("block_size")
    if type(block_size) is not int or block_size < 1 or not _float_convertible(block_size):
        return False
    n_observations = payload.get("n_observations")
    if (
        type(n_observations) is not int
        or n_observations < 0
        or not _float_convertible(n_observations)
    ):
        return False
    per_candidate = payload.get("per_candidate")
    if type(per_candidate) is not dict or not all(type(k) is str for k in per_candidate):
        return False
    if any(
        entry is not None and not _cache_profile_cell_valid(entry, block_size)
        for entry in per_candidate.values()
    ):
        return False
    # Observation recount (movement review 2026-12-16): the stage
    # count covers every stage candidate, including rows outside
    # the requested comparison, so it is at least the sum of the
    # carried cells' n -- a smaller count contradicts the cells.
    if sum(entry["n"] for entry in per_candidate.values() if entry is not None) > n_observations:
        return False
    for key in ("most_sharable", "least_sharable", "excluded_candidates"):
        value = payload.get(key)
        if type(value) is not list or not all(type(c) is str for c in value):
            return False
    gap = payload.get("sharability_gap")
    if gap is not None and not (type(gap) in (int, float) and gap >= 0):
        return False
    if payload.get("uniform") is not None and type(payload.get("uniform")) is not bool:
        return False
    if type(payload.get("evaluable_mismatch")) is not bool:
        return False
    # Profile-level recomputation (cycle 177, wave-7 F6b): the
    # evaluable set, exclusions, gap, extremes, uniformity, and
    # the mismatch flag are all functions of the cells above,
    # recomputed with the producer's own definitions.
    evaluable: dict[str, float] = {}
    excluded: list[str] = []
    evaluable_counts: list[int] = []
    for name, entry in per_candidate.items():
        if entry is None or entry["n_evaluable"] == 0:
            excluded.append(name)
            continue
        evaluable[name] = float(entry["achievable_block_fraction"])
        evaluable_counts.append(entry["n_evaluable"])
    if payload.get("excluded_candidates") != sorted(excluded):
        return False
    if payload.get("evaluable_mismatch") != (len(set(evaluable_counts)) > 1):
        return False
    if not evaluable:
        return (
            gap is None
            and payload.get("uniform") is None
            and not payload["most_sharable"]
            and not payload["least_sharable"]
        )
    values = list(evaluable.values())
    if not _recomputed_equal(gap, max(values) - min(values)):
        return False
    top = max(values)
    bottom = min(values)
    if payload["most_sharable"] != sorted(n for n, v in evaluable.items() if v == top):
        return False
    if payload["least_sharable"] != sorted(n for n, v in evaluable.items() if v == bottom):
        return False
    fraction_keys = (
        "achievable_block_fraction",
        "achievable_token_fraction",
        "potential_block_fraction",
        "potential_token_fraction",
    )
    first = per_candidate[next(iter(evaluable))]
    expected_uniform = all(
        all(per_candidate[name].get(key) == first.get(key) for name in evaluable)
        for key in fraction_keys
    )
    return payload.get("uniform") == expected_uniform


def candidate_cache_profile(
    records: list[Any],
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, Any]:
    """Aggregate one candidate's prefix-cache sharability.

    Parameters
    ----------
    records
        Raw prompt values. :func:`is_evaluable_prompt` determines which
        contribute token evidence. Every record contributes to ``n``.
    block_size
        Positive number of tokens in a complete cache block.

    Returns
    -------
    dict[str, Any]
        Prompt and duplicate counts, shared prefix counts, and potential
        and achievable fractions at token and block granularity. The
        mean prompt length and fractions are ``None`` when no prompt is
        evaluable.

    Raises
    ------
    ValueError
        The records container or block size is invalid.
    """
    if type(records) is not list:
        raise InvalidInputError(f"records must be a list, got {type(records).__name__}")
    if type(block_size) is not int or block_size < 1 or not _float_convertible(block_size):
        # Matches the profile validator's domain (wave 16,
        # BH16-30); never repr the value into the message.
        raise InvalidInputError("block_size must be a positive float-convertible int")
    n = len(records)
    prompts = [tuple(record) for record in records if is_evaluable_prompt(record)]
    n_evaluable = len(prompts)
    if n_evaluable == 0:
        return {
            "n": n,
            "n_evaluable": 0,
            "total_tokens": 0,
            "mean_prompt_tokens": None,
            "cacheable_tokens": 0,
            "shared_prefixes": 0,
            "achievable_tokens": 0,
            # nosec B105 -- dict defaults are report-schema fields, never credentials
            "potential_token_fraction": None,  # nosec B105
            "achievable_token_fraction": None,  # nosec B105
            "block_cacheable_blocks": 0,
            "distinct_block_prefixes": 0,
            "achievable_blocks": 0,
            "potential_block_fraction": None,
            "achievable_block_fraction": None,
            "n_duplicate_prompts": 0,
        }
    root, _node_count = _prefix_trie(prompts)
    total_tokens = sum(len(prompt) for prompt in prompts)
    # Duplication is exact-prompt multiplicity, counted separately
    # (SCI-B-02): a prompt that is merely a proper prefix of a
    # longer one is not a duplicate, so the terminal trie node's
    # passing count -- which conflates the two -- must not decide
    # it. The count is of occurrences: every occurrence of a prompt
    # that appears at least twice counts.
    multiplicity: dict[tuple[int, ...], int] = {}
    for prompt in prompts:
        multiplicity[prompt] = multiplicity.get(prompt, 0) + 1
    n_duplicate_prompts = sum(count for count in multiplicity.values() if count >= 2)
    cacheable_tokens, shared_prefixes, block_cacheable_blocks, distinct_block_prefixes = (
        _trie_aggregates(root, block_size)
    )
    # Exact per the module docstring: every shared prefix contributes
    # exactly one unavoidable first-occurrence miss in every order.
    achievable_tokens = cacheable_tokens - shared_prefixes
    achievable_blocks = block_cacheable_blocks - distinct_block_prefixes
    return {
        "n": n,
        "n_evaluable": n_evaluable,
        "total_tokens": total_tokens,
        "mean_prompt_tokens": total_tokens / n_evaluable,
        "cacheable_tokens": cacheable_tokens,
        "shared_prefixes": shared_prefixes,
        "achievable_tokens": achievable_tokens,
        "potential_token_fraction": cacheable_tokens / total_tokens,
        "achievable_token_fraction": achievable_tokens / total_tokens,
        "block_cacheable_blocks": block_cacheable_blocks,
        "distinct_block_prefixes": distinct_block_prefixes,
        "achievable_blocks": achievable_blocks,
        "potential_block_fraction": block_size * block_cacheable_blocks / total_tokens,
        "achievable_block_fraction": block_size * achievable_blocks / total_tokens,
        "n_duplicate_prompts": n_duplicate_prompts,
    }
