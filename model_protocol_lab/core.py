"""Immutable conversation formats and raw-token evaluation contracts."""

from __future__ import annotations

import time
import unicodedata
from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from threading import Event
from typing import Any, Literal, Protocol


class LabValueError(ValueError):
    """Base for the lab's refusal taxonomy; never raised directly.

    Every lab refusal that historically escaped as a bare ``ValueError``
    now escapes as one of the subclasses below, with the same message,
    caught by the same handlers, and mapped to the same exit codes.
    The split exists so an embedding consumer can distinguish failure
    classes without matching message strings. Classification is by
    what failed, not by message shape.
    """


class InvalidInputError(LabValueError):
    """A caller-supplied value violates its stated contract.

    Arguments, specifications, fixture authoring input, CLI-derived
    request fields, and dataclass construction are validated here;
    the same call with a corrected argument succeeds without touching
    stored state or a backend.
    """


class AdmissionError(LabValueError):
    """A stored lab artifact fails validation on load.

    Bytes or dicts read from results files, bundles, datasets, probe
    results, or report payloads fail schema, shape, pairing, digest,
    or field validation. Checkpoint asset files are not admission
    failures; they describe the stack (see ``StackUnavailableError``).
    """


class ResumeIdentityError(LabValueError):
    """State offered for resumption does not match the frozen identity.

    Progress journals, frozen-protocol bindings, configuration
    digests, and asset digests recorded when work was frozen are
    compared against what resumption offers; a mismatch refuses here.
    """


class BudgetRefusalError(LabValueError):
    """A declared budget, cap, or size limit refuses valid work.

    Budget preflights, context and batch limits, oversized inputs,
    and per-request caps refuse work whose identity and inputs are
    otherwise acceptable.
    """


class StackUnavailableError(LabValueError):
    """The checkpoint or serving stack cannot serve as declared.

    Unavailable or unpinned checkpoints, unreachable endpoints,
    unsupported model types or layouts, unsafe or missing assets,
    tokenizer and vocabulary mismatches, and unplumbable specials
    refuse here.
    """


class ProtocolViolationError(LabValueError):
    """Data produced by measurement breaks the measurement contract.

    Backend returns, observations, counts, classifications, and
    round-trips that are internally inconsistent or violate the
    protocol they were measured under refuse here. The same-shaped
    codes inside stored-payload validators are admission failures.
    """


class InternalInvariantError(LabValueError):
    """A state the construction makes unreachable was reached.

    Journal state-machine misuse, generation non-termination, and
    values outside frozen bands are programmer errors surfaced
    fail-closed rather than allowed to propagate silently.
    """


@dataclass(frozen=True)
class Message:
    """A single conversation turn: a role ("user" or "assistant") plus text content.

    Role and content are validated on construction; anything else raises ValueError.
    """

    role: Literal["user", "assistant"]
    content: str

    def __post_init__(self) -> None:
        """Validate the role and content types at construction."""
        if self.role not in ("user", "assistant"):
            raise InvalidInputError("Only user/assistant roles are supported")
        if type(self.content) is not str:
            raise InvalidInputError("Message content must be a string")


@dataclass(frozen=True)
class Format:
    """One prompt-format hypothesis: how a conversation is rendered to text.

    A Format names a template family and carries its literal framing pieces:
    the BOS text, per-role prefixes, and turn terminators. The optional
    per-role terminators (user_turn_end, assistant_turn_end) and open_suffix
    override the shared turn_end / assistant_prefix when a real template
    needs it; None means "use the shared value". Empty-string overrides are
    honored and are not treated as None.
    """

    name: str
    bos: str
    user_prefix: str
    assistant_prefix: str
    turn_end: str
    repeat_bos: bool = False
    # Optional per-role turn terminators; None means "use turn_end". Some
    # real templates terminate user and assistant turns differently: the
    # DeepSeek V3/R1 template leaves user turns unterminated while assistant
    # turns end with <end of sentence>; Mistral v0.3 ends user turns with
    # [/INST] and assistant turns with </s>. Empty-string overrides are
    # honored (they are not None).
    user_turn_end: str | None = None
    assistant_turn_end: str | None = None
    # Optional override for the trailing open-reply suffix; None means "use
    # assistant_prefix". GLM-4 needs this: assistant turns are framed as
    # <|assistant|>\n{content} but the generation prompt ends with a bare
    # <|assistant|> (no newline).
    open_suffix: str | None = None

    def __post_init__(self) -> None:
        """Validate the format text fields at construction."""
        fields = (self.name, self.bos, self.user_prefix, self.assistant_prefix, self.turn_end)
        if any(type(value) is not str for value in fields):
            raise InvalidInputError("Format text fields must be strings")
        if not self.name.strip():
            raise InvalidInputError("Format name must be nonblank")
        if type(self.repeat_bos) is not bool:
            raise InvalidInputError("repeat_bos must be a bool")
        for optional in (self.user_turn_end, self.assistant_turn_end, self.open_suffix):
            if optional is not None and type(optional) is not str:
                raise InvalidInputError("Optional Format fields must be strings or None")

    def render(self, messages: tuple[Message, ...]) -> str:
        """Render alternate user and assistant turns with an open reply slot.

        Parameters
        ----------
        messages
            Nonempty conversation starting and ending with a user turn.

        Returns
        -------
        str
            Exact prompt text, including the configured turn framing and
            open-reply suffix. With ``repeat_bos``, BOS precedes every turn
            and the open reply. Unset role terminators use ``turn_end`` and
            an unset ``open_suffix`` uses ``assistant_prefix``.

        Raises
        ------
        ValueError
            ``messages`` has an invalid shape or role order.
        """
        if (
            type(messages) is not tuple
            or not messages
            or any(type(message) is not Message for message in messages)
        ):
            raise InvalidInputError("Messages must be a nonempty tuple of Message")
        if messages[-1].role != "user":
            raise InvalidInputError("This initial renderer requires a final user turn")
        parts = [self.bos]
        for index, message in enumerate(messages):
            expected = "user" if index % 2 == 0 else "assistant"
            if message.role != expected:
                raise InvalidInputError("Messages must alternate, starting with user")
            if index and self.repeat_bos:
                parts.append(self.bos)
            prefix = self.user_prefix if message.role == "user" else self.assistant_prefix
            per_role_end = self.user_turn_end if message.role == "user" else self.assistant_turn_end
            turn_end = per_role_end if per_role_end is not None else self.turn_end
            parts.extend((prefix, message.content, turn_end))
        if self.repeat_bos:
            parts.append(self.bos)
        suffix = self.open_suffix if self.open_suffix is not None else self.assistant_prefix
        parts.append(suffix)
        return "".join(parts)


def local_repairs(base: Format) -> tuple[Format, ...]:
    """Propose local format changes in a stable order.

    Parameters
    ----------
    base
        Format whose BOS behavior and assistant prefix will vary.

    Returns
    -------
    tuple[Format, ...]
        The base format followed by distinct variants in proposal order.
        Identical render fields keep the earliest proposal and its name.
    """
    variants = [
        base,
        replace(base, name=base.name + "/toggle-bos", repeat_bos=not base.repeat_bos),
        replace(base, name=base.name + "/no-bos", bos=""),
        replace(
            base, name=base.name + "/prefix-newline", assistant_prefix=base.assistant_prefix + "\n"
        ),
        replace(
            base, name=base.name + "/prefix-trim", assistant_prefix=base.assistant_prefix.rstrip()
        ),
    ]
    unique: dict[tuple[object, ...], Format] = {}
    for candidate in variants:
        key = (
            candidate.bos,
            candidate.user_prefix,
            candidate.assistant_prefix,
            candidate.turn_end,
            candidate.user_turn_end,
            candidate.assistant_turn_end,
            candidate.open_suffix,
            candidate.repeat_bos if candidate.bos else False,
        )
        unique.setdefault(key, candidate)
    return tuple(unique.values())


@dataclass(frozen=True)
class Fixture:
    """One evaluation case: an id, a nonempty tuple of Messages, the expected
    answer string, and a group label.

    Fixtures sharing a group are related/paraphrased variants of the same
    underlying case; the Split validation uses the group to keep related
    fixtures from crossing the search/held-out boundary.
    """

    id: str
    messages: tuple[Message, ...]
    expected: str
    group: str  # Related/paraphrased examples share one group.

    def __post_init__(self) -> None:
        """Validate the fixture identity fields at construction."""
        if type(self.id) is not str or not self.id.strip():
            raise InvalidInputError("Fixture ID must be a nonblank string")
        if type(self.group) is not str or not self.group.strip():
            raise InvalidInputError("Fixture group must be a nonblank string")
        if type(self.expected) is not str:
            raise InvalidInputError("Expected answer must be a string")
        if (
            type(self.messages) is not tuple
            or not self.messages
            or any(type(message) is not Message for message in self.messages)
        ):
            raise InvalidInputError("Fixture messages must be a nonempty tuple")


@dataclass(frozen=True)
class Split:
    """The search/held-out fixture partition with anti-leakage guarantees.

    Both splits must be nonempty tuples of Fixture. Construction enforces,
    on NFC-normalized keys: globally unique fixture IDs, no shared groups
    across the split, and no identical message inputs across the split. Stored
    fixture data stays byte-exact; only the comparisons normalize.
    """

    search: tuple[Fixture, ...]
    held_out: tuple[Fixture, ...]

    def __post_init__(self) -> None:
        """Validate that both splits are nonempty tuples."""
        if (
            type(self.search) is not tuple
            or type(self.held_out) is not tuple
            or not self.search
            or not self.held_out
        ):
            raise InvalidInputError("Both splits must be nonempty tuples")
        all_cases = self.search + self.held_out
        if any(type(case) is not Fixture for case in all_cases):
            raise InvalidInputError("Splits must contain Fixture values")

        # Unicode canonicity: NFD/NFC variants of the same visual string must
        # not evade the uniqueness and leakage checks below (a visually
        # identical fixture could otherwise contaminate the held-out set).
        # Comparisons use NFC-normalized keys; stored fixture data stays
        # byte-exact so the exact-token-sequence principle is preserved.
        # (Homoglyph/confusable detection is out of scope: no normalization
        # form unifies those, and flagging them would need UTS-39 tables.)
        def _nfc(value: str) -> str:
            """Return the nfc."""
            return unicodedata.normalize("NFC", value)

        if len({_nfc(case.id) for case in all_cases}) != len(all_cases):
            raise InvalidInputError("Fixture IDs must be globally unique")
        if {_nfc(c.group) for c in self.search} & {_nfc(c.group) for c in self.held_out}:
            raise InvalidInputError("Related fixtures cannot cross the split")

        def message_key(case: Fixture) -> tuple[tuple[str, str], ...]:
            """Return the message key."""
            return tuple((_nfc(message.role), _nfc(message.content)) for message in case.messages)

        if {message_key(case) for case in self.search} & {
            message_key(case) for case in self.held_out
        }:
            raise InvalidInputError("Identical message inputs cannot cross the split")


@dataclass(frozen=True)
class Generation:
    """A backend generation outcome.

    token_ids holds continuation-only token IDs (prompt tokens excluded).
    reason is "limit" when the token cap was reached, "cancelled" on
    cooperative cancellation, or "error" on backend failure; error carries
    the private adapter diagnostic (never exported) when reason is "error".
    """

    token_ids: tuple[int, ...]
    reason: Literal["limit", "cancelled", "error"]
    error: str | None = None


class Backend(Protocol):
    """Raw-token backend contract.

    Encode the complete rendered prompt with no implicit BOS/EOS insertion.
    Generate exactly the cap unless cancelled or failed. Never stop at EOS or
    candidate boundaries. reason='limit' means the cap was reached. Return
    continuation-only token IDs, excluding prompt tokens, as tuples of nonnegative
    integers (not bool). Use a request-local RNG. Check cancellation in inference.
    Error strings are private adapter diagnostics and are never exported.
    Decode without dropping special tokens. Never execute remote model code.
    """

    fingerprint: str

    def encode(self, text: str) -> tuple[int, ...]:
        """Tokenize a rendered prompt.

        Parameters
        ----------
        text
            Complete rendered text with the format's explicit framing.

        Returns
        -------
        tuple[int, ...]
            Raw token IDs in prompt order. Framing comes from the input text.
        """
        ...

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode raw token IDs.

        Parameters
        ----------
        token_ids
            IDs in the order they were generated or encoded.

        Returns
        -------
        str
            Decoded text with special tokens preserved.
        """
        ...

    def generate(
        self,
        input_ids: tuple[int, ...],
        *,
        max_new_tokens: int,
        seed: int,
        cancel: Event,
    ) -> Generation:
        """Generate continuation tokens using the backend's explicit token cap.

        Parameters
        ----------
        input_ids
            Complete encoded prompt, including any format markers.
        max_new_tokens
            Requested continuation length. An uninterrupted successful
            request returns this many tokens, including any EOS tokens.
        seed
            Unsigned 64-bit seed for request-local randomness, if used.
        cancel
            Shared event that the backend checks while running inference.

        Returns
        -------
        Generation
            Continuation IDs and the limit, cancellation, or error status.
        """
        ...


RunStatus = Literal["completed", "cancelled", "failed"]


@dataclass(frozen=True)
class Observation:
    """The recorded outcome of running one candidate format on one fixture.

    Captures the exact token sequences (input_ids, output_ids), the decoded
    answer, whether it exactly matched the expected answer, whether the
    response boundary was found, and the run status. boundary_text_match is a
    diagnostic cross-check only (never part of the pass criterion): None when
    the check could not run.
    """

    candidate: str
    fixture: str
    input_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    answer: str
    exact_match: bool
    boundary_found: bool
    # Diagnostic cross-check, never part of the pass criterion: whether the
    # decoded retained output ends with the decoded boundary text. A
    # boundary_found=False with boundary_text_match=True flags the known
    # tokenization-mismatch false-negative mode (the same boundary text can be
    # emitted as different token sequences, e.g. ["\n", "\n"] vs ["\n\n"]; see
    # HF transformers' StopStringCriteria). None when the check could not run.
    boundary_text_match: bool | None
    raw_reason: str | None
    error: str | None
    status: RunStatus
    # The exact rendered prompt string that produced input_ids. Stored so
    # post-hoc text-level audits (prompt-boundary canonicality) can compare
    # the string the tokenizer saw against the ids it produced; decode() of
    # input_ids is NOT a substitute (re-decoding is itself canonicalizing).
    input_text: str = ""


@dataclass(slots=True)
class _TokenBudget:
    """The remaining recorded token allowance for a sequential experiment."""

    remaining: int

    def charge(self, observation: Observation) -> None:
        tokens = len(observation.input_ids) + len(observation.output_ids)
        if tokens > self.remaining:
            raise BudgetRefusalError("resume_observations_exceed_accepted_budget")
        self.remaining -= tokens


@dataclass(frozen=True)
class EvaluationReport:
    """The outcome of an evaluation run: its observations plus run metadata.

    planned_count is the number of runs that were scheduled; observations may
    hold fewer entries when the run was cancelled or failed partway (it never
    holds more). status is "completed", "cancelled", or "failed".
    """

    observations: tuple[Observation, ...]
    planned_count: int
    status: RunStatus

    def __post_init__(self) -> None:
        """Validate the report counts and observations at construction."""
        if type(self.planned_count) is not int or self.planned_count < 1:
            raise InvalidInputError("planned_count must be a positive integer")
        if type(self.observations) is not tuple or any(
            type(item) is not Observation for item in self.observations
        ):
            raise InvalidInputError("observations must be a tuple of Observation")
        if self.status not in ("completed", "cancelled", "failed"):
            raise InvalidInputError("Invalid report status")
        if len(self.observations) > self.planned_count:
            raise ProtocolViolationError("Attempts cannot exceed planned_count")
        for index, observation in enumerate(self.observations):
            if observation.status not in ("completed", "cancelled", "failed"):
                raise InvalidInputError("Invalid observation status")
            if observation.status != "completed" and (
                index != len(self.observations) - 1 or observation.status != self.status
            ):
                raise ProtocolViolationError("Only the final attempt may be incomplete")
        if self.status == "completed" and (
            len(self.observations) != self.planned_count
            or any(item.status != "completed" for item in self.observations)
        ):
            raise ProtocolViolationError("A completed report must cover every fixture")
        if self.status == "failed" and (
            not self.observations or self.observations[-1].status != "failed"
        ):
            raise ProtocolViolationError("A failed report needs a failed observation")

    @property
    def attempted_count(self) -> int:
        """Count retained evaluation observations.

        Returns
        -------
        int
            Number of retained attempted fixtures, including an incomplete final
            attempt.
        """
        return len(self.observations)

    @property
    def complete(self) -> bool:
        """Check whether the evaluation completed its full plan.

        Returns
        -------
        bool
            Whether status is completed and retained observation count equals the
            planned fixture count.
        """
        return self.status == "completed" and self.attempted_count == self.planned_count

    @property
    def aggregate_eligible(self) -> bool:
        """Check whether evaluation evidence can contribute to rankings.

        Returns
        -------
        bool
            True only for a complete evaluation report.
        """
        return self.complete


def _valid_token_ids(value: object, *, nonempty: bool = False) -> bool:
    """Return whether token ids is valid."""
    return (
        type(value) is tuple
        and (not nonempty or bool(value))
        and all(type(token) is int and token >= 0 for token in value)
    )


def _valid_generation(result: object, cap: int) -> bool:
    """Return whether generation is valid."""
    if type(result) is not Generation or not _valid_token_ids(result.token_ids):
        return False
    if len(result.token_ids) > cap or type(result.reason) is not str:
        return False
    if result.reason not in ("limit", "cancelled", "error"):
        return False
    if result.error is not None and type(result.error) is not str:
        return False
    if result.reason != "error" and result.error is not None:
        return False
    if result.reason == "limit":
        return len(result.token_ids) == cap
    return True


def request_seed_for(seed: int, case_id: str) -> int:
    """Per-request seed for one fixture, derived from the run seed.

    Extracted from :func:`evaluate` so the determinism self-audit
    (``determinism.py``) re-derives the identical seed through the same
    code path: a second derivation would silently drift from the first,
    and the audit would then report false divergences for seed-using
    backends. The case ID is used byte-exactly as recorded
    (``surrogatepass``); no normalisation is applied anywhere.

    Parameters
    ----------
    seed
        Run seed.
    case_id
        Fixture ID as stored in the run.

    Returns
    -------
    int
        Stable request seed derived from the run seed and fixture ID.
    """
    material = f"{seed}\0{case_id}".encode("utf-8", errors="surrogatepass")
    return int.from_bytes(sha256(material).digest()[:4], "big")


def first_boundary(tokens: tuple[int, ...], stop: tuple[int, ...]) -> int | None:
    """Find a contiguous stop sequence.

    Parameters
    ----------
    tokens
        Token sequence to search. Slices use the input container's equality.
    stop
        Nonempty boundary to match.

    Returns
    -------
    int | None
        The smallest start index whose slice equals ``stop``, or None
        when the boundary is absent. Overlapping matches keep the first.

    Raises
    ------
    ValueError
        ``stop`` is empty or otherwise falsy.
    TypeError
        A sequence has no length or ``tokens`` cannot be sliced.
    """
    if not stop:
        raise InvalidInputError("A nonempty boundary is required")
    for index in range(len(tokens) - len(stop) + 1):
        if tokens[index : index + len(stop)] == stop:
            return index
    return None


_TEMPLATE_DIFF_CHECK_INTERVAL = 4096


def _check_template_diff_deadline(deadline: float) -> None:
    """Stop the scan when its shared monotonic deadline expires."""
    if time.monotonic() > deadline:
        raise BudgetRefusalError("template_diff_too_fragmented")


def _longest_template_match(
    hand: tuple[int, ...],
    index: dict[int, list[int]],
    window: tuple[int, int, int, int],
    deadline: float,
) -> tuple[int, int, int]:
    """Find the longest contiguous match, with ties ordered by both starts."""
    hand_start, hand_stop, template_start, template_stop = window
    best_hand, best_template, best_length = hand_start, template_start, 0
    previous: dict[int, int] = {}
    for left in range(hand_start, hand_stop):
        _check_template_diff_deadline(deadline)
        positions = index.get(hand[left])
        if not positions:
            previous.clear()
            continue
        first = bisect_left(positions, template_start) if positions[0] < template_start else 0
        stop = (
            bisect_left(positions, template_stop, lo=first)
            if positions[-1] >= template_stop
            else len(positions)
        )
        # Each match extends only the previous row's immediately preceding
        # template position. Rows and positions advance in tie-break order.
        current: dict[int, int] = {}
        next_check = first + _TEMPLATE_DIFF_CHECK_INTERVAL
        for offset in range(first, stop):
            if offset == next_check:
                _check_template_diff_deadline(deadline)
                next_check += _TEMPLATE_DIFF_CHECK_INTERVAL
            right = positions[offset]
            length = previous.get(right - 1, 0) + 1
            current[right] = length
            if length > best_length:
                best_hand, best_template, best_length = (
                    left - length + 1,
                    right - length + 1,
                    length,
                )
        previous = current
    _check_template_diff_deadline(deadline)
    return best_hand, best_template, best_length


def template_diff(
    hand_ids: tuple[int, ...], template_ids: tuple[int, ...], *, _deadline_s: float = 10.0
) -> tuple[dict[str, Any], ...]:
    """Compare hand-rendered tokens with those from the checkpoint template.

    Parameters
    ----------
    hand_ids
        Exact token IDs of the format under review.
    template_ids
        Reference template IDs for the same messages.
    _deadline_s
        Wall-clock budget in seconds for constructing the matching blocks.
        Matching checks the clock between rows and within dense rows.

    Returns
    -------
    tuple[dict[str, Any], ...]
        Divergent spans and ID slices with difflib's non-junk alignment
        and tie order. Identical input yields an empty tuple. Applying
        the template slices to the hand spans reconstructs the reference.

    Raises
    ------
    ValueError
        An input is not a valid token ID tuple, or the match scan expires
        with the code ``template_diff_too_fragmented``.
    """
    if not _valid_token_ids(hand_ids) or not _valid_token_ids(template_ids):
        raise InvalidInputError("template_diff needs tuples of token IDs")
    if hand_ids == template_ids:
        return ()
    deadline = time.monotonic() + _deadline_s
    index: dict[int, list[int]] = {}
    for position, token_id in enumerate(template_ids):
        if position % _TEMPLATE_DIFF_CHECK_INTERVAL == 0:
            _check_template_diff_deadline(deadline)
        index.setdefault(token_id, []).append(position)
    queue = [(0, len(hand_ids), 0, len(template_ids))]
    blocks: list[tuple[int, int, int]] = []
    while queue:
        window = queue.pop()
        alo, ahi, blo, bhi = window
        i, j, size = _longest_template_match(hand_ids, index, window, deadline)
        if size:
            blocks.append((i, j, size))
            if alo < i and blo < j:
                queue.append((alo, i, blo, j))
            if i + size < ahi and j + size < bhi:
                queue.append((i + size, ahi, j + size, bhi))
    blocks.sort()
    # Merge adjacent blocks and emit opcodes, mirroring difflib.
    merged: list[tuple[int, int, int]] = []
    for i, j, size in blocks:
        if merged and merged[-1][0] + merged[-1][2] == i and merged[-1][1] + merged[-1][2] == j:
            prev_i, prev_j, prev_size = merged[-1]
            merged[-1] = (prev_i, prev_j, prev_size + size)
        else:
            merged.append((i, j, size))
    merged.append((len(hand_ids), len(template_ids), 0))
    segments: list[dict[str, Any]] = []
    hand_pos = template_pos = 0
    for block_i, block_j, size in merged:
        if hand_pos < block_i and template_pos < block_j:
            tag = "replace"
        elif hand_pos < block_i:
            tag = "delete"
        elif template_pos < block_j:
            tag = "insert"
        else:
            tag = ""
        if tag:
            segments.append(
                {
                    "hand_span": [hand_pos, block_i],
                    "template_span": [template_pos, block_j],
                    "hand_ids": list(hand_ids[hand_pos:block_i]),
                    "template_ids": list(template_ids[template_pos:block_j]),
                }
            )
        hand_pos, template_pos = block_i + size, block_j + size
    return tuple(segments)


def check_boundary_portability(
    boundary_text: str,
    primary_ids: tuple[int, ...],
    secondary_encode: Callable[[str], tuple[int, ...]],
) -> dict[str, Any]:
    """Cross-tokenizer portability of a boundary marker string.

    Re-encodes ``boundary_text`` with a second tokenizer and reports whether
    the primary token-ID subsequence is reproduced exactly. A divergent
    encoding means the boundary IDs are tokenizer-specific and will not
    transfer to the second tokenizer. ``secondary_encode`` failures are
    reported, never raised.

    Parameters
    ----------
    boundary_text
        Text decoded from the source boundary.
    primary_ids
        Nonempty source boundary ID sequence.
    secondary_encode
        Callback that encodes the boundary text with the target tokenizer.

    Returns
    -------
    dict[str, Any]
        Both encodings, match status, and a detail code. Invalid arguments raise
        ``ValueError``.
    """
    if type(boundary_text) is not str or not boundary_text:
        raise InvalidInputError("boundary_text must be a nonempty string")
    if not _valid_token_ids(primary_ids, nonempty=True):
        raise InvalidInputError("primary_ids must be a nonempty tuple of token IDs")
    if not callable(secondary_encode):
        raise InvalidInputError("secondary_encode must be callable")
    try:
        secondary_ids = secondary_encode(boundary_text)
    except Exception:  # noqa: BLE001 -- portability probe must not fail its caller
        return {
            "portable": False,
            "primary_ids": list(primary_ids),
            "secondary_ids": None,
            "detail": "secondary_encode_failed",
        }
    if not _valid_token_ids(secondary_ids):
        return {
            "portable": False,
            "primary_ids": list(primary_ids),
            "secondary_ids": None,
            "detail": "secondary_encode_invalid",
        }
    portable = secondary_ids == primary_ids
    return {
        "portable": portable,
        "primary_ids": list(primary_ids),
        "secondary_ids": list(secondary_ids),
        "detail": "identical" if portable else "divergent_ids",
    }


def template_tokenizer_compatibility(
    name: str,
    inventory: tuple[str, ...],
    registered_tokens: dict[str, int],
    secondary_encode: Callable[[str], tuple[int, ...]],
) -> dict[str, Any]:
    """Static template<->tokenizer compatibility of one format's token inventory.

    Generalizes :func:`check_boundary_portability` from one boundary string
    to a whole format's special-token inventory (see
    ``fixtures._extract_special_tokens``): for each token-shaped literal,
    check it against a second checkpoint's tokenizer --
      (a) registered: the literal is in ``registered_tokens`` (the
          checkpoint's added/special token map, parsed from its
          ``tokenizer.json`` document, which is the authority --
          transformers does not reliably surface added tokens when loading
          from ``tokenizer_file`` alone);
      (b) single-token: ``secondary_encode(literal)`` (which must encode
          with ``add_special_tokens=False``) yields exactly one token id;
      (c) id-consistent: that id equals the registered id (catches vocab
          collisions where the string happens to be one ordinary token).

    The verdict is scoped to these checks on the target tokenizer.
    Invalid arguments raise ``ValueError``. Encode failures result in
    an unknown verdict with a fixed detail code.

    Parameters
    ----------
    name
        Candidate format name to record.
    inventory
        Ordered tuple of token-shaped literals from the candidate format.
    registered_tokens
        Target tokenizer registrations keyed by literal.
    secondary_encode
        Target encoder with automatic special tokens disabled.

    Returns
    -------
    dict[str, Any]
        Per-literal observations and a verdict for the three tokenizer checks.
    """
    if type(name) is not str or not name:
        raise InvalidInputError("name must be a nonempty string")
    if type(inventory) is not tuple or any(
        type(token) is not str or not token for token in inventory
    ):
        raise InvalidInputError("inventory must be a tuple of nonempty strings")
    if type(registered_tokens) is not dict or any(
        type(token) is not str or type(token_id) is not int or token_id < 0
        for token, token_id in registered_tokens.items()
    ):
        raise InvalidInputError("registered_tokens must map strings to non-negative int ids")
    if not callable(secondary_encode):
        raise InvalidInputError("secondary_encode must be callable")

    token_rows: list[dict[str, Any]] = []
    for token in inventory:
        row: dict[str, Any] = {
            "token": token,
            "registered": token in registered_tokens,
            "registered_id": registered_tokens.get(token),
            "single_token": None,  # nosec B105 -- report-schema field default, not a credential
            "encoded_id": None,
            "id_match": None,
            "status": "encode_failed",
        }
        try:
            encoded = secondary_encode(token)
        except Exception:  # noqa: BLE001 -- compatibility probe must not fail its caller
            token_rows.append(row)
            continue
        if not _valid_token_ids(encoded) or not encoded:
            row["status"] = "encode_invalid"
            token_rows.append(row)
            continue
        encoded_id = encoded[0]
        row["encoded_id"] = encoded_id
        row["single_token"] = len(encoded) == 1
        if not row["registered"]:
            row["status"] = "unregistered"
        elif len(encoded) != 1:
            row["status"] = "fragments"
        elif encoded_id != registered_tokens[token]:
            row["status"] = "id_mismatch"
            row["id_match"] = False
        else:
            row["status"] = "ok"
            row["id_match"] = True
        token_rows.append(row)

    if not inventory:
        return {
            "format": name,
            "verdict": "unknown",
            "reason": "empty_inventory",
            "detail": (
                "empty inventory: the format exposes no token-shaped control "
                "literals, so compatibility cannot be judged (never "
                "'compatible')"
            ),
            "tokens": token_rows,
        }
    degraded = next(
        (row for row in token_rows if row["status"] in ("encode_failed", "encode_invalid")),
        None,
    )
    if degraded is not None:
        return {
            "format": name,
            "verdict": "unknown",
            "reason": degraded["status"],
            "detail": (
                f"{degraded['status']} on {degraded['token']!r}: the encode "
                "probe degraded, so compatibility cannot be judged"
            ),
            "tokens": token_rows,
        }
    failed = next((row for row in token_rows if row["status"] != "ok"), None)
    if failed is not None:
        return {
            "format": name,
            "verdict": "incompatible",
            "reason": failed["status"],
            "detail": f"{failed['status']} on {failed['token']!r}",
            "tokens": token_rows,
        }
    count = len(token_rows)
    return {
        "format": name,
        "verdict": "compatible",
        "reason": "",
        "detail": (
            f"{count}/{count} inventory tokens registered, atomic, and id-consistent; "
            "this predicts nothing about experimental success (weights decide)"
        ),
        "tokens": token_rows,
    }


def truncate_text_tail(text: str, drop_bytes: int) -> str | None:
    """Truncate a rendered prompt at a UTF-8 byte offset.

    Parameters
    ----------
    text
        Prompt to shorten, encoded as UTF-8.
    drop_bytes
        Exact integer number of trailing bytes to remove, between one and
        the byte length minus one.

    Returns
    -------
    str | None
        The shortened prompt, or None when the cut splits a Unicode code point.

    Raises
    ------
    ValueError
        The arguments have the wrong types or the byte count is out of range.
    UnicodeEncodeError
        The prompt contains a code point that UTF-8 cannot encode.
    """
    if type(text) is not str or type(drop_bytes) is not int:
        raise InvalidInputError("truncate_text_tail needs a string and an integer")
    raw = text.encode("utf-8")
    if not 1 <= drop_bytes < len(raw):
        raise InvalidInputError("drop_bytes must lie within the text's byte length")
    try:
        return raw[:-drop_bytes].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _boundary_text_match(
    backend: Backend,
    output_ids: tuple[int, ...],
    cut: int | None,
    boundary: tuple[int, ...],
    *,
    cancel: Event,
) -> bool | None:
    """Compare the decoded boundary with the end of the retained output.

    Parameters
    ----------
    backend
        Decoder for the boundary and retained output token IDs.
    output_ids
        Raw continuation token IDs before cutting the answer at a match.
    cut
        Start index of the first token boundary match, or None.
    boundary
        Configured stop token sequence.
    cancel
        Run event checked before submitting or accepting diagnostic decodes.

    Returns
    -------
    bool | None
        Text suffix match, or None when cancellation or a decode problem
        leaves the comparison unmeasured. The token-ID match determines scoring.
    """
    if cancel.is_set():
        return None
    try:
        boundary_text = backend.decode(boundary)
    except Exception:  # noqa: BLE001 -- diagnostic must not fail the run
        return None
    if cancel.is_set() or type(boundary_text) is not str or not boundary_text:
        return None
    retained = output_ids if cut is None else output_ids[: cut + len(boundary)]
    try:
        retained_text = backend.decode(retained)
    except Exception:  # noqa: BLE001 -- diagnostic must not fail the run
        return None
    if cancel.is_set() or type(retained_text) is not str:
        return None
    return retained_text.endswith(boundary_text)


FORWARD_POSITION_CAP_ERROR = "forward_position_cap_exceeded"

# Fixed-vocabulary backend error codes that may be recorded verbatim in an
# Observation. Anything else a backend reports in ``Generation.error``
# (None, the empty string, or arbitrary text) collapses to
# "backend_reported_error": the sanitization boundary holds (no
# backend-controlled text enters the records), while the built-in backend's
# specific codes stay actionable in reports.
_BACKEND_ERROR_CODES = frozenset(
    {
        "invalid_or_empty_input",
        "invalid_output_cap",
        "invalid_seed",
        "invalid_cancellation_event",
        "context_limit_exceeded",
        FORWARD_POSITION_CAP_ERROR,
    }
)


def _prior_binds_to_case(
    prior: Observation,
    candidate: Format,
    case: Fixture,
    backend: Backend,
    boundary: tuple[int, ...],
    max_new_tokens: int,
) -> bool:
    """Recompute whether a stored observation belongs to this evaluation.

    Movement review 2026-12-16: prior reuse bound only the
    candidate and fixture names, so a stored observation from a
    changed fixture, format, boundary, or output cap silently
    supplied its verdicts to a different evaluation. The stored
    record is now rebound by recomputation: the rendered prompt
    and its encoding must reproduce ``input_text``/``input_ids``,
    the boundary cut, decoded answer, exact-match verdict, and
    boundary-text diagnostic must reproduce from the stored
    output under this evaluation's boundary and expected answer,
    and the stored output must fit this evaluation's cap.
    Generation-time inputs a stored record cannot recompute
    (the run seed and EOS id) remain bound by the caller's
    configuration identity -- the CLI journal path checks the
    configuration digest before constructing priors.
    """
    if not _valid_token_ids(prior.input_ids) or not _valid_token_ids(prior.output_ids):
        return False
    if len(prior.output_ids) > max_new_tokens:
        return False
    if type(prior.answer) is not str or type(prior.input_text) is not str:
        return False
    if type(prior.exact_match) is not bool or type(prior.boundary_found) is not bool:
        return False
    if prior.status == "completed":
        if prior.error is not None:
            return False
    elif prior.exact_match:
        return False
    if prior.input_ids or prior.input_text:
        try:
            prompt = candidate.render(case.messages)
            encoded = backend.encode(prompt)
        except Exception:  # noqa: BLE001 -- a prior that cannot rebind is refused
            return False
        if (
            prior.input_text != prompt
            or not _valid_token_ids(encoded)
            or encoded != prior.input_ids
        ):
            return False
    elif prior.status == "completed":
        return False
    cut = first_boundary(prior.output_ids, boundary)
    if prior.boundary_found != (cut is not None):
        return False
    answer_ids = prior.output_ids if cut is None else prior.output_ids[:cut]
    if prior.status == "completed":
        try:
            decoded = backend.decode(answer_ids)
        except Exception:  # noqa: BLE001 -- a prior that cannot rebind is refused
            return False
        if type(decoded) is not str or decoded != prior.answer:
            return False
        if prior.exact_match != (prior.answer == case.expected):
            return False
        text_match = _boundary_text_match(backend, prior.output_ids, cut, boundary, cancel=Event())
        if prior.boundary_text_match != text_match:
            return False
    elif prior.answer:
        try:
            decoded = backend.decode(answer_ids)
        except Exception:  # noqa: BLE001 -- a prior that cannot rebind is refused
            return False
        if type(decoded) is not str or decoded != prior.answer:
            return False
    return True


def evaluate(
    backend: Backend,
    candidate: Format,
    cases: tuple[Fixture, ...],
    *,
    boundary: tuple[int, ...],
    max_new_tokens: int = 64,
    seed: int = 0,
    cancel: Event | None = None,
    on_observation: Callable[[Observation], None] | None = None,
    prior_observations: Mapping[str, Observation] | None = None,
    _token_budget: _TokenBudget | None = None,
) -> EvaluationReport:
    """Evaluate one conversation format on an ordered set of fixtures.

    Parameters
    ----------
    backend
        Adapter for raw tokenization, generation, and decoding.
    candidate
        Frozen format hypothesis used to render every fixture.
    cases
        Nonempty tuple of fixtures with unique IDs after NFC normalization.
    boundary
        Nonempty token-ID sequence verified for the tokenizer in context.
    max_new_tokens
        Requested continuation length between 1 and 4,096 tokens.
    seed
        Unsigned 64-bit run seed used to derive a stable seed for each fixture.
    cancel
        Optional event shared with the adapter and the enclosing run.
        A stop during boundary text comparison leaves that diagnostic
        unmeasured and retains the scored answer.
    on_observation
        Optional callback for each fresh observation, in production order.
    prior_observations
        Observations from the same configuration, keyed by fixture ID. Reused
        observations bypass generation and the callback. A reused incomplete
        observation ends the evaluation with its recorded status.
    _token_budget
        Internal ledger for admitting requests and charging newly retained IDs.

    Returns
    -------
    EvaluationReport
        Planned count, status, and retained evidence through the last attempt.
        Answer equality and boundary presence have separate fields. Evidence
        retains suffix tokens, and only complete reports can rank or aggregate.

    Raises
    ------
    ValueError
        Arguments or replay observations violate the evaluation contract.
    """
    if type(candidate) is not Format:
        raise InvalidInputError("candidate must be a Format")
    if type(cases) is not tuple or not cases or any(type(case) is not Fixture for case in cases):
        raise InvalidInputError("cases must be a nonempty tuple of Fixture")
    if len({unicodedata.normalize("NFC", case.id) for case in cases}) != len(cases):
        # NFC-normalized like Split's global uniqueness check, so canonically
        # equivalent IDs (NFD vs NFC) cannot evade this check either.
        raise InvalidInputError("Evaluation fixture IDs must be unique")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
        raise BudgetRefusalError("Output cap must be an integer between 1 and 4096")
    if not _valid_token_ids(boundary, nonempty=True):
        raise InvalidInputError("Boundary must be a nonempty tuple of token IDs")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise InvalidInputError("seed must be an unsigned 64-bit integer")
    if cancel is not None and not isinstance(cancel, Event):
        raise InvalidInputError("cancel must be a threading.Event")
    if on_observation is not None and not callable(on_observation):
        raise InvalidInputError("on_observation must be callable")
    if prior_observations is not None and not isinstance(prior_observations, Mapping):
        raise InvalidInputError("prior_observations must be a mapping of fixture ID to Observation")
    event = cancel if cancel is not None else Event()
    records: list[Observation] = []

    def report(status: RunStatus) -> EvaluationReport:
        """Freeze the retained records at the requested terminal status."""
        return EvaluationReport(tuple(records), len(cases), status)

    def record(
        status: RunStatus,
        case: Fixture,
        input_ids: tuple[int, ...],
        output_ids: tuple[int, ...],
        answer: str,
        cut: int | None,
        raw_reason: str | None,
        error: str | None = None,
        boundary_text_match: bool | None = None,
        input_text: str = "",
    ) -> None:
        # All per-attempt state is passed explicitly: these helpers are defined
        # once outside the loop so they can never capture a stale loop variable.
        """Append one attempt, charge its retained IDs, and notify the observer."""
        observation = Observation(
            candidate=candidate.name,
            fixture=case.id,
            input_ids=input_ids,
            output_ids=output_ids,
            answer=answer,
            exact_match=status == "completed" and answer == case.expected,
            boundary_found=cut is not None,
            boundary_text_match=boundary_text_match,
            raw_reason=raw_reason,
            error=error,
            status=status,
            input_text=input_text,
        )
        if _token_budget is not None:
            _token_budget.charge(observation)
        records.append(observation)
        if on_observation is not None:
            on_observation(observation)

    def terminate(
        status: RunStatus,
        case: Fixture,
        input_ids: tuple[int, ...],
        output_ids: tuple[int, ...],
        answer: str,
        cut: int | None,
        raw_reason: str | None,
        error: str | None = None,
        input_text: str = "",
    ) -> EvaluationReport:
        """Return the terminate."""
        record(
            status,
            case,
            input_ids,
            output_ids,
            answer,
            cut,
            raw_reason,
            error,
            input_text=input_text,
        )
        return report(status)

    def abort(status: RunStatus, case: Fixture, error: str | None = None) -> EvaluationReport:
        """Terminate before any per-attempt state was produced."""
        return terminate(status, case, (), (), "", None, None, error)

    for case in cases:
        if prior_observations is not None:
            prior = prior_observations.get(case.id)
            if prior is not None:
                if (
                    type(prior) is not Observation
                    or prior.candidate != candidate.name
                    or prior.fixture != case.id
                    or not _prior_binds_to_case(
                        prior, candidate, case, backend, boundary, max_new_tokens
                    )
                ):
                    raise ResumeIdentityError("prior observation does not match this evaluation")
                records.append(prior)
                if prior.status != "completed":
                    return report(prior.status)
                continue
        if event.is_set():
            return report("cancelled")
        input_ids: tuple[int, ...] = ()
        output_ids: tuple[int, ...] = ()
        answer = ""
        raw_reason: str | None = None
        cut: int | None = None
        prompt_text = ""

        try:
            prompt = candidate.render(case.messages)
        except Exception:  # noqa: BLE001 -- sanitization boundary, see pyproject
            return abort("failed", case, "render_failed")
        prompt_text = prompt
        if event.is_set():
            return abort("cancelled", case)
        try:
            encoded = backend.encode(prompt)
        except Exception:  # noqa: BLE001 -- sanitization boundary, see pyproject
            return abort("failed", case, "encode_failed")
        if not _valid_token_ids(encoded):
            return abort("failed", case, "invalid_input_ids")
        input_ids = encoded
        if event.is_set():
            if _token_budget is not None and len(input_ids) > _token_budget.remaining:
                return abort("cancelled", case)
            return terminate(
                "cancelled",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                input_text=prompt_text,
            )
        if _token_budget is not None and len(input_ids) + max_new_tokens > _token_budget.remaining:
            return abort("failed", case, "run_budget_exceeded_runtime")
        request_seed = request_seed_for(seed, case.id)
        try:
            result = backend.generate(
                input_ids, max_new_tokens=max_new_tokens, seed=request_seed, cancel=event
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:  # noqa: BLE001 -- sanitization boundary, see pyproject
            # A misbehaving backend may raise BaseException subclasses (not
            # just Exception); those become one failed observation, not a
            # lost run. KeyboardInterrupt/SystemExit still propagate so
            # Ctrl+C keeps working.
            return terminate(
                "failed",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                "generate_failed",
                input_text=prompt_text,
            )
        if not _valid_generation(result, max_new_tokens):
            return terminate(
                "failed",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                "invalid_generation",
                input_text=prompt_text,
            )
        output_ids = result.token_ids
        raw_reason = result.reason
        cut = first_boundary(output_ids, boundary)
        if result.reason == "error":
            # Pass through only allowlisted fixed-vocabulary codes; anything
            # else (including arbitrary backend text) collapses to the
            # sanitized "backend_reported_error".
            code = (
                result.error
                if type(result.error) is str and result.error in _BACKEND_ERROR_CODES
                else "backend_reported_error"
            )
            return terminate(
                "failed",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                code,
                input_text=prompt_text,
            )
        if result.reason == "cancelled" or event.is_set():
            return terminate(
                "cancelled",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                input_text=prompt_text,
            )
        answer_ids = output_ids if cut is None else output_ids[:cut]
        try:
            decoded = backend.decode(answer_ids)
        except Exception:  # noqa: BLE001 -- sanitization boundary, see pyproject
            return terminate(
                "failed",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                "decode_failed",
                input_text=prompt_text,
            )
        if type(decoded) is not str:
            return terminate(
                "failed",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                "decode_failed",
                input_text=prompt_text,
            )
        answer = decoded
        if event.is_set():
            return terminate(
                "cancelled",
                case,
                input_ids,
                output_ids,
                answer,
                cut,
                raw_reason,
                input_text=prompt_text,
            )
        text_match = _boundary_text_match(backend, output_ids, cut, boundary, cancel=event)
        record(
            "completed",
            case,
            input_ids,
            output_ids,
            answer,
            cut,
            raw_reason,
            boundary_text_match=text_match,
            input_text=prompt_text,
        )
    return report("cancelled" if event.is_set() else "completed")
