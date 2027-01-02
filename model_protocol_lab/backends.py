"""Local safetensors inference with greedy, raw-token, full-prefix decoding."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import os
import re
import stat
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from threading import Event, RLock
from typing import TYPE_CHECKING, Any, TypeVar

from .core import (
    FORWARD_POSITION_CAP_ERROR,
    Backend,
    BudgetRefusalError,
    Generation,
    InternalInvariantError,
    InvalidInputError,
    ProtocolViolationError,
    ResumeIdentityError,
    StackUnavailableError,
    _valid_token_ids,
    truncate_text_tail,
)
from .report_schema import FORWARD_PHASES

if TYPE_CHECKING:
    import torch
    from torch import Tensor as _TorchTensor


def _directory(value: str | Path) -> Path:
    """Return the directory."""
    if not isinstance(value, (str, Path)) or not str(value):
        raise StackUnavailableError("invalid_local_directory")
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        # Missing paths, permission errors and symlink loops all normalize
        # to the function's documented error vocabulary.
        raise StackUnavailableError("invalid_local_directory") from None
    if not path.is_dir():
        raise StackUnavailableError("invalid_local_directory")
    return path


def _member(root: Path, name: str) -> Path:
    """Return the member."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise StackUnavailableError("invalid_asset_name")
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise StackUnavailableError("missing_or_unsafe_asset")
    return path


def _open_regular_read(path: Path) -> int:
    """Open a checkpoint asset for reading without ever blocking on a FIFO.

    Opens with ``O_NONBLOCK`` so a file swapped for a named FIFO (no
    writer) between validation and open cannot hang the opener, then
    ``fstat``s the fd and refuses anything that is not a regular file.
    Checking the opened fd -- not the path -- closes the stat->open TOCTOU
    window. Raises ``ValueError`` with the fixed vocabulary on any problem;
    the caller owns the returned fd (``os.fdopen`` takes ownership).
    Mirrors ``datasets.load_dataset`` / ``diffreports.load_results``.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        raise StackUnavailableError("missing_or_unsafe_asset") from None
    try:
        is_regular = stat.S_ISREG(os.fstat(fd).st_mode)
    except OSError:
        is_regular = False
    if not is_regular:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise StackUnavailableError("missing_or_unsafe_asset")
    return fd


def _reject_asset_constant(_value: str) -> Any:
    """``parse_constant`` hook: NaN/Infinity are not asset JSON."""
    raise StackUnavailableError("invalid_asset_json")


def _reject_asset_nonfinite_float(text: str) -> float:
    """``parse_float`` hook: reject literals that overflow to
    infinity (``1e999``); ``parse_constant`` never sees them because
    ``float()`` conversion reaches ``inf`` directly.
    """
    value = float(text)
    if not math.isfinite(value):
        raise StackUnavailableError("invalid_asset_json")
    return value


def _unique_asset_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook``: duplicate keys are invalid asset JSON
    (last-wins would let a duplicated ``model_type`` be decided by
    position; security audit 2, C-03).
    """
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StackUnavailableError("invalid_asset_json")
        obj[key] = value
    return obj


_ASSET_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _reject_asset_lone_surrogates(value: Any) -> None:
    """Refuse lone surrogates anywhere in a decoded asset document.

    A ``\\ud800`` escape decodes to a lone surrogate that no UTF-8
    consumer downstream can encode; the sibling loaders refuse the
    class structurally (surfacenoise's probe loader, cycle 226).
    The walk is iterative, so the check itself cannot exhaust the
    stack on a nested payload.
    """
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if type(item) is str:
            # Tokenizer JSON can contain large strings of ASCII. Its
            # representation already records whether every code point is ASCII.
            if not item.isascii() and _ASSET_SURROGATE_RE.search(item) is not None:
                raise StackUnavailableError("invalid_asset_json")
        elif type(item) is dict:
            stack.extend(item.keys())
            stack.extend(item.values())
        elif type(item) is list:
            stack.extend(item)


def _read_json(path: Path, *, max_bytes: int = 128 * 1024 * 1024) -> dict[str, Any]:
    """Read a bounded strict JSON object from a regular asset file."""
    fd = _open_regular_read(path)
    try:
        with os.fdopen(fd, "rb") as handle:
            fd = -1  # ownership moved to the file object
            content = handle.read(max_bytes + 1)
    finally:
        if fd != -1:
            os.close(fd)
    if len(content) > max_bytes:
        raise StackUnavailableError("oversized_asset_json")
    try:
        value = json.loads(
            content.decode("utf-8"),
            object_pairs_hook=_unique_asset_object,
            parse_constant=_reject_asset_constant,
            parse_float=_reject_asset_nonfinite_float,
        )
        _reject_asset_lone_surrogates(value)
    except (RecursionError, ValueError):
        # Keep the fixed error vocabulary: raw codec/parser text (which
        # reflects the inspected file's bytes) must not reach doctor check
        # details. Mirrors datasets.parse_dataset, which maps the same
        # failure modes to its own vocabulary. The plain ValueError is
        # the interpreter's integer-length limit on >4300-digit literals
        # (not a JSONDecodeError subclass case — JSONDecodeError is one,
        # named for the record): before cycle 202 it escaped raw.
        raise StackUnavailableError("invalid_asset_json") from None
    if type(value) is not dict:
        raise StackUnavailableError("invalid_asset_json")
    return value


def _model_assets(root: Path) -> tuple[str, ...]:
    """Return the model assets."""
    if (root / "adapter_config.json").exists():
        raise StackUnavailableError("adapters_not_supported")
    single, index = root / "model.safetensors", root / "model.safetensors.index.json"
    if single.exists() == index.exists():
        raise StackUnavailableError("require_one_standard_safetensors_layout")
    names = {"config.json"}
    if (root / "generation_config.json").exists():
        names.add("generation_config.json")
    if single.exists():
        names.add("model.safetensors")
    else:
        names.add("model.safetensors.index.json")
        mapping = _read_json(_member(root, index.name)).get("weight_map")
        if type(mapping) is not dict or not mapping:
            raise StackUnavailableError("invalid_weight_index")
        for name in mapping.values():
            if type(name) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", name):
                raise StackUnavailableError("invalid_weight_index")
            names.add(name)
    for name in names:
        _member(root, name)
    return tuple(sorted(names))


def _manifest_entries(
    root: Path, names: tuple[str, ...]
) -> Iterator[tuple[dict[str, Any], tuple[int, int, int]]]:
    """Yield ``(record, fingerprint)`` per asset.

    The record is the public manifest entry (name, byte size, sha256). The
    fingerprint is the cheap ``(st_size, st_mtime_ns, st_ino)`` stat triple
    captured from the same file that was hashed, for later re-verification
    without re-reading the file (see :func:`_verify_manifest_fingerprints`).
    """
    for name in names:
        path = _member(root, name)
        fd = _open_regular_read(path)
        try:
            # fstat the fd we actually read: the "before" snapshot of the
            # opened file, closing the stat->open race for it.
            before = os.fstat(fd)
            digest = sha256()
            with os.fdopen(fd, "rb") as source:
                fd = -1  # ownership moved to the file object
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
        finally:
            if fd != -1:
                os.close(fd)
        after = path.stat()
        fingerprint = (after.st_size, after.st_mtime_ns, after.st_ino)
        if (before.st_size, before.st_mtime_ns, before.st_ino) != fingerprint:
            raise ResumeIdentityError("assets_changed")
        record = {"name": name, "bytes": after.st_size, "sha256": digest.hexdigest()}
        yield record, fingerprint


def _manifest(root: Path, names: tuple[str, ...]) -> list[dict[str, Any]]:
    """Return the manifest."""
    return [record for record, _ in _manifest_entries(root, names)]


def _manifest_with_fingerprints(
    root: Path, names: tuple[str, ...]
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int, int]]]:
    """Full sha256 manifest plus cheap stat fingerprints for later re-check."""
    records: list[dict[str, Any]] = []
    fingerprints: dict[str, tuple[int, int, int]] = {}
    for record, fingerprint in _manifest_entries(root, names):
        records.append(record)
        fingerprints[record["name"]] = fingerprint
    return records, fingerprints


def _tokenizer_declaration_names(root: Path) -> tuple[str, ...]:
    """Tokenizer declaration assets present in the checkpoint.

    The set serving's tokenizer fingerprint binds
    (servingbackends._TOKENIZER_ASSETS minus tokenizer.json
    itself), so the HF backend identity and the execution
    identity agree on what "the tokenizer" is (BH22-12). A
    symlinked asset is included here and refused by _member when
    the manifest is built, as serving's fingerprint refuses it.
    BH23-21: config.json (it determines the effective tokenizer
    class, BH22-1), generation_config.json (the declared EOS
    union), and tekken.json (the Mistral-common tokenizer where
    that stack is installed) are bound too -- two checkpoints
    differing only there must not share a tokenizer fingerprint.
    """
    return tuple(
        name
        for name in (
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "vocab.txt",
            "tokenizer.model",
            "config.json",
            "generation_config.json",
            "tekken.json",
        )
        if (root / name).exists() or (root / name).is_symlink()
    )


def _additional_chat_template_entries(
    root: Path,
) -> Iterator[tuple[dict[str, Any], tuple[int, int, int]]]:
    """Manifest entries for ``additional_chat_templates/*.jinja``.

    BH21-22: the backend identity must bind every declaration asset;
    these named templates change what serving renders. Mirrors
    doctor's ``_additional_chat_templates`` (BH24-22): a symlinked
    directory/template fails closed, but a non-directory container
    and non-regular ``*.jinja`` entries (a directory or FIFO named
    ``default.jinja``) are ignored exactly as doctor and serving
    ignore them, so identity stays available where measurement
    succeeds; non-.jinja entries ignored; absent directory yields
    nothing, so existing fingerprints are unchanged.
    """
    directory = root / "additional_chat_templates"
    if not directory.exists() and not directory.is_symlink():
        return
    if directory.is_symlink():
        raise StackUnavailableError("missing_or_unsafe_asset")
    if not directory.is_dir():
        return
    for entry in sorted(directory.iterdir(), key=lambda item: item.name):
        if not entry.name.endswith(".jinja"):
            continue
        if entry.is_symlink():
            raise StackUnavailableError("missing_or_unsafe_asset")
        if not entry.is_file():
            continue
        fd = _open_regular_read(entry)
        try:
            before = os.fstat(fd)
            digest = sha256()
            with os.fdopen(fd, "rb") as source:
                fd = -1
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
        finally:
            if fd != -1:
                os.close(fd)
        after = entry.stat()
        fingerprint = (after.st_size, after.st_mtime_ns, after.st_ino)
        if (before.st_size, before.st_mtime_ns, before.st_ino) != fingerprint:
            raise ResumeIdentityError("assets_changed")
        yield (
            {
                "name": f"additional_chat_templates/{entry.name}",
                "bytes": after.st_size,
                "sha256": digest.hexdigest(),
            },
            fingerprint,
        )


def _verify_manifest_fingerprints(
    root: Path, names: tuple[str, ...], fingerprints: dict[str, tuple[int, int, int]]
) -> None:
    """Cheap re-check that assets have not changed since they were manifested.

    Compares the current ``(st_size, st_mtime_ns, st_ino)`` stat triple of
    each asset against the fingerprint captured while it was hashed, raising
    ``ValueError("assets_changed")`` on any mismatch. This detects file
    replacement (new inode), in-place modification (new mtime/size), and
    deletion -- everything the full re-hash detected except a content swap
    that preserves all three stat fields, which would require nanosecond
    mtime forgery during the load window. Used by the backend to verify
    assets are unchanged after transformers reads them, without hashing
    multi-gigabyte weight files a second time.
    """
    for name in names:
        if name.startswith("additional_chat_templates/"):
            path = root / name
            if path.is_symlink() or not path.is_file():
                raise ResumeIdentityError("assets_changed")
        else:
            path = _member(root, name)
        try:
            info = path.stat()
        except OSError:
            raise ResumeIdentityError("assets_changed") from None
        if (info.st_size, info.st_mtime_ns, info.st_ino) != fingerprints[name]:
            raise ResumeIdentityError("assets_changed")


def _ids_valid(value: object, vocab_size: int) -> bool:
    """Return the ids valid."""
    return type(value) is tuple and all(
        type(token) is int and 0 <= token < vocab_size for token in value
    )


@dataclass(frozen=True)
class StopOutcome:
    """Result of emulating one competitor stop semantic on a recorded output.

    ``available=False`` means the emulation could not run (e.g. a decode it
    needed failed); ``detail`` uses a fixed vocabulary, never raw backend
    text. ``truncated_ids`` is the token sequence the competitor would have
    returned: a prefix of the recorded output. ``returned_text`` is the text
    the competitor would have returned when it differs from the decode of
    ``truncated_ids``: set by ``emulate_vllm_holdback`` (whose default
    ``include_stop_str_in_output=False`` strips the stop string from the
    returned text while keeping the completing token in ``truncated_ids``)
    and by ``emulate_sglang_stop`` (whose default ``no_stop_trim=False``
    likewise trims at the leftmost stop-string occurrence) -- token_ids and
    text can disagree, exactly as upstream. None everywhere else; the field
    defaults to None so old callers and positional constructions are
    unaffected.
    """

    available: bool
    fired: bool
    truncated_ids: tuple[int, ...]
    detail: str
    returned_text: str | None = None


# Token representations for the HF stop-string port: decoded strings on the
# classic path, raw token bytes on the byte-space path (see
# _hf_byte_token_mapper). The overlap algorithm only uses len(), slicing and
# prefix/suffix tests, which behave identically on both.
_TokSeq = TypeVar("_TokSeq", str, bytes)


def _hf_overhang_match(token_texts: Sequence[_TokSeq], stop: _TokSeq) -> bool:
    """Port of HF transformers' ``StopStringCriteria`` match rule.

    A match fires only when the stop string overlaps the FINAL token
    representation. The end-overlaps mirror the tensor implementation's
    ``_stop_string_get_matching_positions`` exactly: for every ``k`` in
    ``0..len(last)-1`` (units dropped from the token's end), letting
    ``L = len(last) - k``, an end-overlap of ``min(L, len(stop))`` is
    recorded when ``last[:L]`` ends with the stop string (``L >= len(stop)``)
    or with its length-``L`` suffix (``L < len(stop)``). In particular the
    stop string need only *occur* in the final token -- e.g. token
    ``" world"`` with stop ``"or"`` fires in real HF, as does the
    prefix-overhang ``stop[-i:] == last[:i]`` from the documented string
    algorithm. Every such end-overlap is then walked backwards, consuming
    each earlier token's full length when its suffix matches the remaining
    stop-string suffix (the tensor implementation's valid-position check),
    and the string counts as matched once consumption reaches its length.
    This mirrors both the documented string algorithm and the tensor
    implementation's parallel end-overlap paths (``stopping_criteria.py``,
    ``StopStringCriteria``); the docstring's "impossible to construct"
    claim does not hold for the implementation, which is what is ported
    here. A match can therefore fire when the stop string never appears as
    a literal suffix of the decoded text -- the token-boundary "overhang"
    cases from the HF docstring, e.g. ``["las", "topper"]`` matching
    ``"stop"``.

    The units are whatever the caller supplies: pass per-token decoded
    strings for the classic path, or raw token bytes (with the stop string
    UTF-8-encoded) for the byte-space path that current transformers uses
    for byte-level and byte-fallback decoders (see
    ``_hf_byte_token_mapper``). HF matches on *cleaned vocab strings* on the
    classic path; this port matches on per-token ``decode`` strings there,
    which agree except on exotic spacing edge cases.

    Two faithfulness details mirror the tensor implementation exactly:

    - The walk only consumes the last ``len(stop)`` representations: HF
      truncates ``input_ids`` to ``[:, -maximum_token_len:]`` before
      matching (``maximum_token_len`` is ``len(stop)`` for one stop
      string), so tokens earlier than that window can never participate.
      The bound is a no-op for non-empty representations, which consume at
      least one unit each and end the walk after at most ``len(stop)`` of
      them.
    - An empty representation is transparent to the walk: upstream assigns
      it valid positions ``1..len(stop)-1`` and it adds nothing to the
      running total, so a live walk (``matched < len(stop)``) always passes
      through it. (With a single-unit stop the walk completes at the
      end-overlap, so the empty case is unreachable there -- upstream
      gives it no valid positions then.) Only reachable with exotic
      empty-string vocab entries; out-of-vocabulary ids use the
      ``_OOVTokenBytes`` marker, which keeps killing the walk exactly like
      HF's dummy-row clamp.
    """
    if not stop or not token_texts:
        return False
    last = token_texts[-1]
    if type(last) is not type(stop):
        return False
    target = len(stop)
    token_len = len(last)
    end_overlaps: set[int] = set()
    for dropped in range(token_len):
        width = token_len - dropped
        # The token with ``dropped`` trailing units removed ends with the
        # stop string, or -- when shorter than the stop string -- with the
        # stop string's trailing ``width`` units (the prefix-overhang case).
        suffix = stop if width >= target else stop[target - width :]
        if last[:width].endswith(suffix):
            end_overlaps.add(min(width, target))
    for overlap in sorted(end_overlaps, reverse=True):
        matched = overlap
        index = len(token_texts) - 2
        # HF's per-call ``input_ids[:, -maximum_token_len:]`` truncation:
        # the walk may only consume the last ``target`` representations
        # (the max() keeps the bound from going negative, which would let
        # ``index`` wrap around to the sequence tail).
        earliest = max(0, len(token_texts) - target)
        while matched < target and index >= earliest:
            token = token_texts[index]
            if type(token) is not type(stop):
                break
            if len(token) == 0:
                # Transparent to the walk (see docstring); consumes window
                # budget but no stop-string units.
                index -= 1
                continue
            remainder = stop[: target - matched]
            width = min(len(token), len(remainder))
            if token[len(token) - width :] != remainder[len(remainder) - width :]:
                break
            matched += len(token)
            index -= 1
        if matched >= target:
            return True
    return False


def _first_firing_step(
    token_texts: Sequence[_TokSeq], stop: _TokSeq, base: int, total: int
) -> int | None:
    """1-based output step at which the stop first completes, if any."""
    for step in range(1, total + 1):
        if _hf_overhang_match(token_texts[: base + step], stop):
            return step
    return None


def _bytes_to_unicode() -> dict[int, str]:
    """Port of ``transformers.convert_slow_tokenizer.bytes_to_unicode``.

    The GPT-2 byte-level BPE alphabet: maps each byte value to the unicode
    character the ByteLevel pre-tokenizer represents it with. Inlined
    (rather than imported) so byte-space stop matching works without the HF
    stack; it is a fixed spec mapping, cross-checked against the real
    implementation whenever transformers is available (see tests).
    """
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = byte_values[:]
    extra = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(byte_values, (chr(char) for char in chars), strict=True))


def _decoder_config_has_type(config: Any, decoder_type: str) -> bool:
    """Port of ``StopStringCriteria._decoder_has_type``: does the tokenizers
    decoder config tree contain a decoder of the given type?
    """
    if isinstance(config, dict):
        if config.get("type") == decoder_type:
            return True
        return any(_decoder_config_has_type(value, decoder_type) for value in config.values())
    if isinstance(config, list):
        return any(_decoder_config_has_type(value, decoder_type) for value in config)
    return False


class _OOVTokenBytes(bytes):
    """Byte-space marker for out-of-vocabulary token ids.

    Compares equal to ``b""`` (so an OOV id still "can never match"), but
    its distinct type keeps it from being confused with a genuinely empty
    token representation in :func:`_hf_overhang_match`: upstream clamps OOV
    ids to a dummy table row whose valid positions are all -1, killing any
    walk that reaches it, while a real empty-string token is transparent
    to the walk (valid positions ``1..len(stop)-1``). The walk's
    ``type(token) is not type(stop)`` guards implement both behaviors with
    no extra branches.
    """


def _hf_byte_token_mapper(tokenizer: Any) -> Callable[[int], bytes | None] | None:
    """Byte-space token mapping mirroring HF ``StopStringCriteria``'s table build.

    Ports ``StopStringCriteria._get_stop_string_matching_mode`` and
    ``_token_to_bytes`` (the byte-space fix for transformers issue #46519):
    for byte-level and byte-fallback decoders, current transformers matches
    stop strings on raw token *bytes*, not decoded strings -- a stop string
    split across UTF-8-fragment tokens fires there while a decode-string
    port stays silent. Returns a per-token-id mapping, or None when the
    tokenizer does not use a byte-oriented decoder (the classic string path
    applies) or the mode cannot be determined. A per-token None means
    "unmappable in byte space" (e.g. special tokens under a byte-level
    decoder): the caller falls back to the isolated decode encoded as
    UTF-8, approximating HF's cleaned-vocab-string fallback for such
    tokens. Out-of-vocabulary ids map to an empty ``_OOVTokenBytes``
    marker, which compares equal to ``b""`` (so it can never match) but
    keeps killing the match walk -- mirroring HF clamping them to a dummy
    table row. Never raises: anything unexpected degrades to None (string
    path).
    """
    try:
        decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
        if decoder is None:
            return None
        if decoder.__class__.__name__ == "ByteLevel":
            mode = "byte_level"
        else:
            state = getattr(decoder, "__getstate__", lambda: None)()
            if isinstance(state, str):
                state = state.encode()
            config = None
            if isinstance(state, bytes):
                try:
                    config = json.loads(state)
                except ValueError:
                    config = None
            # Upstream prefers explicit "<0xNN>" byte-fallback tokens when
            # both markers appear.
            if _decoder_config_has_type(config, "ByteFallback"):
                mode = "byte_fallback"
            elif _decoder_config_has_type(config, "ByteLevel"):
                mode = "byte_level"
            else:
                return None
        byte_decoder: dict[str, int] | None = None
        if mode == "byte_level":
            byte_decoder = {char: byte for byte, char in _bytes_to_unicode().items()}
        vocab = tokenizer.get_vocab()
        vocab_size = len(vocab) if isinstance(vocab, dict) else 0
        if vocab_size <= 0:
            return None
    except Exception:  # noqa: BLE001 -- byte path is optional; degrade silently
        return None

    def _map(token_id: int) -> bytes | None:
        """Return the map."""
        if type(token_id) is not int or token_id < 0:
            raise InvalidInputError("token id must be a nonnegative integer")
        if token_id >= vocab_size:
            return _OOVTokenBytes()
        token = tokenizer.convert_ids_to_tokens(token_id)
        if type(token) is not str:
            return None
        if mode == "byte_level":
            if byte_decoder is not None and all(char in byte_decoder for char in token):
                return bytes(byte_decoder[char] for char in token)
            return None
        # byte_fallback: only explicit "<0xNN>" tokens map directly; the
        # caller falls back to the decoded string for everything else.
        if (
            len(token) == 6
            and token.startswith("<0x")
            and token.endswith(">")
            and all(char in "0123456789abcdefABCDEF" for char in token[3:5])
        ):
            return bytes([int(token[3:5], 16)])
        return None

    return _map


def _emulation_ids(value: Any) -> tuple[int, ...]:
    """Ids safe to carry in an unavailable outcome (wave 16, BH16-45).

    The invalid-input branches used to build ``tuple(output_ids)``
    themselves, so a non-iterable raised TypeError inside the
    branch meant to absorb it. Only a valid token-id tuple is
    carried; anything else degrades to the empty tuple.
    """
    return value if _valid_token_ids(value) else ()


def emulate_hf_stop_string(
    backend: Backend,
    prompt_ids: tuple[int, ...],
    output_ids: tuple[int, ...],
    stop_text: str,
    *,
    token_bytes: Callable[[int], bytes | None] | None = None,
) -> StopOutcome:
    """Replay one Transformers stop-string criterion.

    Parameters
    ----------
    backend : Backend
        Backend supplying isolated token decoding.
    prompt_ids : tuple[int, ...]
        Prompt IDs that supply context for a stop spanning the prompt
        boundary.
    output_ids : tuple[int, ...]
        Recorded continuation IDs in generation order.
    stop_text : str
        Nonempty string to match at the token boundary, allowing overhangs.
    token_bytes : Callable[[int], bytes or None] or None
        Optional raw token-byte mapper. An unmappable entry falls back to the
        isolated decoded token.

    Returns
    -------
    StopOutcome
        Availability, whether the criterion fired and the output prefix
        through the completing token. Invalid or undecodable evidence gives
        an unavailable outcome. The retained text is the decode of the
        retained IDs.

    Notes
    -----
    Byte matching follows the byte-level and byte-fallback path. The string
    fallback uses isolated token text. Joint stop lists are composed by the
    comparison caller, with each stop checked in its own window.
    """
    if (
        not _valid_token_ids(prompt_ids)
        or not _valid_token_ids(output_ids)
        or type(stop_text) is not str
        or not stop_text
    ):
        return StopOutcome(False, False, _emulation_ids(output_ids), "invalid_emulation_input")
    if token_bytes is not None and not callable(token_bytes):
        return StopOutcome(False, False, _emulation_ids(output_ids), "invalid_emulation_input")
    base = len(prompt_ids)
    try:
        if token_bytes is None:
            texts = [backend.decode((token,)) for token in (*prompt_ids, *output_ids)]
            if any(type(text) is not str for text in texts):
                return StopOutcome(False, False, tuple(output_ids), "token_text_unavailable")
            step = _first_firing_step(texts, stop_text, base, len(output_ids))
        else:
            byte_texts: list[bytes] = []
            for token in (*prompt_ids, *output_ids):
                mapped = token_bytes(token)
                if mapped is None:
                    decoded = backend.decode((token,))
                    if type(decoded) is not str:
                        return StopOutcome(
                            False, False, tuple(output_ids), "token_text_unavailable"
                        )
                    mapped = decoded.encode("utf-8")
                if type(mapped) not in (bytes, _OOVTokenBytes):
                    return StopOutcome(False, False, tuple(output_ids), "token_text_unavailable")
                byte_texts.append(mapped)
            step = _first_firing_step(byte_texts, stop_text.encode("utf-8"), base, len(output_ids))
    except Exception:  # noqa: BLE001 -- emulation degrades, never fails the run
        return StopOutcome(False, False, tuple(output_ids), "token_text_unavailable")
    if step is None:
        return StopOutcome(True, False, tuple(output_ids), "no_stop_within_cap")
    return StopOutcome(True, True, tuple(output_ids[:step]), f"fired_at_step_{step}")


def emulate_vllm_holdback(
    backend: Backend,
    output_ids: tuple[int, ...],
    stop_text: str,
    *,
    include_stop_str_in_output: bool = False,
    min_tokens: int = 0,
) -> StopOutcome:
    """Replay the vLLM detokenizer rule for one stop string.

    Parameters
    ----------
    backend : Backend
        Backend supplying decoded output prefixes.
    output_ids : tuple[int, ...]
        Recorded continuation IDs in generation order.
    stop_text : str
        Nonempty stop string searched at the new-text boundary.
    include_stop_str_in_output : bool, default False
        Retain the matched stop string in the returned text.
    min_tokens : int, default 0
        Skip stop checks through this many output tokens. A match can span
        the end of the gate.

    Returns
    -------
    StopOutcome
        Whether the replay is available and the stop fired, the retained ID
        prefix, and the trimmed or retained text when it fired. Invalid or
        undecodable evidence gives an unavailable outcome.

    Notes
    -----
    The replay decodes each prefix as an approximation of the incremental
    detokenizer. Store decoded lengths and the first matched text. Every
    prefix is validated before publishing the outcome.
    """
    if not _valid_token_ids(output_ids) or type(stop_text) is not str or not stop_text:
        return StopOutcome(False, False, _emulation_ids(output_ids), "invalid_emulation_input")
    if type(include_stop_str_in_output) is not bool or not (
        type(min_tokens) is int and min_tokens >= 0
    ):
        return StopOutcome(False, False, _emulation_ids(output_ids), "invalid_emulation_input")
    stop_len = len(stop_text)
    texts: list[str] = [""]
    match: tuple[int, int, str] | None = None
    try:
        for step in range(1, len(output_ids) + 1):
            text = backend.decode(tuple(output_ids[:step]))
            if type(text) is not str:
                return StopOutcome(False, False, tuple(output_ids), "decode_unavailable")
            previous = texts[-1]
            texts.append(text)
            # A stop can complete through a same-length text
            # change (byte-fragment UTF-8 completion replaces the
            # replacement char), so search whenever the prefix
            # text changes, anchored at the first differing index
            # (wave 16, BH16-5) -- not only when it grows.
            if match is not None or step <= min_tokens or text == previous:
                continue
            first_diff = 0
            for left, right in zip(previous, text, strict=False):
                if left != right:
                    break
                first_diff += 1
            index = text.find(stop_text, max(0, first_diff - stop_len + 1))
            if index >= 0:
                stop_end = index + stop_len
                returned = text[:stop_end] if include_stop_str_in_output else text[:index]
                match = (step, stop_end, returned)
    except Exception:  # noqa: BLE001 -- emulation degrades, never fails the run
        return StopOutcome(False, False, tuple(output_ids), "decode_unavailable")
    if match is not None:
        step, stop_end, returned = match
        # Retained IDs run through the completing token: walk
        # back over steps that left the stop region unchanged
        # (offsets alone cannot express same-length completion).
        kept = step
        while (
            kept > 1
            and texts[kept - 1][:stop_end] == texts[step][:stop_end]
            and stop_text in texts[kept - 1][:stop_end]
        ):
            kept -= 1
        return StopOutcome(True, True, tuple(output_ids[:kept]), f"fired_at_step_{step}", returned)
    if min_tokens >= len(output_ids) and min_tokens > 0:
        return StopOutcome(True, False, tuple(output_ids), "gated_by_min_tokens")
    return StopOutcome(True, False, tuple(output_ids), "no_stop_within_cap")


def emulate_sglang_stop(
    backend: Backend,
    output_ids: tuple[int, ...],
    stop_text: str,
    *,
    no_stop_trim: bool = False,
) -> StopOutcome:
    """Replay the SGLang string stop check for one stop.

    Parameters
    ----------
    backend : Backend
        Backend supplying decoded output prefixes.
    output_ids : tuple[int, ...]
        Recorded continuation IDs in generation order.
    stop_text : str
        Nonempty string searched within the decoded text.
    no_stop_trim : bool, default False
        Retain the matched string in the returned text.

    Returns
    -------
    StopOutcome
        Availability, fired status and IDs through the first matching step.
        The returned text ends before the leftmost match by default and
        includes it when ``no_stop_trim`` is true.

    Notes
    -----
    The comparison caller handles several stop strings, ordering them by
    firing step and then by input-list position. The serving design records
    the pinned upstream source and the scope of EOS comparisons.
    """
    if not _valid_token_ids(output_ids) or type(stop_text) is not str or not stop_text:
        return StopOutcome(False, False, _emulation_ids(output_ids), "invalid_emulation_input")
    if type(no_stop_trim) is not bool:
        return StopOutcome(False, False, _emulation_ids(output_ids), "invalid_emulation_input")
    stop_len = len(stop_text)
    try:
        for step in range(1, len(output_ids) + 1):
            text = backend.decode(tuple(output_ids[:step]))
            if type(text) is not str:
                return StopOutcome(False, False, tuple(output_ids), "decode_unavailable")
            # Upstream searches the decoded output text for the stop string;
            # trim_matched_stop cuts at the leftmost occurrence.
            index = text.find(stop_text)
            if index == -1:
                continue
            stop_end = index + stop_len
            returned = text[:stop_end] if no_stop_trim else text[:index]
            return StopOutcome(
                True, True, tuple(output_ids[:step]), f"fired_at_step_{step}", returned
            )
    except Exception:  # noqa: BLE001 -- emulation degrades, never fails the run
        return StopOutcome(False, False, tuple(output_ids), "decode_unavailable")
    return StopOutcome(True, False, tuple(output_ids), "no_stop_within_cap")


def _eos_id_set(eos_id: int | Iterable[int] | None) -> frozenset[int] | None:
    """Normalize an EOS declaration to an id set; None when invalid.

    ``None`` (no declaration) yields the empty set. A single int is
    the legacy shape; a checkpoint may declare several EOS ids
    (config lists, BH17-28), and termination fires on any of them.
    """
    if eos_id is None:
        return frozenset()
    if isinstance(eos_id, int):
        return frozenset((eos_id,)) if type(eos_id) is int and eos_id >= 0 else None
    try:
        items = tuple(eos_id)
    except TypeError:
        return None
    if any(type(item) is not int or item < 0 for item in items):
        return None
    return frozenset(items)


def emulate_eos_stop(
    output_ids: tuple[int, ...], eos_id: int | Iterable[int] | None
) -> StopOutcome:
    """Replay termination at the first configured EOS token.

    Parameters
    ----------
    output_ids : tuple[int, ...]
        Recorded continuation IDs in generation order.
    eos_id : int, iterable of int, or None
        Nonnegative configured EOS token ID(s); termination fires
        on any declared id. ``None`` marks missing evidence.

    Returns
    -------
    StopOutcome
        Availability, fired status and retained IDs before the first EOS. All
        IDs are retained when an available replay reaches the cap.
    """
    # Validate the ids themselves (wave 16, BH16-45): a string
    # "12" used to iterate as ('1', '2') and a bool token fired
    # as EOS 1; a non-iterable raised TypeError.
    if not _valid_token_ids(output_ids):
        return StopOutcome(False, False, (), "invalid_emulation_input")
    ids = output_ids
    if eos_id is None:
        return StopOutcome(False, False, ids, "eos_id_unavailable")
    eos_ids = _eos_id_set(eos_id)
    if eos_ids is None:
        return StopOutcome(False, False, ids, "invalid_eos_id")
    if not eos_ids:
        return StopOutcome(False, False, ids, "eos_id_unavailable")
    for index, token in enumerate(ids):
        if token in eos_ids:
            return StopOutcome(True, True, ids[:index], f"fired_at_step_{index + 1}")
    return StopOutcome(True, False, ids, "no_stop_within_cap")


def _pin_hub_offline_env() -> None:
    """Force hub opt-outs and strip hub/provider credentials pre-import.

    BH25-15/BH26-12: loads are local + ``token=False``, but hub
    constants freeze at import; pinning first means a future hub-id
    regression cannot egress with an ambient credential/endpoint.
    Every parent-process transformers import site pins first
    (registry validation included). If hub constants are already
    frozen and do not prove offline + telemetry-off +
    implicit-token-off + default endpoint, fail closed -- the pin
    cannot be honoured retroactively (the vLLM arm's rule, now on
    the HF/doctor arm too). Provider namespaces are stripped whole
    (BH26-24); the operator's HOME and proxy configuration are
    left alone in-process, and no lab code calls ``get_token()``.
    """
    prefixes = (
        "ANTHROPIC_",
        "AZURE_",
        "GEMINI_",
        "HF_",
        "HUGGINGFACE_",
        "LITELLM_",
        "OPENAI_",
        "TRANSFORMERS_",
    )
    for name in list(os.environ):
        upper = name.upper()
        if upper.startswith(prefixes) or upper in {
            "DO_NOT_TRACK",
            "HUGGINGFACE_CO_STAGING",
            "SENTENCE_TRANSFORMERS_HOME",
        }:
            del os.environ[name]
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag
            "DO_NOT_TRACK": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "LITELLM_OFFLINE_MODE": "true",
            "LITELLM_TELEMETRY": "False",
        }
    )
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and not (
        getattr(constants, "HF_HUB_OFFLINE", None) is True
        and getattr(constants, "HF_HUB_DISABLE_TELEMETRY", None) is True
        and getattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", None) is True
        and getattr(constants, "ENDPOINT", None) == "https://huggingface.co"
    ):
        raise StackUnavailableError("stack_config_unpinned")


class TruncatedPromptBackend:
    """Drop trailing UTF-8 bytes from a rendered prompt before tokenization.

    The byte cut may land inside a tokenizer token. It must end at a UTF-8
    code-point boundary. The prompt-boundary sweep uses this wrapper.
    """

    def __init__(self, inner: Backend, drop_bytes: int) -> None:
        """Wrap a tokenizer with a UTF-8 tail truncation.

        Parameters
        ----------
        inner : Backend
            Backend owning encoding, decoding and generation.
        drop_bytes : int
            Positive number of trailing UTF-8 bytes to remove before encoding.

        Returns
        -------
        None
            Stores the wrapper policy and its distinct backend fingerprint.

        Raises
        ------
        ValueError
            The byte count is invalid or the backend fingerprint is missing.
        """
        if type(drop_bytes) is not int or drop_bytes < 1:
            raise InvalidInputError("drop_bytes must be a positive integer")
        inner_fingerprint = getattr(inner, "fingerprint", None)
        if type(inner_fingerprint) is not str:
            raise InvalidInputError("Backend fingerprint must be a string")
        self._inner = inner
        self._drop_bytes = drop_bytes
        self.fingerprint = f"{inner_fingerprint}+prompt-trunc-{drop_bytes}b"
        # Truncation only rewrites prompts; the stop-string byte mapping is a
        # pure tokenizer property, so it forwards unchanged.
        self.hf_stop_token_bytes = getattr(inner, "hf_stop_token_bytes", None)

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode after dropping the configured UTF-8 tail bytes.

        Parameters
        ----------
        text : str
            Complete rendered prompt before byte truncation.

        Returns
        -------
        tuple[int, ...]
            Wrapped tokenizer IDs for the truncated prompt, provided the cut ends
            at a code-point boundary.

        Raises
        ------
        ValueError
            The truncation boundary splits a UTF-8 code point.
        """
        mutated = truncate_text_tail(text, self._drop_bytes)
        if mutated is None:
            raise InvalidInputError("prompt_truncation_splits_codepoint")
        return self._inner.encode(mutated)

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode IDs using the wrapped tokenizer.

        Parameters
        ----------
        token_ids : tuple[int, ...]
            Token IDs in their recorded order.

        Returns
        -------
        str
            Decoded text from the wrapped backend, with its special-token policy.
        """
        return self._inner.decode(token_ids)

    def generate(
        self, input_ids: tuple[int, ...], *, max_new_tokens: int, seed: int, cancel: Event
    ) -> Generation:
        """Generate from the supplied prompt IDs.

        Parameters
        ----------
        input_ids : tuple[int, ...]
            Raw encoded prompt IDs supplied to the wrapped backend.
        max_new_tokens : int
            Maximum requested continuation length in tokens.
        seed : int
            Deterministic request seed forwarded to the wrapped backend.
        cancel : Event
            Request event forwarded for cooperative cancellation.

        Returns
        -------
        Generation
            Raw continuation and terminal status from the wrapped backend.
        """
        return self._inner.generate(
            input_ids, max_new_tokens=max_new_tokens, seed=seed, cancel=cancel
        )


class TokenTruncatedPromptBackend:
    """Wrap a backend, dropping whole trailing tokens from every prompt.

    ``encode(text)`` encodes with the inner backend and drops the last
    ``drop_tokens`` token ids, so the model sees a prompt truncated by
    whole tokens -- never a mangled re-encode of a mid-token cut. This
    is the token-depth counterpart of ``TruncatedPromptBackend`` (which
    drops trailing *bytes* and re-encodes); the two wrappers must never
    be confused, hence the distinct ``t`` fingerprint suffix.

    Defined on the BASE prompt encoding: the wrapper drops tokens from
    whatever ``inner.encode`` returns, so stacking it over a backend
    whose ``encode`` appends ids (``PrefillBackend`` appends prefill
    ids) would drop the appended ids first and leave the prompt
    intact -- a silent wrong measurement. Construction therefore
    refuses any wrapper chain containing a backend carrying a
    ``prefill_ids`` attribute, checked at every depth of the chain,
    not just the direct inner (a prefill backend nested behind
    another wrapper evaded the direct-only check). A backend
    whose ``generate`` rewrites ids (``TokenHealingBackend``) is a
    separate eligibility matter for the sweep caller: the wrapper
    measures whatever ids ``generate`` actually consumes, and the
    fingerprint chain (inner fingerprint + this suffix) keeps that
    visible. ``decode`` and ``generate`` pass through untouched.
    """

    def __init__(self, inner: Backend, drop_tokens: int) -> None:
        """Wrap a base tokenizer with trailing-token truncation.

        Parameters
        ----------
        inner : Backend
            Backend that encodes prompts without appended prefill IDs anywhere in
            its wrapper chain.
        drop_tokens : int
            Positive number of trailing token IDs to remove.

        Returns
        -------
        None
            Stores the wrapper policy and its distinct backend fingerprint.

        Raises
        ------
        ValueError
            The count or backend fingerprint is invalid, or a wrapped backend
            appends prefill IDs.
        """
        if type(drop_tokens) is not int or drop_tokens < 1:
            raise InvalidInputError("drop_tokens must be a positive integer")
        inner_fingerprint = getattr(inner, "fingerprint", None)
        if type(inner_fingerprint) is not str:
            raise InvalidInputError("Backend fingerprint must be a string")
        # Walk the whole wrapper chain: every shipped wrapper stores
        # its wrapped backend as ``_inner``, so a prefill backend
        # nested behind another wrapper (e.g. the byte truncator) is
        # reached here. Cycle-guarded: a pathological _inner loop
        # terminates instead of hanging construction.
        seen: set[int] = set()
        node: Any = inner
        while node is not None and id(node) not in seen:
            seen.add(id(node))
            if isinstance(getattr(node, "prefill_ids", None), tuple):
                raise InvalidInputError(
                    "TokenTruncatedPromptBackend must wrap the base backend, "
                    "not a prefill-wrapped encoding"
                )
            node = getattr(node, "_inner", None)
        self._inner = inner
        self._drop_tokens = drop_tokens
        self.fingerprint = f"{inner_fingerprint}+prompt-trunc-{drop_tokens}t"
        # Truncation only rewrites prompts; the stop-string byte mapping is a
        # pure tokenizer property, so it forwards unchanged.
        self.hf_stop_token_bytes = getattr(inner, "hf_stop_token_bytes", None)

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode the rendered prompt and remove trailing token IDs.

        Parameters
        ----------
        text : str
            Complete rendered prompt before token truncation.

        Returns
        -------
        tuple[int, ...]
            Raw token IDs after dropping the configured number of trailing IDs.
            The prompt must retain at least one ID.

        Raises
        ------
        ValueError
            The tokenizer output is not a tuple, or truncation would remove the
            entire prompt.
        """
        ids = self._inner.encode(text)
        # A3: a non-tuple inner encoding breaks the measurement
        # contract; truncating past a well-formed prompt's length
        # refuses the caller's drop count.
        if type(ids) is not tuple:
            raise ProtocolViolationError("prompt_token_truncation_beyond_length")
        if self._drop_tokens >= len(ids):
            raise InvalidInputError("prompt_token_truncation_beyond_length")
        return ids[: -self._drop_tokens]

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode IDs using the wrapped tokenizer.

        Parameters
        ----------
        token_ids : tuple[int, ...]
            Token IDs in their recorded order.

        Returns
        -------
        str
            Decoded text from the wrapped backend, with its special-token policy.
        """
        return self._inner.decode(token_ids)

    def generate(
        self, input_ids: tuple[int, ...], *, max_new_tokens: int, seed: int, cancel: Event
    ) -> Generation:
        """Generate from the supplied prompt IDs.

        Parameters
        ----------
        input_ids : tuple[int, ...]
            Raw encoded prompt IDs supplied to the wrapped backend.
        max_new_tokens : int
            Maximum requested continuation length in tokens.
        seed : int
            Deterministic request seed forwarded to the wrapped backend.
        cancel : Event
            Request event forwarded for cooperative cancellation.

        Returns
        -------
        Generation
            Raw continuation and terminal status from the wrapped backend.
        """
        return self._inner.generate(
            input_ids, max_new_tokens=max_new_tokens, seed=seed, cancel=cancel
        )


class TokenHealingBackend:
    """Request token healing before generation and count its outcomes.

    ``n_healed`` counts accepted healing results, including unchanged IDs.
    ``n_fallback`` counts prompts sent to generation with native IDs after
    an unavailable or invalid healing result. The backend fingerprint
    carries the ``+token-healing`` suffix.
    """

    def __init__(self, inner: Backend) -> None:
        """Wrap a backend with a token-healing operation.

        Parameters
        ----------
        inner : Backend
            Backend exposing ``heal_input_ids`` as well as encode, decode and
            generate.

        Returns
        -------
        None
            Creates the wrapper fingerprint and zeroed success and fallback
            counters.

        Raises
        ------
        ValueError
            The backend lacks a string fingerprint or a callable healing
            operation.
        """
        inner_fingerprint = getattr(inner, "fingerprint", None)
        if type(inner_fingerprint) is not str:
            raise InvalidInputError("Backend fingerprint must be a string")
        if not callable(getattr(inner, "heal_input_ids", None)):
            raise StackUnavailableError("Inner backend does not support token healing")
        self._inner = inner
        self.fingerprint = f"{inner_fingerprint}+token-healing"
        # Healing only rewrites prompts; the stop-string byte mapping is a
        # pure tokenizer property, so it forwards unchanged.
        self.hf_stop_token_bytes = getattr(inner, "hf_stop_token_bytes", None)
        self.n_healed = 0
        self.n_fallback = 0

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode a complete prompt with the wrapped tokenizer.

        Parameters
        ----------
        text : str
            Rendered prompt before any healing.

        Returns
        -------
        tuple[int, ...]
            Raw token IDs. Healing occurs later, during generation.
        """
        return self._inner.encode(text)

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode IDs using the wrapped tokenizer.

        Parameters
        ----------
        token_ids : tuple[int, ...]
            Token IDs in their recorded order.

        Returns
        -------
        str
            Decoded text from the wrapped backend, with its special-token policy.
        """
        return self._inner.decode(token_ids)

    def generate(
        self, input_ids: tuple[int, ...], *, max_new_tokens: int, seed: int, cancel: Event
    ) -> Generation:
        """Heal prompt IDs before using the wrapped generation operation.

        Parameters
        ----------
        input_ids : tuple[int, ...]
            Raw encoded prompt IDs supplied to the wrapped backend.
        max_new_tokens : int
            Maximum requested continuation length in tokens.
        seed : int
            Deterministic request seed forwarded to the wrapped backend.
        cancel : Event
            Request event forwarded for cooperative cancellation.

        Returns
        -------
        Generation
            Raw continuation with the healed prompt, or the native prompt after
            an unavailable or invalid healing result. Forward-cap exhaustion
            returns a terminal error.
        """
        heal = getattr(self._inner, "heal_input_ids", None)
        try:
            if not callable(heal):
                raise ProtocolViolationError("healing_unavailable")
            healed = heal(input_ids)
            # Enforce the heal_input_ids contract at the boundary: a
            # misbehaving healer must degrade to the native prompt, never
            # feed malformed ids into generation.
            if type(healed) is not tuple or not all(type(t) is int and t >= 0 for t in healed):
                raise ProtocolViolationError("healing_contract_violated")
        except _ForwardPositionCapExceeded:
            return Generation((), "error", FORWARD_POSITION_CAP_ERROR)
        except Exception:  # noqa: BLE001 -- healing failure degrades, not the run
            healed = input_ids
            self.n_fallback += 1
        else:
            self.n_healed += 1
        return self._inner.generate(healed, max_new_tokens=max_new_tokens, seed=seed, cancel=cancel)


class _ContextWindowError(Exception):
    """max_context exceeds the checkpoint's declared context window.

    Converted to a distinct fixed RuntimeError code (not collapsed into the
    generic init failure) so the operator learns the actionable cause:
    stock GPT-2 checkpoints declare n_positions=1024, below the CLI's
    default --max-context of 2048.
    """


class _MissingHfExtraError(Exception):
    """The ``hf`` extra (torch/transformers) is not installed.

    Converted to a distinct fixed RuntimeError code (not collapsed into the
    generic init failure) so the operator gets the actionable install hint
    instead of a dead-end message.
    """


_BATCH_FORWARD_BYTE_BUDGET = 1 << 33
"""Ceiling on one batched forward's estimated transient peak, in bytes.

The estimate (see :func:`_batch_peak_bytes`) covers the tensors a single
forward materializes. 8 GiB sits just above the batch-invariance audit's
default caller scale; the bound exists so an oversize batch degrades to
the labelled ``batch_size_exceeded`` refusal instead of an OOM kill,
which no Python exception handler could convert into the audit's
fail-closed payload. It is an estimate against a stated budget, not a
memory guarantee: weights are already resident and allocator behaviour
varies. See docs/BATCH_PATH_DESIGN.md.
"""


def _batch_peak_bytes(rows: int, length: int, vocab_size: int, heads: int) -> int:
    """Estimated peak transient bytes of one batched forward.

    ``length`` is the batch's final padded length (longest prompt +
    max_new_tokens): the last generation step is the largest, so sizing
    to it bounds every step. Terms: full-sequence fp32 logits
    ``rows * length * vocab``; eager attention scores
    ``rows * heads * length**2`` with a factor of two, because the
    matmul output and the softmax output are both live; the additive
    ``(rows, 1, length, length)`` fp32 mask held for the whole forward.
    Pure arithmetic -- no model, no torch.
    """
    return (
        4 * rows * length * vocab_size
        + 8 * rows * heads * length * length
        + 4 * rows * length * length
    )


def _batch_cache_bytes(config: Any, rows: int, length: int, heads: int) -> int:
    """Estimate the upper bound for a growing batch's cache allocations.

    Parameters
    ----------
    config
        Model configuration declaring layers, key/value heads and head width.
    rows
        Number of padded requests in the batch.
    length
        Maximum padded sequence width, including the continuation allowance.
    heads
        Attention head count when the configuration omits key/value heads.

    Returns
    -------
    int
        Byte allowance for resident and replacement key/value tensors.

    Raises
    ------
    RuntimeError
        If the configured dimensions cannot describe the supported cache.
    """
    layers = getattr(config, "num_hidden_layers", None)
    kv_heads = getattr(config, "num_key_value_heads", None)
    if kv_heads is None:
        kv_heads = heads
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        hidden_size = getattr(config, "hidden_size", None)
        if type(hidden_size) is not int or hidden_size % heads:
            raise RuntimeError("local_batch_failed")
        head_dim = hidden_size // heads
    if (
        type(layers) is not int
        or layers < 1
        or type(kv_heads) is not int
        or kv_heads < 1
        or type(head_dim) is not int
        or head_dim < 1
    ):
        raise RuntimeError("local_batch_failed")
    # Key and value tensors, at up to four bytes per value, can coexist
    # with their replacements while the dynamic cache grows.
    return 16 * rows * length * layers * kv_heads * head_dim


@dataclass(slots=True)
class _ForwardCount:
    """Count submitted tensors and forwards that returned on CPU."""

    submitted_calls: int = 0
    submitted_positions: int = 0
    returned_calls: int = 0
    returned_positions: int = 0


class _ForwardPositionCapExceeded(RuntimeError):
    """The pending request cannot fit its phase's remaining positions."""


@dataclass(slots=True)
class _ForwardPositionBudget:
    """Admission and submitted work under the adapter's request lock."""

    limit: int
    submitted_positions: int = 0
    refused_requests: int = 0

    def admit(self, positions: int) -> None:
        """Check the whole request while it owns the model lock."""
        if positions > self.limit - self.submitted_positions:
            self.refused_requests += 1
            raise _ForwardPositionCapExceeded(FORWARD_POSITION_CAP_ERROR)


def _forward_cache_keyword(model: Any) -> str:
    """Select a supported cache keyword from the loaded model's forward signature.

    Parameters
    ----------
    model
        Loaded Transformers causal-language model.

    Returns
    -------
    str
        Explicit keyword-capable cache spelling when declared; otherwise the
        historical past_key_values spelling. Generic or uninspectable
        signatures do not establish support for a renamed keyword.
    """
    try:
        parameters = inspect.signature(model.forward).parameters
    except (AttributeError, TypeError, ValueError):
        return "past_key_values"
    candidate = parameters.get("cache")
    if candidate is not None and candidate.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return "cache"
    return "past_key_values"


class LocalHFBackend:
    """Run greedy GPT-2 or Llama inference from a local safetensors checkpoint.

    By default, generation recomputes the full prefix at each step. The CPU
    cache option keeps key and value tensors within one request. EOS and format
    markers remain in the returned continuation IDs. Initialization hashes
    the model and tokenizer assets and verifies their identities after loading.
    Loading can advance global RNG state. Generation selects tokens by argmax.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str = "cpu",
        max_context: int = 2048,
        dtype: str = "float32",
        request_cache: bool = False,
    ) -> None:
        """Load a local checkpoint and verify its execution settings.

        Parameters
        ----------
        model_path
            Directory with a supported model configuration, safetensors
            weights, and a self-contained ``tokenizer.json``.
        device
            Explicit ``cpu`` or ``cuda``. CUDA selects device zero.
        max_context
            Maximum input length plus requested continuation length.
            It must fit the checkpoint's declared window and the lab limit.
        dtype
            Parameter precision, ``float32`` or ``bfloat16``.
        request_cache
            Enable request-local key and value caching for greedy CPU generation.
            The default recomputes the full prefix for each output step.

        Raises
        ------
        RuntimeError
            The configuration or assets are unsupported, the optional HF
            stack is unavailable, or loading cannot be verified.
        """
        self._lock = RLock()
        self._model = self._tokenizer = None
        self._forward_cache_keyword = "past_key_values"
        self._forward_work: dict[str, _ForwardCount] | None = None
        self._forward_budgets: dict[str, _ForwardPositionBudget] = {}
        self._active_forward_budget: _ForwardPositionBudget | None = None
        try:
            if type(max_context) is not int or not 1 <= max_context <= 32768:
                raise InvalidInputError("invalid_context_limit")
            if device not in ("cpu", "cuda"):
                raise InvalidInputError("invalid_explicit_device")
            if dtype not in ("float32", "bfloat16"):
                raise InvalidInputError("invalid_dtype")
            if type(request_cache) is not bool or (request_cache and device != "cpu"):
                raise InvalidInputError("invalid_request_cache")
            self._request_cache = request_cache
            effective_device = "cuda:0" if device == "cuda" else "cpu"
            root = _directory(model_path)
            model_names = _model_assets(root)
            # Hash the weight files once (the sha256 record for the report).
            # The cheap stat fingerprints below re-verify the assets are
            # unchanged after transformers reads them, without hashing
            # multi-gigabyte files a second time.
            model_records, model_prints = _manifest_with_fingerprints(root, model_names)
            # The tokenizer identity covers every declaration asset
            # that changes measurement (BH17-28/31): two checkpoints
            # differing only in declared specials or in a standalone
            # chat template must not share a fingerprint. A
            # symlinked declaration asset fails closed via _member.
            declaration_names = _tokenizer_declaration_names(root)
            tok_names = ("tokenizer.json", *declaration_names)
            tok_records, tok_prints = _manifest_with_fingerprints(root, tok_names)
            for record, fingerprint in _additional_chat_template_entries(root):
                tok_records.append(record)
                tok_prints[record["name"]] = fingerprint
            tok_names = (*tok_names, *(r["name"] for r in tok_records[len(tok_names) :]))
            before = {
                "model": model_records,
                "tokenizer": tok_records,
            }
            raw_config = _read_json(_member(root, "config.json"))
            declared_dtype = raw_config.get("dtype", raw_config.get("torch_dtype"))
            if type(declared_dtype) is not str:
                declared_dtype = None
            if raw_config.get("model_type") not in {"gpt2", "llama"}:
                raise StackUnavailableError("unsupported_model_type")
            if any(
                raw_config.get(key)
                for key in (
                    "auto_map",
                    "quantization_config",
                    "is_encoder_decoder",
                    "add_cross_attention",
                )
            ):
                raise StackUnavailableError("unsupported_model_configuration")
            _tokenizer_doc = _read_json(_member(root, "tokenizer.json"))
            token_model = _tokenizer_doc.get("model")
            if type(token_model) is not dict:
                raise StackUnavailableError("invalid_tokenizer")
            if token_model.get("dropout") not in (None, 0, 0.0):
                raise StackUnavailableError("stochastic_tokenizer_not_supported")

            _pin_hub_offline_env()
            try:
                import torch
                from transformers import (  # noqa: E402 -- deferred optional import
                    AutoConfig,
                    AutoModelForCausalLM,
                    PreTrainedTokenizerFast,
                )
            except ImportError:
                # The hf extra is not installed: fail with the actionable code,
                # not the generic initialization failure. Fixed vocabulary.
                raise _MissingHfExtraError from None

            self._torch = torch
            self._device = torch.device(effective_device)
            if self._device.type == "cuda" and not torch.cuda.is_available():
                raise StackUnavailableError("requested_device_unavailable")
            # downloading; trust_remote_code=False blocks custom model code.
            config = AutoConfig.from_pretrained(  # nosec B615 -- local_files_only, no remote code
                str(root), local_files_only=True, trust_remote_code=False, token=False
            )
            declared = (
                config.n_positions
                if config.model_type == "gpt2"
                else config.max_position_embeddings
            )
            if type(declared) is not int or not 1 <= max_context <= declared:
                raise _ContextWindowError(
                    f"max_context {max_context} exceeds declared window {declared}"
                )
            config.use_cache = False
            # _read_json capped this file at 128 MB, but HF re-reads it below;
            # enforce the same bound on the file HF will actually parse so a
            # swapped-in oversized tokenizer.json cannot exhaust memory.
            tokenizer_path = _member(root, "tokenizer.json")
            if tokenizer_path.stat().st_size > 128 * 1024 * 1024:
                raise StackUnavailableError("oversized_tokenizer_file")
            # transformers ships without type stubs (PreTrainedTokenizerFast
            # resolves to the untyped TokenizersBackend factory). Bind it
            # through a typed Callable so strict mode stays clean whether or
            # not transformers is installed (missing imports become Any).
            from .render_worker import declared_specials_from_docs

            def _declaration_doc(name: str) -> dict[str, Any] | None:
                candidate = root / name
                if not candidate.exists() and not candidate.is_symlink():
                    return None
                return _read_json(_member(root, name))

            _config_doc = _declaration_doc("tokenizer_config.json")
            # Serving skips special_tokens_map.json and
            # added_tokens.json entirely when the config carries
            # added_tokens_decoder (BH18-1, BH19-16). The added
            # document is resolved too so a malformed
            # added_tokens.json fails backend init closed instead
            # of only doctor; the roles result is unchanged by it.
            _decoder_declared = _config_doc is not None and "added_tokens_decoder" in _config_doc
            _map_doc = None if _decoder_declared else _declaration_doc("special_tokens_map.json")
            _added_doc = None if _decoder_declared else _declaration_doc("added_tokens.json")
            declared = declared_specials_from_docs(
                _config_doc, _map_doc, _added_doc, tokenizer_doc=_tokenizer_doc
            )
            # BH29-10/BH30-4/16: BH28-1's GPT2 undeclared-defaults
            # refusal was doctor/render only, so this construction
            # -- the measuring path behind CLI run/transfer, MCP
            # local_hf, surface-noise, and verify --determinism --
            # still measured checkpoints serving loads with
            # <|endoftext|> registered as bos/eos/unk while the
            # bare load here leaves the roles unset, and likewise
            # checkpoints declaring a non-allowlist tokenizer class
            # whose serving defaults diverge (or whose serving
            # load fails) and falsy non-string classes serving
            # TypeErrors on. Refuse those shapes at construction,
            # with the same code (wrapped in the fixed
            # initialization failure below, exactly as the BH25-17
            # mirror is).
            from .render_worker import refuse_undeclared_gpt2_default_roles

            refuse_undeclared_gpt2_default_roles(_config_doc, declared, raw_config)
            # BH25-17: this backend's model_type gate admits gpt2
            # without validate_tokenizer_class, so the GPT2 padding
            # refusal is mirrored here -- a non-null padding section
            # with no declared pad_token would make the bare load
            # invent a pad role serving GPT2 does not have.
            if (
                raw_config.get("model_type") == "gpt2"
                and _tokenizer_doc.get("padding") is not None
                and declared.roles.get("pad_token") is None
            ):
                raise StackUnavailableError("special_tokens_unplumbable")
            declared_roles = declared.roles
            from .render_worker import tokenizer_ctor_kwargs

            _factory: Callable[..., Any] = PreTrainedTokenizerFast
            tokenizer: Any = _factory(
                tokenizer_file=str(tokenizer_path),
                clean_up_tokenization_spaces=False,
                **tokenizer_ctor_kwargs(declared),
            )
            # transformers ships without type stubs; keep the untyped boundary
            # explicit so mypy does not have to infer through it.
            pretrained: Any = AutoModelForCausalLM.from_pretrained(  # nosec B615 -- local only
                str(root),
                config=config,
                local_files_only=True,
                trust_remote_code=False,
                token=False,
                use_safetensors=True,
                weights_only=True,
                dtype=torch.float32 if dtype == "float32" else torch.bfloat16,
                device_map=None,
                attn_implementation="eager",
                output_loading_info=True,
            )
            model: Any
            loading: Any
            model, loading = pretrained
            if any(
                loading.get(key)
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise StackUnavailableError("checkpoint_loading_mismatch")
            # The identity records the verified dtype, never the requested
            # one and never the config's claim (after a bf16 load the config
            # object still reports float32). Parameters only: buffers such
            # as rotary inv_freq stay fp32 by design in HF Llama.
            wanted_dtype = torch.float32 if dtype == "float32" else torch.bfloat16
            if {p.dtype for p in model.parameters()} != {wanted_dtype}:
                raise StackUnavailableError("dtype_verification_failed")
            model.eval()
            model.requires_grad_(False)
            model.to(self._device)
            vocab_size = model.get_input_embeddings().num_embeddings
            tokenizer_ids = frozenset(tokenizer.get_vocab().values())
            if not tokenizer_ids or any(
                type(t) is not int or not 0 <= t < vocab_size for t in tokenizer_ids
            ):
                raise StackUnavailableError("tokenizer_model_vocabulary_mismatch")
            _verify_manifest_fingerprints(root, model_names, model_prints)
            _verify_manifest_fingerprints(root, tok_names, tok_prints)
            identity = {
                "adapter": "local-hf-greedy-v1",
                "assets": before,
                "versions": {
                    p: version(p) for p in ("torch", "transformers", "tokenizers", "safetensors")
                },
                "device": effective_device,
                "dtype": dtype,
                "attention": "eager",
                "context_limit": max_context,
                "seed_used_for_selection": False,
                "tokenizer_policy": "raw-tokenizer-json-no-added-specials",
                "generation_policy": (
                    "greedy-request-cache-no-stops"
                    if request_cache
                    else "greedy-full-prefix-no-stops-no-cache"
                ),
            }
            payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
            self.fingerprint = "sha256:" + sha256(payload).hexdigest()
            self.dtype = dtype
            self.declared_dtype = declared_dtype
            self.seed_used_for_selection = False
            # EOS resolution unions every declaration surface
            # (BH17-28): the tokenizer role, config.json and
            # generation_config.json id declarations (scalar or
            # list), and the declared eos string mapped through
            # vocabulary membership. The pre-fix scalar-config-only
            # fallback read a multi-EOS checkpoint as having no EOS
            # at all, so eos-without-boundary failures classified
            # as no-boundary. Ids are bounded to the model vocab:
            # an id the model cannot emit is inert for taxonomy.
            vocab = tokenizer.get_vocab()
            eos_found: set[int] = set()

            def _collect_eos(raw: Any) -> None:
                values = raw if type(raw) is list else [raw]
                for value in values:
                    if type(value) is int and 0 <= value < vocab_size:
                        eos_found.add(value)

            tokenizer_eos = tokenizer.eos_token_id
            _collect_eos(tokenizer_eos)
            _collect_eos(raw_config.get("eos_token_id"))
            generation_path = root / "generation_config.json"
            if generation_path.exists() or generation_path.is_symlink():
                # Present-but-invalid fails init closed (the outer
                # handler maps it to the fixed initialization code).
                generation_doc = _read_json(_member(root, "generation_config.json"))
                _collect_eos(generation_doc.get("eos_token_id"))
            declared_eos = declared_roles.get("eos_token")
            if type(declared_eos) is str and declared_eos:
                # Vocabulary membership, not convert_tokens_to_ids:
                # the latter reports the unk id for absent tokens.
                # No registration: this backend's policy is
                # raw-tokenizer-json-no-added-specials, and an
                # absent-from-vocab EOS cannot be emitted anyway.
                mapped = vocab.get(declared_eos) if type(vocab) is dict else None
                if type(mapped) is int and 0 <= mapped < vocab_size:
                    eos_found.add(mapped)
            # BH21-5/C21-4: declared attributes change encode even
            # under the raw-tokenizer policy (split_special_tokens
            # governs special matching inside encode itself).
            tokenizer.split_special_tokens = declared.split_special_tokens
            from .render_worker import install_add_special_post_processor

            install_add_special_post_processor(tokenizer, declared)
            tokenizer.padding_side = declared.padding_side
            tokenizer.truncation_side = declared.truncation_side
            if declared.model_max_length is not None:
                tokenizer.model_max_length = declared.model_max_length
            tokenizer.add_prefix_space = declared.add_prefix_space
            self.eos_token_ids: tuple[int, ...] = tuple(sorted(eos_found))
            self.eos_token_id: int | None = (
                tokenizer_eos
                if type(tokenizer_eos) is int and 0 <= tokenizer_eos < vocab_size
                else (self.eos_token_ids[0] if self.eos_token_ids else None)
            )
            self.eos_from_model_config = (
                not (type(tokenizer_eos) is int and 0 <= tokenizer_eos < vocab_size)
                and self.eos_token_id is not None
            )
            self._context_limit, self._vocab_size = max_context, vocab_size
            self._tokenizer_ids, self._tokenizer, self._model = tokenizer_ids, tokenizer, model
            self._forward_cache_keyword = _forward_cache_keyword(model)
            # Byte-space stop-string matching is optional diagnostics: if the
            # mode cannot be determined the HF emulation falls back to the
            # classic string path, so a mapper failure must never fail init.
            self.hf_stop_token_bytes: Callable[[int], bytes | None] | None
            try:
                self.hf_stop_token_bytes = _hf_byte_token_mapper(tokenizer)
            except Exception:  # noqa: BLE001 -- byte path is optional diagnostics
                self.hf_stop_token_bytes = None
        except _ContextWindowError:
            self._model = self._tokenizer = None
            raise RuntimeError("local_context_limit_exceeds_declared_window") from None
        except _MissingHfExtraError:
            self._model = self._tokenizer = None
            raise RuntimeError("local_hf_extra_not_installed") from None
        except Exception:  # noqa: BLE001 -- init must fail closed on any dependency error
            self._model = self._tokenizer = None
            raise RuntimeError("local_backend_initialization_failed") from None
        except BaseException as exc:  # noqa: BLE001 -- BH24-7 panic boundary
            # The Rust tokenizer loader's PanicException is a
            # BaseException and escaped the handler above as a raw
            # traceback; it earns the same fixed code. Operator
            # interrupts pass through.
            self._model = self._tokenizer = None
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise RuntimeError("local_backend_initialization_failed") from None

    def close(self) -> None:
        """Release the model and tokenizer after admitted work finishes.

        Repeated calls are safe. Pending requests check that the components
        are loaded once they obtain the same lock used here.
        """
        with self._lock:
            self._model = None
            self._tokenizer = None
            torch = getattr(self, "_torch", None)
            device = getattr(self, "_device", None)
            if torch is not None and device is not None and device.type == "cuda":
                # Cache release is best-effort.
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()

    def _request_lock(self) -> RLock:
        """Return the admission lock or raise the uninitialized-adapter error."""
        try:
            return self._lock
        except AttributeError:
            raise RuntimeError("local_backend_not_initialized") from None

    def _ready(self) -> tuple[Any, Any]:
        """Return the loaded components or raise ``local_backend_not_initialized``."""
        tokenizer, model = self._tokenizer, self._model
        if tokenizer is None or model is None:
            raise RuntimeError("local_backend_not_initialized")
        return tokenizer, model

    @contextlib.contextmanager
    def _generation_components(self, cancel: Event) -> Iterator[tuple[Any, Any] | None]:
        """Admit a generation request under the backend lock.

        Parameters
        ----------
        cancel
            Stop event polled while waiting for admission.

        Yields
        ------
        tuple[Any, Any] | None
            Loaded tokenizer and model protected by the lock until the caller
            exits the context. None signifies cancellation before admission.
        """
        while not cancel.is_set():
            lock = self._request_lock()
            if lock.acquire(timeout=0.05):
                try:
                    yield None if cancel.is_set() else self._ready()
                finally:
                    lock.release()
                return
        yield None

    def enable_forward_work(self) -> None:
        """Start CPU forward accounting, preserving any existing counters.

        Raises
        ------
        ValueError
            This backend uses a device other than CPU.
        """
        if self._device.type != "cpu":
            raise StackUnavailableError("forward_work_requires_cpu")
        with self._lock:
            if self._forward_work is None:
                self._forward_work = {}

    def forward_work_snapshot(self) -> dict[str, dict[str, int]]:
        """Read a consistent copy of the CPU forward-work counters.

        Returns
        -------
        dict[str, dict[str, int]]
            Submitted and returned call and position counts by operation. An
            inactive accumulator or one with no recorded work yields an empty mapping.
        """
        with self._lock:
            return {kind: asdict(count) for kind, count in (self._forward_work or {}).items()}

    def configure_forward_position_caps(self, caps: Mapping[str, int]) -> None:
        """Enable forward accounting and install the CPU invocation's caps.

        Parameters
        ----------
        caps
            Nonempty mapping from ``search``, ``held_out``, or ``diagnostics``
            to nonnegative forward-position limits. Search starts active.

        Raises
        ------
        ValueError
            The mapping is invalid, the backend uses another device, or caps
            are already installed.
        """
        if (
            not isinstance(caps, Mapping)
            or not caps
            or any(
                phase not in FORWARD_PHASES or type(limit) is not int or limit < 0
                for phase, limit in caps.items()
            )
        ):
            raise InvalidInputError("invalid_forward_position_caps")
        self.enable_forward_work()
        with self._lock:
            if self._forward_budgets:
                raise InternalInvariantError("forward_position_caps_already_configured")
            self._forward_budgets = {
                phase: _ForwardPositionBudget(limit) for phase, limit in caps.items()
            }
            self._active_forward_budget = self._forward_budgets.get("search")

    def select_forward_phase(self, phase: str) -> None:
        """Switch to the existing allowance for ``phase``.

        Parameters
        ----------
        phase
            One of ``search``, ``held_out``, or ``diagnostics``. A phase with
            no configured allowance can submit uncapped work.

        Raises
        ------
        ValueError
            ``phase`` is unknown.
        """
        # Type-gate before membership (wave 16, BH16-44): an
        # unhashable phase raised TypeError outside the fixed
        # vocabulary.
        if type(phase) is not str or phase not in FORWARD_PHASES:
            raise InvalidInputError("invalid_forward_phase")
        with self._lock:
            self._active_forward_budget = self._forward_budgets.get(phase)

    def forward_position_caps_snapshot(self) -> dict[str, dict[str, int]]:
        """Read a consistent copy of the configured CPU phase allowances.

        Returns
        -------
        dict[str, dict[str, int]]
            The limit, submitted positions, and refused requests for each capped
            phase. Uncapped phases have no entry.
        """
        with self._lock:
            return {phase: asdict(budget) for phase, budget in self._forward_budgets.items()}

    def _admit_generation(self, rows: int, width: int, cap: int, *, use_cache: bool) -> None:
        """Check a whole request against the active phase's position allowance.

        Parameters
        ----------
        rows
            Number of rows submitted together.
        width
            Padded prompt width in positions per row.
        cap
            Maximum number of output steps.
        use_cache
            Whether each step after prefill submits one new position per row.

        Raises
        ------
        _ForwardPositionCapExceeded
            If the whole request cannot fit. Admission checks the allowance
            under the model lock. The ledger charges only submitted positions.
        """
        budget: _ForwardPositionBudget | None = getattr(self, "_active_forward_budget", None)
        if budget is not None:
            row_positions = width + cap - 1 if use_cache else width * cap + cap * (cap - 1) // 2
            budget.admit(rows * row_positions)

    def _forward_model(
        self,
        model: Any,
        sequence: _TorchTensor,
        mask: _TorchTensor,
        *,
        kind: str,
        position_ids: _TorchTensor | None = None,
        past_key_values: Any = None,
        use_cache: bool = False,
    ) -> Any:
        """Submit one model forward while holding the request's backend lock.

        Parameters
        ----------
        model
            Loaded local causal-language model.
        sequence
            Token IDs for the input positions in this forward.
        mask
            Attention mask spanning any cached history and the new positions.
        kind
            Accounting category for submitted and returned work.
        position_ids
            Optional position indices for the submitted tokens.
        past_key_values
            Prior cache from the same request, or None for the first forward.
        use_cache
            Ask the model to produce reusable key and value tensors.

        Returns
        -------
        Any
            Model output carrying logits and the cache when requested.
            Backend exceptions propagate to the caller's error boundary.
        """
        extra: dict[str, Any] = {
            getattr(self, "_forward_cache_keyword", "past_key_values"): past_key_values
        }
        if position_ids is not None:
            extra["position_ids"] = position_ids
        count = None
        width = 0
        work: dict[str, _ForwardCount] | None = getattr(self, "_forward_work", None)
        if work is not None:
            width = sequence.numel()
            budget = self._active_forward_budget
            if budget is not None:
                budget.admit(width)
                budget.submitted_positions += width
            count = work.get(kind)
            if count is None:
                count = work[kind] = _ForwardCount()
            count.submitted_calls += 1
            count.submitted_positions += width
        result = model(
            input_ids=sequence,
            attention_mask=mask,
            use_cache=use_cache,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            **extra,
        )
        if count is not None:
            count.returned_calls += 1
            count.returned_positions += width
        return result

    def _cache_from_output(self, result: Any) -> Any:
        """Read the output cache field corresponding to the admitted forward spelling.

        The input keyword and the output field are separate
        spellings: a model may accept the renamed ``cache=``
        input while its output object still exposes the
        historical ``past_key_values`` field. When the selected
        spelling is absent from the output, fall back to the
        historical field; a present-but-None selected field
        still means the model returned no cache.
        """
        keyword = getattr(self, "_forward_cache_keyword", "past_key_values")
        missing = object()
        value = getattr(result, keyword, missing)
        if value is missing:
            return getattr(result, "past_key_values", None)
        return value

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode text using the checkpoint's tokenizer.

        Parameters
        ----------
        text
            Exact prompt text, including any caller-supplied framing.

        Returns
        -------
        tuple[int, ...]
            Unpadded IDs with no automatic special-token insertion.

        Raises
        ------
        ValueError
            ``text`` is not a string.
        RuntimeError
            The backend is closed or the tokenizer cannot produce valid IDs.
        """
        if type(text) is not str:
            raise InvalidInputError("invalid_text")
        with self._request_lock():
            tokenizer, _ = self._ready()
            try:
                values = tuple(
                    tokenizer.encode(
                        text, add_special_tokens=False, truncation=False, padding=False
                    )
                )
                if not _ids_valid(values, self._vocab_size):
                    raise ProtocolViolationError("invalid_encoded_ids")
                return values
            except Exception:  # noqa: BLE001 -- sanitization boundary, see pyproject
                raise RuntimeError("local_encode_failed") from None

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode IDs with the checkpoint's tokenizer.

        Parameters
        ----------
        token_ids
            Ordered tuple of IDs present in the tokenizer's vocabulary.

        Returns
        -------
        str
            Decoded text retaining special tokens and tokenizer whitespace.

        Raises
        ------
        ValueError
            The ID tuple is invalid or contains IDs outside the vocabulary.
        RuntimeError
            The backend is closed or the tokenizer cannot decode the IDs.
        """
        if not _ids_valid(token_ids, self._vocab_size) or any(
            t not in self._tokenizer_ids for t in token_ids
        ):
            raise InvalidInputError("invalid_decode_ids")
        with self._request_lock():
            tokenizer, _ = self._ready()
            try:
                text: str = tokenizer.decode(
                    list(token_ids),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                return text
            except Exception:  # noqa: BLE001 -- sanitization boundary, see pyproject
                raise RuntimeError("local_decode_failed") from None

    @property
    def vocab_size(self) -> int:
        """Expose the loaded model's vocabulary bound.

        Returns
        -------
        int
            Vocabulary size, the exclusive upper bound on valid model token IDs.
        """
        size: int = self._vocab_size
        return size

    def heal_input_ids(self, input_ids: tuple[int, ...]) -> tuple[int, ...]:
        """Re-encode a prompt and apply the documented HF-style tail biases.

        Parameters
        ----------
        input_ids
            Nonempty raw prompt IDs inside the model vocabulary.

        Returns
        -------
        tuple[int, ...]
            Re-encoded IDs, with a replacement tail when the vocabulary
            supplies multiple extensions. The scoring forward adds 10 to
            each extension's logit and 1 more to the original tail's logit.

        Raises
        ------
        ValueError, RuntimeError
            The prompt is invalid or healing cannot finish. The wrapper can
            fall back to the original IDs and record the fallback.

        See Also
        --------
        model_protocol_lab.healing.heal_prompt_ids
            Pure adaptation of the upstream token-healing algorithm.
        """
        from .healing import heal_prompt_ids

        if not _ids_valid(input_ids, self._vocab_size) or not input_ids:
            raise InvalidInputError("invalid_input_ids")
        with self._request_lock():
            tokenizer, model = self._ready()
            torch = self._torch
            try:
                vocab = dict(tokenizer.get_vocab())
            except Exception as exc:  # noqa: BLE001 -- tokenizer introspection
                raise RuntimeError("local_heal_failed") from exc
            space_token_text: str | None = None
            try:
                space_id = tokenizer.convert_tokens_to_ids(" ")
                if type(space_id) is int:
                    texts = tokenizer.convert_ids_to_tokens([space_id])
                    if texts and type(texts[0]) is str:
                        space_token_text = texts[0]
            except Exception:  # noqa: BLE001 -- optional whitespace trick
                space_token_text = None

            def _decode_prompt(ids: tuple[int, ...]) -> str:
                # Skip-specials is False (deliberate adaptation, see healing):
                # the lab's prompts are exact id sequences that must round-trip.
                """Return the decode prompt."""
                text: str = tokenizer.decode(
                    list(ids),
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                return text

            def _decode_token(token_id: int) -> str:
                """Return the decode token."""
                text: str = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
                return text

            def _reencode(text: str) -> tuple[int, ...]:
                """Return the reencode."""
                values = tuple(
                    tokenizer.encode(
                        text, add_special_tokens=False, truncation=False, padding=False
                    )
                )
                if not _ids_valid(values, self._vocab_size):
                    raise ProtocolViolationError("invalid_healed_ids")
                return values

            def _biased_argmax(trimmed: tuple[int, ...], biases: dict[int, float]) -> int:
                """Return the biased argmax."""
                if len(trimmed) > self._context_limit:
                    raise BudgetRefusalError("heal_context_limit_exceeded")
                with torch.inference_mode():
                    sequence = torch.tensor([trimmed], dtype=torch.long, device=self._device)
                    result = self._forward_model(
                        model, sequence, torch.ones_like(sequence), kind="healing"
                    )
                    logits = result.logits[0, -1, :]
                    if (
                        logits.ndim != 1
                        or logits.numel() != self._vocab_size
                        or not bool(torch.isfinite(logits).all().item())
                    ):
                        raise RuntimeError("local_heal_failed")
                    for token_id, bias in biases.items():
                        if type(token_id) is int and 0 <= token_id < self._vocab_size:
                            logits[token_id] = logits[token_id] + bias
                    return int(torch.argmax(logits).item())

            try:
                return heal_prompt_ids(
                    input_ids,
                    decode_prompt=_decode_prompt,
                    decode_token=_decode_token,
                    reencode=_reencode,
                    vocab=vocab,
                    space_token_text=space_token_text,
                    biased_argmax=_biased_argmax,
                )
            except (ValueError, RuntimeError):
                raise
            except Exception as exc:  # noqa: BLE001 -- healing must fail closed
                raise RuntimeError("local_heal_failed") from exc

    def forward_logits(self, input_ids: tuple[int, ...]) -> torch.Tensor:
        """Run one full-sequence forward for teacher-forced scoring.

        Parameters
        ----------
        input_ids
            Nonempty prompt and target IDs within the configured context.

        Returns
        -------
        torch.Tensor
            Detached, contiguous float32 CPU logits of shape ``(T, vocab)``.
            Row ``i`` predicts the token following input position ``i``.

        Raises
        ------
        ValueError
            The sequence is invalid or exceeds the context limit.
        RuntimeError
            The backend is closed, the active cap refuses the forward, or the
            model cannot return valid logits.
        """
        if not _ids_valid(input_ids, self._vocab_size) or not input_ids:
            raise InvalidInputError("invalid_input_ids")
        if len(input_ids) > self._context_limit:
            raise BudgetRefusalError("context_limit_exceeded")
        torch = self._torch
        with self._request_lock():
            _, model = self._ready()
            try:
                with torch.inference_mode():
                    sequence = torch.tensor([input_ids], dtype=torch.long, device=self._device)
                    result = self._forward_model(
                        model, sequence, torch.ones_like(sequence), kind="scoring"
                    )
                    logits: _TorchTensor = result.logits[0]
                    if (
                        logits.ndim != 2
                        or logits.shape[0] != len(input_ids)
                        or logits.shape[1] != self._vocab_size
                        or not bool(torch.isfinite(logits).all().item())
                    ):
                        raise RuntimeError("local_forward_failed")
                    output: _TorchTensor = (
                        logits.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    )
                    return output
            except _ForwardPositionCapExceeded:
                raise
            except Exception:  # noqa: BLE001 -- inference errors become fixed codes
                raise RuntimeError("local_forward_failed") from None

    def generate(
        self, input_ids: tuple[int, ...], *, max_new_tokens: int, seed: int, cancel: Event
    ) -> Generation:
        """Generate a greedy continuation using the configured cache policy.

        Parameters
        ----------
        input_ids
            Nonempty tuple of valid prompt IDs.
        max_new_tokens
            Output length from 1 to 4,096. Input and output must fit the context.
        seed
            Unsigned 64-bit request seed validated for the backend contract.
        cancel
            Cooperative stop event checked before dispatch and between forwards.

        Returns
        -------
        Generation
            Greedy output IDs and status. A refused cap reports
            ``forward_position_cap_exceeded`` before the first forward.
            Cancellation and forward errors preserve IDs already accepted.

        Raises
        ------
        RuntimeError
            The backend closed before a valid request could be admitted.
        """
        if not _ids_valid(input_ids, self._vocab_size) or not input_ids:
            return Generation((), "error", "invalid_or_empty_input")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
            return Generation((), "error", "invalid_output_cap")
        if type(seed) is not int or not 0 <= seed < 2**64:
            return Generation((), "error", "invalid_seed")
        if not isinstance(cancel, Event):
            return Generation((), "error", "invalid_cancellation_event")
        if cancel.is_set():
            return Generation((), "cancelled")
        if len(input_ids) + max_new_tokens > self._context_limit:
            return Generation((), "error", "context_limit_exceeded")
        output: list[int] = []
        sequence = mask = result = logits = cache = None
        torch = self._torch
        use_cache: bool = getattr(self, "_request_cache", False)
        continuation_kind = "decode" if use_cache else "context_rebuild"
        width = len(input_ids)
        with self._generation_components(cancel) as components:
            if components is None:
                return Generation((), "cancelled")
            _, model = components
            try:
                self._admit_generation(1, width, max_new_tokens, use_cache=use_cache)
                with torch.inference_mode():
                    sequence = torch.tensor([input_ids], dtype=torch.long, device=self._device)
                    for step in range(max_new_tokens):
                        if cancel.is_set():
                            return Generation(tuple(output), "cancelled")
                        mask = (
                            torch.ones((1, width + step), dtype=sequence.dtype, device=self._device)
                            if use_cache
                            else torch.ones_like(sequence)
                        )
                        result = self._forward_model(
                            model,
                            sequence,
                            mask,
                            kind="prefill" if step == 0 else continuation_kind,
                            past_key_values=cache,
                            use_cache=use_cache,
                        )
                        logits = result.logits[0, -1, :]
                        if (
                            logits.ndim != 1
                            or logits.numel() != self._vocab_size
                            or not bool(torch.isfinite(logits).all().item())
                        ):
                            return Generation(tuple(output), "error", "invalid_next_token_logits")
                        token = int(torch.argmax(logits).item())
                        if cancel.is_set():
                            return Generation(tuple(output), "cancelled")
                        if use_cache:
                            cache = self._cache_from_output(result)
                            if cache is None:
                                return Generation(tuple(output), "error", "local_inference_failed")
                        output.append(token)
                        result = logits = None
                        if step + 1 < max_new_tokens:
                            column = torch.tensor([[token]], dtype=torch.long, device=self._device)
                            sequence = column if use_cache else torch.cat((sequence, column), dim=1)
                return Generation(tuple(output), "cancelled" if cancel.is_set() else "limit")
            except _ForwardPositionCapExceeded:
                return Generation(tuple(output), "error", FORWARD_POSITION_CAP_ERROR)
            except Exception:  # noqa: BLE001 -- inference errors become fixed codes
                return Generation(tuple(output), "error", "local_inference_failed")
            finally:
                sequence = mask = result = logits = cache = None
                output.clear()

    def generate_batch(
        self,
        prompts: tuple[tuple[int, ...], ...],
        *,
        max_new_tokens: int,
        seed: int,
        cancel: Event,
    ) -> tuple[tuple[int, ...], ...]:
        """Greedy-generate a left-padded batch with one forward per output step.

        Parameters
        ----------
        prompts
            Ordered tuple of nonempty raw prompt-ID tuples.
        max_new_tokens
            Output length from 1 to 4,096, fitting every row's context.
        seed
            Unsigned 64-bit request seed validated for the backend contract.
        cancel
            Cooperative stop event shared across the batch.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            Complete continuations in prompt order. Each has exactly
            ``max_new_tokens`` IDs. An empty prompt batch returns an empty tuple.

        Raises
        ------
        ValueError
            Arguments are invalid or the estimated forward peak exceeds the byte
            budget. The ``batch_size_exceeded`` error precedes model dispatch.
        RuntimeError
            The backend is closed, the active cap refuses the batch, or its
            execution fails or is cancelled. The error carries no partial rows.
        """
        if type(prompts) is not tuple or any(
            not _ids_valid(prompt, self._vocab_size) or not prompt for prompt in prompts
        ):
            raise InvalidInputError("invalid_input_ids")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
            raise BudgetRefusalError("invalid_output_cap")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise InvalidInputError("invalid_seed")
        if not isinstance(cancel, Event):
            raise InvalidInputError("invalid_cancellation_event")
        if cancel.is_set():
            raise RuntimeError("local_batch_cancelled")
        if any(len(prompt) + max_new_tokens > self._context_limit for prompt in prompts):
            raise BudgetRefusalError("context_limit_exceeded")
        with self._generation_components(cancel) as components:
            if components is None:
                raise RuntimeError("local_batch_cancelled")
            _, model = components
            if not prompts:
                return ()
            config = model.config
            heads = getattr(config, "num_attention_heads", None)
            if type(heads) is not int or heads < 1:
                heads = getattr(config, "n_head", None)
            if type(heads) is not int or heads < 1:
                raise RuntimeError("local_batch_failed")
            longest = max(len(prompt) for prompt in prompts)
            rows = len(prompts)
            length = longest + max_new_tokens
            use_cache: bool = getattr(self, "_request_cache", False)
            continuation_kind = "batch_decode" if use_cache else "batch_context_rebuild"
            peak = _batch_peak_bytes(rows, length, self._vocab_size, heads)
            if use_cache:
                peak += _batch_cache_bytes(config, rows, length, heads)
            if peak > _BATCH_FORWARD_BYTE_BUDGET:
                raise BudgetRefusalError("batch_size_exceeded")
            torch = self._torch
            outputs: list[list[int]] = [[] for _ in prompts]
            self._admit_generation(rows, longest, max_new_tokens, use_cache=use_cache)
            cancelled = False
            failed = False
            sequence = mask = result = logits = cache = None
            try:
                with torch.inference_mode():
                    sequence = torch.tensor(
                        [[0] * (longest - len(prompt)) + list(prompt) for prompt in prompts],
                        dtype=torch.long,
                        device=self._device,
                    )
                    mask = torch.zeros_like(sequence)
                    for row, prompt in enumerate(prompts):
                        mask[row, longest - len(prompt) :] = 1
                    for step in range(max_new_tokens):
                        if cancel.is_set():
                            cancelled = True
                            break
                        # Position ids are recomputed from the current
                        # mask at every step: generated columns extend
                        # the mask, and each row's next position is its
                        # own count of real tokens, as in its solo run.
                        positions = (mask.cumsum(-1) - 1).clamp(min=0)
                        if use_cache:
                            positions = positions[:, -sequence.shape[-1] :]
                        result = self._forward_model(
                            model,
                            sequence,
                            mask,
                            kind="batch_prefill" if step == 0 else continuation_kind,
                            position_ids=positions,
                            past_key_values=cache,
                            use_cache=use_cache,
                        )
                        logits = result.logits[:, -1, :]
                        if (
                            logits.ndim != 2
                            or logits.shape[0] != rows
                            or logits.shape[1] != self._vocab_size
                            or not bool(torch.isfinite(logits).all().item())
                        ):
                            failed = True
                            break
                        tokens = [int(torch.argmax(row).item()) for row in logits]
                        if use_cache:
                            cache = self._cache_from_output(result)
                            if cache is None:
                                failed = True
                                break
                        # Drop the step's tensors before anything else
                        # can retain them: a kept slice would pin every
                        # step's full logits tensor for the whole call.
                        result = logits = None
                        if cancel.is_set():
                            cancelled = True
                            break
                        for row, token in enumerate(tokens):
                            outputs[row].append(token)
                        if step + 1 < max_new_tokens:
                            column = torch.tensor(
                                [[token] for token in tokens],
                                dtype=torch.long,
                                device=self._device,
                            )
                            sequence = column if use_cache else torch.cat((sequence, column), dim=1)
                            mask = torch.cat(
                                (
                                    mask,
                                    torch.ones((rows, 1), dtype=mask.dtype, device=self._device),
                                ),
                                dim=1,
                            )
            except _ForwardPositionCapExceeded:
                raise
            except Exception:  # noqa: BLE001 -- inference errors become the fixed code below
                failed = True
            finally:
                sequence = mask = result = logits = cache = None
            if cancelled:
                raise RuntimeError("local_batch_cancelled")
            if failed:
                raise RuntimeError("local_batch_failed")
            return tuple(tuple(row) for row in outputs)
