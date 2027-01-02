"""Owned worker process for checkpoint-controlled chat-template renders.

A checkpoint's Jinja ``chat_template`` is attacker-influenced code: a
legal template can burn CPU in a loop or materialize gigabytes of
output. Rendering it in the CLI's own process (the pre-W4 design)
contained those failure modes with a SIGALRM watchdog and a transient
address-space cap — two guards that degrade *silently* exactly where
containment matters most: the watchdog cannot arm off the main thread
or on Windows, and without ``resource``/``/proc`` the cap cannot
install, so the render ran unbounded in the host process (RR-10).

This module is the replacement boundary. :class:`RenderSession` (the
parent side, used by :mod:`model_protocol_lab.doctor`) spawns one
worker per doctor-section invocation — ``python -m
model_protocol_lab.render_worker`` on the parent's own interpreter, so
the transformers/jinja2 versions are the parent's by construction and
are cross-checked at the init handshake. The worker constructs the
checkpoint tokenizer, then serves render/encode requests over a
length-prefixed JSON frame protocol on its stdio. Containment is
structural, not best-effort:

* the parent uses one deadline for sending a frame and receiving
  its reply. On expiry cleanup begins and the pair becomes
  ``"unavailable"``. The next pair can
  start a fresh worker after successful cleanup;
* the worker renders under the same transient address-space cap as
  before (now process-local, inside the worker, via
  :mod:`model_protocol_lab.platform_caps`), so a memory bomb raises
  there or kills at most the worker — never the parent;
* the rendered-length cap is enforced in the worker *before* the text
  crosses the wire, and both directions enforce a hard frame ceiling,
  so a hostile or broken worker cannot make the parent read
  unboundedly;
* three consecutive worker deaths trip a circuit breaker: the section
  fails closed with the fixed detail ``render_worker_failed``. There
  is no in-process fallback — a fallback would be the RR-10 failure
  surface under a new name (worker-or-refuse, audit decision D-1).

The worker never sends exception text: render/encode failures cross
the wire as fixed-vocabulary codes, the same sanitization doctrine as
``doctor._loader_failure_code``. Its stderr is /dev/null for the same
reason — diagnostics from checkpoint-influenced code must not reach
the operator's terminal.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import platform
import queue
import signal
import stat
import struct
import subprocess  # nosec B404 -- spawning the owned worker is this module's purpose; see the Popen call site
import sys
import threading
import time
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import IO, Any, NamedTuple, NoReturn

from . import platform_caps
from .core import (
    BudgetRefusalError,
    InvalidInputError,
    ProtocolViolationError,
    StackUnavailableError,
)

#: Rendered-text cap, enforced in the worker before the text crosses
#: the wire. Mirrors ``doctor._RENDERED_MAX_CHARS`` (the parent keeps
#: its own post-render check as well); a test pins the two equal.
MAX_RENDERED_CHARS = 1_000_000

#: Hard ceiling on one protocol frame, either direction. The largest
#: legitimate frame is an encode reply for a cap-sized render (at most
#: MAX_RENDERED_CHARS token ids) or a JSON-escaped cap-sized text —
#: both far below this; the ceiling exists so a hostile or broken peer
#: cannot make either side allocate unboundedly on a length prefix.
_MAX_FRAME_BYTES = 33_554_432

#: Address-space headroom for one render inside the worker — the same
#: 256 MiB the in-process cap used (doctor.py, pre-W4).
_HEADROOM_BYTES = 256 * 1024 * 1024

#: tokenizer.json admission cap, mirroring
#: ``doctor._TOKENIZER_JSON_CAP`` (the parent keeps its own check
#: as well). BH27-11: the worker enforces it itself, so a direct
#: RenderSession caller cannot load an oversize tokenizer past
#: the parent's cap.
_TOKENIZER_JSON_CAP = 128 * 1024 * 1024

#: Consecutive worker deaths that trip the circuit breaker.
_MAX_CONSECUTIVE_DEATHS = 3

#: Liveness bound for the init handshake (one tokenizer load). Not a
#: measurement value and never recorded; a wedged load is a broken
#: environment, not a slow one.
_INIT_DEADLINE_S = 60.0

#: Default per-request deadline: the pre-W4 render CPU budget.
_DEFAULT_BUDGET_S = 10.0

#: How the parent spawns the worker. A module-level constant (read at
#: session construction) so tests can substitute a scripted fake worker
#: through the real protocol.
WORKER_ARGV: tuple[str, ...] = (
    sys.executable,
    "-m",
    "model_protocol_lab.render_worker",
)


#: Special-token roles a checkpoint may declare, in the order
#: transformers registers them (``SPECIAL_TOKENS_ATTRIBUTES`` minus the
#: additional list). Registration order decides which fresh ids
#: previously-unregistered specials receive, so plumbing must follow
#: it exactly to reproduce the serving load's id surface (BH17-29).
SPECIAL_ROLE_ORDER: tuple[str, ...] = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)

#: ``added_tokens_decoder`` declared ids are parsed with Python
#: ``int()`` exactly as serving parses them (BH20-34): surrounding
#: whitespace, digit-group underscores, and non-ASCII decimal digits
#: all parse; anything ``int()`` rejects is a load failure there.


class AddedTokenSpec(NamedTuple):
    """One added-token entry, in registration order.

    ``declared_id`` is set only for ``added_tokens.json`` entries
    (BH19-16): serving writes ``tokenizer.json``'s own added tokens
    into the same decoder dict by id, so an ``added_tokens.json``
    entry whose declared id equals a ``tokenizer.json`` added id
    vanishes entirely. Plumbing drops such specs; the declared id
    itself is otherwise only a registration-order key.
    """

    content: str
    single_word: bool = False
    lstrip: bool = False
    rstrip: bool = False
    normalized: bool = False
    special: bool = False
    declared_id: int | None = None
    #: Whether ``normalized`` was declared explicitly. Serving's
    #: ``AddedToken`` flips an implicit ``normalized`` when a named
    #: special forces ``special=True`` on the entry (BH20-13), so
    #: plumbing must know which form it carries.
    normalized_explicit: bool = True


#: Model-specific names that must never be plumbed as attributes
#: (BH19-19, BH20-34). The dict forms (``extra_special_tokens``,
#: ``additional_special_tokens``, ``model_specific_special_tokens``)
#: can carry any key; serving accepts even API- and
#: internal-colliding keys into its special-tokens map, but the lab
#: sets model-specific names as tokenizer attributes (that is what
#: defines the Jinja variable), so a key naming tokenizer API or
#: internals (``backend_tokenizer``, ``init_kwargs``, ``verbose``,
#: ...) would overwrite a method, property, or live internal on
#: the measurement tokenizer. The lab fails closed on these instead
#: (adjudicated stricter than serving; the denylist below is the
#: mechanism, enumerated execute-verified). Empty and dunder keys
#: are refused by the same check in
#: :func:`declared_specials_from_docs`.
_MODEL_SPECIFIC_DENYLIST = frozenset(
    {
        "SPECIAL_TOKENS_ATTRIBUTES",
        "added_tokens_decoder",
        "added_tokens_encoder",
        "add_special_tokens",
        "add_tokens",
        "all_special_ids",
        "all_special_tokens",
        "apply_chat_template",
        "bos_token_id",
        "chat_template",
        "clean_up_tokenization_spaces",
        "cls_token_id",
        "convert_ids_to_tokens",
        "convert_tokens_to_ids",
        "decode",
        "encode",
        "eos_token_id",
        "eos_token_ids",
        "extra_special_tokens",
        "additional_special_tokens",
        "from_pretrained",
        "get_vocab",
        "is_fast",
        "mask_token_id",
        "model_max_length",
        "name_or_path",
        "pad_token_id",
        "padding_side",
        "save_pretrained",
        "sep_token_id",
        "special_tokens_map",
        "truncation_side",
        "unk_token_id",
        "vocab",
        "vocab_size",
        # BH20-34: tokenizer internals beyond the API surface.
        "_added_tokens_decoder",
        "_special_tokens_map",
        "_tokenizer",
        "backend_tokenizer",
        "bos_token_ids",
        "decoder",
        "init_kwargs",
        "model",
        "model_input_names",
        "num_special_tokens_to_add",
        "pad_token_type_id",
        "split_special_tokens",
        "verbose",
        "vocab_files_names",
    }
)


def _model_specific_name_refused(name: Any) -> bool:
    """Whether a model-specific name must not be plumbed (BH19-19)."""
    return (
        type(name) is not str
        or not name
        or name in _MODEL_SPECIFIC_DENYLIST
        or (name.startswith("__") and name.endswith("__"))
    )


class DeclaredSpecials(NamedTuple):
    """Every declared token surface, resolved serving-exactly.

    ``roles`` covers :data:`SPECIAL_ROLE_ORDER` (``None`` when
    undeclared or declared null); ``extra`` is the resolved
    extra-specials list; ``model_specific`` the custom ``*_token``
    declarations by name, in registration order (BH19-19: the name
    is load-bearing — it becomes the tokenizer attribute and Jinja
    variable); ``added_tokens`` the ``added_tokens_decoder`` or
    ``added_tokens.json`` entries sorted by declared id.
    Registration order is added tokens, roles, model-specific,
    extra (execute-verified, BH18-1).
    """

    roles: dict[str, str | None]
    extra: list[str]
    model_specific: dict[str, str]
    added_tokens: list[AddedTokenSpec]
    #: Flag specs for named declarations made in a mapping form
    #: (map dict form, ``{"__type": "AddedToken"}``), by name
    #: (BH20-5). A name absent here was declared as a plain string.
    named_specs: dict[str, AddedTokenSpec] | None = None
    #: Flag specs for extra specials declared in a mapping form, by
    #: content; the last occurrence's form decides (BH20-34).
    extra_specs: dict[str, AddedTokenSpec] | None = None
    #: BH21-5/9/10 + C21-4: declared tokenizer attributes resolved
    #: serving-exactly (config, map wins when the map is read).
    split_special_tokens: bool = False
    add_bos_token: bool = False
    add_eos_token: bool = False
    padding_side: str = "right"
    truncation_side: str = "right"
    model_max_length: int | None = None
    add_prefix_space: bool = False
    #: BH22-5: whether the map declared add_bos_token/add_eos_token
    #: at all. Serving replaces the tokenizer.json post-processor
    #: whenever either key reaches its constructor (explicit False
    #: included) and preserves it when neither is declared, so
    #: presence -- not just the flag values -- is load-bearing.
    add_bos_eos_declared: bool = False


_FLAG_NAMES = ("single_word", "lstrip", "rstrip", "normalized", "special")


def _is_type_added_token(value: Any) -> bool:
    """Whether a config value is the ``__type`` AddedToken form.

    Serving's ``convert_added_tokens`` turns
    ``{"__type": "AddedToken", ...}`` anywhere in the config (and
    nested in the map's dict-form extra specials) into an
    ``AddedToken`` with its declared flags (BH20-5 class).
    """
    return type(value) is dict and value.get("__type") == "AddedToken"


def _spec_from_mapping(value: dict[str, Any], *, special_mode: str) -> AddedTokenSpec:
    """One mapping-form added-token declaration as a spec.

    Serving constructs ``AddedToken(**value)`` for these shapes
    (BH20-5/34, execute-verified): unknown keys are ignored, a
    missing or null ``content`` defaults to ``""``, present flags
    must be bool, and an absent ``normalized`` defaults to
    ``not special`` implicitly. ``special_mode`` is ``"declared"``
    (decoder entries, ``__type`` forms: ``special`` as declared,
    default False), ``"forced"`` (map named dict form: a declared
    ``special`` is popped and True forced), or ``"forced_no_key"``
    (map extra-list dict entries: serving passes ``special=True``
    alongside, so a declared ``special`` key is a TypeError there).
    """
    if special_mode == "forced_no_key" and "special" in value:
        raise StackUnavailableError("special_tokens_unplumbable")
    content = value.get("content")
    if content is None:
        content = ""
    if type(content) is not str:
        raise StackUnavailableError("special_tokens_unplumbable")
    attrs: dict[str, bool] = {}
    for name in _FLAG_NAMES:
        attr = value.get(name, False)
        if type(attr) is not bool:
            raise StackUnavailableError("special_tokens_unplumbable")
        attrs[name] = attr
    if special_mode != "declared":
        attrs["special"] = True
    normalized_explicit = "normalized" in value
    if not normalized_explicit:
        attrs["normalized"] = not attrs["special"]
    return AddedTokenSpec(content=content, normalized_explicit=normalized_explicit, **attrs)


def _named_value(value: Any, *, mapping_form: bool) -> tuple[str | None, AddedTokenSpec | None]:
    """One declared named special: (content, flag spec or None).

    ``None`` content means absent/null. A present value must be a
    string (the empty string is a real declaration: serving defines
    the Jinja variable as ``""``, BH17-30), the ``__type`` form, or
    — only where ``mapping_form`` holds
    (``special_tokens_map.json``, BH20-5) — a plain mapping form
    whose flags serving preserves. Serving rejects a plain mapping
    form in ``tokenizer_config.json`` with a TypeError, so the lab
    fails closed there too (BH17-27, execute-verified).
    """
    if value is None:
        return None, None
    if type(value) is str:
        return value, None
    if type(value) is dict and mapping_form:
        spec = _spec_from_mapping(value, special_mode="forced")
        return spec.content, spec
    if _is_type_added_token(value):
        spec = _spec_from_mapping(value, special_mode="declared")
        return spec.content, spec
    raise StackUnavailableError("special_tokens_unplumbable")


def _dict_form_value(value: Any) -> tuple[str, AddedTokenSpec | None]:
    """One dict-form model-specific value (extra/additional/msst).

    Strings and ``__type`` forms declare; anything else (a plain
    mapping form included) is a TypeError in serving's
    model-specific setter, so the lab fails closed (BH20-12).
    """
    if type(value) is str:
        return value, None
    if _is_type_added_token(value):
        spec = _spec_from_mapping(value, special_mode="declared")
        return spec.content, spec
    raise StackUnavailableError("special_tokens_unplumbable")


def _extra_entries(value: Any, *, map_form: bool) -> list[tuple[str, AddedTokenSpec | None]]:
    """One extra/additional-specials list declaration, in order.

    Entries are strings (the empty string is a real extra special
    in serving, BH20-34) or mapping forms: dict entries in the
    map's ``extra_special_tokens`` list become ``AddedToken``s with
    ``special=True`` forced (``map_form``), and ``__type`` entries
    convert in either document. A plain dict entry anywhere else
    is a TypeError in serving (execute-verified, BH18-1), so the
    lab fails closed instead of registering a shape serving never
    produces.
    """
    if value is None:
        return []
    if type(value) is not list:
        raise StackUnavailableError("special_tokens_unplumbable")
    out: list[tuple[str, AddedTokenSpec | None]] = []
    for entry in value:
        if type(entry) is str:
            out.append((entry, None))
        elif type(entry) is dict and map_form:
            spec = _spec_from_mapping(entry, special_mode="forced_no_key")
            out.append((spec.content, spec))
        elif _is_type_added_token(entry):
            spec = _spec_from_mapping(entry, special_mode="declared")
            out.append((spec.content, spec))
        else:
            raise StackUnavailableError("special_tokens_unplumbable")
    return out


def _added_token_specs(value: Any) -> list[AddedTokenSpec]:
    """``added_tokens_decoder`` entries sorted by declared id.

    Serving registers the contents sequentially from the vocab end
    in declared-id order (the declared id itself is not preserved
    when it disagrees with the vocab size), parses each key with
    Python ``int()`` (BH20-34: whitespace, underscores, and
    non-ASCII digits parse), ignores unknown entry keys, and
    defaults a missing/null ``content`` to ``""``; it raises on an
    unparseable key or a malformed entry, and the lab fails closed
    with the fixed code on the same shapes (BH18-1). An absent
    ``normalized`` defaults to ``not special`` implicitly
    (execute-verified, BH19-16 snapshot extension, BH20-13).
    """
    if type(value) is not dict:
        raise StackUnavailableError("special_tokens_unplumbable")
    by_id: dict[int, AddedTokenSpec] = {}
    for key, entry in value.items():
        if type(key) is not str or type(entry) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        try:
            declared_id = int(key)
        except ValueError:
            raise StackUnavailableError("special_tokens_unplumbable") from None
        by_id[declared_id] = _spec_from_mapping(entry, special_mode="declared")
    return [by_id[key] for key in sorted(by_id)]


def _declared_tokenizer_attrs(
    config: dict[str, Any],
    map_doc: dict[str, Any] | None,
    *,
    map_is_read: bool,
    tokenizer_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Declared tokenizer attributes (BH21-5, C21-4, snapshot leads).

    Serving merges config kwargs then map kwargs (map wins; a config
    ``added_tokens_decoder`` skips the map entirely). ``add_bos_token``
    / ``add_eos_token`` are live only from the map (config form is
    ignored by serving, execute-verified). A map ``tokenizer_file``
    redirects the serving load to an arbitrary path (BH21-9) and is
    refused outright: honouring it would read outside the checkpoint
    member discipline, and every relative/null/non-string form makes
    serving fail anyway. Invalid shapes fail closed with
    ``special_tokens_unplumbable`` -- for split/padding/truncation
    serving's load itself refuses them; for the rest the lab is
    adjudicated stricter than serving's verbatim-attr acceptance.
    ``clean_up_tokenization_spaces`` is deliberately not resolved:
    the lab forces it False and its decode sites rely on that.
    """
    if map_is_read and map_doc is not None and "tokenizer_file" in map_doc:
        raise StackUnavailableError("special_tokens_unplumbable")
    merged: dict[str, Any] = {}
    for key in (
        "split_special_tokens",
        "padding_side",
        "truncation_side",
        "model_max_length",
        "add_prefix_space",
    ):
        if key in config:
            merged[key] = config[key]
        if map_is_read and map_doc is not None and key in map_doc:
            merged[key] = map_doc[key]
    # BH23-12: an undeclared side inherits tokenizer.json's
    # truncation/padding section direction in serving; defaulting
    # to "right" and plumbing it unconditionally overwrote a Left
    # direction the bare load had already inherited. A declared
    # side (config, then map) still wins below.
    inherited: dict[str, str] = {}
    if type(tokenizer_doc) is dict:
        for key, section in (
            ("padding_side", "padding"),
            ("truncation_side", "truncation"),
        ):
            value = tokenizer_doc.get(section)
            if type(value) is dict and value.get("direction") in ("Left", "Right"):
                inherited[key] = str(value["direction"]).lower()
    out: dict[str, Any] = {
        "split_special_tokens": False,
        # B105 false positive: boolean flags, not credentials.
        "add_bos_token": False,  # nosec B105 -- boolean flag, not a credential
        "add_eos_token": False,  # nosec B105 -- boolean flag, not a credential
        "padding_side": inherited.get("padding_side", "right"),
        "truncation_side": inherited.get("truncation_side", "right"),
        "model_max_length": None,
        "add_prefix_space": False,
        "add_bos_eos_declared": False,
    }
    for key in ("split_special_tokens", "add_prefix_space"):
        if key in merged:
            if type(merged[key]) is not bool:
                raise StackUnavailableError("special_tokens_unplumbable")
            out[key] = merged[key]
    for key in ("padding_side", "truncation_side"):
        if key in merged:
            if merged[key] not in ("left", "right"):
                raise StackUnavailableError("special_tokens_unplumbable")
            out[key] = merged[key]
    if "model_max_length" in merged:
        value = merged["model_max_length"]
        if value is not None and type(value) is not int:
            raise StackUnavailableError("special_tokens_unplumbable")
        out["model_max_length"] = value
    if map_is_read and map_doc is not None:
        out["add_bos_eos_declared"] = any(
            key in map_doc for key in ("add_bos_token", "add_eos_token")
        )
        for key in ("add_bos_token", "add_eos_token"):
            if key in map_doc:
                if type(map_doc[key]) is not bool:
                    raise StackUnavailableError("special_tokens_unplumbable")
                out[key] = map_doc[key]
    return out


#: tokenizer_class values whose serving load the lab's bare load +
#: plumbing reproduces on the lab's measurement surfaces (render
#: tokenize=False, encode add_special_tokens=False/default),
#: execute-verified on WordLevel and byte-BPE fixtures (BH21-10).
#: GPT2 classes are conditional: with split_special_tokens or
#: add_prefix_space declared, serving's slow conversion diverges,
#: and BH23-5 conditions GPT2 on a complete-byte BPE model with
#: the canonical ByteLevel pipeline serving's conversion rebuilds
#: (BH24-1) and Llama on a BPE model (derived Llama refused
#: outright) -- the
#: Llama names stay in the allowlist set but are checked first in
#: validate_tokenizer_class.
_TOKENIZER_CLASS_ALLOWLIST = frozenset(
    {
        "PreTrainedTokenizer",
        "PreTrainedTokenizerFast",
        "MistralTokenizerFast",
        "LlamaTokenizer",
        "LlamaTokenizerFast",
    }
)
_TOKENIZER_CLASS_CONDITIONAL = frozenset({"GPT2Tokenizer", "GPT2TokenizerFast"})
_TOKENIZER_CLASS_LLAMA = frozenset({"LlamaTokenizer", "LlamaTokenizerFast"})


def _byte_level_alphabet() -> frozenset[str]:
    """The 256 byte-level BPE alphabet characters (GPT2's bytes_to_unicode)."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return frozenset(chr(char) for char in chars)


_BYTE_LEVEL_ALPHABET = _byte_level_alphabet()


def _gpt2_pipeline_canonical(tokenizer_doc: dict[str, Any] | None, model: dict[str, Any]) -> bool:
    """Whether tokenizer.json carries GPT2's canonical pipeline (BH24-1).

    Serving's GPT2 slow conversion discards tokenizer.json's
    pipeline and rebuilds canonical ByteLevel; the lab's bare load
    honours the declared pipeline, so any non-canonical shape is
    admitted-and-divergent (execute-verified, wave 24 lane C):
    a non-ByteLevel (or prefix-space) pre-tokenizer, any
    normalizer, a non-ByteLevel decoder, and the BPE model fields
    conversion drops (``end_of_word_suffix``,
    ``continuing_subword_prefix``, ``fuse_unk``, ``byte_fallback``,
    ``ignore_merges``). A lone-ByteLevel ``Sequence`` pre-tokenizer
    and either ByteLevel ``use_regex``/``trim_offsets`` value
    measured MATCH and stay admitted; absent optional model
    fields and an absent/null normalizer are canonical. Without
    the document the pipeline is unprovable and fails closed.
    """
    if type(tokenizer_doc) is not dict:
        return False
    if tokenizer_doc.get("normalizer") is not None:
        return False

    def byte_level_pre(value: Any) -> bool:
        return (
            type(value) is dict
            and value.get("type") == "ByteLevel"
            and value.get("add_prefix_space") is False
        )

    pre_tokenizer = tokenizer_doc.get("pre_tokenizer")
    if not byte_level_pre(pre_tokenizer):
        inner = pre_tokenizer.get("pretokenizers") if type(pre_tokenizer) is dict else None
        if not (
            type(pre_tokenizer) is dict
            and pre_tokenizer.get("type") == "Sequence"
            and type(inner) is list
            and len(inner) == 1
            and byte_level_pre(inner[0])
        ):
            return False
    decoder = tokenizer_doc.get("decoder")
    if not (
        type(decoder) is dict
        and decoder.get("type") == "ByteLevel"
        and decoder.get("add_prefix_space") is True
    ):
        return False
    if model.get("end_of_word_suffix") is not None:
        return False
    if model.get("continuing_subword_prefix") is not None:
        return False
    return all(
        model.get(key) in (None, False) for key in ("fuse_unk", "byte_fallback", "ignore_merges")
    )


def validate_tokenizer_document(tokenizer_doc: dict[str, Any] | None) -> None:
    """Fail closed on tokenizer.json shapes serving cannot reproduce.

    BH25-21: a document without an ``added_tokens`` key loads in the
    lab's bare load while serving ``KeyError``s on it -- the lab
    would measure a checkpoint serving cannot load at all. BH25-19:
    a vocab assigning one id to two tokens decodes to different
    winners lab vs serving (execute-verified, wave 25 lane C), so
    duplicate vocab ids are refused rather than decoded by loader
    position. Both refusals carry the admission fixed code.
    """
    if type(tokenizer_doc) is not dict:
        return
    if "added_tokens" not in tokenizer_doc:
        raise StackUnavailableError("special_tokens_unplumbable")
    model = tokenizer_doc.get("model")
    vocab = model.get("vocab") if type(model) is dict else None
    if type(vocab) is dict:
        seen: set[int] = set()
        for token_id in vocab.values():
            if type(token_id) is int:
                if token_id in seen:
                    raise StackUnavailableError("special_tokens_unplumbable")
                seen.add(token_id)


def _auto_map_shape_ok(value: Any) -> bool:
    """Whether an ``auto_map`` AutoTokenizer value survives serving (BH23-20).

    Serving subscripts the value for its slow/fast entries and
    iterates each entry as a dotted path: a list needs at least
    two entries, each a string or null, not both null (``[]``,
    ``["x"]``, ``[None, None]``, ``[123, None]`` all serving-fail);
    a bare string and null are accepted verbatim.
    """
    if value is None or type(value) is str:
        return True
    if type(value) is not list or len(value) < 2:
        return False
    slow, fast = value[0], value[1]
    return all(entry is None or type(entry) is str for entry in (slow, fast)) and not (
        slow is None and fast is None
    )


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


def validate_tokenizer_class(
    config_doc: dict[str, Any] | None,
    declared: DeclaredSpecials,
    model_config_doc: dict[str, Any] | None,
    *,
    tokenizer_doc: dict[str, Any] | None = None,
) -> None:
    """Fail closed on an effective tokenizer class the lab cannot reproduce.

    Serving instantiates a class the lab's bare load + plumbing
    cannot mirror in general (Bert/Roberta/Qwen/Gemma register
    default specials and change default-encode post-processing;
    T5/XLNet/Albert serving-fail on a tokenizer.json-only
    checkpoint; non-string classes serving-fail). The lab therefore
    refuses any effective class outside the execute-verified
    allowlist, bogus declared names included (adjudicated stricter:
    serving sometimes falls back to TokenizersBackend, but a future
    registry class must not silently enter measurement).

    BH22-1: the effective class is not just tokenizer_config's
    ``tokenizer_class``. AutoTokenizer (transformers 5.27.1,
    execute-verified) derives it from config.json when the
    tokenizer_config class is absent/null -- ``tokenizer_class``
    there, else the ``model_type`` registry (bert/roberta/qwen2/
    gemma/...; llama/mistral/unknown derive TokenizersBackend,
    which the lab reproduces) -- and a ``model_type`` in
    transformers' incorrect-hub-class set (qwen2, qwen3_5, ...)
    or a ``model_name`` in that set overrides even an allowlisted
    declared class with the registered one. An empty-string
    tokenizer_config class blocks derivation except through that
    mismatch override. The registry tables are read from the
    installed transformers so the derivation tracks the serving
    stack actually present; without transformers, any config.json
    surface that could derive a class fails closed. Doctor-path
    only, except the BH28-1 GPT2-defaults refusal and the
    declared-class allowlist, which ``LocalHFBackend``
    construction mirrors through
    :func:`refuse_undeclared_gpt2_default_roles` (BH29-10,
    BH30-4/16): the generation backend's raw tokenizer policy
    otherwise does not consult tokenizer_class and its
    model_type gate is gpt2/llama.

    BH23-1/5/20 (execute-verified, transformers 5.27.1): serving
    mirrors the *constructed* config, not the literal document --
    an ``encoder-decoder`` config with no encoder ``model_type``
    defaults its encoder to BertConfig and loads BertTokenizer,
    and a config whose construction itself fails (gemma4_assistant
    validation, gemma3n_vision/timm_wrapper's missing timm) fails
    the serving tokenizer load even behind an allowlisted class,
    so construction is mirrored here. GPT2/Llama classes convert
    tokenizer.json through a slow-tokenizer reconstruction that
    destroys encode on a non-BPE model (WordLevel/Unigram encD
    ``[]`` vs the lab's ``[3, 4]``): a declared GPT2 needs a BPE
    model with the complete byte alphabet (an incomplete-byte BPE
    still diverges on unknown text) and the canonical ByteLevel
    pipeline the conversion rebuilds (BH24-1: the lab honours a
    declared Whitespace pre-tokenizer, Lowercase normalizer,
    Metaspace decoder, ``end_of_word_suffix`` etc. that serving
    discards), a declared Llama needs BPE,
    and a *derived/forced* Llama (idefics/idefics2) diverges on
    every fixture shape probed, complete-byte BPE included, so it
    is refused outright. ``tokenizer_doc`` is the checkpoint's
    tokenizer.json document; without it the BPE condition is
    unprovable and GPT2/Llama fail closed.
    """

    def refuse() -> NoReturn:
        raise StackUnavailableError("special_tokens_unplumbable")

    def tokenizer_model() -> dict[str, Any]:
        if type(tokenizer_doc) is dict:
            model = tokenizer_doc.get("model")
            if type(model) is dict:
                return model
        return {}

    def check_declared(name: str, *, derived: bool = False) -> None:
        if name in _TOKENIZER_CLASS_LLAMA:
            # Declared Llama on a BPE tokenizer.json loads as the
            # lab's own TokenizersBackend in serving; derived
            # Llama reconstructs and diverges (BH23-5).
            if derived or tokenizer_model().get("type") != "BPE":
                refuse()
            return
        if name in _TOKENIZER_CLASS_ALLOWLIST:
            return
        if name in _TOKENIZER_CLASS_CONDITIONAL and not (
            declared.split_special_tokens or declared.add_prefix_space
        ):
            model = tokenizer_model()
            vocab = model.get("vocab")
            if model.get("type") != "BPE" or type(vocab) is not dict:
                refuse()
            if not _BYTE_LEVEL_ALPHABET.issubset(vocab):
                refuse()
            if not _gpt2_pipeline_canonical(tokenizer_doc, model):
                refuse()
            # BH25-17: a non-null padding section with no declared
            # pad_token makes the lab's bare load invent the pad
            # role from the section while serving GPT2 has none
            # (execute-verified, wave 25 lane C); a declared pad --
            # same token or not -- measured MATCH and stays
            # admitted.
            if (
                type(tokenizer_doc) is dict
                and tokenizer_doc.get("padding") is not None
                and declared.roles.get("pad_token") is None
            ):
                refuse()
            # BH28-1: serving GPT2 registers <|endoftext|> as the
            # bos/eos/unk default for any of those roles the
            # checkpoint leaves undeclared (execute-verified, wave
            # 28 lane C: all 14 GPT2-derived model_types diverged
            # on roles, length, and the literal's encode), while
            # the lab's bare load plumbs only declared roles.
            # Refuse the undeclared shape -- the BH25-17 shape --
            # rather than inventing a default the checkpoint never
            # declared; all three declared measured MATCH.
            if any(
                declared.roles.get(role) is None for role in ("bos_token", "eos_token", "unk_token")
            ):
                refuse()
            return
        refuse()

    def check_effective(name: str) -> None:
        # A derived TokenizersBackend is the lab's own bare load.
        if name in ("TokenizersBackend", "PythonBackend"):
            return
        check_declared(name, derived=True)

    config = config_doc if type(config_doc) is dict else {}
    model_config = model_config_doc if type(model_config_doc) is dict else {}
    tok_present = "tokenizer_class" in config
    tok_class = config.get("tokenizer_class")
    if tok_present and tok_class is not None and type(tok_class) is not str:
        refuse()
    # auto_map: a malformed value serving-fails (.get on a string,
    # subscripting a short/non-string entry list -- BH23-20); a
    # dict without AutoTokenizer, or no auto_map, leaves the
    # mismatch override below active, exactly as serving.
    auto_map: Any = None
    if "auto_map" in config:
        raw_auto = config["auto_map"]
        if type(raw_auto) is dict:
            auto_map = raw_auto.get("AutoTokenizer")
        elif type(raw_auto) in (list, tuple):
            auto_map = raw_auto
        else:
            refuse()
        if not _auto_map_shape_ok(auto_map):
            refuse()
    cfg_class = model_config.get("tokenizer_class")
    hub = tok_class or cfg_class
    if hub is not None and type(hub) is not str:
        refuse()
    # BH23-20: a list/dict model_type is unhashable in serving's
    # registry lookup on every path (allowlisted and empty-string
    # declarations included); a list/dict model_name is hashed
    # only when a declared class meets a non-empty string
    # model_type (the mismatch check), and is inert otherwise.
    model_type_raw = model_config.get("model_type")
    if type(model_type_raw) in (list, dict):
        refuse()
    if (
        hub
        and type(model_type_raw) is str
        and model_type_raw
        and type(model_config.get("model_name")) in (list, dict)
    ):
        refuse()
    # BH26-12: pin before the registry import freezes hub constants
    # online/ambient; refuse if they already froze unpinned. The pin
    # is outside the try so its refusal is never read as "no stack".
    _pin_hub_offline_env()
    try:
        from transformers.models.auto.configuration_auto import (
            CONFIG_MAPPING,
        )
        from transformers.models.auto.tokenization_auto import (
            MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS,
            TOKENIZER_MAPPING_NAMES,
        )
    except Exception:  # noqa: BLE001 -- no serving stack: fail closed below
        # Without the registry, only shapes that cannot derive a
        # class are provably safe: no config.json derivation surface
        # and an allowlisted/absent declared class.
        if any(
            key in model_config
            for key in ("model_type", "tokenizer_class", "model_name", "encoder")
        ):
            refuse()
        if type(tok_class) is str and tok_class:
            check_declared(tok_class)
        return
    model_type = model_config.get("model_type")
    registered = TOKENIZER_MAPPING_NAMES.get(model_type) if type(model_type) is str else None
    # BH23-20: serving constructs the model config before loading
    # the tokenizer, so a config.json whose construction fails
    # outside serving's own fallback (validation, a missing
    # optional dependency, a malformed encoder sub-config) fails
    # the serving load on every path, allowlisted declaration
    # included. Mirror that construction for known model_types,
    # including serving's ValueError/OSError fallback to a generic
    # config (an encoder sub-config with a null/unknown model_type
    # takes that fallback and derives TokenizersBackend); an
    # unknown/absent model_type is not constructed there either.
    if type(model_type) is str and model_type in CONFIG_MAPPING:
        try:
            CONFIG_MAPPING[model_type].from_dict(copy.deepcopy(model_config))
        except (ValueError, OSError):
            pass
        except Exception:  # noqa: BLE001 -- construction failure is serving's
            refuse()
    if (
        auto_map is None
        and hub
        and type(model_type) is str
        and model_type
        and registered is not None
        and registered.removesuffix("Fast") != hub.removesuffix("Fast")
    ):
        # Declared-vs-registered mismatch: serving trusts the
        # declared class (or TokenizersBackend for a backend
        # registration) unless the model_type/model_name is in the
        # incorrect-hub-class set, where the registered class wins
        # even over an allowlisted declaration (BH22-1, qwen2).
        check_declared(hub)
        registered_base = registered.removesuffix("Fast")
        if registered_base == "MistralCommonBackend":
            refuse()
        model_name = model_config.get("model_name")
        if model_type in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS or (
            type(model_name) is str and model_name in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
        ):
            check_effective(registered)
        return
    if tok_present and tok_class is not None:
        # Includes "": serving loads TokenizersBackend and config
        # derivation is blocked outside the mismatch override above.
        if tok_class:
            check_declared(tok_class)
        return
    if cfg_class:
        check_declared(cfg_class)
        return
    if model_config_doc is None:
        return
    # model_type derivation (encoder-decoder derives from its
    # encoder sub-config, as serving does). BH23-1: serving
    # constructs the EncoderDecoderConfig, whose default encoder
    # is BertConfig -- an absent/null/empty/architectures-only
    # encoder (or a decoder-only document) therefore derives
    # BertTokenizer, not the literal document's silence. An
    # encoder explicitly declaring a null model_type derives
    # TokenizersBackend in serving and passes.
    deriving: dict[str, Any] = model_config
    if model_type == "encoder-decoder" or (
        registered is None and type(model_config.get("encoder")) is dict
    ):
        encoder = model_config.get("encoder")
        if model_type == "encoder-decoder" and (
            type(encoder) is not dict or "model_type" not in encoder
        ):
            deriving = {"model_type": "bert"}
        else:
            deriving = encoder if type(encoder) is dict else {}
        model_type = deriving.get("model_type")
        registered = TOKENIZER_MAPPING_NAMES.get(model_type) if type(model_type) is str else None
        if model_type is None and "model_type" in deriving:
            return
    if "model_type" in deriving and (model_type is None or type(model_type) in (list, dict)):
        refuse()
    if type(model_type) is not str or not model_type:
        return
    if model_type not in TOKENIZER_MAPPING_NAMES:
        return
    if registered is None:
        refuse()
    check_effective(registered)


#: Top-level declaration keys that make the serving load fail
#: (BH22-11): PreTrainedTokenizerBase.__init__ refuses any init
#: kwarg naming a callable attribute ("<key> conflicts with the
#: method <key>"), and all_special_ids fails on its property.
#: Execute-verified census over the allowlisted classes on
#: transformers 5.27.1 (81 callables + GPT2/Llama ``model`` +
#: ``all_special_ids``); a pin test re-derives it from the
#: installed transformers so registry drift is loud.
_DECLARATION_COLLISION_KEYS = frozenset(
    {
        "__bool__",
        "__call__",
        "__class__",
        "__delattr__",
        "__dir__",
        "__eq__",
        "__format__",
        "__ge__",
        "__getattr__",
        "__getattribute__",
        "__getstate__",
        "__gt__",
        "__hash__",
        "__init__",
        "__init_subclass__",
        "__le__",
        "__len__",
        "__lt__",
        "__ne__",
        "__new__",
        "__reduce__",
        "__reduce_ex__",
        "__replace__",
        "__repr__",
        "__setattr__",
        "__sizeof__",
        "__str__",
        "__subclasshook__",
        "_add_tokens",
        "_convert_encoding",
        "_convert_from_sentencepiece",
        "_convert_from_tiktoken",
        "_convert_id_to_token",
        "_convert_token_to_id_with_added_voc",
        "_decode",
        "_encode_plus",
        "_encode_without_added_tokens",
        "_eventual_warn_about_too_long_sequence",
        "_from_pretrained",
        "_get_control_tokens",
        "_get_files_timestamps",
        "_get_padding_truncation_strategies",
        "_mark_chat_inputs",
        "_pad",
        "_patch_mistral_regex",
        "_post_init",
        "_save_pretrained",
        "_set_model_specific_special_tokens",
        "_set_processor_class",
        "_tokenizer_json_has_byte_level",
        "_upload_modified_files",
        "add_special_tokens",
        "add_tokens",
        "apply_chat_template",
        "batch_decode",
        "clean_up_tokenization",
        "convert_added_tokens",
        "convert_ids_to_tokens",
        "convert_to_native_format",
        "convert_tokens_to_ids",
        "convert_tokens_to_string",
        "decode",
        "encode",
        "encode_message_with_chat_template",
        "from_pretrained",
        "get_added_vocab",
        "get_chat_template",
        "get_response_parser",
        "get_special_tokens_mask",
        "get_vocab",
        "model",
        "num_special_tokens_to_add",
        "pad",
        "parse_response",
        "push_to_hub",
        "register_for_auto_class",
        "save_chat_templates",
        "save_pretrained",
        "save_vocabulary",
        "set_truncation_and_padding",
        "tokenize",
        "train_new_from_iterator",
        "update_post_processor",
        "all_special_ids",
    }
)


def _validate_declaration_keys(
    config: dict[str, Any], map_doc: dict[str, Any] | None, *, map_is_read: bool
) -> None:
    """Refuse declaration keys the serving load refuses (BH22-11).

    Serving merges tokenizer_config.json and (unless a config
    ``added_tokens_decoder`` skips it) special_tokens_map.json into
    tokenizer init kwargs. A method-colliding key in either
    document, and a non-iterable ``model_input_names`` (null
    included; a dict form in the map likewise), make serving fail
    while the lab resolver ignored the keys and certified the
    checkpoint. List/string ``model_input_names`` serving accepts
    verbatim and the lab never tokenizes through it, so those
    remain accepted (C22-5, inert).
    """
    docs = [config]
    if map_is_read and map_doc is not None:
        docs.append(map_doc)
    for index, doc in enumerate(docs):
        if any(key in _DECLARATION_COLLISION_KEYS for key in doc):
            raise StackUnavailableError("special_tokens_unplumbable")
        if "model_input_names" in doc:
            value = doc["model_input_names"]
            if type(value) not in (list, str, dict) or (index and type(value) is dict):
                raise StackUnavailableError("special_tokens_unplumbable")


def declared_specials_from_docs(
    config_doc: dict[str, Any] | None,
    map_doc: dict[str, Any] | None,
    added_doc: dict[str, Any] | None = None,
    *,
    tokenizer_doc: dict[str, Any] | None = None,
) -> DeclaredSpecials:
    """Resolve declared specials from the declaration documents.

    ``tokenizer_config.json``, ``special_tokens_map.json``, and
    ``added_tokens.json`` are all declaration surfaces a serving
    load reads; specials declared only in the map were invisible
    to every lab render path (BH17-21), and ``added_tokens.json``
    tokens were invisible to the lab load entirely (BH19-16). The
    merge semantics are serving's, execute-verified against
    ``AutoTokenizer.from_pretrained`` on transformers 5.27.1
    (BH18-1, BH19-16/19, BH20-5/12/34):

    * a config carrying ``added_tokens_decoder`` makes serving skip
      ``special_tokens_map.json`` and ``added_tokens.json``
      entirely;
    * otherwise the map wins per role, including a null role
      overriding a config declaration; mapping-form declarations
      (map dict form, ``{"__type": "AddedToken"}``) carry their
      flags into ``named_specs``/``extra_specs``;
    * ``additional_special_tokens`` converts to extra only when
      the config extra value is falsy, in list or dict form (the
      dict form is model-specific declarations, BH20-34); extra
      lists merge config-then-map, a map extra null overwrites the
      config list, and a map additional list converts only when no
      extra key survives (a consumed map extra dict lets it);
    * model-specific specials resolve as serving's explicit/auto
      merge: config ``*_token`` keys (empty string included) and
      the dict form of extra/additional are collected explicit and
      replace a config ``model_specific_special_tokens`` dict
      whole (BH20-12; a malformed msst is then never validated),
      plain map ``*_token`` keys (string or mapping form) are
      auto, the map dict form updates explicit, a map
      ``model_specific_special_tokens`` key overwrites explicit
      whole (null clears it; any other value is a serving
      TypeError), and the final map is ``{**auto, **explicit}`` —
      config custom beats map plain custom, msst beats map plain
      custom, map dict beats both. A dict-form entry naming a
      standard role overrides that role;
    * ``added_tokens.json`` entries register in declared-id order
      (duplicate declared id: last in document order wins), each
      special exactly when its content is a truthy declared role
      value (before any dict-form role override) or an extra
      special, and normalized otherwise.

    Any present-but-invalid shape raises
    ``StackUnavailableError("special_tokens_unplumbable")`` so
    callers fail closed instead of rendering unplumbed. Three
    ``added_tokens.json`` shapes are adjudicated stricter than
    serving, which accepts or silently drops them: a float or
    bool declared id and empty content are refused. Model-specific
    names colliding with tokenizer API/internals are likewise
    refused (see :data:`_MODEL_SPECIFIC_DENYLIST`).
    """
    # BH25-19/21: document shapes serving cannot reproduce refuse
    # here so every consumer that resolves declarations against a
    # readable tokenizer.json inherits the admission check.
    validate_tokenizer_document(tokenizer_doc)
    roles: dict[str, str | None] = dict.fromkeys(SPECIAL_ROLE_ORDER)
    named_specs: dict[str, AddedTokenSpec] = {}
    config: dict[str, Any] = {}
    if config_doc is not None:
        if type(config_doc) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        config = config_doc
    added_tokens: list[AddedTokenSpec] = []
    map_is_read = True
    if "added_tokens_decoder" in config:
        added_tokens = _added_token_specs(config["added_tokens_decoder"])
        map_is_read = False
    _validate_declaration_keys(
        config,
        map_doc if type(map_doc) is dict else None,
        map_is_read=map_is_read,
    )
    for name in SPECIAL_ROLE_ORDER:
        if name in config:
            content, spec = _named_value(config[name], mapping_form=False)
            roles[name] = content
            if spec is not None:
                named_specs[name] = spec
    # Collected explicit model-specific declarations (BH19-19):
    # custom *_token config keys in document order (string or
    # __type form; other values declare nothing in serving),
    # overridden in place by a dict-form extra/additional. The
    # empty string is a real declaration in both forms.
    collected: dict[str, tuple[str, AddedTokenSpec | None]] = {}
    for key, value in config.items():
        if (
            type(key) is str
            and key.endswith("_token")
            and key not in SPECIAL_ROLE_ORDER
            and key not in ("add_bos_token", "add_eos_token")
        ):
            if type(value) is str:
                collected[key] = (value, None)
            elif _is_type_added_token(value):
                collected[key] = _dict_form_value(value)
    # additional converts to extra only when the config extra
    # value is falsy (absent, null, empty, ...), BH20-34.
    config_extra = config.get("extra_special_tokens")
    effective_extra: Any = config_extra
    if "additional_special_tokens" in config and not config_extra:
        effective_extra = config["additional_special_tokens"]
    extra_entries: list[tuple[str, AddedTokenSpec | None]] | None = None
    extra_present = False
    if type(effective_extra) is dict:
        for key, entry in effective_extra.items():
            if type(key) is not str:
                raise StackUnavailableError("special_tokens_unplumbable")
            collected[key] = _dict_form_value(entry)
    elif effective_extra is not None:
        extra_entries = _extra_entries(effective_extra, map_form=False)
        extra_present = True
    elif "extra_special_tokens" in config and effective_extra is config_extra:
        # An explicit config extra null survives as a present key
        # and blocks a map additional conversion in serving.
        extra_entries = []
        extra_present = True
    auto: dict[str, tuple[str, AddedTokenSpec | None]] = {}
    map_extra_dict: dict[str, tuple[str, AddedTokenSpec | None]] = {}
    map_msst_present = False
    map_msst_value: Any = None
    if map_is_read and map_doc is not None:
        if type(map_doc) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        map_msst_present = "model_specific_special_tokens" in map_doc
        map_msst_value = map_doc.get("model_specific_special_tokens")
        for name in SPECIAL_ROLE_ORDER:
            if name in map_doc:
                content, spec = _named_value(map_doc[name], mapping_form=True)
                roles[name] = content
                if spec is not None:
                    named_specs[name] = spec
                else:
                    named_specs.pop(name, None)
        for key, value in map_doc.items():
            # Plain map custom keys are auto declarations; the
            # mapping form is accepted here as for roles. A null
            # or non-string/non-mapping value declares nothing
            # (the pre-BH19-19 reading, kept).
            if (
                type(key) is str
                and key.endswith("_token")
                and key not in SPECIAL_ROLE_ORDER
                and key not in ("add_bos_token", "add_eos_token")
                and (type(value) is str or type(value) is dict)
            ):
                content, spec = _named_value(value, mapping_form=True)
                if content is not None:
                    auto[key] = (content, spec)
        if "extra_special_tokens" in map_doc:
            map_extra = map_doc["extra_special_tokens"]
            if type(map_extra) is dict:
                # The map dict overwrites any config extra list in
                # the serving merge and updates the explicit
                # model-specific declarations (execute-verified,
                # BH18-1/BH19-19); the extra key is consumed, so a
                # map additional list may still convert below.
                extra_entries = None
                extra_present = False
                for key, entry in map_extra.items():
                    if type(key) is not str:
                        raise StackUnavailableError("special_tokens_unplumbable")
                    map_extra_dict[key] = _dict_form_value(entry)
            elif map_extra is None:
                # A map extra null overwrites the config list and
                # blocks a map additional conversion.
                extra_entries = []
                extra_present = True
            else:
                merged = list(extra_entries or [])
                merged.extend(_extra_entries(map_extra, map_form=True))
                extra_entries = merged
                extra_present = True
        if not extra_present and "additional_special_tokens" in map_doc:
            extra_entries = _extra_entries(map_doc["additional_special_tokens"], map_form=False)
            extra_present = True
    # Explicit resolution (BH20-12): collected declarations replace
    # a config msst whole; a map msst key overwrites explicit whole
    # (null clears, anything else is a serving TypeError, as is a
    # map extra dict updating the cleared null); otherwise the
    # config msst dict is explicit and malformed forms fail closed.
    explicit: dict[str, tuple[str, AddedTokenSpec | None]]
    if map_msst_present:
        if map_msst_value is not None or map_extra_dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        explicit = {}
    elif collected:
        explicit = collected
    else:
        msst = config.get("model_specific_special_tokens")
        if msst is None:
            explicit = {}
        elif type(msst) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        else:
            explicit = {}
            for key, entry in msst.items():
                if type(key) is not str:
                    raise StackUnavailableError("special_tokens_unplumbable")
                explicit[key] = _dict_form_value(entry)
    explicit.update(map_extra_dict)
    extra_contents = [content for content, _spec in extra_entries or []]
    if map_is_read and added_doc is not None:
        # BH19-16: added_tokens.json, read only when the config
        # carries no added_tokens_decoder. The special set is
        # serving's: truthy role values as resolved above (before
        # the dict-form role override below) plus the extra list.
        if type(added_doc) is not dict:
            raise StackUnavailableError("special_tokens_unplumbable")
        special_set = {value for value in roles.values() if value} | set(extra_contents)
        by_id: dict[int, AddedTokenSpec] = {}
        for content, declared_id in added_doc.items():
            if type(content) is not str or not content or type(declared_id) is not int:
                raise StackUnavailableError("special_tokens_unplumbable")
            is_special = content in special_set
            by_id[declared_id] = AddedTokenSpec(
                content=content,
                normalized=not is_special,
                special=is_special,
                declared_id=declared_id,
            )
        added_tokens = [by_id[key] for key in sorted(by_id)]
    # Final model-specific map: auto position, explicit value. A
    # standard-role key (only reachable via a dict form) overrides
    # the role instead of registering as model-specific.
    model_specific: dict[str, str] = {}
    for name, (content, spec) in {**auto, **explicit}.items():
        if spec is not None:
            named_specs[name] = spec
        else:
            named_specs.pop(name, None)
        if name in SPECIAL_ROLE_ORDER:
            roles[name] = content
        else:
            model_specific[name] = content
    if any(_model_specific_name_refused(name) for name in model_specific):
        raise StackUnavailableError("special_tokens_unplumbable")
    # BH29-11: an empty unk_token combined with an empty bos or
    # eos makes the serving load recurse to RecursionError
    # (execute-verified, wave 29 lane C: every such combination,
    # however declared -- config, map, or dict-form extra -- while
    # a lone empty role, empty bos+eos with a declared/absent unk,
    # and empty pad/sep/cls/mask/extra/model-specific values all
    # load and match). The lab's bare load admitted the shape, so
    # it measured a checkpoint serving cannot load at all. Refuse
    # the resolved combination here so every consumer resolving
    # declarations (primary loader, LocalHFBackend) fails closed
    # with the admission code instead of certifying it.
    if roles.get("unk_token") == "" and (
        roles.get("bos_token") == "" or roles.get("eos_token") == ""
    ):
        raise StackUnavailableError("special_tokens_unplumbable")
    extra_specs: dict[str, AddedTokenSpec] = {}
    for content, spec in extra_entries or []:
        if spec is not None:
            extra_specs[content] = spec
        else:
            extra_specs.pop(content, None)
    return DeclaredSpecials(
        roles=roles,
        extra=list(dict.fromkeys(extra_contents)),
        model_specific=model_specific,
        added_tokens=added_tokens,
        named_specs=named_specs,
        extra_specs=extra_specs,
        **_declared_tokenizer_attrs(
            config,
            map_doc if map_is_read else None,
            map_is_read=map_is_read,
            tokenizer_doc=tokenizer_doc,
        ),
    )


def refuse_undeclared_gpt2_default_roles(
    config_doc: dict[str, Any] | None,
    declared: DeclaredSpecials,
    model_config_doc: dict[str, Any] | None,
) -> None:
    """Refuse declared tokenizer classes a bare load cannot reproduce.

    BH29-10: BH28-1 made GPT2 admission refuse undeclared
    bos/eos/unk on the doctor/render path, but ``LocalHFBackend``
    construction -- the measuring path behind CLI run/transfer,
    MCP ``local_hf``, surface-noise, and verify ``--determinism``
    -- never consulted it, so an undeclared-defaults GPT2
    checkpoint still measured with the roles unset and
    ``<|endoftext|>`` encoded byte-wise while serving registers
    it as the bos/eos/unk default (execute-verified, wave 29
    lane C). BH30-4: the same divergence through an explicit
    declaration -- this gate refused only GPT2 names, but most
    other declared classes also register default specials in
    serving (GPTNeoX/Qwen2 length and encode diverge from the
    bare load; Bert fails the serving load), all-roles-declared
    included (GPTNeoX still registers a pad default), and no
    doctor gate precedes the measuring paths. The effective
    declared class (tokenizer_config first, then config.json,
    the serving precedence ``validate_tokenizer_class`` mirrors)
    is therefore allowlist-gated against doctor's allowlist plus
    the conditional GPT2 names, before the all-roles early
    return; bogus names and ``TokenizersBackend`` refuse too,
    doctor's adjudicated stricter stance, so a future registry
    class cannot silently enter measurement. The empty string
    blocks derivation and stays admitted when no config.json
    class rides behind it (on gpt2 serving instantiates that
    class over the empty declaration, execute-verified; on
    llama the refusal is a fail-closed over-refusal of a
    contradictory declaration). BH30-16: the tokenizer_config
    value is type-checked itself, so a falsy non-string
    (0/false/[]/{}/0.0) fails closed instead of slipping the
    ``or`` fallthrough into the empty-string branch while
    serving TypeErrors. An all-declared GPT2 stays admitted
    (empty-string declarations included: they are declarations,
    and the empty-unk combination is BH29-11's refusal in
    ``declared_specials_from_docs``), as does an allowlisted
    declaration. The GPT2/Llama conditional conditions beyond
    undeclared defaults (BPE model, canonical pipeline,
    split_special_tokens, padding section) remain doctor-only,
    as under BH29-10. An unprovable effective class -- an
    ``auto_map`` custom tokenizer class with undeclared roles --
    fails closed rather than guessing that no defaults are
    registered.
    """
    config = config_doc if type(config_doc) is dict else {}
    model_config = model_config_doc if type(model_config_doc) is dict else {}
    tok_class = config.get("tokenizer_class")
    hub = tok_class or model_config.get("tokenizer_class")
    if (
        # BH30-16: a non-string tokenizer_config class, falsy
        # included, is unprovable however config.json reads.
        ("tokenizer_class" in config and tok_class is not None and type(tok_class) is not str)
        # A non-string config.json class reached through the
        # fallthrough is likewise unprovable.
        or (hub is not None and type(hub) is not str)
        # BH30-4: a declared class outside doctor's allowlist
        # and the conditional GPT2 names registers serving
        # defaults (or fails the serving load) the bare load
        # cannot reproduce.
        or (
            hub
            and hub not in _TOKENIZER_CLASS_ALLOWLIST
            and hub not in _TOKENIZER_CLASS_CONDITIONAL
        )
    ):
        raise StackUnavailableError("special_tokens_unplumbable")
    if all(
        declared.roles.get(role) is not None for role in ("bos_token", "eos_token", "unk_token")
    ):
        return
    auto_map = config.get("auto_map")
    if type(auto_map) is dict:
        auto_map = auto_map.get("AutoTokenizer")
    if auto_map is not None:
        raise StackUnavailableError("special_tokens_unplumbable")
    if hub:
        effective_gpt2 = hub in _TOKENIZER_CLASS_CONDITIONAL
        if not effective_gpt2 and model_config.get("model_type") == "gpt2":
            # The incorrect-hub-class override: a model_name in
            # transformers' set makes serving instantiate the
            # registered GPT2 class over the declared one
            # (validate_tokenizer_class mirrors the same branch),
            # defaults included. Without the registry the shape
            # is unprovable and fails closed.
            model_name = model_config.get("model_name")
            if type(model_name) is str and model_name:
                _pin_hub_offline_env()
                try:
                    from transformers.models.auto.tokenization_auto import (
                        MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS,
                    )
                except Exception:  # noqa: BLE001 -- unprovable: fail closed
                    raise StackUnavailableError("special_tokens_unplumbable") from None
                effective_gpt2 = model_name in MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS
    elif "tokenizer_class" in config and tok_class is not None:
        # The empty string blocks config derivation in serving.
        effective_gpt2 = False
    else:
        effective_gpt2 = model_config.get("model_type") == "gpt2"
    if effective_gpt2:
        raise StackUnavailableError("special_tokens_unplumbable")


def tokenizer_ctor_kwargs(declared: DeclaredSpecials) -> dict[str, Any]:
    """Constructor kwargs for declared attributes (BH21-5, C21-4).

    add_bos_token/add_eos_token only take effect as constructor
    kwargs: transformers installs a TemplateProcessing
    post-processor at init, and the post-load property setter is a
    no-op (execute-verified). The bos/eos role values ride along
    only when the corresponding add flag is set, so registration
    order for every other shape is unchanged.
    """
    kwargs: dict[str, Any] = {
        "split_special_tokens": declared.split_special_tokens,
        "padding_side": declared.padding_side,
        "truncation_side": declared.truncation_side,
        "add_prefix_space": declared.add_prefix_space,
    }
    if declared.model_max_length is not None:
        kwargs["model_max_length"] = declared.model_max_length
    return kwargs


def install_add_special_post_processor(tokenizer: Any, declared: DeclaredSpecials) -> None:
    """Install serving's add_bos/add_eos post-processor (C21-4).

    Transformers installs a TemplateProcessing post-processor at
    init when add_bos_token/add_eos_token are constructor kwargs,
    replacing any post-processor tokenizer.json carries
    (execute-verified). Passing the role values as constructor
    kwargs would register a fresh bos/eos before added_tokens.json
    entries and move their ids, so the lab installs the identical
    post-processor after registration instead. A null role is inert
    in serving; an empty or whitespace-bearing content is refused
    (serving encodes unk / fails there). Contents must already be
    in the vocab.
    """
    parts: list[tuple[str, str]] = []
    if declared.add_bos_token and declared.roles.get("bos_token") is not None:
        parts.append(("bos", declared.roles["bos_token"] or ""))
    if declared.add_eos_token and declared.roles.get("eos_token") is not None:
        parts.append(("eos", declared.roles["eos_token"] or ""))
    if not parts and not declared.add_bos_eos_declared:
        # BH22-5: neither add flag was declared in the map, so
        # serving never passes them to its constructor and the
        # tokenizer.json post-processor survives its load. The
        # property setters rebuild that post-processor (deleting
        # its specials), so only the backing fields are set here;
        # the getters read them back for the plumb post-condition.
        for name, value in (
            ("add_bos_token", declared.add_bos_token),
            ("add_eos_token", declared.add_eos_token),
        ):
            setattr(tokenizer, f"_{name}", value)
            if not isinstance(getattr(type(tokenizer), name, None), property):
                # Test fakes carry plain attributes, not the property.
                setattr(tokenizer, name, value)
        return
    # Declared (explicit False included) or installing: serving's
    # constructor replaces the tokenizer.json post-processor, and
    # the setters reproduce that. Plain setattr is a no-op on the
    # real property (backing field below is load-bearing) and a
    # plain attribute on test fakes.
    tokenizer.add_bos_token = declared.add_bos_token
    tokenizer.add_eos_token = declared.add_eos_token
    tokenizer._add_bos_token = declared.add_bos_token
    tokenizer._add_eos_token = declared.add_eos_token
    if not parts:
        return
    vocab = tokenizer.get_vocab()
    special: list[tuple[str, int]] = []
    for _kind, content in parts:
        if not content or any(ch.isspace() for ch in content) or content not in vocab:
            raise StackUnavailableError("special_tokens_unplumbable")
        special.append((content, vocab[content]))
    bos = dict(parts).get("bos")
    eos = dict(parts).get("eos")
    single = " ".join(x for x in (bos, "$A", eos) if x)
    pair = " ".join(
        x
        for x in (
            bos,
            "$A",
            eos,
            f"{bos}:1" if bos else None,
            "$B:1",
            f"{eos}:1" if eos else None,
        )
        if x
    )
    from tokenizers.processors import TemplateProcessing

    tokenizer.backend_tokenizer.post_processor = TemplateProcessing(
        single=single, pair=pair, special_tokens=special
    )


def plumb_declared_specials(tokenizer: Any, declared: DeclaredSpecials) -> None:
    """Make a bare-loaded tokenizer carry the declared specials.

    Registers in serving order — added tokens, roles,
    model-specific specials, extra specials — so fresh ids match
    the serving load exactly (BH17-29, BH18-1, BH19-16/19).
    Model-specific names are plumbed as attributes (extending the
    instance ``SPECIAL_TOKENS_ATTRIBUTES`` exactly as serving's
    model-specific setter does), which is what defines the Jinja
    variables; empty-string declarations are set as attributes
    only (there is nothing to register). An ``added_tokens.json``
    spec whose declared id the bare load already carries (a
    ``tokenizer.json`` added token) is dropped, mirroring
    serving's by-id decoder overwrite.

    Flag semantics are serving's (BH20-5/13, execute-verified): a
    content the backend already carries as an added token
    (``tokenizer.json``, decoder, or ``added_tokens.json`` entry)
    is never re-registered by a named/extra declaration — its
    entry flags stand, except that a named declaration forces
    ``special=True`` (flipping an implicit ``normalized`` to
    False, as serving's ``AddedToken`` does); an extra-only
    declaration changes nothing. A fresh named/extra content
    registers with its mapping-form flag spec when declared in
    one, else serving's plain-string defaults. The post-condition
    is verified, never assumed: every declared role and
    model-specific name must read back equal, every non-empty
    model-specific and extra special must be registered (and
    ``""`` when an empty model-specific or extra value is
    declared), and every non-empty added token must be in the
    vocab, else
    ``StackUnavailableError("special_tokens_unplumbable")`` — the
    pre-fix suppress-and-proceed is what let divergent renders
    certify as clean (BH17-21/25).
    """
    # BH26-12: AddedToken import below must not freeze hub online.
    _pin_hub_offline_env()
    named_specs = declared.named_specs or {}
    extra_specs = declared.extra_specs or {}
    # BH21-5/C21-4: declared attributes before registration, as in
    # serving's init; verified by readback below (the padding_side
    # setter accepts bogus values, so resolution validated already).
    tokenizer.split_special_tokens = declared.split_special_tokens
    tokenizer.padding_side = declared.padding_side
    tokenizer.truncation_side = declared.truncation_side
    if declared.model_max_length is not None:
        tokenizer.model_max_length = declared.model_max_length
    tokenizer.add_prefix_space = declared.add_prefix_space
    # Snapshot the bare load's added entries before registering
    # anything: those are tokenizer.json's own added tokens.
    pre_existing = getattr(tokenizer, "added_tokens_decoder", None)
    pre_existing_by_content: dict[str, Any] = {}
    if type(pre_existing) is dict:
        for entry in pre_existing.values():
            content = getattr(entry, "content", None)
            if type(content) is str:
                pre_existing_by_content[content] = entry
    pre_existing_ids = set(pre_existing) if type(pre_existing) is dict else set()
    added_specs = [
        spec
        for spec in declared.added_tokens
        if spec.declared_id is None or spec.declared_id not in pre_existing_ids
    ]
    named_values = {
        value
        for value in [*declared.roles.values(), *declared.model_specific.values()]
        if type(value) is str and value
    }

    def _added_token(spec: AddedTokenSpec, *, named: bool = False) -> Any:
        from transformers import AddedToken

        special = spec.special or named
        normalized = spec.normalized
        if named and not spec.normalized_explicit:
            # Named forcing flips an implicit normalized (BH20-13).
            normalized = False
        return AddedToken(
            spec.content,
            single_word=spec.single_word,
            lstrip=spec.lstrip,
            rstrip=spec.rstrip,
            normalized=normalized,
            special=special,
        )

    try:
        register_added = [spec for spec in added_specs if spec.content]
        if register_added:
            tokenizer.add_tokens(
                [_added_token(spec, named=spec.content in named_values) for spec in register_added],
                special_tokens=False,
            )
        # Named forcing on tokenizer.json's own added entries:
        # special=True, every other flag as the backend carries it.
        force = [
            entry
            for content, entry in pre_existing_by_content.items()
            if content in named_values and not getattr(entry, "special", False)
        ]
        if force:
            from transformers import AddedToken

            tokenizer.add_tokens(
                [
                    AddedToken(
                        entry.content,
                        single_word=bool(entry.single_word),
                        lstrip=bool(entry.lstrip),
                        rstrip=bool(entry.rstrip),
                        normalized=bool(entry.normalized),
                        special=True,
                    )
                    for entry in force
                ],
                special_tokens=False,
            )
        if declared.model_specific:
            # Mirror serving's _set_model_specific_special_tokens:
            # extend a copy of the instance attribute list, never
            # the class attribute, before add_special_tokens (which
            # rejects keys it does not know).
            current = getattr(tokenizer, "SPECIAL_TOKENS_ATTRIBUTES", SPECIAL_ROLE_ORDER)
            attributes = (
                list(current) if type(current) in (list, tuple) else list(SPECIAL_ROLE_ORDER)
            )
            tokenizer.SPECIAL_TOKENS_ATTRIBUTES = attributes + [
                name for name in declared.model_specific if name not in attributes
            ]
        decoder = getattr(tokenizer, "added_tokens_decoder", None)
        existing_contents = (
            {
                entry.content
                for entry in decoder.values()
                if type(getattr(entry, "content", None)) is str
            }
            if type(decoder) is dict
            else set()
        )
        registration: dict[str, Any] = {}
        for name in SPECIAL_ROLE_ORDER:
            value = declared.roles.get(name)
            if type(value) is str and value and value not in existing_contents:
                spec = named_specs.get(name)
                registration[name] = _added_token(spec, named=True) if spec is not None else value
        for name, value in declared.model_specific.items():
            if value and value not in existing_contents:
                spec = named_specs.get(name)
                registration[name] = _added_token(spec, named=True) if spec is not None else value
        if registration:
            tokenizer.add_special_tokens(registration)
        # Extra specials register after named, as in serving, so a
        # duplicate content's extra form overwrites the named form.
        # They go through add_tokens, not add_special_tokens: the
        # latter forces special=True on mapping-form entries whose
        # declared special is False (BH20-5). Contents the backend
        # already carries are excluded (their flags stand,
        # BH20-13); the full extra list is restored as an attribute
        # below so all_special_tokens stays exact.
        extra_registration: list[Any] = []
        for value in declared.extra:
            if value and value not in existing_contents:
                spec = extra_specs.get(value)
                if spec is not None:
                    extra_registration.append(_added_token(spec))
                else:
                    from transformers import AddedToken

                    extra_registration.append(AddedToken(value, normalized=False, special=True))
        if extra_registration:
            tokenizer.add_tokens(extra_registration, special_tokens=False)
        for name in SPECIAL_ROLE_ORDER:
            value = declared.roles.get(name)
            if type(value) is str:
                setattr(tokenizer, name, value)
        for name, value in declared.model_specific.items():
            setattr(tokenizer, name, value)
        if declared.extra:
            tokenizer.extra_special_tokens = list(declared.extra)
        install_add_special_post_processor(tokenizer, declared)
    except Exception:  # noqa: BLE001 -- any plumb failure is the fixed code
        raise StackUnavailableError("special_tokens_unplumbable") from None
    declared_names: dict[str, str] = {
        name: value for name, value in declared.roles.items() if type(value) is str
    }
    declared_names.update(declared.model_specific)
    for name, value in declared_names.items():
        if getattr(tokenizer, name, None) != value:
            raise StackUnavailableError("special_tokens_unplumbable")
    wanted = [
        *[value for value in declared.model_specific.values() if value],
        *declared.extra,
    ]
    if any(value == "" for value in declared.model_specific.values()):
        wanted.append("")
    if wanted:
        registered = getattr(tokenizer, "all_special_tokens", None)
        if not isinstance(registered, (list, tuple)) or not set(wanted) <= set(registered):
            raise StackUnavailableError("special_tokens_unplumbable")
    for attr in (
        "split_special_tokens",
        "add_bos_token",
        "add_eos_token",
        "padding_side",
        "truncation_side",
        "add_prefix_space",
    ):
        if getattr(tokenizer, attr, None) != getattr(declared, attr):
            raise StackUnavailableError("special_tokens_unplumbable")
    if (
        declared.model_max_length is not None
        and getattr(tokenizer, "model_max_length", None) != declared.model_max_length
    ):
        raise StackUnavailableError("special_tokens_unplumbable")
    register_added = [spec for spec in added_specs if spec.content]
    if register_added:
        vocab = tokenizer.get_vocab()
        if type(vocab) is not dict or any(spec.content not in vocab for spec in register_added):
            raise StackUnavailableError("special_tokens_unplumbable")


class RenderWorkerError(Exception):
    """Base class for render-worker failures."""


class RenderFailed(RenderWorkerError):
    """The worker answered with an error/oversize status.

    Pair-level: the worker is alive and healthy; this one render (or
    encode) failed or exceeded the rendered cap. Degrades one pair to
    ``"unavailable"``, exactly like a render exception did pre-W4.
    """


class WorkerDied(RenderWorkerError):
    """The worker died or broke the protocol mid-request.

    Transport-level: timeout kill, EOF, a malformed or oversize frame.
    The current pair degrades; a fresh worker is spawned for the next
    request. Consecutive deaths trip the circuit breaker (see
    :class:`WorkerUnavailable`).
    """


class WorkerUnavailable(RenderWorkerError):
    """The section cannot be served at all; ``code`` is the detail.

    Raised when the worker cannot be spawned, when the init handshake
    reports a fixed failure (``transformers_not_installed`` /
    ``tokenizer_load_failed`` — the pre-W4 section details, carried
    verbatim), or when the circuit breaker trips
    (``render_worker_failed``, the one detail code W4 adds).
    """

    def __init__(self, code: str) -> None:
        """Init."""
        super().__init__(code)
        self.code = code


def _encode_frame(payload: dict[str, Any]) -> bytes:
    """Encode frame."""
    body = json.dumps(payload).encode("utf-8")
    return struct.pack(">I", len(body)) + body


def _send_frame(stream: IO[bytes], payload: dict[str, Any]) -> None:
    """Send a length-prefixed JSON frame."""
    _write_frame(stream, _encode_frame(payload))


def _write_frame(stream: IO[bytes], frame: bytes) -> None:
    # An unbuffered pipe may accept only part of the frame on each write.
    remaining = memoryview(frame)
    while remaining:
        sent = stream.write(remaining)
        if sent is None or sent <= 0:
            raise OSError("render worker pipe accepted no data")
        remaining = remaining[sent:]
    stream.flush()


def _read_exact(stream: IO[bytes], count: int) -> bytes | None:
    """Read exact."""
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream: IO[bytes]) -> dict[str, Any] | None:
    """Read one frame; ``None`` on EOF or an over-ceiling announcement.

    A malformed JSON body raises — the worker treats that as a dead
    channel and exits; the parent's reader thread classifies it as a
    closed worker.
    """
    header = _read_exact(stream, 4)
    if header is None:
        return None
    (size,) = struct.unpack(">I", header)
    if size > _MAX_FRAME_BYTES:
        return None
    body = _read_exact(stream, size)
    if body is None:
        return None
    parsed = json.loads(body)
    return parsed if type(parsed) is dict else None


class _FrameReader(threading.Thread):
    """Pump worker frames into a queue; any transport failure closes it.

    Runs as a daemon thread so the parent can wait on a frame with a
    deadline (the containment primitive the SIGALRM watchdog used to
    approximate, now portable to every thread and platform). A frame
    announcing more than the ceiling is a protocol violation: the pump
    stops without reading the body, so the parent never allocates on
    a hostile length prefix.
    """

    def __init__(self, stream: IO[bytes], inbox: queue.Queue[tuple[str, Any]]) -> None:
        """Init."""
        super().__init__(daemon=True, name="mpl-render-worker-reader")
        self._stream = stream
        self._inbox = inbox

    def run(self) -> None:
        """Run."""
        try:
            with self._stream as stream:
                while (frame := _read_frame(stream)) is not None:
                    self._inbox.put_nowait(("frame", frame))
        except Exception:  # noqa: BLE001 -- a broken pipe/frame is a closed worker
            return
        finally:
            with contextlib.suppress(queue.Full):
                self._inbox.put_nowait(("closed", None))


class _FrameWriter(threading.Thread):
    """Own stdin so the session can wait for a send with a deadline."""

    def __init__(self, stream: IO[bytes]) -> None:
        super().__init__(daemon=True, name="mpl-render-worker-writer")
        self._stream = stream
        self._pending: queue.Queue[tuple[bytes, queue.Queue[bool]] | None] = queue.Queue(maxsize=1)
        self._stopping = threading.Event()

    def submit(self, frame: bytes) -> queue.Queue[bool]:
        """Enqueue the session's single outstanding frame."""
        completed: queue.Queue[bool] = queue.Queue(maxsize=1)
        self._pending.put_nowait((frame, completed))
        return completed

    def stop(self) -> None:
        """Wake an idle writer or let an active writer exit after its send."""
        self._stopping.set()
        with contextlib.suppress(queue.Full):
            self._pending.put_nowait(None)

    def run(self) -> None:
        """Pump complete writes until the session closes or the pipe fails."""
        with self._stream as stream:
            if (
                sys.platform != "win32"
                and hasattr(signal, "pthread_sigmask")
                and hasattr(signal, "SIGPIPE")
            ):
                # This thread owns only internal pipe writes. Keep any SIGPIPE
                # from those writes blocked until the thread exits.
                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPIPE})
            while (job := self._pending.get()) is not None and not self._stopping.is_set():
                frame, completed = job
                try:
                    _write_frame(stream, frame)
                except (OSError, ValueError):
                    completed.put_nowait(False)
                    return
                completed.put_nowait(True)


def _exchange_frame(
    writer: _FrameWriter, inbox: queue.Queue[tuple[str, Any]], frame: bytes, timeout: float
) -> tuple[str, Any]:
    deadline = time.monotonic() + timeout
    written = writer.submit(frame)
    if not written.get(timeout=max(0, deadline - time.monotonic())):
        raise OSError("the render worker input pipe closed")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise queue.Empty
    reply = inbox.get(timeout=remaining)
    if time.monotonic() > deadline:
        raise queue.Empty
    return reply


# Wave-25/26/27/28/29/30 egress discipline (BH25-30, BH26-13/23/24/25,
# BH27 D-1..D-4/D-7, BH28-7/17/18/19/20/24, BH29-13..19,
# BH30-3/11/12): one rule for every
# child-env builder, byte-identical in every copy (the drift
# guard censuses the tree for copies and pins the whole block,
# constants and functions, not just the predicate; wrapper and
# allowlist builders are pinned behaviourally against the same
# discipline). Ambient credentials (exact, case-variant, and
# generic shapes -- including the BH28-17 ring: SSLKEYLOGFILE,
# GCONV_PATH, KRB5*, compiler/build flags, generic *_PROXY /
# *_PASSPHRASE / *_ASKPASS and identity/redirect shapes),
# redirect variables, interpreter/loader/git execution variables
# (the whole PYTHON namespace -- PYTHONPYCACHEPREFIX crafted
# bytecode and PYTHONOPTIMIZE assert-stripping included --
# PYTEST_*/COVERAGE_*/LD_*/DYLD_*/GIT_*/NODE_*/PERL*/RUBY*/
# OPENSSL_*), and the HOME family (operator config/token files)
# never reach a child; the eight proven opt-outs,
# PYTHONNOUSERSITE and PYTHONSAFEPATH are forced, never
# inherited. HOME is replaced with a fresh isolated directory
# per scrub call (BH28-18: never shared between children, so one
# child cannot plant token/config state for the next; never
# under ambient TMPDIR; removed at process exit), TMPDIR/TEMP/
# TMP point inside it, and USER/LOGNAME are neutral. Callers
# that legitimately need a home, temp dir or search path set an
# isolated one explicitly after scrubbing (fixed roots keep
# daemon fingerprints stable). Proxy and package-index variables
# pass through as host egress config, but embedded credentials
# (userinfo and sensitive query/fragment parameters) are
# stripped by default: only install/download children that must
# authenticate to the proxy/index keep them
# (keep_egress_credentials). NO_PROXY/no_proxy pass as host
# egress config with any embedded userinfo stripped the same
# way (BH30-12: a bypass-list entry can carry u:pass@host).
# This remains a
# denylist: a credential shape none of the names, prefixes,
# suffixes or substrings below recognise still passes, which is
# why foreign-code children use allowlists instead.
_EGRESS_OPT_OUTS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105 -- env flag, not a credential
    "DO_NOT_TRACK": "1",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_OFFLINE_MODE": "true",
    "LITELLM_TELEMETRY": "False",
}
# Host egress configuration that survives scrubbing (see above).
_EGRESS_KEPT_NAMES = frozenset(
    {"PIP_EXTRA_INDEX_URL", "PIP_INDEX_URL", "UV_DEFAULT_INDEX", "UV_INDEX_URL"}
)
# Retained egress variables that may embed userinfo credentials;
# scrubbing strips the userinfo unless the caller keeps it.
_EGRESS_CREDENTIAL_BEARING_NAMES = _EGRESS_KEPT_NAMES | frozenset(
    {"ALL_PROXY", "FTP_PROXY", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"}
)
_CREDENTIAL_NAMES = frozenset(
    {
        "ACTIONS_ID_TOKEN_REQUEST_URL",
        "ANT_OPTS",
        "APPDATA",
        "AR",
        "AWKPATH",
        "AWS_ACCESS_KEY_ID",
        "AWS_CONFIG_FILE",
        "BASH_ENV",
        "BROWSER",
        "CC",
        "CFLAGS",
        "CPP",
        "CPPFLAGS",
        "CXX",
        "CXXFLAGS",
        "DATABASE_URL",
        "DISPLAY",
        "DOCKER_CONFIG",
        "DOCKER_HOST",
        "EDITOR",
        "ENV",
        "EXINIT",
        "FCEDIT",
        "FONTCONFIG_FILE",
        "GCONV_PATH",
        "GNUPGHOME",
        "GOFLAGS",
        "GPG_AGENT_INFO",
        "HOME",
        "HOMEDRIVE",
        "HOMEPATH",
        "HOSTALIASES",
        "HOSTNAME",
        "IPYTHONDIR",
        "JDK_JAVA_OPTIONS",
        "KUBECONFIG",
        "LD",
        "LDFLAGS",
        "LESS",
        "LESSCLOSE",
        "LESSOPEN",
        "LOCALAPPDATA",
        "LOCALDOMAIN",
        "LOCPATH",
        "LOGNAME",
        "MAKEFLAGS",
        "MANPAGER",
        "MPLCONFIGDIR",
        "NETRC",
        "NLSPATH",
        "OLDPWD",
        "PAGER",
        "PGPASSFILE",
        "PWD",
        "PYTHONBREAKPOINT",
        "PYTHONEXECUTABLE",
        "PYTHONHOME",
        "PYTHONINSPECT",
        "PYTHONNOUSERSITE",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONUSERBASE",
        "PYTHONWARNINGS",
        "REDIS_URL",
        "RES_OPTIONS",
        "RUSTFLAGS",
        "SBT_OPTS",
        "SHELL",
        "SHLVL",
        "SSH_ASKPASS",
        "SSLKEYLOGFILE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SUDO_ASKPASS",
        "SUDO_USER",
        "TCLLIBPATH",
        "TEMP",
        "TMP",
        "TMPDIR",
        "TZDIR",
        "USER",
        "USERPROFILE",
        "VIMINIT",
        "VISUAL",
        "WAYLAND_DISPLAY",
        "WGETRC",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "ZDOTDIR",
        "_",
        "_JAVA_OPTIONS",
        "ANSIBLE_CONFIG",
        "ANSIBLE_REMOTE_USER",
        "ASAN_OPTIONS",
        "BASHOPTS",
        "BUN_INSTALL",
        "CCACHE_DIR",
        "CDPATH",
        "CHICKEN_REPOSITORY",
        "CLASSPATH",
        "COMPOSE_FILE",
        "COMPOSE_PROJECT_NAME",
        "CVSROOT",
        "DD_ENV",
        "DENO_DIR",
        "DISTCC_HOSTS",
        "DOTNET_ROOT",
        "FLY_ORG",
        "FNM_DIR",
        "GCLOUD_PROJECT",
        "GCOV_PREFIX",
        "GLIBC_TUNABLES",
        "GLOBIGNORE",
        "GNOME_KEYRING_CONTROL",
        "GO111MODULE",
        "GOCACHE",
        "GOINSECURE",
        "GOMODCACHE",
        "GONOSUMCHECK",
        "GONOSUMDB",
        "GOOGLE_CLOUD_PROJECT",
        "GOPATH",
        "GOPROXY",
        "GOSUMDB",
        "GPG_TTY",
        "GSSAPI_CONFIG",
        "GUILE_LOAD_PATH",
        "HATCH_DATA_DIR",
        "HEIMDAL_CONFIG",
        "HELM_REGISTRY_CONFIG",
        "HGRCPATH",
        "HISTFILE",
        "HOMEBREW_PREFIX",
        "ICECC_VERSION",
        "IFS",
        "INFOPATH",
        "INPUTRC",
        "INVOCATION_ID",
        "JOURNAL_STREAM",
        "JULIA_DEPOT_PATH",
        "KSH_ENV",
        "KUBECACHEDIR",
        "LDAPCONF",
        "LDAPPASS",
        "LDAPRC",
        "LISTEN_FDS",
        "LSAN_OPTIONS",
        "MALLOC_CHECK_",
        "MAMBA_ROOT_PREFIX",
        "MANPATH",
        "MATLABPATH",
        "MAXIMA_PREFIX",
        "MICROMAMBA_EXE",
        "MSAN_OPTIONS",
        "MYSQL_USER",
        "NEW_RELIC_APP_NAME",
        "NOTIFY_SOCKET",
        "NSSDB",
        "NUGET_PACKAGES",
        "NVM_DIR",
        "OCTAVE_PATH",
        "OS_PROJECT_NAME",
        "OS_USERNAME",
        "P11_KIT_CONFIG",
        "P4PORT",
        "P4USER",
        "PGDATABASE",
        "PGHOST",
        "PGOPTIONS",
        "PGPORT",
        "PGSERVICE",
        "PGSSLMODE",
        "PGUSER",
        "PKCS11_MODULE",
        "PROMPT_COMMAND",
        "PS4",
        "RACKETPLTCOLLECTS",
        "R_LIBS",
        "R_LIBS_USER",
        "SASL_PATH",
        "SCCACHE_DIR",
        "SENTRY_ENVIRONMENT",
        "SHELLOPTS",
        "SOFTHSM2_CONF",
        "SSH_CONFIG",
        "SSL_CERT_PATH",
        "SSL_CIPHER_LIST",
        "SVN_CONFIG_DIR",
        "SWIFT_USERNAME",
        "SYSTEMD_PAGER",
        "TCL_LIBRARY",
        "TERMINFO",
        "TERMINFO_DIRS",
        "TF_DATA_DIR",
        "TF_PLUGIN_CACHE_DIR",
        "TK_LIBRARY",
        "TSAN_OPTIONS",
        "TWINE_USERNAME",
        "UBSAN_OPTIONS",
        "VCPKG_ROOT",
        "VERCEL_ORG_ID",
        "WATCHDOG_USEC",
        "XDG_CONFIG_DIRS",
        "XDG_CURRENT_DESKTOP",
        "XDG_DATA_DIRS",
        "XDG_MENU_PREFIX",
        "YARN_CACHE_FOLDER",
        # BH30-11 ring round 2: systemd spoof siblings, toolchain
        # execution names, credential/config carriers, identity.
        "AT_SPI_BUS_ADDRESS",
        "CLIENTNAME",
        "COMSPEC",
        "COMPUTERNAME",
        "FIGNORE",
        "GCP_PROJECT",
        "GOOGLE_PROJECT",
        "GONOSUMDB2",
        "GSSAPI_MECH",
        "HATCH_ENV",
        "HOMESHARE",
        "HOSTFILE",
        "HOSTNAME2",
        "KIND_EXPERIMENTAL_PROVIDER",
        "LDR_CNTRL",
        "LIBPATH",
        "LINKER",
        "LOGONSERVER",
        "MAIL",
        "MAILPATH",
        "MFLAGS",
        "NETRC_FILE",
        "NM",
        "OBJCOPY",
        "PATHEXT",
        "PIPEWIRE_REMOTE",
        "PS0",
        "PS1",
        "PS2",
        "RANLIB",
        "RUSTC",
        "SHLIB_PATH",
        "STRIP",
        "TMOUT",
        "USERDOMAIN",
        "USERNAME",
        "WINDOWID",
        "_RLD_LIST",
    }
)
_CREDENTIAL_SUFFIXES = (
    "_ACCESS",
    "_ACCOUNT_ID",
    "_ADDR",
    "_API_BASE",
    "_API_KEYS",
    "_ASKPASS",
    "_BASE_URL",
    "_BROWSER",
    "_CERT",
    "_CLIENT_ID",
    "_CONFIG_FILE",
    "_CONNECTION",
    "_CONNECTION_STRING",
    "_CONNECT_STRING",
    "_EDITOR",
    "_ENDPOINT",
    "_ENDPOINTS",
    "_GATEWAY",
    "_HOME",
    "_HOST",
    "_INDEX",
    "_KEY",
    "_KEYS",
    "_KEYSTORE",
    "_KEY_ID",
    "_LOGIN",
    "_MIRROR",
    "_MNEMONIC",
    "_OTP",
    "_PASS",
    "_PASSPHRASE",
    "_PASS_ID",
    "_PEM",
    "_PIN",
    "_PROXY",
    "_PWD",
    "_REFRESH",
    "_REGISTRY",
    "_SALT",
    "_SEED",
    "_SERVER",
    "_SESSION",
    "_SESSIONS",
    "_SESSION_ID",
    "_SIGNATURE",
    "_SUBSCRIPTION_ID",
    "_TENANT_ID",
    "_URI",
    "_URL",
    "_VAULT",
    "_2FA",
    "_BACKUP_CODE",
    "_BIP39",
    "_CIPHER",
    "_CRED",
    "_CREDS",
    "_DECRYPT",
    "_DID",
    "_ENTROPY",
    "_HMAC",
    "_IDENTITY",
    "_IDENTITY_FILE",
    "_INVITE",
    "_KEYFILE",
    "_MAC",
    "_MFA",
    "_NONCE",
    "_OPTIONS",
    "_PWD_FILE",
    "_RECOVERY",
    "_SHADOW",
    "_TOTP",
    "_WALLET",
    "_XPUB",
    "_XPRV",
    "FLAGS",
    "_WRAPPER",
    "_HEADERS",
    "_PROJECT",
    "_ENTITY",
    "_USERNAME",
    "_USER_ID",
    "_CONFIG_DIR",
    "_CONFIG_PATH",
)
_CREDENTIAL_SUBSTRINGS = (
    "APIKEY",
    "ASKPASS",
    "AUTH",
    "BEARER",
    "CONNECTION",
    "COOKIE",
    "CREDENTIAL",
    "DSN",
    "ENCRYPTION",
    "JWT",
    "KEYLOG",
    "KEYSTORE",
    "MNEMONIC",
    "PASSPHRASE",
    "PASSWD",
    "PASSWORD",
    "PRIVATE",
    "SECRET",
    "SESSION",
    "SIGNING",
    "TOKEN",
    "WEBHOOK",
    "BIP39",
    "CIPHER",
    "ENTROPY",
    "HMAC",
    "IDENTITY",
    "KEYFILE",
    "NONCE",
    "RECOVERY",
    "SHADOW",
    "TOTP",
    "WALLET",
)
# Whole provider/tool namespaces are ambient-decided surface: strip
# the namespace, then force back only the proven opt-outs (and any
# isolated value a caller sets explicitly after scrubbing). The
# PIP_/UV_ namespaces keep only the index names above; PYTHON
# (no underscore) covers every interpreter variable, present and
# future, including PYTHONPYCACHEPREFIX/PYTHONOPTIMIZE.
_CREDENTIAL_PREFIXES = (
    "AGE_",
    "ANTHROPIC_",
    "AWS_",
    "AZURE_",
    "CARGO_",
    "CMAKE_",
    "COCOINDEX_",
    "CONDA_",
    "CONSUL_",
    "COVERAGE_",
    "DBUS_",
    "DOCKER_",
    "DYLD_",
    "FONTCONFIG_",
    "GEMINI_",
    "GIT_",
    "GNUTLS_",
    "GRADLE_",
    "HF_",
    "HUGGINGFACE_",
    "JAVA_",
    "JUPYTER_",
    "KRB5",
    "LD_",
    "LITELLM_",
    "LUA_",
    "MAVEN_",
    "NODE_",
    "NOMAD_",
    "NPM_",
    "OPENAI_",
    "OPENSSL_",
    "PERL",
    "PIP_",
    "PKG_CONFIG_",
    "PLAYWRIGHT_",
    "PYTEST_",
    "PYTHON",
    "RUBY",
    "RUSTUP_",
    "SENTENCE_TRANSFORMERS_",
    "SESSION_",
    "SOPS_",
    "TRANSFORMERS_",
    "UV_",
    "VAULT_",
    "VLLM_",
    "ANSIBLE_",
    "BASH_FUNC_",
    "BUILDKITE_",
    "CLOUDSDK_",
    "COMPOSE_",
    "DD_",
    "GH_",
    "GITHUB_",
    "GITLAB_",
    "GNOME_KEYRING",
    "JENKINS_",
    "JOURNALD_",
    "KUBE",
    "LANGSMITH_",
    "LISTEN_",
    "MLFLOW_",
    "NOTIFY_",
    "OTEL_",
    "PKEXEC_",
    "SUDO_",
    "WANDB_",
    "WATCHDOG_",
    "GPG_",
    "HELM_",
    "LDAP",
    "NEW_RELIC_",
    "PKCS11_",
    "SENTRY_",
    "SSH_",
    "SSL_",
    "SVN_",
    "SYSTEMD_",
    "TF_",
    "TWINE_",
    "XDG_",
)
_REDIRECT_NAMES = frozenset(
    {
        "CURL_CA_BUNDLE",
        "HUGGINGFACE_CO_STAGING",
        "PIP_CONFIG_FILE",
        "REQUESTS_CA_BUNDLE",
        "UV_CONFIG_FILE",
        "VIRTUAL_ENV",
    }
)
# Fresh isolated HOME per scrub call (BH28-18). Every created
# home is registered for removal at process exit; a child that
# outlives the parent (the ccc daemon) runs under its wrapper's
# fixed root, never under a scrub home, so exit cleanup cannot
# pull a live daemon's home away.
_ISOLATED_HOMES: list[str] = []
_ISOLATED_HOME_CLEANUP_REGISTERED = False


def _cleanup_isolated_homes() -> None:
    import shutil

    while _ISOLATED_HOMES:
        shutil.rmtree(_ISOLATED_HOMES.pop(), ignore_errors=True)


def _fresh_isolated_home() -> str:
    """A new 0700 isolated HOME, never under ambient TMPDIR."""
    global _ISOLATED_HOME_CLEANUP_REGISTERED
    import atexit
    import tempfile

    base: str | None = None
    if os.name == "nt":
        system_root = os.environ.get("SYSTEMROOT", "")
        candidate = os.path.join(system_root, "Temp") if system_root else ""
        base = candidate if candidate and os.path.isdir(candidate) else None
    elif os.path.isdir("/tmp"):  # noqa: S108 # nosec B108 -- mkdtemp 0700 subdir; ambient TMPDIR must not place it
        base = "/tmp"  # noqa: S108 # nosec B108 -- see above
    # BH29-15: the fallback must never land under ambient
    # TMPDIR/TEMP/TMP. tempfile caches its tempdir on first use
    # and reads those variables then, so a bare mkdtemp() in a
    # fresh process inherits the ambient placement. Scrub them
    # (and the cache) around the fallback call, then restore.
    home = None
    if base is not None:
        try:
            home = tempfile.mkdtemp(prefix="mpl-isolated-home-", dir=base)
        except OSError:
            home = None
    if home is None:
        saved = {
            name: os.environ.pop(name) for name in ("TMPDIR", "TEMP", "TMP") if name in os.environ
        }
        tempfile.tempdir = None
        try:
            home = tempfile.mkdtemp(prefix="mpl-isolated-home-")
        finally:
            os.environ.update(saved)
            tempfile.tempdir = None
    os.mkdir(os.path.join(home, "tmp"), 0o700)
    _ISOLATED_HOMES.append(home)
    if not _ISOLATED_HOME_CLEANUP_REGISTERED:
        atexit.register(_cleanup_isolated_homes)
        _ISOLATED_HOME_CLEANUP_REGISTERED = True
    return home


def _is_credential_or_redirect(name: str) -> bool:
    upper = name.upper()
    if upper in _EGRESS_KEPT_NAMES or upper in _EGRESS_CREDENTIAL_BEARING_NAMES:
        return False
    if upper == "NO_PROXY":
        return False
    return (
        upper in _CREDENTIAL_NAMES
        or upper in _REDIRECT_NAMES
        or upper in _EGRESS_OPT_OUTS
        or upper.startswith(_CREDENTIAL_PREFIXES)
        or upper.endswith(_CREDENTIAL_SUFFIXES)
        or any(part in upper for part in _CREDENTIAL_SUBSTRINGS)
    )


_SENSITIVE_QUERY_KEYS = (
    "accesskey",
    "accesskeyid",
    "accesstoken",
    "accountkey",
    "apikey",
    "auth",
    "authorization",
    "bearer",
    "clientsecret",
    "cookie",
    "credential",
    "csrf",
    "encryptionkey",
    "jwt",
    "masterkey",
    "nonce",
    "passwd",
    "password",
    "private",
    "privatekey",
    "refresh",
    "secret",
    "secretkey",
    "session",
    "signature",
    "signingkey",
    "storagekey",
    "token",
    "xsrf",
)
# Short sensitive spellings match as a whole key token
# (user_pwd, access_key, x-sig, otp_code) or as a key suffix
# (mysig, userpwd), never as a bare substring: monkey/signal
# stay benign (BH29-16), BH30-12 closes the token forms.
_SENSITIVE_QUERY_TOKENS = frozenset(
    {"code", "csrf", "key", "otp", "pass", "pin", "pwd", "sas", "sig", "xsrf"}
)


def _is_sensitive_query_key(key: str) -> bool:
    # BH29-16: percent-encoded (%74oken) and hyphenated
    # (api-key, x-api-key) spellings normalise to the same key.
    import re
    from urllib.parse import unquote_plus

    decoded = unquote_plus(key).lower()
    normalised = "".join(char for char in decoded if char.isalnum())
    tokens = [token for token in re.split(r"[^a-z0-9]+", decoded) if token]
    if any(token in _SENSITIVE_QUERY_TOKENS for token in tokens):
        return True
    if normalised in _SENSITIVE_QUERY_TOKENS:
        return True
    if normalised.endswith(("pass", "pwd", "sig")) and len(normalised) > 4:
        return True
    return any(
        part == normalised or (len(part) > 3 and part in normalised)
        for part in _SENSITIVE_QUERY_KEYS
    )


def _scrub_nested_value(value: str) -> str | None:
    """Scrub a parameter value carrying nested userinfo.

    Returns None when the value must be dropped whole
    (percent-encoded nested userinfo or an encoded separator
    smuggling a sensitive parameter, BH30-12).
    """
    from urllib.parse import unquote_plus

    decoded = unquote_plus(value)
    if decoded != value:
        # ?x=1%26token%3D<secret>: the decoded form carries a
        # second, sensitive parameter behind an encoded
        # separator; it cannot be re-encoded safely, drop it.
        for chunk in decoded.replace(";", "&").split("&")[1:]:
            if _is_sensitive_query_key(chunk.partition("=")[0]):
                return None
        if "@" in decoded and "@" not in value:
            return None
    if "@" in value and ("://" in value or value.startswith("//") or ":" in value.split("@", 1)[0]):
        return _strip_url_userinfo(value)
    return value


def _scrub_query_params(text: str) -> str:
    import re

    kept: list[str] = []
    for param in re.split(r"[&;]", text):
        key, separator, value = param.partition("=")
        if _is_sensitive_query_key(key):
            continue
        if separator and ("@" in value or "%40" in value.lower() or "%26" in value.lower()):
            scrubbed = _scrub_nested_value(value)
            if scrubbed is None:
                continue
            param = f"{key}={scrubbed}"
        kept.append(param)
    return "&".join(kept)


def _strip_url_userinfo(value: str) -> str:
    """Drop credentials from a proxy/index URL (BH27 D-4, BH28-19).

    Only the authority is rewritten: an ``@`` in the path, query,
    fragment or after a backslash never promotes a new host, and
    the destination a child would have used is preserved.
    Scheme-less spellings (``user:pass@host:port``) and backslash
    scheme spellings (``https:/\\\\user:pass@host``) are handled;
    sensitive query/fragment parameters (``?token=...``) are
    dropped. List-valued spellings (comma, semicolon or
    whitespace separated, BH30-12) scrub every entry, and matrix
    parameter values carrying nested userinfo are scrubbed like
    query values. A credential embedded as a bare path segment
    cannot be distinguished from a path and is not claimed here.
    """
    # BH30-12: list-valued proxy/index/NO_PROXY spellings: every
    # entry is scrubbed, not just the first authority. A comma
    # or whitespace inside a single URL's path/query scrubs to
    # itself unless an entry carries userinfo, which is exactly
    # the credential being removed.
    for separator in (",", " ", "\t"):
        if separator in value:
            return separator.join(
                _strip_url_userinfo(entry) if entry else entry for entry in value.split(separator)
            )
    if ";" in value:
        head, _, rest = value.partition(";")
        # A semicolon list (proxy;proxy) has a scheme or userinfo
        # in a later entry; a matrix parameter (path;key=value)
        # is handled below, where values are scrubbed too.
        if "://" in rest or rest.startswith("//"):
            return ";".join(_strip_url_userinfo(entry) for entry in value.split(";"))
    # BH29-16: matrix parameters are scrubbed below; a bare
    # fragment (like a bare path segment) cannot be distinguished
    # from a legitimate anchor and is the stated bound, while
    # key=value fragment parameters are scrubbed like the query.
    main, hash_separator, fragment = value.partition("#")
    main, query_separator, query = main.partition("?")
    if main.startswith("//"):
        prefix, rest = "//", main[2:]
    elif "://" in main:
        scheme, separator, rest = main.partition("://")
        prefix = f"{scheme}{separator}"
    else:
        prefix, rest = "", main
        colon = main.find(":")
        if colon > 0 and main[0].isalpha():
            scheme = main[:colon]
            after = main[colon + 1 :]
            slashes = len(after) - len(after.lstrip("/\\"))
            if slashes and all(char.isalnum() or char in "+.-" for char in scheme):
                prefix, rest = main[: colon + 1 + slashes], after[slashes:]
    end = len(rest)
    for delimiter in ("/", "\\"):
        index = rest.find(delimiter)
        if index != -1:
            end = min(end, index)
    authority, tail = rest[:end], rest[end:]
    if "@" in authority:
        authority = authority.rpartition("@")[2]
    if ";" in tail:
        segments = tail.split(";")
        kept_segments = [segments[0]]
        for segment in segments[1:]:
            key, separator, segment_value = segment.partition("=")
            if _is_sensitive_query_key(key):
                continue
            if separator and (
                "@" in segment_value
                or "%40" in segment_value.lower()
                or "%26" in segment_value.lower()
            ):
                # BH30-12: matrix values get the query treatment;
                # nested userinfo there retained whole before.
                scrubbed = _scrub_nested_value(segment_value)
                if scrubbed is None:
                    continue
                segment = f"{key}={scrubbed}"
            elif "@" in segment and ":" in segment.split("@", 1)[0]:
                segment = _strip_url_userinfo(segment)
            kept_segments.append(segment)
        tail = ";".join(kept_segments)
    rebuilt = prefix + authority + tail
    if query_separator:
        scrubbed_query = _scrub_query_params(query)
        if scrubbed_query:
            rebuilt = f"{rebuilt}?{scrubbed_query}"
    if hash_separator:
        scrubbed_fragment = _scrub_query_params(fragment) if "=" in fragment else fragment
        if scrubbed_fragment:
            rebuilt = f"{rebuilt}#{scrubbed_fragment}"
    return rebuilt


def _ensure_fixed_root(path: str) -> str:
    """Create/repair a fixed HOME/TMP root, refusing symlinks.

    BH30-3: a prior child sharing a fixed root can replace the
    root itself with a symlink to the operator home; the old
    mkdir(exist_ok=True)+chmod(0700) then handed the next child
    the operator home as its "isolated" HOME and chmodded the
    target. Fail closed instead: a symlink, a regular file, a
    dangling link, or any non-directory at the root raises
    OSError and no child env is built. The mode repair goes
    through a no-follow directory fd where the platform has
    one, so chmod can never follow a swapped-in link. The
    parent chain is the operator-supplied root (cache/work
    dir); only the final component is the fixed root a prior
    child can replace, and that is the component refused here.
    """
    import stat as _stat

    try:
        info = os.lstat(path)
    except FileNotFoundError:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            info = os.lstat(path)
        else:
            info = os.lstat(path)
    if _stat.S_ISLNK(info.st_mode) or not _stat.S_ISDIR(info.st_mode):
        raise OSError(f"fixed isolated root is not a real directory: {path}")
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    if flags and hasattr(os, "fchmod"):
        fd = os.open(path, os.O_RDONLY | flags)
        try:
            if not _stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(f"fixed isolated root is not a real directory: {path}")
            os.fchmod(fd, 0o700)
        finally:
            os.close(fd)
    else:  # Windows: no no-follow fd; the lstat above refused links.
        os.chmod(path, 0o700)
    return path


def _scrubbed_child_env(
    *, offline: bool = True, keep_egress_credentials: bool = False
) -> dict[str, str]:
    """Ambient env minus credentials/redirects/execution surface.

    ``offline=False`` is only for the ccc first-download arm: both
    offline spellings are absent (never ambient-decided) while the
    other six opt-outs stay forced. ``keep_egress_credentials``
    is only for install/download children (ccc/crawl/sdist pip
    installs) that must authenticate to the ambient proxy/index;
    every other child gets the same egress config with embedded
    credentials stripped (BH27 D-4, BH28-7/19). HOME/USERPROFILE
    are a fresh isolated directory per call, TMPDIR/TEMP/TMP
    point inside it, USER/LOGNAME are neutral, and
    PYTHONSAFEPATH/PYTHONNOUSERSITE are forced (BH28-18/24).
    Matching is case-insensitive, so lowercase spellings of
    stripped/forced names never survive (BH26 Windows-case lead;
    on Windows ``os.environ`` itself is case-insensitive, so
    kept-name duplicates cannot arise from the ambient env there,
    and on POSIX both spellings are legitimately distinct, e.g.
    ``no_proxy``/``NO_PROXY``).
    """
    result = {
        key: value for key, value in os.environ.items() if not _is_credential_or_redirect(key)
    }
    if not keep_egress_credentials:
        for key in list(result):
            if key.upper() in _EGRESS_CREDENTIAL_BEARING_NAMES:
                result[key] = _strip_url_userinfo(result[key])
    home = _fresh_isolated_home()
    result["HOME"] = home
    result["USERPROFILE"] = home
    isolated_tmp = os.path.join(home, "tmp")
    result["TMPDIR"] = isolated_tmp
    result["TEMP"] = isolated_tmp
    result["TMP"] = isolated_tmp
    result["USER"] = "mpl-isolated"
    result["LOGNAME"] = "mpl-isolated"
    result.update(_EGRESS_OPT_OUTS)
    result["PYTHONNOUSERSITE"] = "1"
    result["PYTHONSAFEPATH"] = "1"
    if not offline:
        result.pop("HF_HUB_OFFLINE", None)
        result.pop("TRANSFORMERS_OFFLINE", None)
    return result


def _worker_environment() -> dict[str, str]:
    """Child env for the render worker: ambient minus HF egress surface.

    The worker imports transformers but loads only a local
    ``tokenizer_file=``; stripping HF tokens and forcing offline /
    telemetry opt-outs (BH24-24) means a future hub-id regression
    cannot egress with an ambient credential. Unrelated ambient
    settings pass through untouched.
    """
    # BH25-30/36: full scrub (GitHub/DeepSource/OpenAI and generic
    # credential shapes included) and all eight opt-outs forced,
    # litellm trio included -- same discipline as every builder.
    # BH26-13: ambient PYTHONPATH is stripped by the scrub, so the
    # one legitimate search path -- this package's own root, derived
    # from __file__, never the shell -- is set explicitly, and
    # PYTHONSAFEPATH keeps the caller's cwd off sys.path so a
    # checkpoint directory cannot shadow the worker module.
    env = _scrubbed_child_env()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    env["PYTHONSAFEPATH"] = "1"
    return env


class RenderSession:
    """Parent-side client for one per-invocation render worker.

    One session serves one doctor-section call and is used from one
    thread. Requests are single-flight. The deadline covers the send
    and reply. The session owns the worker lifecycle:
    spawn + init handshake (:meth:`start`), respawn after a death,
    the consecutive-death circuit breaker, and reap-on-close.
    """

    def __init__(
        self,
        tokenizer_file: str,
        template: str,
        bos_token: str | None,
        *,
        eos_token: str | None = None,
        pad_token: str | None = None,
        unk_token: str | None = None,
        sep_token: str | None = None,
        cls_token: str | None = None,
        mask_token: str | None = None,
        extra_special_tokens: tuple[str, ...] = (),
        model_specific_special_tokens: tuple[tuple[str, str], ...] = (),
        added_tokens: tuple[AddedTokenSpec, ...] = (),
        named_specs: tuple[tuple[str, AddedTokenSpec], ...] = (),
        extra_specs: tuple[tuple[str, AddedTokenSpec], ...] = (),
        split_special_tokens: bool = False,
        add_bos_token: bool = False,
        add_eos_token: bool = False,
        padding_side: str = "right",
        truncation_side: str = "right",
        model_max_length: int | None = None,
        add_prefix_space: bool = False,
        add_bos_eos_declared: bool = False,
        budget_s: float = _DEFAULT_BUDGET_S,
        argv: tuple[str, ...] | None = None,
    ) -> None:
        """Init."""
        if not math.isfinite(budget_s) or budget_s <= 0:
            # The pre-W4 watchdog treated a non-positive/non-finite
            # budget as "disabled" — a documented escape hatch the
            # worker design deliberately removes (the deadline is
            # structural now). Refuse the value instead of letting it
            # reach a queue wait, where inf would block forever and
            # nan would behave arbitrarily.
            raise InvalidInputError("render budget must be positive and finite")
        self._tokenizer_file = tokenizer_file
        self._template = template
        self._bos_token = bos_token
        self._eos_token = eos_token
        self._pad_token = pad_token
        self._unk_token = unk_token
        self._sep_token = sep_token
        self._cls_token = cls_token
        self._mask_token = mask_token
        self._extra_special_tokens = extra_special_tokens
        self._model_specific_special_tokens = model_specific_special_tokens
        self._added_tokens = added_tokens
        self._named_specs = named_specs
        self._extra_specs = extra_specs
        self._split_special_tokens = split_special_tokens
        self._add_bos_token = add_bos_token
        self._add_eos_token = add_eos_token
        self._padding_side = padding_side
        self._truncation_side = truncation_side
        self._model_max_length = model_max_length
        self._add_prefix_space = add_prefix_space
        self._add_bos_eos_declared = add_bos_eos_declared
        self._budget_s = budget_s
        self._argv = argv if argv is not None else WORKER_ARGV
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader: _FrameReader | None = None
        self._writer: _FrameWriter | None = None
        self._inbox: queue.Queue[tuple[str, Any]] | None = None
        self._deaths = 0
        self._failed_code: str | None = None
        self._closed = False

    def __enter__(self) -> RenderSession:
        """Enter."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Exit."""
        self.close()

    def start(self) -> None:
        """Spawn the worker and run the init handshake.

        Raises :class:`WorkerUnavailable` with the section detail the
        caller should report: the pre-W4 codes for a missing
        transformers or an unloadable tokenizer, or
        ``render_worker_failed`` when the worker itself cannot run.
        """
        self._ensure_worker()

    def render(self, conversation: list[dict[str, str]]) -> str:
        """Render one conversation using the owned worker.

        Parameters
        ----------
        conversation
            List of role/content message dictionaries.

        Returns
        -------
        str
            Text rendered by the worker's admitted template.

        Raises
        ------
        RenderFailed
            The worker returns an unsuccessful render response.
        RenderWorkerError
            The owned worker is unavailable or its protocol fails.
        """
        reply = self._request({"op": "render", "conversation": conversation})
        if reply.get("status") == "ok":
            text = reply.get("text")
            if type(text) is str:
                return text
        if reply.get("status") == "oversize":
            # Keep the oversize outcome distinguishable from a render
            # error: the template rendered, its output exceeded the
            # cap (wave-17 lead; the two outcomes were collapsed).
            raise RenderFailed("render_oversize")
        raise RenderFailed(str(reply.get("code", "render_failed")))

    def encode(self, text: str) -> tuple[int, ...]:
        """Encode text with the owned worker's checkpoint tokenizer.

        Parameters
        ----------
        text
            Exact text to encode.

        Returns
        -------
        tuple[int, ...]
            Validated integer token sequence returned by the worker.

        Raises
        ------
        RenderFailed
            The worker returns an unsuccessful encode response or malformed IDs.
        RenderWorkerError
            The owned worker is unavailable or its protocol fails.
        """
        reply = self._request({"op": "encode", "text": text})
        if reply.get("status") == "ok":
            ids = reply.get("ids")
            if type(ids) is list and all(type(i) is int for i in ids):
                return tuple(ids)
        raise RenderFailed(str(reply.get("code", "encode_failed")))

    def close(self) -> None:
        """Kill and reap the worker if one is alive; idempotent."""
        self._closed = True
        self._kill()

    def _ensure_worker(self) -> None:
        """Ensure worker."""
        if self._closed:
            raise RenderWorkerError("render session is closed")
        if self._failed_code is not None:
            raise WorkerUnavailable(self._failed_code)
        if self._proc is None:
            try:
                self._spawn_and_init()
            except WorkerUnavailable as exc:
                # Latch: a worker that cannot initialize will not start
                # succeeding inside the same section call.
                self._failed_code = exc.code
                raise

    def _spawn_and_init(self) -> None:
        """Spawn and init."""
        try:
            # Fixed argv (this interpreter, this package's worker
            # module), never a shell, never checkpoint-derived input.
            proc: subprocess.Popen[bytes] = subprocess.Popen(  # noqa: S603  # nosec B603
                list(self._argv),
                # BH24-24: the worker loads a local tokenizer file only;
                # never inherit ambient HF tokens or disabling opt-outs.
                env=_worker_environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                # The input pipe must close without flushing a failed send.
                bufsize=0,
                start_new_session=os.name == "posix",
            )
        except OSError:
            raise WorkerUnavailable("render_worker_failed") from None
        self._proc = proc
        if proc.stdout is None or proc.stdin is None:
            self._kill()
            raise WorkerUnavailable("render_worker_failed")
        try:
            # One reply plus EOF fits. Additional queued replies indicate
            # a protocol violation and cannot grow memory indefinitely.
            inbox: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=2)
            self._reader = _FrameReader(proc.stdout, inbox)
            writer = self._writer = _FrameWriter(proc.stdin)
            self._inbox = inbox
            self._reader.start()
            writer.start()
            frame = _encode_frame(
                {
                    "op": "init",
                    "tokenizer_file": self._tokenizer_file,
                    "template": self._template,
                    "bos_token": self._bos_token,
                    "eos_token": self._eos_token,
                    "pad_token": self._pad_token,
                    "unk_token": self._unk_token,
                    "sep_token": self._sep_token,
                    "cls_token": self._cls_token,
                    "mask_token": self._mask_token,
                    "extra_special_tokens": list(self._extra_special_tokens),
                    "model_specific_special_tokens": dict(self._model_specific_special_tokens),
                    "added_tokens": [spec._asdict() for spec in self._added_tokens],
                    "named_specs": {name: spec._asdict() for name, spec in self._named_specs},
                    "extra_specs": {name: spec._asdict() for name, spec in self._extra_specs},
                    "split_special_tokens": self._split_special_tokens,
                    "add_bos_token": self._add_bos_token,
                    "add_eos_token": self._add_eos_token,
                    "padding_side": self._padding_side,
                    "truncation_side": self._truncation_side,
                    "model_max_length": self._model_max_length,
                    "add_prefix_space": self._add_prefix_space,
                    "add_bos_eos_declared": self._add_bos_eos_declared,
                }
            )
            if len(frame) > _MAX_FRAME_BYTES:
                raise BudgetRefusalError("the render worker init frame is too large")
            kind, value = _exchange_frame(writer, inbox, frame, _INIT_DEADLINE_S)
        except (OSError, RuntimeError, ValueError, queue.Empty, queue.Full):
            self._kill()
            raise WorkerUnavailable("render_worker_failed") from None
        if kind != "frame" or type(value) is not dict:
            self._kill()
            raise WorkerUnavailable("render_worker_failed")
        status = value.get("status")
        if status == "init_error":
            code = value.get("code")
            self._kill()
            raise WorkerUnavailable(
                code
                if code
                in (
                    "transformers_not_installed",
                    "tokenizer_load_failed",
                    "stochastic_tokenizer_not_supported",
                    "oversized_tokenizer_file",
                    "missing_or_unsafe_asset",
                )
                else "tokenizer_load_failed"
            )
        if status != "ok":
            self._kill()
            raise WorkerUnavailable("render_worker_failed")
        # The worker must be running this parent's own environment:
        # same interpreter by construction, verified here for every
        # version the parent can read — a worker reporting a different
        # transformers/jinja2 version would make every render a
        # cross-version measurement. A version the parent cannot read
        # (broken metadata) is not checked: the doctor sections stamp
        # such versions "unavailable" and proceed, by design.
        versions = value.get("versions")
        expected: dict[str, str] = {}
        for package in ("transformers", "jinja2"):
            try:
                expected[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
        if type(versions) is not dict or any(
            versions.get(name) != want for name, want in expected.items()
        ):
            self._kill()
            raise WorkerUnavailable("render_worker_failed")

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Request."""
        self._ensure_worker()
        proc = self._proc
        inbox = self._inbox
        writer = self._writer
        if proc is None or inbox is None or writer is None:
            raise RenderWorkerError("render worker is not running")
        try:
            exited = proc.poll() is not None
        except OSError:
            raise self._death() from None
        if exited:
            # Skip a worker that exited between requests. The writer
            # blocks SIGPIPE if the worker exits during a send.
            raise self._death() from None
        try:
            inbox.get_nowait()
        except queue.Empty:
            pass
        else:
            # The reader already reported the channel closed, or the
            # worker sent an unsolicited frame — single-flight means
            # the inbox is empty at the start of every request, and a
            # worker that broke that is dead for protocol purposes.
            raise self._death()
        frame = _encode_frame(payload)
        if len(frame) > _MAX_FRAME_BYTES:
            raise RenderFailed("request_frame_too_large")
        try:
            kind, value = _exchange_frame(writer, inbox, frame, self._budget_s)
        except (OSError, ValueError, queue.Empty, queue.Full):
            raise self._death() from None
        if kind != "frame" or type(value) is not dict:
            raise self._death()
        # Any well-formed reply — including an error status — proves
        # the worker is alive; only transport failures count as deaths.
        self._deaths = 0
        return value

    def _death(self) -> RenderWorkerError:
        """Death."""
        self._kill()
        self._deaths += 1
        if self._failed_code is not None or self._deaths >= _MAX_CONSECUTIVE_DEATHS:
            self._failed_code = "render_worker_failed"
            return WorkerUnavailable("render_worker_failed")
        return WorkerDied("render worker died or broke the protocol")

    def _kill(self) -> None:
        """Reap the owned process and release its pipes, or retain it for retry."""
        proc, reader, writer = self._proc, self._reader, self._writer
        self._inbox = None
        if proc is None:
            return
        if writer is not None:
            writer.stop()
        try:
            with contextlib.suppress(OSError):
                proc.kill()
            proc.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self._failed_code = "render_worker_failed"
        else:
            self._proc = None
            self._reader = None
            self._writer = None
        finally:
            # Started threads close their own pipes. A native pipe operation
            # may outlive the child while another handle holds the pipe open.
            join_deadline = time.monotonic() + 1
            for worker, stream in ((writer, proc.stdin), (reader, proc.stdout)):
                if worker is not None and worker.ident is not None:
                    worker.join(timeout=max(0, join_deadline - time.monotonic()))
                elif stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()


def _render_once(tokenizer: Any, conversation: list[dict[str, str]]) -> str:
    """Render one conversation under the worker-local address-space cap.

    The cap formula is the pre-W4 one (current VmSize + 256 MiB,
    :func:`platform_caps.address_space_cap`); what changed is whose
    process it constrains. Where the cap cannot install (no
    ``resource``/``/proc``), the render runs unbounded *inside the
    worker only* — the parent's deadline and the frame discipline
    still bound the consequence, and a memory bomb can kill at most
    this worker.
    """
    with platform_caps.address_space_cap(_HEADROOM_BYTES):
        rendered = tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=True,
        )
        if type(rendered) is not str:
            raise ProtocolViolationError("chat_template_did_not_render_text")
        return rendered


def _worker_tokenizer_refusal(path_value: Any) -> str | None:
    """Fixed refusal code for the worker's tokenizer.json, or None.

    The worker is a loader surface of its own: template_conformance
    encodes through it, so it must refuse stochastic dropout like
    every other measurement load (BH24-14, BH25-7). The document
    is read tolerantly (plain ``json.loads``, last duplicate key
    wins -- the Rust loader's own reading, BH25-4) and bounded by
    the same 128 MB cap the parent enforces. BH27-11: a present
    file over the cap (clean or dropout) is refused as
    ``oversized_tokenizer_file`` and a present non-regular member
    (symlink/directory/FIFO) as ``missing_or_unsafe_asset`` --
    the primary loader's codes -- instead of passing to a load
    that follows the member or parses past the cap; the parent
    normally pre-validates both, but a direct RenderSession
    caller is not protected by it. An absent or unreadable
    document is not refused here; the load below reports it as
    ``tokenizer_load_failed``.
    """
    try:
        info = os.lstat(str(path_value))
    except Exception:  # noqa: BLE001 -- the load below reports absent files
        return None
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        return "missing_or_unsafe_asset"
    if info.st_size > _TOKENIZER_JSON_CAP:
        return "oversized_tokenizer_file"
    try:
        with open(str(path_value), "rb") as handle:  # noqa: PTH123 -- worker-local read
            content = handle.read(_TOKENIZER_JSON_CAP + 1)
        if len(content) > _TOKENIZER_JSON_CAP:
            return "oversized_tokenizer_file"
        doc = json.loads(content.decode("utf-8"))
    except Exception:  # noqa: BLE001 -- the load below reports unreadable files
        return None
    model = doc.get("model") if type(doc) is dict else None
    if type(model) is dict and model.get("dropout") not in (None, 0, 0.0):
        return "stochastic_tokenizer_not_supported"
    return None


def _worker_dropout_refused(path_value: Any) -> bool:
    """Whether the worker refuses this tokenizer.json (BH25-7).

    Retained name for the init guard's original dropout check;
    BH27-11 widened the refusal to oversize/non-regular members
    as well (see :func:`_worker_tokenizer_refusal`).
    """
    return _worker_tokenizer_refusal(path_value) is not None


def _init_worker(frame: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Init worker."""
    # BH27 D-6: pin hub offline before the transformers import
    # here too -- production workers already run under the
    # scrubbed env, but an in-process caller must not freeze hub
    # constants unpinned (BH26-12 shape).
    try:
        _pin_hub_offline_env()
    except StackUnavailableError:
        return None, {"status": "init_error", "code": "stack_config_unpinned"}
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        return None, {"status": "init_error", "code": "transformers_not_installed"}
    refusal = _worker_tokenizer_refusal(frame.get("tokenizer_file"))
    if refusal is not None:
        return None, {"status": "init_error", "code": refusal}
    try:
        # Untyped transformers boundary: bind through a typed Callable
        # so strict mode stays clean with or without transformers
        # installed (the same pattern doctor.py used pre-W4).
        factory: Callable[..., Any] = PreTrainedTokenizerFast
        # Declared attributes are constructor kwargs (C21-4: the
        # add_bos/eos post-processor is installed at init only);
        # validated again here, frame content is never trusted.
        ctor_kwargs: dict[str, Any] = {}
        for key in (
            "split_special_tokens",
            "add_bos_token",
            "add_eos_token",
            "add_prefix_space",
            "add_bos_eos_declared",
        ):
            value = frame.get(key, False)
            if type(value) is not bool:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            ctor_kwargs[key] = value
        for key in ("padding_side", "truncation_side"):
            value = frame.get(key, "right")
            if value not in ("left", "right"):
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            ctor_kwargs[key] = value
        if frame.get("model_max_length") is not None:
            if type(frame["model_max_length"]) is not int:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            ctor_kwargs["model_max_length"] = frame["model_max_length"]
        ctor_kwargs.pop("add_bos_token")
        ctor_kwargs.pop("add_eos_token")
        add_bos_eos_declared = ctor_kwargs.pop("add_bos_eos_declared")
        tokenizer: Any = factory(
            tokenizer_file=str(frame["tokenizer_file"]),
            clean_up_tokenization_spaces=False,
            **ctor_kwargs,
        )
        tokenizer.chat_template = str(frame["template"])
        # A bare tokenizer.json load leaves every special-token role
        # unset, and transformers then omits the corresponding Jinja
        # variable entirely: a template referencing eos_token raises
        # UndefinedError on every render (TinyLlama, BH16-1) -- and
        # unplumbed specials diverge silently in conditional/default
        # forms (BH17-21). Plumb every declared special the parent
        # resolved, with the post-condition verified: a tokenizer
        # that cannot carry its declarations fails the init instead
        # of rendering a checkpoint serving never produces.
        roles: dict[str, str | None] = {}
        for name in SPECIAL_ROLE_ORDER:
            value = frame.get(name)
            if value is not None and type(value) is not str:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            roles[name] = value
        extra_raw = frame.get("extra_special_tokens")
        if extra_raw is None:
            extra_raw = []
        if type(extra_raw) is not list or any(type(item) is not str for item in extra_raw):
            return None, {"status": "init_error", "code": "tokenizer_load_failed"}
        model_raw = frame.get("model_specific_special_tokens")
        if model_raw is None:
            model_raw = {}
        if type(model_raw) is not dict or any(
            _model_specific_name_refused(name) or type(value) is not str
            for name, value in model_raw.items()
        ):
            return None, {"status": "init_error", "code": "tokenizer_load_failed"}

        def _frame_spec(entry: Any) -> AddedTokenSpec | None:
            if type(entry) is not dict or type(entry.get("content")) is not str:
                return None
            declared_id = entry.get("declared_id")
            if declared_id is not None and type(declared_id) is not int:
                return None
            return AddedTokenSpec(
                content=entry["content"],
                single_word=entry.get("single_word") is True,
                lstrip=entry.get("lstrip") is True,
                rstrip=entry.get("rstrip") is True,
                normalized=entry.get("normalized") is True,
                special=entry.get("special") is True,
                declared_id=declared_id,
                normalized_explicit=entry.get("normalized_explicit") is not False,
            )

        added_raw = frame.get("added_tokens")
        if added_raw is None:
            added_raw = []
        if type(added_raw) is not list:
            return None, {"status": "init_error", "code": "tokenizer_load_failed"}
        added_specs: list[AddedTokenSpec] = []
        for entry in added_raw:
            spec = _frame_spec(entry)
            if spec is None:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            added_specs.append(spec)
        spec_maps: dict[str, dict[str, AddedTokenSpec]] = {}
        for field in ("named_specs", "extra_specs"):
            raw = frame.get(field)
            if raw is None:
                raw = {}
            if type(raw) is not dict:
                return None, {"status": "init_error", "code": "tokenizer_load_failed"}
            parsed: dict[str, AddedTokenSpec] = {}
            for name, entry in raw.items():
                spec = _frame_spec(entry)
                if type(name) is not str or spec is None:
                    return None, {
                        "status": "init_error",
                        "code": "tokenizer_load_failed",
                    }
                parsed[name] = spec
            spec_maps[field] = parsed
        # Attributes were validated above before construction; the
        # add_bos/add_eos flags were popped from ctor_kwargs (the
        # post-processor installs after registration instead).
        attrs: dict[str, Any] = {
            **ctor_kwargs,
            "add_bos_token": frame.get("add_bos_token", False),
            "add_eos_token": frame.get("add_eos_token", False),
            "add_bos_eos_declared": add_bos_eos_declared,
            "model_max_length": frame.get("model_max_length"),
        }
        plumb_declared_specials(
            tokenizer,
            DeclaredSpecials(
                roles=roles,
                extra=list(extra_raw),
                model_specific=dict(model_raw),
                added_tokens=added_specs,
                named_specs=spec_maps["named_specs"],
                extra_specs=spec_maps["extra_specs"],
                **attrs,
            ),
        )
        versions: dict[str, str] = {"python": platform.python_version()}
        for package in ("transformers", "jinja2"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = "unavailable"
        return tokenizer, {
            "status": "ok",
            "versions": versions,
            "tokenizer_vocab_size": len(tokenizer),
        }
    except Exception:  # noqa: BLE001 -- any load failure maps to the fixed code
        return None, {"status": "init_error", "code": "tokenizer_load_failed"}
    except BaseException as exc:  # noqa: BLE001 -- BH24-7 panic boundary
        # tokenizers' Rust loader raises PanicException (a
        # BaseException) on hostile shapes such as
        # continuing_subword_prefix="##"; it must earn the fixed
        # code, not kill the worker. Operator interrupts pass.
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return None, {"status": "init_error", "code": "tokenizer_load_failed"}


def _render_reply(tokenizer: Any, frame: dict[str, Any]) -> dict[str, Any]:
    """Render reply."""
    conversation = frame.get("conversation")
    if type(conversation) is not list:
        return {"status": "error", "code": "render_failed"}
    try:
        text = _render_once(tokenizer, conversation)
    except BaseException as exc:  # noqa: BLE001 -- fixed vocabulary only
        # A Rust PanicException is a BaseException (BH24-7/BH25-18);
        # it earns the fixed code instead of killing the worker.
        # Operator interrupts pass through.
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return {"status": "error", "code": "render_failed"}
    if len(text) > MAX_RENDERED_CHARS:
        # The cap is enforced here so the payload never crosses the wire.
        return {"status": "oversize"}
    return {"status": "ok", "text": text}


def _encode_reply(tokenizer: Any, frame: dict[str, Any]) -> dict[str, Any]:
    """Encode reply."""
    text = frame.get("text")
    if type(text) is not str:
        return {"status": "error", "code": "encode_failed"}
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except BaseException as exc:  # noqa: BLE001 -- fixed vocabulary only
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return {"status": "error", "code": "encode_failed"}
    return {"status": "ok", "ids": [int(i) for i in ids]}


def main() -> int:
    """Serve the owned rendering worker's framed standard-I/O requests.

    Returns
    -------
    int
        Zero when the request loop ends, including parent pipe closure or a
        malformed input frame. The parent owns worker-exit classification; no
        in-process fallback is implied.
    """
    tokenizer: Any = None
    ready = False
    while True:
        try:
            frame = _read_frame(sys.stdin.buffer)
        except Exception:  # noqa: BLE001 -- a malformed frame is a dead channel
            return 0
        if frame is None:
            return 0
        op = frame.get("op")
        try:
            if op == "init":
                tokenizer, reply = _init_worker(frame)
                ready = tokenizer is not None
                _send_frame(sys.stdout.buffer, reply)
            elif not ready:
                _send_frame(sys.stdout.buffer, {"status": "error", "code": "not_initialized"})
            elif op == "render":
                _send_frame(sys.stdout.buffer, _render_reply(tokenizer, frame))
            elif op == "encode":
                _send_frame(sys.stdout.buffer, _encode_reply(tokenizer, frame))
            else:
                _send_frame(sys.stdout.buffer, {"status": "error", "code": "unknown_op"})
        except (OSError, ValueError):
            # The parent is gone or the pipe broke; nothing else to do.
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
