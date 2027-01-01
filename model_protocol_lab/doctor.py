"""Pre-flight validation for local checkpoints and fixture files.

`doctor` inspects a model directory and (optionally) a fixture file without
loading model weights, executing model code, or touching the network. It is
meant to run before any experiment so configuration problems fail fast with
a clear report instead of mid-run.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import shlex
import stat
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

from .backends import (
    _directory,
    _manifest,
    _member,
    _model_assets,
    _open_regular_read,
    _read_json,
)
from .catalog import CATALOG, candidates
from .core import (
    Fixture,
    Format,
    InvalidInputError,
    LabValueError,
    StackUnavailableError,
    check_boundary_portability,
    template_diff,
    template_tokenizer_compatibility,
)
from .datasets import load_dataset
from .fixtures import _extract_special_tokens, audit_special_token_literals
from .render_worker import (
    DeclaredSpecials,
    RenderSession,
    WorkerUnavailable,
    declared_specials_from_docs,
    plumb_declared_specials,
    tokenizer_ctor_kwargs,
    validate_tokenizer_class,
    validate_tokenizer_document,
)

_SUPPORTED_TYPES = ("gpt2", "llama")
_REJECTED_CONFIG_KEYS = (
    "auto_map",
    "quantization_config",
    "is_encoder_decoder",
    "add_cross_attention",
)
# Same 128 MB bound the backend enforces before its own HF load: the loader
# re-reads tokenizer.json after our capped _read_json parse, so the size is
# re-checked immediately before handing the path to transformers. Without
# this a swapped-in oversized tokenizer.json is parsed into memory uncapped.
_TOKENIZER_JSON_CAP = 128 * 1024 * 1024
# The same 128 MB bound for the declaration documents the primary
# loader reads through ``_optional_json_doc`` (tokenizer_config,
# special_tokens_map, added_tokens): BH28-4 gives the serving/vLLM
# arm parity with that cap, so it is named once here and passed to
# ``_read_json`` explicitly instead of relying on its default.
_DECLARATION_DOC_CAP = 128 * 1024 * 1024
# Bounds for the checkpoint-controlled Jinja chat template. Real templates
# are a few KB; a hostile one can render unbounded text (e.g.
# "{{ 'x' * 10**9 }}"), so the template source and its rendered output are
# both capped and oversized pairs degrade to "unavailable" instead of
# feeding a memory bomb to the encoder. The render itself executes in an
# owned worker process (model_protocol_lab.render_worker, W4/RR-10): the
# parent enforces the per-render deadline on every platform and thread,
# and the address-space cap now constrains the worker, so a memory bomb
# or a CPU burn can kill at most the worker — never this process. A
# worker that cannot start fails the section closed
# ("render_worker_failed"); there is no in-process fallback.
_CHAT_TEMPLATE_MAX_CHARS = 1_000_000
_RENDERED_MAX_CHARS = 1_000_000
# Per-render deadline enforced on the worker by the parent session. A
# template can burn CPU without allocating (nested loops inside the
# sandbox's range bound), so the length caps cannot bound it; the
# deadline can. 10 s matches the template_diff fragmentation budget;
# legitimate renders complete in milliseconds, so the deadline only
# ever fires on hostile templates.
_RENDER_CPU_BUDGET_S = 10.0


def _tokenizer_file(root: Path) -> Path:
    """tokenizer.json member, with the pre-load size cap enforced."""
    path = _member(root, "tokenizer.json")
    if path.stat().st_size > _TOKENIZER_JSON_CAP:
        raise StackUnavailableError("oversized_tokenizer_file")
    return path


def _declared_special(config_doc: dict[str, Any], name: str) -> str | None:
    """One special token declared in tokenizer_config.json, or None.

    Plain-string form only: serving rejects the ``{"content": ...}``
    mapping form in this document (execute-verified, BH17-27), and
    the empty string is a declaration, not an absence (BH17-30).
    Full resolution across both declaration documents lives in
    :func:`_resolve_declared_specials`; this accessor remains for
    single-document callers.
    """
    value = config_doc.get(name)
    return value if type(value) is str else None


def _optional_json_doc(root: Path, name: str) -> dict[str, Any] | None:
    """One optional declaration document, or None when absent.

    Absent means no directory entry at all. A present document --
    symlinked, unreadable, malformed, duplicate-keyed -- fails
    closed with ``tokenizer_config_unreadable``: serving either
    rejects such checkpoints or reads them differently, and a lab
    render built on a guessed reading certifies text serving never
    produces (BH17-27). The pre-fix loader swallowed every read
    failure into ``{}`` and rendered unplumbed.
    """
    candidate = root / name
    if not candidate.exists() and not candidate.is_symlink():
        return None
    try:
        return _read_json(_member(root, name), max_bytes=_DECLARATION_DOC_CAP)
    except Exception:  # noqa: BLE001 -- any read failure is the fixed code
        raise StackUnavailableError("tokenizer_config_unreadable") from None


def _resolve_declared_specials(root: Path) -> DeclaredSpecials:
    """Declared specials from every declaration document.

    Reads ``tokenizer_config.json``, ``special_tokens_map.json``,
    and ``added_tokens.json`` (BH19-16). Raises
    ``StackUnavailableError`` with a fixed code on any
    present-but-invalid declaration surface: a document that
    cannot be read as a JSON object is
    ``tokenizer_config_unreadable`` (the shared reader's code,
    ``added_tokens.json`` included), a readable document with an
    unplumbable shape is ``special_tokens_unplumbable``. A config
    carrying ``added_tokens_decoder`` makes the serving load skip
    the map and ``added_tokens.json`` entirely, so neither is even
    read then (BH18-1, BH19-16).
    """
    # BH23-5/12: tokenizer.json's model type/vocab and its
    # truncation/padding directions decide GPT2/Llama admission
    # and the undeclared sides. BH26-11: resolve against the
    # admission document -- the Rust loader's own last-wins
    # reading -- not the strict reader. BH25-4 kept no-dropout
    # duplicate-key checkpoints admitted, but the strict read
    # here swallowed into ``tokenizer_doc=None`` and dropped
    # the direction inheritance, plumbing right/right over a
    # Left checkpoint serving keeps left/left. An absent or
    # unreadable tokenizer.json is still the tokenizer load's
    # own failure to report, and admission fails closed without
    # the document rather than guessing a model type.
    tokenizer_doc = _tokenizer_document_for_admission(root)
    config_doc = _optional_json_doc(root, "tokenizer_config.json")
    if config_doc is not None and "added_tokens_decoder" in config_doc:
        declared = declared_specials_from_docs(config_doc, None, tokenizer_doc=tokenizer_doc)
    else:
        map_doc = _optional_json_doc(root, "special_tokens_map.json")
        added_doc = _optional_json_doc(root, "added_tokens.json")
        declared = declared_specials_from_docs(
            config_doc, map_doc, added_doc, tokenizer_doc=tokenizer_doc
        )
    # BH21-10/BH22-1: doctor-path only (see validate_tokenizer_class).
    # config.json is a derivation surface for the effective class,
    # so it is read with the same member discipline; absent is
    # None (serving derives TokenizersBackend), present-but-invalid
    # fails closed instead of guessing a derivation.
    model_config_doc = _optional_json_doc(root, "config.json")
    validate_tokenizer_class(config_doc, declared, model_config_doc, tokenizer_doc=tokenizer_doc)
    return declared


def _template_from_config_value(value: Any) -> tuple[str | None, str]:
    """The default template of a config ``chat_template`` value.

    Serving accepts a string (verbatim, empty/whitespace included),
    a dict of named templates, and the legacy list of
    ``{"name", "template"}`` dicts; renders use the ``default``
    entry and refuse when none exists (execute-verified, BH18-1).
    A declared-but-defaultless template is
    ``chat_template_no_default``, never ``no_chat_template_declared``:
    reporting absence would skip the firewall/conformance scan of a
    checkpoint that does declare templates.
    """
    if value is None:
        # Serving treats an explicit null as no template declared
        # (execute-verified, BH18-1).
        return None, "no_chat_template_declared"
    if type(value) is str:
        if len(value) > _CHAT_TEMPLATE_MAX_CHARS:
            return None, "chat_template_too_large"
        return value, ""
    named: dict[str, Any] | None = None
    if type(value) is dict:
        named = value
    elif type(value) is list:
        named = {}
        for entry in value:
            if (
                type(entry) is not dict
                or type(entry.get("name")) is not str
                or "template" not in entry
            ):
                return None, "chat_template_unreadable"
            named[entry["name"]] = entry["template"]
    if named is not None:
        if "default" not in named:
            return None, "chat_template_no_default"
        default = named["default"]
        if type(default) is not str:
            return None, "chat_template_unreadable"
        if len(default) > _CHAT_TEMPLATE_MAX_CHARS:
            return None, "chat_template_too_large"
        return default, ""
    return None, "chat_template_unreadable"


#: Cap on named templates in ``additional_chat_templates/``. Real
#: checkpoints declare a handful; the cap bounds the directory scan
#: a hostile checkpoint can make the lab perform (BH19-35).
_ADDITIONAL_CHAT_TEMPLATES_MAX = 64


def _read_template_file(path: Path) -> tuple[str | None, str]:
    """One standalone template file, capped, or its detail code."""
    try:
        with os.fdopen(_open_regular_read(path), "rb") as stream:
            raw = stream.read(_CHAT_TEMPLATE_MAX_CHARS * 4 + 1)
    except Exception:  # noqa: BLE001 -- any read failure is the fixed code
        return None, "chat_template_unreadable"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "chat_template_unreadable"
    if len(text) > _CHAT_TEMPLATE_MAX_CHARS:
        return None, "chat_template_too_large"
    return text, ""


def _additional_chat_templates(root: Path) -> tuple[dict[str, str] | None, str]:
    """Named templates from ``additional_chat_templates/*.jinja``.

    This directory is serving's named-template surface (BH19-35,
    execute-verified): any ``*.jinja`` file there makes the
    serving load build a named set that overwrites the config
    template. Returns ``({}, "")`` when the directory is absent
    or a regular file (serving's discovery ignores a
    non-directory, BH20-34), else the stem-to-text map (an empty
    stem registers under ``""``, as serving does), or
    ``(None, detail)`` when a present surface is invalid: a
    symlinked ``additional_chat_templates`` or ``*.jinja`` entry
    (adjudicated stricter: the lab never reads through checkpoint
    symlinks), more than
    :data:`_ADDITIONAL_CHAT_TEMPLATES_MAX` templates, or an
    unreadable/oversize file. Non-``.jinja`` entries and
    non-regular ``*.jinja`` entries (a directory named
    ``default.jinja``) are ignored, as serving ignores them
    (BH20-34).
    """
    directory = root / "additional_chat_templates"
    if not directory.exists() and not directory.is_symlink():
        return {}, ""
    if directory.is_symlink():
        return None, "chat_template_unreadable"
    if not directory.is_dir():
        return {}, ""
    try:
        entries = sorted(directory.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return None, "chat_template_unreadable"
    named: dict[str, str] = {}
    for entry in entries:
        if not entry.name.endswith(".jinja"):
            continue
        if len(named) >= _ADDITIONAL_CHAT_TEMPLATES_MAX:
            return None, "chat_template_unreadable"
        if entry.is_symlink():
            return None, "chat_template_unreadable"
        if not entry.is_file():
            continue
        text, detail = _read_template_file(entry)
        if text is None:
            return None, detail
        named[entry.name[: -len(".jinja")]] = text
    return named, ""


def _resolve_chat_template(root: Path) -> tuple[str | None, str]:
    """The checkpoint's chat template and its declaration detail.

    A ``chat_template`` key in ``special_tokens_map.json`` wins
    over every other surface (BH20-6, execute-verified): serving
    merges any map key into its init kwargs after the template
    files, so the map value beats the config value,
    ``chat_template.jinja``, and ``additional_chat_templates/``
    alike — and it is therefore the template the
    firewall/conformance scan must see. A string is verbatim
    (empty included), a list is the legacy named form, null
    declares no template, and any other shape (a dict becomes an
    ``AddedToken`` in serving and rendering raises TypeError)
    fails closed as ``chat_template_unreadable``. A config
    carrying ``added_tokens_decoder`` makes serving skip the map
    entirely, template key included. Template files are still
    read first, as serving reads them before the map merge, so an
    unreadable file fails closed even under a map template.

    Otherwise template files win over the config value
    (execute-verified against the serving load, BH17-31/BH19-35):
    ``chat_template.jinja`` is the default template verbatim
    (empty/whitespace included, BH18-1), and any
    ``additional_chat_templates/*.jinja`` file makes the
    declaration a named set — the root file as ``default`` when
    present, overwritten by an additional ``default.jinja`` —
    whose default is the render template; a named set without a
    default is ``chat_template_no_default`` and the config
    template does not rescue it, because serving's named set
    overwrites the config value. A root
    ``chat_template_<name>.jinja`` sibling is not a serving
    declaration surface at all and is ignored exactly as serving
    ignores it (BH19-35; the pre-fix scan fail-closed the whole
    load on a file serving never reads). The config value may be
    a string, a dict of named templates, or the legacy list form;
    renders use ``default``. Only the default template is
    resolved (and therefore firewall/conformance scanned); named
    templates are not scanned, as with the config dict form.
    Returns ``(template, "")`` or ``(None, detail)`` where detail
    is ``no_chat_template_declared``,
    ``chat_template_no_default``, ``chat_template_too_large`` or
    ``chat_template_unreadable``. A present-but-invalid
    tokenizer_config or special_tokens_map raises
    ``tokenizer_config_unreadable``.
    """
    config_doc = _optional_json_doc(root, "tokenizer_config.json")
    map_doc: dict[str, Any] | None = None
    if config_doc is None or "added_tokens_decoder" not in config_doc:
        map_doc = _optional_json_doc(root, "special_tokens_map.json")
    jinja = root / "chat_template.jinja"
    root_template: str | None = None
    if jinja.exists() or jinja.is_symlink():
        try:
            path = _member(root, "chat_template.jinja")
        except Exception:  # noqa: BLE001 -- any read failure is the fixed code
            return None, "chat_template_unreadable"
        root_template, detail = _read_template_file(path)
        if root_template is None:
            return None, detail
    additional, detail = _additional_chat_templates(root)
    if additional is None:
        return None, detail
    if map_doc is not None and "chat_template" in map_doc:
        value = map_doc["chat_template"]
        if value is None:
            return None, "no_chat_template_declared"
        if type(value) is str:
            if len(value) > _CHAT_TEMPLATE_MAX_CHARS:
                return None, "chat_template_too_large"
            return value, ""
        if type(value) is list:
            return _template_from_config_value(value)
        return None, "chat_template_unreadable"
    if additional:
        named: dict[str, str] = {}
        if root_template is not None:
            named["default"] = root_template
        named.update(additional)
        if "default" not in named:
            return None, "chat_template_no_default"
        return named["default"], ""
    if root_template is not None:
        return root_template, ""
    if config_doc is None or "chat_template" not in config_doc:
        return None, "no_chat_template_declared"
    return _template_from_config_value(config_doc["chat_template"])


#: Fixed-vocabulary codes ``_build_primary_tokenizer`` may raise as
#: ValueError with a message that is safe to show. Anything else a loader
#: raises -- notably ``PreTrainedTokenizerFast`` parse failures, which echo
#: hostile checkpoint bytes into the exception text -- must never reach the
#: terminal and collapses to ``tokenizer_load_failed``.
_LOADER_FIXED_CODES = frozenset(
    {
        "oversized_tokenizer_file",
        "tokenizer_config_unreadable",
        "special_tokens_unplumbable",
        "chat_template_unreadable",
        "chat_template_too_large",
        "tokenizer_load_failed",
        "stochastic_tokenizer_not_supported",
    }
)


def _loader_failure_code(exc: BaseException) -> str:
    """Map a tokenizer-loader exception to a terminal-safe fixed code.

    Returns the exception's own message only on an exact allowlist match;
    every other failure (including non-ValueError parse blowups) maps to
    ``"tokenizer_load_failed"``. Sanitization boundary for all
    tokenizer-load call sites (debug, diff-backends): call it instead of
    interpolating the exception.
    """
    text = str(exc)
    return text if text in _LOADER_FIXED_CODES else "tokenizer_load_failed"


def _check(status: str, detail: str = "") -> dict[str, str]:
    """Return the check."""
    return {"status": status, "detail": detail}


#: Cap on a safetensors JSON header read. Headers are metadata, never
#: weights; a larger declared header is not plausible (real headers are
#: kilobytes to low megabytes) and would turn the check into a memory sink.
_SAFETENSORS_HEADER_CAP = 64 * 1024 * 1024


def _reject_header_constant(_value: str) -> Any:
    """``parse_constant`` hook: NaN/Infinity are not header JSON."""
    raise StackUnavailableError("invalid_safetensors_header")


def _reject_header_nonfinite_float(text: str) -> float:
    """``parse_float`` hook: reject literals that overflow to
    infinity (``1e999``); ``parse_constant`` never sees them because
    ``float()`` conversion reaches ``inf`` directly.
    """
    value = float(text)
    if not math.isfinite(value):
        raise StackUnavailableError("invalid_safetensors_header")
    return value


def _unique_header_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """``object_pairs_hook``: duplicate keys are invalid header JSON
    (security audit 2, C-03: a duplicated tensor entry would
    otherwise be decided by position, and this check would certify
    headers the real loader rejects).
    """
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StackUnavailableError("invalid_safetensors_header")
        obj[key] = value
    return obj


def _reject_header_lone_surrogates(value: Any) -> None:
    """Refuse lone surrogates anywhere in a decoded header (the
    sibling loaders' structural discipline; the walk is iterative,
    so the check itself cannot exhaust the stack).
    """
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if type(item) is str:
            if any(0xD800 <= ord(char) <= 0xDFFF for char in item):
                raise StackUnavailableError("invalid_safetensors_header")
        elif type(item) is dict:
            stack.extend(item.keys())
            stack.extend(item.values())
        elif type(item) is list:
            stack.extend(item)


def _check_weight_headers(root: Path, names: tuple[str, ...]) -> dict[str, str]:
    r"""Byte-level validation of safetensors weight files; never loads weights.

    ``_model_assets`` is filename-level: a truncated download or a renamed
    foreign file passes the layout check. This check reads only the 8-byte
    little-endian header length plus the JSON header itself (tensor data is
    never read) and verifies the file is at least that long and the header
    parses as a JSON object. Details use the fixed error vocabulary -- raw
    file bytes never reach them (names come from ``_model_assets``, which
    restricts them to ``[A-Za-z0-9_.-]+\.safetensors``).
    """
    for name in names:
        if not name.endswith(".safetensors"):
            continue
        try:
            # _open_regular_read (not a plain open): a FIFO swapped in for
            # the shard between validation and open must fail closed, never
            # block the opener forever.
            fd = _open_regular_read(root / name)
        except ValueError:
            return _check("failed", f"invalid_safetensors_header: {name}")
        try:
            with os.fdopen(fd, "rb") as handle:
                fd = -1  # ownership moved to the file object
                prefix = handle.read(8)
                if len(prefix) < 8:
                    return _check("failed", f"invalid_safetensors_header: {name}")
                (size,) = struct.unpack("<Q", prefix)
                if size > _SAFETENSORS_HEADER_CAP:
                    return _check("failed", f"invalid_safetensors_header: {name}")
                header_bytes = handle.read(size)
                if len(header_bytes) < size:
                    return _check("failed", f"invalid_safetensors_header: {name}")
        except OSError:
            return _check("failed", f"invalid_safetensors_header: {name}")
        finally:
            if fd != -1:
                os.close(fd)
        try:
            header = json.loads(
                header_bytes.decode("utf-8"),
                object_pairs_hook=_unique_header_object,
                parse_constant=_reject_header_constant,
                parse_float=_reject_header_nonfinite_float,
            )
            _reject_header_lone_surrogates(header)
        except (RecursionError, ValueError):
            # RecursionError: a deeply-nested header ([[[...]]]) exhausts the
            # parser stack -- a hostile but small file; fail closed like
            # _read_json does, never propagate. The plain ValueError is the
            # interpreter's integer-length limit on >4300-digit literals:
            # before cycle 202 it escaped examine_model as a raw exception
            # instead of failing this check.
            return _check("failed", f"invalid_safetensors_header: {name}")
        if type(header) is not dict:
            return _check("failed", f"invalid_safetensors_header: {name}")
    return _check("ok", "safetensors headers valid")


def _model_result(
    verdict: str,
    checks: dict[str, dict[str, str]],
    *,
    assets: list[dict[str, Any]] | None = None,
    special_tokens: dict[str, int] | None = None,
    added_tokens: dict[str, int] | None = None,
    context_window: int | None = None,
) -> dict[str, Any]:
    """Every examine_model return carries the same keys.

    Early-failure returns previously omitted "assets"/"special_tokens"/
    "added_tokens", so consumers can key on them unconditionally; the
    collections are simply empty when the corresponding stage never ran.
    "context_window" is the checkpoint's declared window
    (``n_positions``/``max_position_embeddings``) when the config supplied
    one, else None.
    """
    return {
        "verdict": verdict,
        "model": {
            "checks": checks,
            "assets": assets if assets is not None else [],
            "special_tokens": special_tokens if special_tokens is not None else {},
            "added_tokens": added_tokens if added_tokens is not None else {},
            "context_window": context_window,
        },
    }


def _portability_check(
    reference_model_path: str | Path,
    boundary_ids: tuple[int, ...] | None,
    primary_tokenizer: Any,
) -> dict[str, str]:
    """Cross-tokenizer boundary portability against a reference checkpoint.

    Decodes the boundary IDs with the primary tokenizer and re-encodes the
    marker text with the reference checkpoint's tokenizer (tokenizer only,
    never weights). Informational: "mismatch" does not fail the verdict,
    because boundary IDs are per-checkpoint by design. Never raises.
    """
    if primary_tokenizer is None:
        return _check("skipped", "primary tokenizer unavailable")
    if boundary_ids is None:
        return _check("skipped", "needs --boundary-ids")
    try:
        clean_ids = tuple(boundary_ids)
    except TypeError:
        clean_ids = ()
    if not clean_ids or any(type(token) is not int or token < 0 for token in clean_ids):
        return _check("skipped", "invalid boundary ids")
    try:
        boundary_text = primary_tokenizer.decode(list(clean_ids))
    except Exception:  # noqa: BLE001 -- auxiliary check degrades, never fails
        return _check("skipped", "boundary_decode_failed")
    if type(boundary_text) is not str or not boundary_text:
        return _check("skipped", "boundary_decode_failed")
    try:
        ref_root = _directory(reference_model_path)
        # The reference tokenizer carries its declared specials
        # (BH17-26): a bare load leaves config-declared specials
        # unregistered, so boundary text containing one re-encoded
        # as pieces where serving encodes it atomically.
        ref_tokenizer: Any = _build_primary_tokenizer(ref_root)

        def encode(text: str) -> tuple[int, ...]:
            """Return the encode."""
            return tuple(ref_tokenizer.encode(text, add_special_tokens=False))

        outcome = check_boundary_portability(boundary_text, clean_ids, encode)
    except Exception:  # noqa: BLE001 -- auxiliary check degrades, never fails
        return _check("skipped", "reference_tokenizer_unavailable")
    if outcome["detail"] == "identical":
        return _check("ok", "boundary ids identical under reference tokenizer")
    if outcome["detail"] in ("secondary_encode_failed", "secondary_encode_invalid"):
        return _check("skipped", "reference_tokenizer_unavailable")
    return _check(
        "mismatch",
        f"primary={outcome['primary_ids']} reference={outcome['secondary_ids']}",
    )


#: Scope of a tokenizer-only check, also printed in the terminal table.
_PORTABILITY_ASYMMETRY = (
    "ASYMMETRY WARNING: 'incompatible' means a required literal failed the "
    "atomic-token check. 'compatible' means every checked literal matched "
    "its registered token ID. 'unknown' indicates incomplete evidence. "
    "Behavioral compatibility requires exact-prompt inference on the target checkpoint."
)


def _secondary_registered(tokenizer: Any, doc: dict[str, Any]) -> dict[str, int]:
    """Added/special token map of a second checkpoint, literal -> id.

    Parsed from the checkpoint's own ``tokenizer.json`` document (the
    authority: transformers does not reliably surface added tokens when
    loading from ``tokenizer_file`` alone -- the same reason
    ``examine_model`` reads them from the document), supplemented with the
    loaded tokenizer's special-token attributes for literals the document
    does not list. Hostile content degrades, never raises: malformed
    entries are skipped, and a hostile ``convert_tokens_to_ids`` degrades
    per attribute.
    """
    registered: dict[str, int] = {}
    added_section = doc.get("added_tokens")
    if type(added_section) is list:
        for entry in added_section:
            if (
                type(entry) is dict
                and type(entry.get("content")) is str
                and entry["content"]
                and type(entry.get("id")) is int
                and entry["id"] >= 0
                and entry["content"] not in registered
            ):
                registered[entry["content"]] = entry["id"]
    for attr in (
        "unk_token",
        "bos_token",
        "eos_token",
        "pad_token",
        "sep_token",
        "cls_token",
        "mask_token",
    ):
        token = getattr(tokenizer, attr, None)
        if type(token) is str and token and token not in registered:
            with contextlib.suppress(Exception):
                token_id = tokenizer.convert_tokens_to_ids(token)
                if type(token_id) is int and token_id >= 0:
                    registered[token] = token_id
    return registered


def portability_matrix(second_checkpoint: str | Path) -> dict[str, Any]:
    """Check the catalog's control-token inventory against one tokenizer.

    Parameters
    ----------
    second_checkpoint
        Directory path containing the second checkpoint's local tokenizer file.

    Returns
    -------
    dict[str, Any]
        One row per base format and mutation, ordered by family and candidate.
        Each literal is checked for registration, single-token encoding, and
        agreement with its registered ID. Empty inventories are unknown and
        rows without a BOS literal carry ``bos_skipped``. A checkpoint whose
        tokenizer cannot be inspected returns an unavailable section with a
        detail code. The check loads only the tokenizer.

    Raises
    ------
    ValueError
        ``second_checkpoint`` is neither a string nor a Path.
    """
    if not isinstance(second_checkpoint, (str, Path)):
        raise InvalidInputError("second_checkpoint must be a path")

    def unavailable(detail: str) -> dict[str, Any]:
        """Return the unavailable."""
        return {
            "status": "unavailable",
            "detail": detail,
            "second_checkpoint": str(second_checkpoint),
            "asymmetry": _PORTABILITY_ASYMMETRY,
            "rows": [],
        }

    try:
        root = _directory(second_checkpoint)
    except ValueError:
        return unavailable("not_a_readable_directory")
    try:
        doc = _read_json(_tokenizer_file(root))
    except ValueError as exc:
        return unavailable(_loader_failure_code(exc))
    except OSError:
        # Unreadable tokenizer.json (e.g. permission denied for a non-root
        # user): the second checkpoint is unusable, not a crash. Fixed
        # vocabulary, per this function's "never raises" contract.
        return unavailable("missing_or_unsafe_asset")
    try:
        # Declared specials plumbed and registered (BH17-26): the
        # bare load left _secondary_registered's attribute supplement
        # dead and config-only specials read as unregistered.
        tokenizer: Any = _build_primary_tokenizer(root)
    except ImportError:
        return unavailable("transformers_not_installed")
    except Exception as exc:  # noqa: BLE001 -- sanitized fixed vocabulary only
        return unavailable(_loader_failure_code(exc))

    def encode(text: str) -> tuple[int, ...]:
        """Return the encode."""
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    registered = _secondary_registered(tokenizer, doc)

    rows: list[dict[str, Any]] = []
    for family in sorted(CATALOG):
        for fmt in candidates(family, mutate=True):
            row = template_tokenizer_compatibility(
                fmt.name, _extract_special_tokens(fmt), registered, encode
            )
            # BOS-less formats (chatml/qwen3-style, bos="") carry no BOS
            # requirement: their inventory holds no BOS literal, and the
            # flag documents that the skip is by design, not an omission.
            row["bos_skipped"] = fmt.bos == ""
            rows.append(row)
    return {
        "status": "ok",
        "detail": f"{len(rows)} candidates checked (tokenizer only, no weights)",
        "second_checkpoint": str(root),
        "asymmetry": _PORTABILITY_ASYMMETRY,
        "rows": rows,
    }


# C0/C1 controls (incl. ESC), DEL, lone surrogates, and Unicode bidi
# controls are stripped from stderr-bound strings: they can inject terminal
# escape sequences or reorder displayed text (Trojan Source, CVE-2021-42574).
# Other invisible format characters (BOM, zero-width space, ...) are
# deliberately preserved for diagnostic fidelity, mirroring debug.py and
# cli.py (kept local so doctor.py stays importable without cli).
_CONTROL_CHARS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\u200e\u200f"
    r"\u2028\u2029\u202a-\u202e\u2066-\u2069]"
)


def _sanitize_stderr(value: str) -> str:
    """Strip terminal-control characters from an operator-visible string."""
    return _CONTROL_CHARS.sub("", value)


def render_portability_table(section: dict[str, Any]) -> str:
    """Render candidate portability results for terminal display.

    Parameters
    ----------
    section
        Recorded portability section with candidate verdicts and token checks.

    Returns
    -------
    str
        Terminal-safe text including per-candidate verdicts and atomic-token
        check interpretation.
    """
    second = _sanitize_stderr(str(section.get("second_checkpoint", "?")))
    lines = [f"portability matrix vs {second}"]
    if section.get("status") != "ok":
        status = _sanitize_stderr(str(section.get("status")))
        detail = _sanitize_stderr(str(section.get("detail", "")))
        lines.append(f"status: {status} ({detail})")
    else:
        rows = section.get("rows")
        rows = rows if type(rows) is list else []
        lines[0] += f": {len(rows)} candidates (tokenizer-only; no weights loaded)"
        names = [_sanitize_stderr(str(row.get("format", ""))) for row in rows if type(row) is dict]
        width = max([len(name) for name in names] + [len("format")])
        lines.append(f"{'format':<{width}}  {'verdict':<12}  {'reason':<14}".rstrip())
        for row in rows:
            if type(row) is not dict:
                continue
            line = (
                f"{_sanitize_stderr(str(row.get('format', ''))):<{width}}  "
                f"{_sanitize_stderr(str(row.get('verdict', ''))):<12}  "
                f"{_sanitize_stderr(str(row.get('reason', ''))):<14}"
            ).rstrip()
            if row.get("bos_skipped"):
                line += "  bos-skipped"
            lines.append(line)
    lines.extend(("", _PORTABILITY_ASYMMETRY))
    return "\n".join(lines)


def examine_model(
    model_path: str | Path,
    *,
    boundary_ids: tuple[int, ...] | None = None,
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    reference_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate the assets and optional boundaries of a local checkpoint.

    Parameters
    ----------
    model_path
        Directory containing a supported local checkpoint.
    boundary_ids
        Optional default boundary token IDs to check against the tokenizer.
    boundary_map
        Optional mapping from candidate names to candidate-specific boundary IDs.
    reference_model_path
        Optional tokenizer directory for re-encoding the default boundary text.

    Returns
    -------
    dict[str, Any]
        Pre-flight verdict, ordered checks, hashed asset manifest, and tokenizer
        and context metadata where available. Manifesting reads asset bytes.
        Safetensors header checks validate the container metadata. No model
        object or device-loaded weights are required.
    """
    checks: dict[str, dict[str, str]] = {}
    try:
        root = _directory(model_path)
    except ValueError:
        checks["directory"] = _check("failed", "not a readable local directory")
        return _model_result("failed", checks)
    checks["directory"] = _check("ok", str(root))

    try:
        names = _model_assets(root)
    except ValueError as exc:
        checks["asset_layout"] = _check("failed", str(exc))
        return _model_result("failed", checks)
    except OSError:
        # Unreadable asset (e.g. permission denied): fail closed with the
        # fixed vocabulary, never a raw OSError.
        checks["asset_layout"] = _check("failed", "missing_or_unsafe_asset")
        return _model_result("failed", checks)
    try:
        manifest = _manifest(root, names)
    except ValueError as exc:
        # Asset enumeration succeeded, so the asset_layout stage is ok even
        # though manifesting failed (e.g. a file vanished between the two
        # stages): report both, like every other stage does.
        checks["asset_layout"] = _check("ok", f"{len(names)} assets")
        checks["asset_manifest"] = _check("failed", str(exc))
        return _model_result("failed", checks)
    except OSError:
        checks["asset_layout"] = _check("ok", f"{len(names)} assets")
        checks["asset_manifest"] = _check("failed", "missing_or_unsafe_asset")
        return _model_result("failed", checks)
    checks["asset_layout"] = _check("ok", f"{len(names)} assets")
    checks["asset_manifest"] = _check("ok", "sha256 recorded")
    checks["weight_headers"] = _check_weight_headers(root, names)
    if checks["weight_headers"]["status"] == "failed":
        return _model_result("failed", checks, assets=manifest)

    try:
        config = _read_json(_member(root, "config.json"))
    except ValueError as exc:
        checks["config"] = _check("failed", str(exc))
        return _model_result("failed", checks, assets=manifest)
    except OSError:
        # Unreadable config.json (e.g. permission denied for a non-root
        # user): fail closed with the fixed vocabulary, never a raw OSError.
        checks["config"] = _check("failed", "missing_or_unsafe_asset")
        return _model_result("failed", checks, assets=manifest)
    model_type = config.get("model_type")
    rejected = [key for key in _REJECTED_CONFIG_KEYS if config.get(key)]
    if model_type not in _SUPPORTED_TYPES:
        # model_type is checkpoint-controlled and unbounded (the asset cap is
        # 128MB); truncate the preview so a hostile config cannot bloat the
        # machine-readable report. The fixed code carries the verdict.
        preview = repr(model_type)
        if len(preview) > 200:
            preview = preview[:200] + "..."
        checks["config"] = _check("failed", f"unsupported model_type: {preview}")
    elif rejected:
        checks["config"] = _check("failed", f"rejected config keys: {', '.join(rejected)}")
    else:
        checks["config"] = _check("ok", f"model_type={model_type}")
    if checks["config"]["status"] == "failed":
        return _model_result("failed", checks, assets=manifest)
    # The declared context window feeds the backend's max_context gate and
    # the post-check `run` suggestion; a missing or malformed value leaves
    # it unknown rather than failing the check.
    declared = (
        config.get("n_positions") if model_type == "gpt2" else config.get("max_position_embeddings")
    )
    context_window = declared if type(declared) is int and declared > 0 else None

    try:
        tokenizer_doc = _read_json(_member(root, "tokenizer.json"))
    except ValueError as exc:
        checks["tokenizer_file"] = _check("failed", str(exc))
        return _model_result("failed", checks, assets=manifest, context_window=context_window)
    except OSError:
        # Unreadable tokenizer.json: fail closed with the fixed vocabulary.
        checks["tokenizer_file"] = _check("failed", "missing_or_unsafe_asset")
        return _model_result("failed", checks, assets=manifest, context_window=context_window)
    token_model = tokenizer_doc.get("model")
    if type(token_model) is not dict:
        checks["tokenizer_file"] = _check("failed", "tokenizer model section missing")
    elif token_model.get("dropout") not in (None, 0, 0.0):
        checks["tokenizer_file"] = _check("failed", "stochastic tokenizer not supported")
    else:
        checks["tokenizer_file"] = _check("ok", "standalone tokenizer.json")

    vocab_size: int | None = None
    specials: dict[str, int] = {}
    added_tokens: dict[str, int] = {}
    primary_tokenizer: Any = None
    # Added tokens are read from the document itself: transformers does not
    # reliably surface them when loading from tokenizer_file alone, and the
    # file is the authority for what the checkpoint ships.
    added_section = tokenizer_doc.get("added_tokens")
    if type(added_section) is list:
        for entry in added_section:
            if (
                type(entry) is dict
                and type(entry.get("content")) is str
                and type(entry.get("id")) is int
            ):
                added_tokens[entry["content"]] = entry["id"]
    try:
        tokenizer = _build_primary_tokenizer(root)
        primary_tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        vocab_size = len(vocab)
        for attr in (
            "unk_token",
            "bos_token",
            "eos_token",
            "pad_token",
            "sep_token",
            "cls_token",
            "mask_token",
        ):
            token = getattr(tokenizer, attr, None)
            # An empty-string declaration has no id surface:
            # convert_tokens_to_ids("") would report the unk id and
            # record a special the checkpoint does not carry.
            if type(token) is str and token:
                token_id = tokenizer.convert_tokens_to_ids(token)
                if type(token_id) is int:
                    specials[attr] = token_id
        checks["tokenizer_deep"] = _check(
            "ok", f"vocab_size={vocab_size}, {len(added_tokens)} added tokens"
        )
    except ImportError:
        checks["tokenizer_deep"] = _check(
            "skipped", "transformers not installed; install the 'hf' extra for deep checks"
        )
    except Exception:  # noqa: BLE001 -- deep check must fail closed
        # Sanitized vocabulary: never interpolate raw dependency exception
        # text (controlled by the inspected tokenizer.json) into output.
        checks["tokenizer_deep"] = _check("failed", "tokenizer_deep_check_failed")

    if boundary_ids is not None:
        if vocab_size is None:
            checks["boundary_ids"] = _check(
                "skipped", "vocabulary size unknown without the 'hf' extra"
            )
        else:
            # Strict element types (bool is not an int here, matching the
            # backend's _ids_valid): a non-iterable or mistyped element is a
            # failed check, never a bare TypeError.
            try:
                ids = tuple(boundary_ids)
            except TypeError:
                ids = ()
            if ids and all(type(token) is int and 0 <= token < vocab_size for token in ids):
                checks["boundary_ids"] = _check("ok", f"{len(ids)} ids within vocabulary")
            else:
                checks["boundary_ids"] = _check("failed", "invalid boundary ids")

    if boundary_map is not None:
        # Per-candidate boundaries (Cycle 2): every mapped candidate's IDs
        # are verified against the same vocabulary, reported under a
        # per-name check so one bad mapping cannot hide behind the default.
        if type(boundary_map) is not dict:
            checks["boundary_map"] = _check("failed", "invalid boundary map")
        elif vocab_size is None:
            for name in boundary_map:
                checks[f"boundary_ids:{name}"] = _check(
                    "skipped", "vocabulary size unknown without the 'hf' extra"
                )
        else:
            for name, mapped in boundary_map.items():
                try:
                    ids = tuple(mapped)
                except TypeError:
                    ids = ()
                label = f"boundary_ids:{name}"
                if (
                    type(name) is str
                    and name
                    and ids
                    and all(type(token) is int and 0 <= token < vocab_size for token in ids)
                ):
                    checks[label] = _check("ok", f"{len(ids)} ids within vocabulary")
                else:
                    checks[label] = _check("failed", "invalid boundary ids")

    if reference_model_path is not None:
        checks["boundary_portability"] = _portability_check(
            reference_model_path, boundary_ids, primary_tokenizer
        )

    verdict = "failed" if any(c["status"] == "failed" for c in checks.values()) else "ok"
    return _model_result(
        verdict,
        checks,
        assets=manifest,
        special_tokens=specials,
        added_tokens=added_tokens,
        context_window=context_window,
    )


def examine_dataset(path: str | Path) -> dict[str, Any]:
    """Load and validate a fixture file for the doctor report.

    Parameters
    ----------
    path
        Local fixture file path.

    Returns
    -------
    dict[str, Any]
        Verdict and dataset section. Successful loading records search/held-out
        counts, advisory control-token audit and split contamination
        diagnostics. Failures return a failed verdict and dataset detail.
    """
    try:
        # a bounded local JSON reader; not huggingface_hub.datasets.
        split = load_dataset(path)  # nosec B615 -- own bounded JSON reader, not HF datasets
    except (OSError, ValueError) as exc:
        # BH18-15: the detail names the exact lab family (the
        # taxonomy is the diagnostic); a foreign ValueError reads
        # as plain ValueError whatever its class name claims, and
        # an OSError reads as fixed vocabulary -- errno and path
        # never reach the serialized payload.
        if isinstance(exc, LabValueError):
            detail = f"{type(exc).__name__}: {exc}"
        elif isinstance(exc, ValueError):
            detail = f"ValueError: {exc}"
        else:
            detail = "OSError: unreadable fixture file"
        return {
            "verdict": "failed",
            "dataset": {"status": "failed", "detail": detail},
        }
    findings = audit_special_token_literals(split, tuple(CATALOG.values()))
    audit: dict[str, Any] = {
        "status": "warning" if findings else "ok",
        "detail": (
            f"{len(findings)} special-token literal(s) in fixture text; a literal "
            "that collides with a candidate format's special token can forge a "
            "role boundary when the fixture is composed into a prompt "
            "(advisory GHSA-g5f9-3xfg-p9mf)"
            if findings
            else "no special-token literals in fixture text"
        ),
        "findings": [
            {
                "fixture_id": finding.fixture_id,
                "field": finding.field,
                "literal": finding.literal,
                "format_name": finding.format_name,
                "offset": finding.offset,
            }
            for finding in findings
        ],
    }
    from .contamination import contamination_report

    return {
        "verdict": "ok",
        "dataset": {
            "status": "ok",
            "search_cases": len(split.search),
            "held_out_cases": len(split.held_out),
            "special_token_audit": audit,
            "contamination": contamination_report(split.search, split.held_out),
        },
    }


def template_firewall(model_path: str | Path, *, cancel: Event | None = None) -> dict[str, Any]:
    """Scan the declared chat template before any local rendering.

    Parameters
    ----------
    model_path
        Checkpoint directory containing ``tokenizer_config.json``.
    cancel
        Optional event. A set event skips the scan and records cancellation.

    Returns
    -------
    dict[str, Any]
        Status, detail code, and findings from the restricted-syntax rules.
        ``allowed`` means the configured rules reported no findings.
        Missing, unreadable or oversized string templates report their own status.
    """
    if cancel is not None and cancel.is_set():
        return {"status": "unavailable", "detail": "cancelled", "findings": []}
    from .template_audit import scan_template_ast

    try:
        root = _directory(model_path)
        try:
            template, detail = _resolve_chat_template(root)
        except ValueError:
            return {
                "status": "unavailable",
                "detail": "tokenizer_config_unreadable",
                "findings": [],
            }
        if template is None:
            if detail == "no_chat_template_declared":
                return {"status": "no_template", "detail": detail, "findings": []}
            return {"status": "unavailable", "detail": detail, "findings": []}
    except Exception:  # noqa: BLE001 -- firewall must not fail the run
        return {"status": "unavailable", "detail": "firewall_check_failed", "findings": []}
    findings = scan_template_ast(template)
    if findings:
        return {
            "status": "denied",
            "detail": "template_firewall_denied",
            "findings": [{"rule": f.rule, "detail": f.detail} for f in findings],
        }
    return {"status": "allowed", "detail": "no_rce_primitives_found", "findings": []}


def template_conformance(
    model_path: str | Path,
    formats: tuple[Format, ...],
    cases: tuple[Fixture, ...],
    *,
    cancel: Event | None = None,
) -> dict[str, Any]:
    """Compare lab-rendered prompts with the checkpoint template's input IDs.

    Parameters
    ----------
    model_path
        Checkpoint directory containing the tokenizer and an embedded chat
        template string.
    formats
        Nonempty tuple of candidate formats.
    cases
        Nonempty tuple of fixtures to render for every candidate.
    cancel
        Optional event checked before each render pair. Cancellation discards
        partial results and returns an unavailable section.

    Returns
    -------
    dict[str, Any]
        Per-candidate and per-fixture token-ID diffs from rendering with the
        generation prompt and encoding without implicit specials. Missing,
        denied, or unavailable templates carry their own statuses. The child
        worker renders with the tokenizer and uses no model inference.

    Raises
    ------
    ValueError
        ``formats`` or ``cases`` is empty or contains values of the wrong type.
    """
    if (
        type(formats) is not tuple
        or not formats
        or any(type(fmt) is not Format for fmt in formats)
        or type(cases) is not tuple
        or not cases
        or any(type(case) is not Fixture for case in cases)
    ):
        raise InvalidInputError("template_conformance needs nonempty tuples of Format and Fixture")
    if cancel is not None and cancel.is_set():
        return {"status": "unavailable", "detail": "cancelled", "diffs": []}
    try:
        root = _directory(model_path)
        try:
            template, detail = _resolve_chat_template(root)
        except ValueError as exc:
            # A present-but-invalid declaration surface fails closed
            # (BH17-27); it is not "no template declared".
            return {
                "status": "unavailable",
                "detail": _loader_failure_code(exc),
                "diffs": [],
            }
        if template is None:
            # BH23-5: template absence is knowable without admitting
            # the tokenizer for encoding; a derived class that would
            # destroy encode does not turn "no template" into
            # "unavailable" when there is nothing to render.
            if detail == "no_chat_template_declared":
                return {"status": "no_template_declared", "detail": detail, "diffs": []}
            return {"status": "unavailable", "detail": detail, "diffs": []}
        try:
            declared = _resolve_declared_specials(root)
            roles, extra = declared.roles, declared.extra
        except ValueError as exc:
            return {
                "status": "unavailable",
                "detail": _loader_failure_code(exc),
                "diffs": [],
            }
        # Firewall: static AST scan before the template reaches any Jinja
        # compiler. A denied template is never rendered (fail closed).
        from .template_audit import scan_template_ast

        firewall_findings = scan_template_ast(template)
        if firewall_findings:
            return {
                "status": "denied",
                "detail": "template_firewall_denied",
                "findings": [{"rule": f.rule, "detail": f.detail} for f in firewall_findings],
                "diffs": [],
            }
        # BH25-7: conformance encodes through the render worker, so
        # it inherits the measurement-load guards -- stochastic
        # dropout made identical runs diverge, and unservable
        # document shapes (BH25-19/21) must not be certified.
        try:
            _refuse_stochastic_tokenizer(root)
            _refuse_unservable_tokenizer_document(root)
        except ValueError as exc:
            return {
                "status": "unavailable",
                "detail": _loader_failure_code(exc),
                "diffs": [],
            }
        # The template may reference any declared special token; all
        # seven roles plus the additional specials are plumbed from
        # both declaration documents (BH17-21/25). Rendering happens
        # in the owned worker (RR-10): the tokenizer is constructed
        # there, never here, and the session's init handshake reports
        # the same fixed details this block used to produce.
        session = RenderSession(
            str(_tokenizer_file(root)),
            template,
            roles["bos_token"],
            eos_token=roles["eos_token"],
            pad_token=roles["pad_token"],
            unk_token=roles["unk_token"],
            sep_token=roles["sep_token"],
            cls_token=roles["cls_token"],
            mask_token=roles["mask_token"],
            extra_special_tokens=tuple(extra),
            model_specific_special_tokens=tuple(declared.model_specific.items()),
            added_tokens=tuple(declared.added_tokens),
            named_specs=tuple((declared.named_specs or {}).items()),
            extra_specs=tuple((declared.extra_specs or {}).items()),
            split_special_tokens=declared.split_special_tokens,
            add_bos_token=declared.add_bos_token,
            add_eos_token=declared.add_eos_token,
            padding_side=declared.padding_side,
            truncation_side=declared.truncation_side,
            model_max_length=declared.model_max_length,
            add_prefix_space=declared.add_prefix_space,
            add_bos_eos_declared=declared.add_bos_eos_declared,
            budget_s=_RENDER_CPU_BUDGET_S,
        )
        try:
            session.start()
        except BaseException:
            session.close()
            raise
    except WorkerUnavailable as exc:
        return {"status": "unavailable", "detail": exc.code, "diffs": []}
    except Exception:  # noqa: BLE001 -- conformance must not fail the run
        return {"status": "unavailable", "detail": "tokenizer_load_failed", "diffs": []}

    diffs: list[dict[str, Any]] = []
    try:
        with session:
            for fmt in formats:
                for case in cases:
                    if cancel is not None and cancel.is_set():
                        return {"status": "unavailable", "detail": "cancelled", "diffs": []}
                    entry: dict[str, Any] = {
                        "format": fmt.name,
                        "fixture": case.id,
                        "status": "ok",
                        "diff": [],
                        "hand_tokens": 0,
                        "template_tokens": 0,
                    }
                    try:
                        hand_ids = session.encode(fmt.render(case.messages))
                        rendered = session.render(
                            [{"role": m.role, "content": m.content} for m in case.messages],
                        )
                        if len(rendered) > _RENDERED_MAX_CHARS:
                            # The worker enforces the same cap before the
                            # text crosses the wire, so this only fires if
                            # a worker misbehaves; keep the parent's own
                            # check as the last word.
                            entry["status"] = "unavailable"
                        else:
                            template_ids = session.encode(rendered)
                            entry["diff"] = list(template_diff(hand_ids, template_ids))
                            entry["hand_tokens"] = len(hand_ids)
                            entry["template_tokens"] = len(template_ids)
                    except WorkerUnavailable:
                        raise
                    except Exception:  # noqa: BLE001 -- one bad pair degrades, not the run
                        entry["status"] = "unavailable"
                    diffs.append(entry)
    except WorkerUnavailable as exc:
        # The circuit breaker tripped: the section fails closed rather
        # than reporting a partial sweep as if it were complete.
        return {"status": "unavailable", "detail": exc.code, "diffs": []}
    ok_count = sum(1 for entry in diffs if entry["status"] == "ok")
    if ok_count == 0:
        # Zero token comparisons were performed; an unconditional
        # ok read as conformance measured (wave 16, BH16-11).
        return {"status": "unavailable", "detail": "no_comparisons_computed", "diffs": diffs}
    if (len(diffs) - ok_count) * 2 > len(diffs):
        # A minority of computed comparisons cannot carry an ok
        # verdict for the whole sweep (wave 17, BH17-24): the
        # same majority rule the template probe applies.
        return {"status": "unavailable", "detail": "comparisons_inconclusive", "diffs": diffs}
    return {"status": "ok", "diffs": diffs}


class _TemplateProbeBudgetExceeded(Exception):
    """The probe's global render / wall-clock budget ran out."""


def template_probe_section(
    model_path: str | Path, *, cancel: Event | None = None
) -> dict[str, Any]:
    """Measure changes across frozen chat-template render pairs.

    Parameters
    ----------
    model_path
        Checkpoint directory containing the tokenizer and the template string
        in ``tokenizer_config.json``.
    cancel
        Optional event. A cancelled section reports no partial findings.

    Returns
    -------
    dict[str, Any]
        Probe and template identity, outcome counts, and bounded findings from
        template renders. Findings distinguish changes in the varied message
        from changes elsewhere. A template denied by the static rules is not
        passed to the worker. Findings remain advisory in the pre-flight report.
    """
    import hashlib
    import time
    from datetime import UTC, datetime
    from importlib import metadata

    from . import templateprobe as tp

    def _versions() -> dict[str, str]:
        """Return the versions."""
        out: dict[str, str] = {}
        for package in ("transformers", "jinja2"):
            try:
                out[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                out[package] = "unavailable"
        return out

    protocol = tp.protocol_block()
    protocol["versions"] = _versions()
    protocol["run_date_utc"] = datetime.now(UTC).date().isoformat()
    section: dict[str, Any] = {
        "status": "unavailable",
        "detail": "template_probe_failed",
        "protocol": protocol,
        "template_sha256": None,
        "sentinel_in_template_source": False,
        "renders_used": 0,
        "counts": dict.fromkeys(tp.PAIR_OUTCOMES, 0),
        "role_arms": [],
        "findings": [],
        "findings_overflow": 0,
    }
    if cancel is not None and cancel.is_set():
        section["detail"] = "cancelled"
        return section
    firewall = template_firewall(model_path)
    if firewall["status"] == "denied":
        section["status"] = "denied"
        section["detail"] = "template_firewall_denied"
        section["firewall_findings"] = len(firewall["findings"])
        return section
    if firewall["status"] == "no_template":
        section["status"] = "no_template"
        section["detail"] = str(firewall["detail"])
        return section
    if firewall["status"] != "allowed":
        section["detail"] = str(firewall.get("detail", "firewall_unavailable"))
        return section
    session: RenderSession | None = None
    try:
        root = _directory(model_path)
        # The firewall's "allowed" guarantees a resolved template;
        # resolve again here so the probe renders the same text the
        # firewall scanned (config string or standalone .jinja).
        template, _detail = _resolve_chat_template(root)
        if template is None:
            section["detail"] = "tokenizer_load_failed"
            return section
        declared = _resolve_declared_specials(root)
        # BH25-7: the worker refuses stochastic/unservable
        # tokenizers at init; surface the same fixed detail here
        # instead of a generic worker failure.
        try:
            _refuse_stochastic_tokenizer(root)
            _refuse_unservable_tokenizer_document(root)
        except ValueError as exc:
            section["detail"] = _loader_failure_code(exc)
            return section
        roles, extra = declared.roles, declared.extra
        section["template_sha256"] = hashlib.sha256(template.encode("utf-8")).hexdigest()
        section["sentinel_in_template_source"] = any(
            sentinel in template for sentinel in tp.all_sentinels()
        )
        # Rendering happens in the owned worker (RR-10), as in
        # template_conformance: the session's init handshake reports the
        # same fixed details the in-process load used to produce. All
        # declared specials are plumbed (BH17-21/25).
        try:
            session = RenderSession(
                str(_tokenizer_file(root)),
                template,
                roles["bos_token"],
                eos_token=roles["eos_token"],
                pad_token=roles["pad_token"],
                unk_token=roles["unk_token"],
                sep_token=roles["sep_token"],
                cls_token=roles["cls_token"],
                mask_token=roles["mask_token"],
                extra_special_tokens=tuple(extra),
                model_specific_special_tokens=tuple(declared.model_specific.items()),
                added_tokens=tuple(declared.added_tokens),
                named_specs=tuple((declared.named_specs or {}).items()),
                extra_specs=tuple((declared.extra_specs or {}).items()),
                split_special_tokens=declared.split_special_tokens,
                add_bos_token=declared.add_bos_token,
                add_eos_token=declared.add_eos_token,
                padding_side=declared.padding_side,
                truncation_side=declared.truncation_side,
                model_max_length=declared.model_max_length,
                add_prefix_space=declared.add_prefix_space,
                add_bos_eos_declared=declared.add_bos_eos_declared,
                budget_s=_RENDER_CPU_BUDGET_S,
            )
            session.start()
        except WorkerUnavailable as exc:
            section["detail"] = exc.code
            return section
        except Exception:  # noqa: BLE001 -- an unloadable tokenizer degrades
            section["detail"] = "tokenizer_load_failed"
            return section

        deadline = time.monotonic() + tp.WALL_CLOCK_S
        renders = 0
        worker_failure: str | None = None

        def _render(conversation: list[dict[str, str]]) -> str:
            """Return the render."""
            nonlocal renders, worker_failure
            if renders >= tp.MAX_RENDERS or time.monotonic() > deadline:
                raise _TemplateProbeBudgetExceeded
            try:
                text = session.render(conversation)
            except WorkerUnavailable as exc:
                # Latched by the session before any render was
                # attempted, so it does not consume the render budget;
                # recorded here so the section fails closed once the
                # current pair has degraded.
                worker_failure = exc.code
                raise
            except Exception:
                renders += 1
                raise
            renders += 1
            return text

        outcomes: list[dict[str, Any]] = []
        budget_hit = False
        for spec in tp.PAIRS:
            if cancel is not None and cancel.is_set():
                section["detail"] = "cancelled"
                section["renders_used"] = renders
                return section
            base, swapped = tp.build_pair(spec)
            try:
                base_a = _render(base)
                base_b = _render(base)
                swapped_a = _render(swapped)
                swapped_b = _render(swapped)
            except _TemplateProbeBudgetExceeded:
                budget_hit = True
                break
            except Exception:  # noqa: BLE001 -- one bad pair degrades
                outcomes.append(
                    {
                        "pair_id": str(spec["id"]),
                        "message_index": int(spec["swap_index"]),
                        "outcome": "render_error",
                    }
                )
                continue
            outcomes.append(tp.classify_pair(spec, base_a, base_b, swapped_a, swapped_b))
        if worker_failure is not None:
            section["detail"] = worker_failure
            section["renders_used"] = renders
            return section
        role_results: list[dict[str, Any]] = []
        if not budget_hit:
            for arm in tp.ROLE_ARMS:
                if cancel is not None and cancel.is_set():
                    section["detail"] = "cancelled"
                    section["renders_used"] = renders
                    return section
                baseline, arm_conv = tp.build_role_arm(arm)
                try:
                    base_a = _render(baseline)
                    base_b = _render(baseline)
                    arm_a = _render(arm_conv)
                    arm_b = _render(arm_conv)
                except _TemplateProbeBudgetExceeded:
                    budget_hit = True
                    break
                except Exception:  # noqa: BLE001 -- a role arm degrades alone
                    role_results.append({"arm_id": str(arm["id"]), "facts": ["role_render_error"]})
                    continue
                if base_a != base_b or arm_a != arm_b:
                    role_results.append(
                        {"arm_id": str(arm["id"]), "facts": ["nondeterministic_render"]}
                    )
                    continue
                role_results.append(tp.role_arm_facts(arm, base_a, arm_a))
        if worker_failure is not None:
            section["detail"] = worker_failure
            section["renders_used"] = renders
            return section
        summary = tp.summarize(outcomes)
        section["counts"] = summary["counts"]
        section["findings"] = summary["findings"]
        section["findings_overflow"] = summary["findings_overflow"]
        section["role_arms"] = role_results
        section["renders_used"] = renders
        if budget_hit:
            section["detail"] = "template_probe_budget_exceeded"
            return section
        if tp.probe_inconclusive(summary["counts"], [arm["facts"] for arm in role_results]):
            # The probe could not see this template; that must not
            # read as a quiet pass.
            section["detail"] = "template_probe_inconclusive"
            return section
        section["status"] = "ok"
        section["detail"] = ""
        return section
    except ValueError as exc:
        # Fixed-code loader failures (unreadable/unplumbable
        # declarations, BH17-27) keep their code; anything else
        # collapses to tokenizer_load_failed via the allowlist.
        section["detail"] = _loader_failure_code(exc)
        return section
    except Exception:  # noqa: BLE001 -- the probe must never fail the report
        section["detail"] = "template_probe_failed"
        return section
    finally:
        if session is not None:
            session.close()


def marker_isolation(
    model_path: str | Path,
    formats: tuple[Format, ...],
    cases: tuple[Fixture, ...],
    *,
    cancel: Event | None = None,
) -> dict[str, Any]:
    """Measure changes in registered control-token counts during marker probes.

    Parameters
    ----------
    model_path
        Directory containing the checkpoint's tokenizer.
    formats
        Nonempty tuple of candidate render formats.
    cases
        Nonempty tuple of fixtures used for the baseline and probes.
    cancel
        Optional event checked before loading the tokenizer and between
        tokenizations. A cancelled section discards partial probes.

    Returns
    -------
    dict[str, Any]
        Per-format and per-marker summaries of count changes, or a stable
        unavailable status when the tokenizer cannot be measured or the
        sweep is cancelled. Individual tokenizer failures can leave an
        unavailable probe inside an otherwise available section.

    Raises
    ------
    ValueError
        The format or fixture tuple is empty or malformed.
    """
    from .control_tokens import (
        HOSTILE_MARKER_STRINGS,
        check_isolation,
        count_control_tokens,
        inject_hostile,
        summarize_probes,
    )

    if (
        type(formats) is not tuple
        or not formats
        or any(type(fmt) is not Format for fmt in formats)
        or type(cases) is not tuple
        or not cases
        or any(type(case) is not Fixture for case in cases)
    ):
        raise InvalidInputError("marker_isolation needs nonempty tuples of Format and Fixture")
    cancelled = {"status": "unavailable", "detail": "cancelled", "probes": []}
    if cancel is not None and cancel.is_set():
        return cancelled
    try:
        root = _directory(model_path)
        try:
            tokenizer: Any = _build_primary_tokenizer(root)
        except ImportError:
            return {"status": "unavailable", "detail": "transformers_not_installed", "probes": []}
        raw_special = tokenizer.all_special_ids
        special_ids = (
            {int(i) for i in raw_special}
            if isinstance(raw_special, (list, tuple, set, frozenset))
            else set()
        )

        # Some tokenizers under-declare all_special_ids while the
        # tokenizer.json marks added tokens as special; union both so the
        # probe measures what the tokenizer actually treats as special.
        def _special_id(pair: Any) -> int | None:
            """Return the special id."""
            _id, _tok = pair
            if not getattr(_tok, "special", False):
                return None
            try:
                return int(_id)
            except (TypeError, ValueError):
                return None

        try:
            decoder = tokenizer.added_tokens_decoder
            items = decoder.items() if hasattr(decoder, "items") else []
        except Exception:  # noqa: BLE001 -- best effort, all_special_ids suffices
            items = []
        for pair in items:
            sid = _special_id(pair)
            if sid is not None:
                special_ids.add(sid)
    except Exception:  # noqa: BLE001 -- conformance must not fail the run
        return {"status": "unavailable", "detail": "tokenizer_load_failed", "probes": []}
    if not special_ids:
        return {
            "status": "no_special_ids",
            "detail": "tokenizer_declares_no_special_ids",
            "probes": [],
        }

    def _encode(text: str) -> tuple[int, ...]:
        # Same call the backend's encode makes: no added specials, so any
        # control token in the output came from the text itself.
        """Return the encode."""
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    probes: list[dict[str, Any]] = []
    for fmt in formats:
        for case in cases:
            if cancel is not None and cancel.is_set():
                return cancelled
            try:
                benign_ids = _encode(fmt.render(case.messages))
                baseline = count_control_tokens(benign_ids, special_ids)
            except Exception:  # noqa: BLE001 -- one bad pair degrades, not the run
                for marker in HOSTILE_MARKER_STRINGS:
                    probes.append(
                        {
                            "format": fmt.name,
                            "fixture": case.id,
                            "marker": marker,
                            "status": "unavailable",
                        }
                    )
                continue
            for marker in HOSTILE_MARKER_STRINGS:
                if cancel is not None and cancel.is_set():
                    return cancelled
                entry: dict[str, Any] = {
                    "format": fmt.name,
                    "fixture": case.id,
                    "marker": marker,
                    "status": "ok",
                    "baseline": baseline,
                }
                try:
                    hostile_ids = _encode(fmt.render(inject_hostile(case.messages, marker)))
                    probe = check_isolation(benign_ids, hostile_ids, special_ids)
                    entry["probed"] = probe.probed
                    entry["delta"] = probe.delta
                    entry["isolated"] = probe.isolated
                except Exception:  # noqa: BLE001 -- one bad triple degrades
                    entry["status"] = "unavailable"
                probes.append(entry)

    if cancel is not None and cancel.is_set():
        return cancelled
    return summarize_probes(probes, len(special_ids))


def _tokenizer_document_for_admission(root: Path) -> dict[str, Any] | None:
    """tokenizer.json as the Rust loader reads it, or None.

    The strict reader rejects duplicate keys; the Rust loader
    accepts them last-wins (BH25-4), so a guard that only consulted
    the strict reading could be bypassed by duplicating any key.
    Admission guards therefore fall back to a tolerant plain-JSON
    reading (bounded by the same 128 MB cap, member discipline
    unchanged) when the strict read fails. A document neither
    reading can parse is the load's own failure to report.
    """
    strict: dict[str, Any] | None = None
    with contextlib.suppress(Exception):  # tolerant re-read below
        strict = _read_json(_member(root, "tokenizer.json"))
    if strict is not None:
        return strict
    try:
        fd = _open_regular_read(_member(root, "tokenizer.json"))
        try:
            with os.fdopen(fd, "rb") as handle:
                fd = -1  # ownership moved to the file object
                content = handle.read(_TOKENIZER_JSON_CAP + 1)
        finally:
            if fd != -1:
                os.close(fd)
        if len(content) > _TOKENIZER_JSON_CAP:
            return None
        doc = json.loads(content.decode("utf-8"))
    except Exception:  # noqa: BLE001 -- load path reports this failure
        return None
    return doc if type(doc) is dict else None


def _refuse_unadmittable_tokenizer_file(root: Path) -> None:
    """Refuse a present-but-unsafe/oversize tokenizer.json (BH27-11).

    The admission document is None both when tokenizer.json is
    absent and when it is present but unadmittable (over the
    128 MB cap, or a symlink/directory/FIFO member), and the
    guards below used to pass on either -- so the serving loader
    (``_load_hf_tokenizer``) and the vLLM backend re-guard loaded
    an oversize or symlinked dropout tokenizer stochastically
    while the primary loader refused it. Distinguish the two:
    absent passes (the load reports it, and a checkpoint may
    carry another tokenizer form serving reads), present is
    held to the primary loader's own member + cap discipline
    via ``_tokenizer_file`` -- ``missing_or_unsafe_asset`` for a
    non-regular member, ``oversized_tokenizer_file`` over the
    cap. The cap is an admission rule, not a dropout rule: a
    clean oversize tokenizer.json is refused identically on
    every arm, exactly as the primary loader already refused
    it. A present regular file within the cap passes here even
    when unparseable; the Rust load itself fails on those
    shapes, which stays the load's failure to report.
    """
    candidate = root / "tokenizer.json"
    if candidate.exists() or candidate.is_symlink():
        _tokenizer_file(root)


def _tolerant_declaration_doc(root: Path, name: str) -> dict[str, Any] | None:
    """One declaration document as serving reads it, or None.

    Duplicate keys resolve last-wins (the serving reading), so a
    duplicate-key document the primary loader refuses strict still
    yields its effective ``added_tokens_decoder`` / ``chat_template``
    here. Absent, non-regular, oversize, unparseable, and
    non-object forms are None: the cap/member refusal is
    :func:`_refuse_oversize_declaration_documents`' own check, and
    a merely unparseable document stays the load's failure to
    report, exactly as for ``tokenizer.json`` (BH27-11).
    """
    candidate = root / name
    if not candidate.exists() and not candidate.is_symlink():
        return None
    try:
        fd = _open_regular_read(_member(root, name))
        try:
            with os.fdopen(fd, "rb") as handle:
                fd = -1  # ownership moved to the file object
                content = handle.read(_DECLARATION_DOC_CAP + 1)
        finally:
            if fd != -1:
                os.close(fd)
        if len(content) > _DECLARATION_DOC_CAP:
            return None
        doc = json.loads(content.decode("utf-8"))
    except Exception:  # noqa: BLE001 -- load path reports this failure
        return None
    return doc if type(doc) is dict else None


def _oversize_template_detail(
    root: Path, config_doc: dict[str, Any] | None, *, decoder_declared: bool
) -> str:
    """The chat-template cap detail the primary loader would give.

    Cap shapes only -- ``chat_template_too_large`` for an oversize
    root/additional ``.jinja`` file or config/map ``chat_template``
    default, and the additional-templates count/member detail from
    :func:`_additional_chat_templates` -- with the primary
    precedence mirrored (BH28-4): template files are read first and
    refuse even under a map template, a map ``chat_template`` wins
    over files and config (and is skipped whole under
    ``added_tokens_decoder``), and the config value is consulted
    only when no template file declares the template. Non-cap
    details (no default, unreadable shapes) are not this guard's:
    they stay the primary loader's refusal and the serving load's
    own reading, as before.
    """
    jinja = root / "chat_template.jinja"
    root_template = False
    if jinja.exists() or jinja.is_symlink():
        try:
            path = _member(root, "chat_template.jinja")
        except Exception:  # noqa: BLE001 -- any read failure is the fixed code
            return "chat_template_unreadable"
        text, detail = _read_template_file(path)
        if text is None:
            return detail
        root_template = True
    additional, detail = _additional_chat_templates(root)
    if additional is None:
        return detail
    if not decoder_declared:
        map_doc = _tolerant_declaration_doc(root, "special_tokens_map.json")
        if map_doc is not None and "chat_template" in map_doc:
            value = map_doc["chat_template"]
            if type(value) is str:
                return "chat_template_too_large" if len(value) > _CHAT_TEMPLATE_MAX_CHARS else ""
            if type(value) is list:
                _template, detail = _template_from_config_value(value)
                return detail if detail == "chat_template_too_large" else ""
            return ""
    if additional or root_template:
        return ""
    if config_doc is None or "chat_template" not in config_doc:
        return ""
    _template, detail = _template_from_config_value(config_doc["chat_template"])
    return detail if detail == "chat_template_too_large" else ""


def _refuse_oversize_declaration_documents(root: Path) -> None:
    """Refuse oversize declaration docs/templates (BH28-4).

    BH27-11 gave the serving loader (``_load_hf_tokenizer``) and
    the vLLM backend re-guard cap parity for ``tokenizer.json``
    only, so a declaration document over the 128 MB cap
    (``tokenizer_config.json``, ``special_tokens_map.json``,
    ``added_tokens.json`` -- duplicate-key forms included; and,
    BH29-12, ``config.json``, the derivation surface the primary
    loader reads capped while serving re-read it uncapped) and an
    oversize chat template still loaded and constructed there
    while the primary loader refused them. This guard is the
    serving/vLLM arm's parity check, with the primary codes:
    ``tokenizer_config_unreadable`` for a present declaration
    document that is non-regular or over
    :data:`_DECLARATION_DOC_CAP` (delegated to
    :func:`_optional_json_doc`, the primary reader, so the code
    is identical by construction; the size/member pre-check means
    a within-cap duplicate-key document is never strict-read
    here and keeps its serving-mirror admission), and the
    template-cap detail from :func:`_oversize_template_detail`.
    Absent documents pass (the load reports what it needs), and
    a config carrying ``added_tokens_decoder`` skips the map and
    ``added_tokens.json`` exactly as serving and the primary
    loader skip them. Exactly-at-cap documents and templates
    admit, as on the primary arm.
    """

    def refuse_unsafe_or_oversize(name: str) -> None:
        candidate = root / name
        if not candidate.exists() and not candidate.is_symlink():
            return
        try:
            info = candidate.lstat()
        except OSError:
            info = None
        if info is None or not stat.S_ISREG(info.st_mode) or info.st_size > _DECLARATION_DOC_CAP:
            # Raises tokenizer_config_unreadable, the primary code
            # for every present-but-unreadable declaration form.
            _optional_json_doc(root, name)

    refuse_unsafe_or_oversize("tokenizer_config.json")
    # BH29-12: config.json is a declaration document too -- the
    # primary loader reads it (capped, tokenizer_config_unreadable)
    # as the effective-class derivation surface, while the
    # serving loader's AutoTokenizer re-reads it uncapped, so an
    # oversize config.json loaded and constructed on the
    # serving/vLLM arm while the primary loader refused it
    # (execute-verified, wave 29 lane C; every other oversize
    # declaration-adjacent document -- generation_config, vocab,
    # merges, tekken, processor configs, sentencepiece models --
    # measured parity between the arms and stays unguarded).
    refuse_unsafe_or_oversize("config.json")
    config_doc = _tolerant_declaration_doc(root, "tokenizer_config.json")
    decoder_declared = config_doc is not None and "added_tokens_decoder" in config_doc
    if not decoder_declared:
        refuse_unsafe_or_oversize("special_tokens_map.json")
        refuse_unsafe_or_oversize("added_tokens.json")
    detail = _oversize_template_detail(root, config_doc, decoder_declared=decoder_declared)
    if detail:
        raise StackUnavailableError(detail)


def _refuse_empty_unk_role_combination(root: Path) -> None:
    """Refuse the empty-unk role combination on the serving arm.

    BH29-11: ``unk_token == ""`` combined with an empty bos or
    eos makes the serving ``AutoTokenizer`` load recurse to
    ``RecursionError`` (execute-verified, wave 29 lane C), while
    the lab's bare load admitted it. ``declared_specials_from_docs``
    now refuses the resolved combination for the primary loader
    and ``LocalHFBackend``; the serving loader and the vLLM
    backend resolve no declarations, so they consult this guard
    instead of surfacing a raw ``RecursionError`` (or, for the
    engine's own load, crashing inside vLLM). Documents are read
    tolerantly -- duplicate keys last-wins, the serving reading --
    and a config carrying ``added_tokens_decoder`` skips the map
    exactly as serving does. Absent, oversize, or unparseable
    documents resolve to no declaration here: the oversize cap is
    :func:`_refuse_oversize_declaration_documents`' refusal and a
    merely unparseable document stays the load's own failure.
    A present-but-unplumbable declaration shape raises the same
    ``special_tokens_unplumbable`` the primary loader gives.
    """
    config_doc = _tolerant_declaration_doc(root, "tokenizer_config.json")
    if config_doc is not None and "added_tokens_decoder" in config_doc:
        declared_specials_from_docs(config_doc, None)
        return
    map_doc = _tolerant_declaration_doc(root, "special_tokens_map.json")
    declared_specials_from_docs(config_doc, map_doc)


def _refuse_stochastic_tokenizer(root: Path) -> None:
    """Refuse BPE dropout before any measurement load (BH24-14).

    Doctor's ``tokenizer_file`` check, the HF backend, and
    template_contract already refused dropout in (0, 1); the bare
    loader admitted it, so debug/diff-backends/exec-backends
    measured stochastically with no flag. The guard lives in the
    shared loader path now, so every consumer inherits it. An
    absent tokenizer.json is the load's own failure to report,
    not this guard's; a present-but-unsafe/oversize one is
    refused first (BH27-11). BH25-4: the document is read the
    way the Rust loader reads it, so duplicate keys cannot hide a
    dropout declaration from the guard.
    """
    _refuse_unadmittable_tokenizer_file(root)
    doc = _tokenizer_document_for_admission(root)
    if doc is None:
        return
    model = doc.get("model")
    if type(model) is dict and model.get("dropout") not in (None, 0, 0.0):
        raise StackUnavailableError("stochastic_tokenizer_not_supported")


def _refuse_unservable_tokenizer_document(root: Path) -> None:
    """Refuse tokenizer.json shapes serving cannot reproduce.

    BH25-19/21 (duplicate vocab ids, absent ``added_tokens``),
    checked against the loader's own reading so duplicate keys
    cannot hide the shape from admission either. Consumers that
    resolve declarations against a strict-readable document get
    the same check from ``declared_specials_from_docs``; this
    guard covers the tolerant-reading case and the serving loader,
    which resolves no declarations. BH27-11: a present-but-
    unsafe/oversize tokenizer.json is refused here too, so a
    caller consulting only this guard cannot load past the cap
    or the member discipline either.
    """
    _refuse_unadmittable_tokenizer_file(root)
    doc = _tokenizer_document_for_admission(root)
    if doc is not None:
        validate_tokenizer_document(doc)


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


def _build_primary_tokenizer(root: Path) -> Any:
    """Load the checkpoint's tokenizer for measurement (never weights).

    Raises ImportError when transformers is unavailable,
    ``stochastic_tokenizer_not_supported`` for BPE dropout
    (BH24-14), ``tokenizer_load_failed`` when the Rust loader
    panics (BH24-7: ``PanicException`` is a ``BaseException`` and
    escaped every caller's ``except Exception`` guard as a raw
    traceback), and anything else when the tokenizer cannot be
    built. Callers decide the check status; the 128 MB pre-load
    cap from ``_tokenizer_file`` applies.
    """
    _pin_hub_offline_env()
    from transformers import PreTrainedTokenizerFast

    # Untyped transformers boundary: bind through a typed Callable so
    # strict mode stays clean with or without transformers installed.
    _factory: Callable[..., Any] = PreTrainedTokenizerFast
    try:
        _refuse_stochastic_tokenizer(root)
        _refuse_unservable_tokenizer_document(root)
        declared = _resolve_declared_specials(root)
        result: Any = _factory(
            tokenizer_file=str(_tokenizer_file(root)),
            clean_up_tokenization_spaces=False,
            **tokenizer_ctor_kwargs(declared),
        )
        # Serving-stack parity for the special-token roles (BH16-1,
        # BH17-21/25/29): the bare tokenizer.json load leaves them
        # unset, so templates rendered through this tokenizer diverge
        # from the serving load -- loudly on concatenation, silently in
        # conditional/default forms. Resolve every declared special
        # from both declaration documents and plumb with the
        # post-condition verified. A present-but-invalid declaration
        # surface raises a fixed code (BH17-27) instead of degrading
        # to an unplumbed tokenizer. Declared tokenizer attributes
        # (split_special_tokens, map add_bos/add_eos, sides,
        # model_max_length, add_prefix_space) are resolved and plumbed
        # the same way (BH21-5, C21-4); a map tokenizer_file redirect
        # (BH21-9) and any tokenizer_class outside the execute-verified
        # allowlist (BH21-10) fail closed. Measurement encodes use
        # add_special_tokens=False and match serving there, split
        # specials included.
        plumb_declared_specials(result, declared)
        # Serving parity for the template itself: the serving load
        # attaches the declared chat template (config string or
        # standalone .jinja, BH17-31); a bare load leaves it unset, so
        # apply_chat_template through this tokenizer would refuse
        # where serving renders. An unreadable or oversized declared
        # template fails closed.
        template, detail = _resolve_chat_template(root)
        if template is None and detail != "no_chat_template_declared":
            raise StackUnavailableError(detail)
        if template is not None:
            result.chat_template = template
        return result
    except BaseException as exc:  # noqa: BLE001 -- BH24-7 panic boundary
        # Ordinary failures keep their type and text for the
        # callers' fixed-vocabulary mapping; only a non-Exception
        # BaseException (the Rust loader's PanicException) is
        # converted, and operator interrupts always pass through.
        if isinstance(exc, (Exception, KeyboardInterrupt, SystemExit)):
            raise
        raise StackUnavailableError("tokenizer_load_failed") from None


_DEFAULT_NEW_TOKENS = 64


def _prompt_token_count(tokenizer: Any, fmt: Any, case: Any) -> int | None:
    """Encode one rendered fixture prompt; None when it cannot be measured."""
    try:
        text = fmt.render(tuple(case.messages))
        return len(
            tokenizer.encode(text, add_special_tokens=False, truncation=False, padding=False)
        )
    except Exception:  # noqa: BLE001 -- one bad pair degrades
        return None


def _longest_prompt_tokens(tokenizer: Any, dataset_path: str | Path) -> int | None:
    """Longest fixture prompt in tokens, over every catalog candidate.

    Renders each fixture's messages with every candidate of every format
    family (both mutate states) and encodes with the checkpoint tokenizer,
    so a budget derived from it fits whichever family the operator later
    picks. Mirrors the backend's ``encode`` (no special tokens added).
    Returns None when it cannot be measured; the caller keeps the default
    budget.
    """
    try:
        # bandit B615: load_dataset is this repo's own bounded JSON
        # reader, not the Hugging Face datasets library.
        split = load_dataset(Path(dataset_path))  # nosec B615
        fixtures = (*split.search, *split.held_out)
        longest = 0
        for family in CATALOG:
            for mutate in (False, True):
                for fmt in candidates(family, mutate=mutate):
                    for case in fixtures:
                        count = _prompt_token_count(tokenizer, fmt, case)
                        if count is not None:
                            longest = max(longest, count)
        return longest if longest > 0 else None
    except Exception:  # noqa: BLE001 -- measurement aid; degrade silently
        return None


def _next_command(
    model_path: str | Path,
    dataset_path: str | Path | None,
    boundary_ids: tuple[int, ...] | None,
    report: dict[str, Any],
    *,
    tokenizer: Any = None,
) -> dict[str, str] | None:
    """The exact `run` invocation implied by a clean pre-flight report.

    Emitted only when the verdict is ok and a dataset plus boundary IDs were
    supplied: every remaining choice is then determined except the format
    family, which stays an explicit placeholder (the family is the
    hypothesis under test, not something doctor can infer).
    ``--max-context`` comes from the checkpoint's declared window -- the
    value operators most often get wrong. ``--max-new-tokens`` is sized so
    the longest fixture prompt (over every catalog candidate) still fits
    that window; without a measurable tokenizer it keeps the default 64.
    Paths are shell-quoted. Returns None whenever the suggestion would be
    misleading.
    """
    if report.get("verdict") != "ok" or dataset_path is None:
        return None
    try:
        ids = tuple(boundary_ids or ())
    except TypeError:
        return None
    if not ids or any(type(token) is not int or token < 0 for token in ids):
        return None
    model = report.get("model")
    window = model.get("context_window") if type(model) is dict else None
    if type(window) is not int:
        return None

    new_tokens = _DEFAULT_NEW_TOKENS
    longest: int | None = None
    if tokenizer is not None:
        longest = _longest_prompt_tokens(tokenizer, dataset_path)
        if longest is not None:
            # The backend refuses generation when prompt tokens plus new
            # tokens exceed the declared window; size the suggestion to fit.
            new_tokens = max(1, min(_DEFAULT_NEW_TOKENS, window - longest))
    families = ", ".join(sorted(CATALOG))
    command = (
        "python -m model_protocol_lab run"
        f" --model {shlex.quote(str(model_path))}"
        f" --dataset {shlex.quote(str(dataset_path))}"
        f" --family FAMILY --mutate --boundary-ids {','.join(str(token) for token in ids)}"
        f" --max-new-tokens {new_tokens} --max-context {window} --device cpu"
        " --output NEW_REPORT_DIRECTORY"
    )
    note = (
        f"Replace FAMILY with one of: {families} (see the `catalog` command). "
        f"--max-context {window} is this checkpoint's declared window; "
    )
    if longest is not None:
        note += (
            f"--max-new-tokens {new_tokens} is sized so the longest fixture "
            f"prompt ({longest} tokens) fits that window; "
        )
    if longest is not None and longest >= window:
        note += (
            f"WARNING: the longest fixture prompt ({longest} tokens) already "
            f"fills the declared window ({window}) -- shorten the fixtures or "
            "use a checkpoint with a larger window before running; "
        )
    note += (
        "--output must be a fresh directory. "
        "Candidates that need a different boundary sequence take a repeatable "
        "--boundary-map NAME=ID,ID flag (see docs/USAGE.md section 4)."
    )
    return {"next_command": command, "note": note}


def _suggestion_tokenizer(report: dict[str, Any], model_path: str | Path) -> Any:
    """Tokenizer for sizing the suggested --max-new-tokens, or None.

    Only attempted when the deep tokenizer check passed; any failure
    degrades to None and the suggestion keeps the default budget.
    """
    try:
        model = report.get("model")
        checks = model.get("checks") if type(model) is dict else None
        deep = checks.get("tokenizer_deep") if type(checks) is dict else None
        if not (type(deep) is dict and deep.get("status") == "ok"):
            return None
        return _build_primary_tokenizer(_directory(model_path))
    except Exception:  # noqa: BLE001 -- suggestion aid; degrade silently
        return None


def doctor(
    model_path: str | Path,
    dataset_path: str | Path | None = None,
    *,
    boundary_ids: tuple[int, ...] | None = None,
    boundary_map: dict[str, tuple[int, ...]] | None = None,
    reference_model_path: str | Path | None = None,
    portability_matrix_path: str | Path | None = None,
    template_probe: bool = False,
) -> dict[str, Any]:
    """Build the pre-flight report for local inference.

    Parameters
    ----------
    model_path
        Local checkpoint directory to inspect.
    dataset_path
        Optional fixture file to validate.
    boundary_ids
        Optional default boundary IDs to check against the tokenizer.
    boundary_map
        Optional candidate-specific boundary IDs.
    reference_model_path
        Optional second tokenizer for re-encoding the default boundary text.
    portability_matrix_path
        Optional checkpoint whose tokenizer is checked against the catalog's
        control-token inventory.
    template_probe
        Run the advisory render probe on the embedded chat template when True.

    Returns
    -------
    dict[str, Any]
        Verdict and evidence for the requested pre-flight checks. The fixture
        file can fail the pre-flight verdict. The portability and render probes
        report their own statuses. A suggested command is included when its
        required inputs can be determined.
    """
    report = examine_model(
        model_path,
        boundary_ids=boundary_ids,
        boundary_map=boundary_map,
        reference_model_path=reference_model_path,
    )
    if dataset_path is not None:
        dataset_report = examine_dataset(dataset_path)
        report["dataset"] = dataset_report["dataset"]
        if dataset_report["verdict"] == "failed":
            report["verdict"] = "failed"
    if portability_matrix_path is not None:
        # Triage, never verdict: a broken second checkpoint degrades the
        # section instead of failing the pre-flight report.
        try:
            report["portability_matrix"] = portability_matrix(portability_matrix_path)
        except Exception:  # noqa: BLE001 -- matrix must never fail the report
            report["portability_matrix"] = {
                "status": "unavailable",
                "detail": "matrix_failed",
                "second_checkpoint": str(portability_matrix_path),
                "asymmetry": _PORTABILITY_ASYMMETRY,
                "rows": [],
            }
    if template_probe:
        # Triage, never verdict: probe findings degrade the section,
        # never the pre-flight report.
        try:
            report["template_probe"] = template_probe_section(model_path)
        except Exception:  # noqa: BLE001 -- probe must never fail the report
            report["template_probe"] = {
                "status": "unavailable",
                "detail": "template_probe_failed",
            }
    report["suggestion"] = _next_command(
        model_path,
        dataset_path,
        boundary_ids,
        report,
        tokenizer=_suggestion_tokenizer(report, model_path),
    )
    return report
