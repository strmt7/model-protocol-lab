"""Export and verify the lab's text-only format in a local target tokenizer."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from contextlib import suppress
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any

from .backends import (
    _directory,
    _manifest_with_fingerprints,
    _member,
    _read_json,
    _verify_manifest_fingerprints,
)
from .catalog import candidates
from .core import Format, Message, ProtocolViolationError
from .datasets import load_dataset
from .doctor import _build_primary_tokenizer, _tokenizer_file
from .experiments_core import candidate_fingerprint

_SCHEMA_VERSION = 1
_CONTRACT_LIMIT = 256 * 1024
_TARGET = "transformers-chat-template"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_GOLDEN: tuple[tuple[Message, ...], ...] = (
    (Message("user", "  λ & café: 😀\r\n"),),
    (Message("user", ""),),
    (
        Message("user", "First   question"),
        Message("assistant", " The first answer\n"),
        Message("user", "{{ literal }} {% still content %} <|im_end|>"),
    ),
)


class _ContractError(ProtocolViolationError):
    """A fixed public diagnostic for artifact admission and verification."""


def _literal_output(text: str) -> str:
    return "{{ " + json.dumps(text, ensure_ascii=False) + " }}"


def render_template(fmt: Format) -> str:
    """Compile a lab format to the Transformers chat-template subset.

    Parameters
    ----------
    fmt
        Format whose framing literals, turn terminators, and open assistant
        suffix define the prompt.

    Returns
    -------
    str
        Jinja template source for alternating user and assistant text turns.
        The template requires a final user turn and an open generation prompt.
    """
    user_end = fmt.turn_end if fmt.user_turn_end is None else fmt.user_turn_end
    assistant_end = fmt.turn_end if fmt.assistant_turn_end is None else fmt.assistant_turn_end
    suffix = fmt.assistant_prefix if fmt.open_suffix is None else fmt.open_suffix
    repeated = _literal_output(fmt.bos) if fmt.repeat_bos and fmt.bos else ""
    return "".join(
        (
            "{% if not add_generation_prompt or not messages or messages[-1].role != 'user' %}",
            "{{ raise_exception('An open assistant prompt must follow a user turn') }}",
            "{% endif %}",
            _literal_output(fmt.bos),
            "{% for message in messages %}",
            "{% if message.role != ('user' if loop.index0 is even else 'assistant') "
            "or message.content is not string %}",
            "{{ raise_exception('User and assistant text turns must alternate') }}",
            "{% endif %}",
            "{% if not loop.first %}",
            repeated,
            "{% endif %}",
            "{% if message.role == 'user' %}",
            _literal_output(fmt.user_prefix),
            "{{ message.content }}",
            _literal_output(user_end),
            "{% else %}",
            _literal_output(fmt.assistant_prefix),
            "{{ message.content }}",
            _literal_output(assistant_end),
            "{% endif %}{% endfor %}",
            repeated,
            _literal_output(suffix),
        )
    )


def _target_versions() -> dict[str, str]:
    try:
        return {name: metadata.version(name) for name in ("transformers", "tokenizers", "jinja2")}
    except metadata.PackageNotFoundError:
        raise _ContractError("template_runtime_not_installed") from None


def _contract(fmt: Format, eos: object, digest: object, versions: object) -> dict[str, Any]:
    if type(eos) is not int or eos < 0:
        raise _ContractError("template_scalar_eos_required")
    if type(digest) is not str or _DIGEST.fullmatch(digest) is None:
        raise _ContractError("template_tokenizer_digest_invalid")
    if (
        type(versions) is not dict
        or set(versions) != {"transformers", "tokenizers", "jinja2"}
        or any(type(version) is not str or not version.strip() for version in versions.values())
    ):
        raise _ContractError("template_runtime_versions_invalid")
    return {
        "schema_version": _SCHEMA_VERSION,
        "target": _TARGET,
        "runtime_versions": versions,
        "format": asdict(fmt),
        "format_fingerprint": candidate_fingerprint(fmt),
        "tokenizer_sha256": digest,
        "eos_token_id": eos,
        "chat_template": render_template(fmt),
    }


def _load_contract(path: Path) -> tuple[Format, dict[str, Any]]:
    if path.is_symlink():
        raise _ContractError("template_contract_symlink")
    data = _read_json(path, max_bytes=_CONTRACT_LIMIT)
    if type(data.get("schema_version")) is not int or data["schema_version"] != _SCHEMA_VERSION:
        raise _ContractError("template_schema_version_unsupported")
    if type(data.get("format")) is not dict:
        raise _ContractError("template_format_invalid")
    try:
        fmt = Format(**data["format"])
    except (TypeError, ValueError):
        raise _ContractError("template_format_invalid") from None
    expected = _contract(
        fmt, data.get("eos_token_id"), data.get("tokenizer_sha256"), data.get("runtime_versions")
    )
    if expected != data:
        raise _ContractError("template_contract_inconsistent")
    return fmt, data


def _scalar_checkpoint_eos(root: Path, has_generation_config: bool) -> int:
    base = _read_json(_member(root, "config.json")).get("eos_token_id")
    if type(base) is not int or base < 0:
        raise _ContractError("template_scalar_eos_required")
    if has_generation_config:
        declared = _read_json(_member(root, "generation_config.json")).get("eos_token_id", base)
        if type(declared) is not int or declared != base:
            raise _ContractError("template_inconsistent_checkpoint_eos")
    return base


def _prove_prompt_pairs(
    fmt: Format,
    data: dict[str, Any],
    tokenizer: Any,
    cases: tuple[tuple[Message, ...], ...],
) -> None:
    for number, messages in enumerate(cases, start=1):
        expected = fmt.render(messages)
        conversation = [asdict(message) for message in messages]
        options = {"chat_template": data["chat_template"], "add_generation_prompt": True}
        rendered = tokenizer.apply_chat_template(conversation, tokenize=False, **options)
        if type(rendered) is not str or rendered != expected:
            raise _ContractError(f"template_prompt_mismatch_case_{number}")
        reference_ids = tokenizer.encode(expected, add_special_tokens=False)
        applied_ids = tokenizer.apply_chat_template(
            conversation, tokenize=True, return_dict=False, **options
        )
        if (
            type(applied_ids) is not list
            or any(type(token) is not int for token in applied_ids)
            or applied_ids != reference_ids
        ):
            raise _ContractError(f"template_token_ids_mismatch_case_{number}")


def _validate(
    fmt: Format,
    data: dict[str, Any] | None,
    root: Path,
    cases: tuple[tuple[Message, ...], ...],
    *,
    boundary_id: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    versions = _target_versions()
    if data is not None and versions != data["runtime_versions"]:
        raise _ContractError("template_runtime_version_mismatch")
    path = _tokenizer_file(root)
    generation_config = root / "generation_config.json"
    has_generation_config = generation_config.exists() or generation_config.is_symlink()
    filenames: tuple[str, ...] = (path.name, "config.json")
    if has_generation_config:
        filenames += (generation_config.name,)
    records, fingerprints = _manifest_with_fingerprints(root, filenames)
    eos = _scalar_checkpoint_eos(root, has_generation_config)
    digest = records[0]["sha256"]
    if data is None:
        if boundary_id != eos:
            raise _ContractError("template_checkpoint_eos_mismatch")
        data = _contract(fmt, eos, digest, versions)
    elif eos != data["eos_token_id"]:
        raise _ContractError("template_checkpoint_eos_mismatch")
    elif digest != data["tokenizer_sha256"]:
        raise _ContractError("template_tokenizer_digest_mismatch")
    model = _read_json(path).get("model")
    if type(model) is not dict or model.get("dropout") not in (None, 0, 0.0):
        raise _ContractError("template_deterministic_tokenizer_required")
    tokenizer = _build_primary_tokenizer(root)
    if not 0 <= eos < len(tokenizer):
        raise _ContractError("template_eos_outside_tokenizer")
    from jinja2 import TemplateError

    try:
        _prove_prompt_pairs(fmt, data, tokenizer, cases)
    except TemplateError:
        raise _ContractError("template_target_render_failed") from None
    _verify_manifest_fingerprints(root, filenames, fingerprints)
    if (generation_config.exists() or generation_config.is_symlink()) != has_generation_config:
        raise _ContractError("template_checkpoint_changed")
    return data, {
        "target": data["target"],
        "format_fingerprint": data["format_fingerprint"],
        "tokenizer_sha256": data["tokenizer_sha256"],
        "eos_token_id": data["eos_token_id"],
        "prompt_bytes_matched": len(cases),
        "input_token_ids_matched": len(cases),
    }


def _write_contract(path: Path, data: dict[str, Any]) -> None:
    payload = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if len(payload) > _CONTRACT_LIMIT:
        raise _ContractError("template_contract_too_large")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    complete = False
    try:
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            stream.write(payload)
        complete = True
    finally:
        try:
            if fd != -1:
                os.close(fd)
        finally:
            if not complete:
                with suppress(OSError):
                    path.unlink()


def run_template(args: argparse.Namespace) -> int:
    """Dispatch a local template export or verification and print its verdict.

    Parameters
    ----------
    args
        Parsed command arguments naming a local checkpoint, an optional
        fixture dataset, and either a new export path or an existing contract.

    Returns
    -------
    int
        Zero after the runtime, tokenizer, and exact prompt-pair checks pass.
        An export writes its contract on success. A rejected input or runtime
        failure prints a diagnostic and returns one.
    """
    try:
        checkpoint = _directory(args.model)
        cases = _GOLDEN
        if args.dataset is not None:
            split = load_dataset(args.dataset)  # nosec B615 -- repo-local bounded JSON reader
            cases += tuple(case.messages for case in (*split.search, *split.held_out))
        if args.template_operation == "export":
            choices = candidates(args.family, mutate=True)
            name = args.candidate or args.family
            fmt = next((candidate for candidate in choices if candidate.name == name), None)
            if fmt is None:
                raise _ContractError("template_candidate_unknown")
            data, result = _validate(fmt, None, checkpoint, cases, boundary_id=args.boundary_id)
            _write_contract(args.output, data)
        else:
            fmt, data = _load_contract(args.contract)
            _, result = _validate(fmt, data, checkpoint, cases)
    except _ContractError as exc:
        print(f"template: {exc}", file=sys.stderr)
        return 1
    except (OSError, ImportError, RuntimeError, TypeError, ValueError):
        print("template: local input, output or tokenizer runtime failed", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0
