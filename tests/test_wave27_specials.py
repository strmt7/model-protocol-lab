"""Wave-27 specials repairs (BH27-11 + member-discipline leads).

Spec: lane C of bug-hunt wave 27 (``agents_out/bughunt27/
laneC_specials.md`` section C-1), execute-verified. An oversize
(>128 MiB) ``tokenizer.json`` made the admission document None and
the dropout guard pass on None, so the serving loader
(``_load_hf_tokenizer``) and the vLLM backend re-guard loaded a
dropout tokenizer stochastically while the primary loader refused
it; a symlinked ``tokenizer.json`` did the same on the library
surface, and the render-worker guard passed oversize too. The cap
is an admission rule, not a dropout rule: clean oversize is
refused identically on every arm. Absent stays the load's failure
to report, and a present regular file within the cap that is
merely unparseable still passes the guards (the Rust load fails
on it). Leads fixed alongside: ``_read_declared_document`` follows
no symlink and reports directory/FIFO forms in the fixed
``stack_checkpoint_unavailable`` taxonomy, and the vLLM backend
census refuses present-but-unsafe tokenizer assets (directory/
FIFO/dangling ``tokenizer_config.json`` constructed pre-fix).
Oversize is exercised by patching the cap constants down, never
by writing 128 MiB fixtures. Every refused shape below loaded,
constructed, or passed pre-fix; every control passed pre-fix and
must keep passing.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from model_protocol_lab import doctor, render_worker
from model_protocol_lab.core import StackUnavailableError
from model_protocol_lab.doctor import (
    _build_primary_tokenizer,
    _refuse_stochastic_tokenizer,
    _refuse_unservable_tokenizer_document,
)
from model_protocol_lab.render_worker import (
    _init_worker,
    _worker_dropout_refused,
    _worker_tokenizer_refusal,
)
from model_protocol_lab.servingbackends import (
    VllmOfflineBackend,
    _load_hf_tokenizer,
    _read_declared_document,
    _read_declared_eos_ids,
)
from tests.test_cycle314_wave23_specials import CBPE

_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
BASE: dict[str, Any] = {
    "bos_token": "<s>",
    "eos_token": "</s>",
    "unk_token": "<unk>",
    "chat_template": _TEMPLATE,
    "tokenizer_class": "PreTrainedTokenizerFast",
}
# Far below the CBPE fixture's serialized size, so every fixture
# file is "oversize" while the patch is active.
_SMALL_CAP = 64


def _dropout_tok() -> dict[str, Any]:
    tok = copy.deepcopy(CBPE)
    tok["model"]["dropout"] = 0.5
    return tok


def _checkpoint(root: Path, tok: dict[str, Any] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer.json").write_text(json.dumps(CBPE if tok is None else tok), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps(BASE), encoding="utf-8")
    (root / "config.json").write_text(
        '{"eos_token_id": 2, "max_position_embeddings": 512}', encoding="utf-8"
    )
    (root / "generation_config.json").write_text('{"eos_token_id": 1}', encoding="utf-8")
    return root


def _backend(root: Path) -> VllmOfflineBackend:
    return VllmOfflineBackend(root, tokenizer=object(), kv_cache_memory_bytes=1 << 20)


class _LoaderMixin(unittest.TestCase):
    def setUp(self) -> None:
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")

    def assert_code(self, code: str, fn: Any, *args: Any) -> None:
        with self.assertRaises(StackUnavailableError) as caught:
            fn(*args)
        self.assertEqual(str(caught.exception), code)


class OversizeTokenizerTests(_LoaderMixin):
    """BH27-11: oversize refuses on every arm, clean or dropout.

    Kills the mutant that drops the
    ``_refuse_unadmittable_tokenizer_file`` call from
    ``_refuse_stochastic_tokenizer`` (guard/backend load past the
    cap again) and the mutant that drops it from
    ``_refuse_unservable_tokenizer_document``.
    """

    def test_dropout_oversize_refused_everywhere(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt", _dropout_tok())
            with mock.patch.object(doctor, "_TOKENIZER_JSON_CAP", _SMALL_CAP):
                self.assert_code("oversized_tokenizer_file", _refuse_stochastic_tokenizer, root)
                self.assert_code(
                    "oversized_tokenizer_file",
                    _refuse_unservable_tokenizer_document,
                    root,
                )
                self.assert_code("oversized_tokenizer_file", _build_primary_tokenizer, root)
                self.assert_code("oversized_tokenizer_file", _load_hf_tokenizer, root)
                self.assert_code("oversized_tokenizer_file", _backend, root)

    def test_clean_oversize_refused_identically(self) -> None:
        # Parity decision: the primary loader already refused a
        # clean oversize tokenizer.json, so the serving arm and
        # the backend refuse it with the same code -- the cap is
        # not a dropout-only rule.
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            with mock.patch.object(doctor, "_TOKENIZER_JSON_CAP", _SMALL_CAP):
                self.assert_code("oversized_tokenizer_file", _refuse_stochastic_tokenizer, root)
                self.assert_code("oversized_tokenizer_file", _build_primary_tokenizer, root)
                self.assert_code("oversized_tokenizer_file", _load_hf_tokenizer, root)
                self.assert_code("oversized_tokenizer_file", _backend, root)

    def test_within_cap_controls_still_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            _refuse_stochastic_tokenizer(root)
            _refuse_unservable_tokenizer_document(root)
            tokenizer = _load_hf_tokenizer(root)
            self.assertEqual(tokenizer.encode("hello world", add_special_tokens=False), [262, 267])
            self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))

    def test_small_dropout_still_stochastic_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt", _dropout_tok())
            self.assert_code(
                "stochastic_tokenizer_not_supported",
                _refuse_stochastic_tokenizer,
                root,
            )


class UnsafeMemberTokenizerTests(_LoaderMixin):
    """BH27-11: present-but-unsafe members refuse, never follow.

    Kills the same guard-call mutants as the oversize shapes:
    pre-fix a symlinked dropout tokenizer.json passed the guard
    and encoded stochastically through ``_load_hf_tokenizer``,
    and directory/FIFO forms constructed the vLLM backend.
    """

    def test_symlinked_dropout_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            target = Path(tmp) / "target.json"
            target.write_text(json.dumps(_dropout_tok()), encoding="utf-8")
            (root / "tokenizer.json").unlink()
            (root / "tokenizer.json").symlink_to(target)
            self.assert_code("missing_or_unsafe_asset", _refuse_stochastic_tokenizer, root)
            self.assert_code("missing_or_unsafe_asset", _load_hf_tokenizer, root)
            self.assert_code("missing_or_unsafe_asset", _build_primary_tokenizer, root)
            # The backend manifest wraps the member refusal in its
            # own checkpoint taxonomy (the pre-existing symlink
            # precedent); construction still fails closed.
            self.assert_code("stack_checkpoint_unavailable", _backend, root)

    def test_symlinked_clean_refused(self) -> None:
        # Member discipline is not a dropout rule either.
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            target = Path(tmp) / "target.json"
            target.write_text(json.dumps(CBPE), encoding="utf-8")
            (root / "tokenizer.json").unlink()
            (root / "tokenizer.json").symlink_to(target)
            self.assert_code("missing_or_unsafe_asset", _refuse_stochastic_tokenizer, root)
            self.assert_code("missing_or_unsafe_asset", _load_hf_tokenizer, root)

    def test_directory_and_dangling_forms_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "dir")
            (root / "tokenizer.json").unlink()
            (root / "tokenizer.json").mkdir()
            self.assert_code("missing_or_unsafe_asset", _refuse_stochastic_tokenizer, root)
            self.assert_code("missing_or_unsafe_asset", _load_hf_tokenizer, root)
            self.assert_code("stack_checkpoint_unavailable", _backend, root)
            dangling = _checkpoint(Path(tmp) / "dangling")
            (dangling / "tokenizer.json").unlink()
            (dangling / "tokenizer.json").symlink_to(Path(tmp) / "absent.json")
            self.assert_code("missing_or_unsafe_asset", _refuse_stochastic_tokenizer, dangling)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO support required")
    def test_fifo_form_refused_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer.json").unlink()
            os.mkfifo(root / "tokenizer.json")
            self.assert_code("missing_or_unsafe_asset", _refuse_stochastic_tokenizer, root)
            self.assert_code("stack_checkpoint_unavailable", _backend, root)


class AbsentAndUnparseableControlTests(_LoaderMixin):
    """Absent/unparseable stays the load's failure to report.

    Kills the mutant that refuses unconditionally in
    ``_refuse_unadmittable_tokenizer_file`` (absent checkpoints
    and mocked-engine synthetic directories must keep their
    pre-fix behaviour).
    """

    def test_absent_tokenizer_passes_guards_and_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "config.json").write_text(
                '{"eos_token_id": 2, "max_position_embeddings": 512}',
                encoding="utf-8",
            )
            _refuse_stochastic_tokenizer(root)
            _refuse_unservable_tokenizer_document(root)
            self.assertEqual(_backend(root)._declared_eos_ids, (2,))
            with self.assertRaises(Exception):  # noqa: B017 -- serving load reports it
                _load_hf_tokenizer(root)

    def test_unparseable_present_passes_guards_load_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer.json").write_text("{oops", encoding="utf-8")
            _refuse_stochastic_tokenizer(root)
            _refuse_unservable_tokenizer_document(root)
            with self.assertRaises(Exception):  # noqa: B017 -- Rust load reports it
                _load_hf_tokenizer(root)
            (root / "tokenizer.json").write_text("[1, 2]", encoding="utf-8")
            _refuse_stochastic_tokenizer(root)


class DeclaredDocumentMemberTests(unittest.TestCase):
    """BH27-11 lead: declared documents get member discipline.

    Kills the mutant that reads the candidate path directly in
    ``_read_declared_document`` again (symlinked generation/
    config followed into the EOS union) and pins the fixed
    taxonomy for directory/FIFO forms.
    """

    def assert_stack_code(self, root: Path) -> None:
        with self.assertRaises(StackUnavailableError) as caught:
            _read_declared_eos_ids(root)
        self.assertEqual(str(caught.exception), "stack_checkpoint_unavailable")

    def test_symlinked_generation_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "config.json").write_text('{"eos_token_id": 2}', encoding="utf-8")
            target = Path(tmp) / "gen.json"
            target.write_text('{"eos_token_id": 7}', encoding="utf-8")
            (root / "generation_config.json").symlink_to(target)
            self.assert_stack_code(root)

    def test_symlinked_config_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            target = Path(tmp) / "cfg.json"
            target.write_text('{"eos_token_id": 7}', encoding="utf-8")
            (root / "config.json").symlink_to(target)
            self.assert_stack_code(root)

    def test_directory_generation_fixed_taxonomy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "generation_config.json").unlink()
            (root / "generation_config.json").mkdir()
            self.assert_stack_code(root)
            with self.assertRaises(StackUnavailableError) as caught:
                _backend(root)
            self.assertEqual(str(caught.exception), "stack_checkpoint_unavailable")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO support required")
    def test_fifo_generation_fixed_taxonomy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "generation_config.json").unlink()
            os.mkfifo(root / "generation_config.json")
            self.assert_stack_code(root)

    def test_duplicate_key_and_absent_controls(self) -> None:
        # BH26-16 last-wins reading and absent-skip are preserved.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ckpt"
            root.mkdir()
            (root / "config.json").write_text('{"eos_token_id": 2}', encoding="utf-8")
            (root / "generation_config.json").write_text(
                '{"eos_token_id": 2, "eos_token_id": 1}', encoding="utf-8"
            )
            self.assertEqual(_read_declared_eos_ids(root), (1, 2))
            (root / "generation_config.json").unlink()
            self.assertEqual(_read_declared_eos_ids(root), (2,))


class BackendAssetCensusTests(unittest.TestCase):
    """BH27-11 lead: unsafe tokenizer assets refuse construction.

    Kills the mutant that restores the files-only manifest census
    in ``VllmOfflineBackend.__init__`` (directory/FIFO/dangling
    ``tokenizer_config.json`` constructed pre-fix).
    """

    def assert_backend_refused(self, root: Path) -> None:
        with self.assertRaises(StackUnavailableError) as caught:
            _backend(root)
        self.assertEqual(str(caught.exception), "stack_checkpoint_unavailable")

    def test_directory_tokenizer_config_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer_config.json").unlink()
            (root / "tokenizer_config.json").mkdir()
            self.assert_backend_refused(root)

    def test_dangling_tokenizer_config_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer_config.json").unlink()
            (root / "tokenizer_config.json").symlink_to(Path(tmp) / "absent.json")
            self.assert_backend_refused(root)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO support required")
    def test_fifo_tokenizer_config_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            (root / "tokenizer_config.json").unlink()
            os.mkfifo(root / "tokenizer_config.json")
            self.assert_backend_refused(root)

    def test_template_container_directory_still_constructs(self) -> None:
        # additional_chat_templates/ is a legitimate directory
        # container, not a tokenizer asset file.
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt")
            templates = root / "additional_chat_templates"
            templates.mkdir()
            (templates / "default.jinja").write_text(_TEMPLATE, encoding="utf-8")
            self.assertEqual(_backend(root)._declared_eos_ids, (1, 2))


class WorkerRefusalTests(unittest.TestCase):
    """BH27-11: the worker guard refuses oversize/unsafe itself.

    Kills the mutant that returns None for oversize in
    ``_worker_tokenizer_refusal`` (pre-fix pass) and the mutant
    that drops its non-regular member check (symlink followed).
    """

    def _file(self, root: Path, tok: dict[str, Any] | None = None) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        path = root / "tokenizer.json"
        path.write_text(json.dumps(CBPE if tok is None else tok), encoding="utf-8")
        return path

    def test_oversize_dropout_and_clean_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for tok in (_dropout_tok(), CBPE):
                path = self._file(Path(tmp), tok)
                with mock.patch.object(render_worker, "_TOKENIZER_JSON_CAP", _SMALL_CAP):
                    self.assertEqual(
                        _worker_tokenizer_refusal(str(path)),
                        "oversized_tokenizer_file",
                    )
                    self.assertTrue(_worker_dropout_refused(str(path)))

    def test_unsafe_members_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = self._file(Path(tmp) / "real")
            link = Path(tmp) / "link.json"
            link.symlink_to(target)
            self.assertEqual(_worker_tokenizer_refusal(str(link)), "missing_or_unsafe_asset")
            directory = Path(tmp) / "dir.json"
            directory.mkdir()
            self.assertEqual(
                _worker_tokenizer_refusal(str(directory)),
                "missing_or_unsafe_asset",
            )

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO support required")
    def test_fifo_refused_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "fifo.json"
            os.mkfifo(fifo)
            self.assertEqual(_worker_tokenizer_refusal(str(fifo)), "missing_or_unsafe_asset")

    def test_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            clean = self._file(Path(tmp) / "clean")
            self.assertIsNone(_worker_tokenizer_refusal(str(clean)))
            self.assertFalse(_worker_dropout_refused(str(clean)))
            dropout = self._file(Path(tmp) / "dropout", _dropout_tok())
            self.assertEqual(
                _worker_tokenizer_refusal(str(dropout)),
                "stochastic_tokenizer_not_supported",
            )
            self.assertIsNone(_worker_tokenizer_refusal(str(Path(tmp) / "absent.json")))
            malformed = Path(tmp) / "malformed.json"
            malformed.write_text("{oops", encoding="utf-8")
            self.assertIsNone(_worker_tokenizer_refusal(str(malformed)))


class WorkerInitRefusalTests(_LoaderMixin):
    """The refusal code crosses the worker init handshake verbatim."""

    def test_init_oversize_and_symlink_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _checkpoint(Path(tmp) / "ckpt", _dropout_tok())
            with mock.patch.object(render_worker, "_TOKENIZER_JSON_CAP", _SMALL_CAP):
                tokenizer, reply = _init_worker({"tokenizer_file": str(root / "tokenizer.json")})
            self.assertIsNone(tokenizer)
            self.assertEqual(reply, {"status": "init_error", "code": "oversized_tokenizer_file"})
            link = Path(tmp) / "link.json"
            link.symlink_to(root / "tokenizer.json")
            tokenizer, reply = _init_worker({"tokenizer_file": str(link)})
            self.assertIsNone(tokenizer)
            self.assertEqual(reply, {"status": "init_error", "code": "missing_or_unsafe_asset"})


class DeclaredDocumentBranchTests(unittest.TestCase):
    """Cycle 333: tolerant-reading branches of _read_declared_document.

    The diff-coverage gate refused cycle 332's own diff; these
    branches (strict-read failure falling back to the bounded
    tolerant reading, oversize and non-object refusals) are the
    uncovered units, exercised genuinely rather than charged.
    """

    def test_duplicate_key_document_reads_tolerantly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "generation_config.json").write_text(
                '{"eos_token_id": 1, "eos_token_id": 2}', encoding="utf-8"
            )
            self.assertEqual(
                _read_declared_document(root, "generation_config.json"),
                {"eos_token_id": 2},
            )

    def test_oversize_declared_document_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with open(root / "generation_config.json", "wb") as handle:
                handle.truncate(128 * 1024 * 1024 + 1)
            with self.assertRaises(StackUnavailableError) as caught:
                _read_declared_document(root, "generation_config.json")
            self.assertEqual(str(caught.exception), "stack_checkpoint_unavailable")

    def test_non_object_and_malformed_documents_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for payload in ("[1, 2]", "{not json"):
                (root / "generation_config.json").write_text(payload, encoding="utf-8")
                with self.assertRaises(StackUnavailableError) as caught:
                    _read_declared_document(root, "generation_config.json")
                self.assertEqual(str(caught.exception), "stack_checkpoint_unavailable")


if __name__ == "__main__":
    unittest.main()
