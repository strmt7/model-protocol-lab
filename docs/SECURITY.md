# Security and data handling

## Trust boundaries

Treat checkpoints, tokenizer files, fixtures, generated text and reports as separate trust boundaries. Local-only loading and safetensors reduce exposure; they do not make arbitrary files, native dependencies or GPU drivers safe. Run unfamiliar model assets in an appropriately isolated environment with resource limits.

Use trusted, immutable checkpoint directories. Do not grant this process unnecessary filesystem or network access. The adapter requests local-only model resolution, disables remote model code and rejects pickle weight layouts; runtime network isolation is verified by `test_no_network_access_during_doctor_and_backend_init`. Run `doctor` on any unfamiliar checkpoint before evaluation; it validates assets without loading weights.

## Security audit (2026-10-12)

A full audit was conducted against this tree and every finding was resolved or
explicitly accepted below. Methodology: `pip-audit 2.10.1` (OSV DB) on the
installed dependency set; `bandit 1.9.4` on `model_protocol_lab/`; ruff
flake8-bandit (`S`) rules in CI; manual line-by-line review of all package
modules; adversarial PoCs (XSS payloads through `render_html`, path-traversal
names through `_member`, 100 kB ReDoS probes, deeply-nested/NaN JSON through
the dataset loader). `semgrep` could not run (sandbox `/tmp` exhaustion);
bandit + ruff `S` + manual review covered the same ground.

### Findings and resolutions

| ID | Severity | Finding | Resolution |
|----|----------|---------|------------|
| F1 | Medium | No lockfile/hashes; `torch>=2.6` unbounded — fresh installs trust PyPI tip-of-range. | Upper-bound discipline documented; `pip-audit` runs as a CI gate (`security` job) on every build; torch CVE posture tracked below. `torch` capped `<3` in cycle 201 (2026-10-23); the lockfile gap remains accepted (residual 2). |
| F2 | Low | `pip-audit` cannot see `torch 2.14.1+cpu` (local version tag). | Manual CVE review 2026-10-12: postdates fixes for CVE-2025-3000 and CVE-2025-32434; CVE-2026-4538 (`torch.export.load`) is not reachable — the codebase never calls `torch.export.load`/`torch.load`; weights load only via `from_pretrained(use_safetensors=True, weights_only=True)`. Re-verify on every torch bump. |
| F3 | Low | Report files created with default umask (0644) — readable by other local users. | Fixed: `save_report` now creates the directory with `0o700` and files with `0o600`, using `O_EXCL` exclusive creation. Regression test asserts the modes. |
| F4 | Info | `_read_json` caps JSON at 128 MB but HF re-reads `tokenizer.json` uncapped. | Fixed: `stat()` size check (128 MB) on `tokenizer.json` before `PreTrainedTokenizerFast` loads it; sparse-file regression test. |
| F5 | Info | Deeply nested JSON raised bare `RecursionError`, not `ValueError`. | Fixed: caught and re-raised as `ValueError("Dataset nesting too deep")`. |
| F6 | Info | `load_dataset` on a TTY/char device could block indefinitely. | Fixed: refuse character/block devices with `ValueError`. Superseded by H1 (2026-10-12): FIFOs, sockets and directories are now refused too; only regular files are accepted. |
| F7 | Low | CI used mutable action tags and had no audit gate. | Fixed: actions pinned to SHAs; new `security` CI job runs `pip-audit` (after `pip install -U pip setuptools`) and `bandit`, both gating. |

### Red-team round (2026-10-12)

An adversarial review round found 1 high, 1 medium and 4 low issues; all
fixed with regression tests:

| ID | Severity | Finding | Resolution |
|----|----------|---------|------------|
| H1 | High | F6 was fixed incompletely: a named FIFO with no writer hangs `load_dataset` forever (no timeout), contradicting F6's own rationale. | Fixed: `load_dataset` now opens with `O_NONBLOCK` and `fstat`s the fd, refusing everything that is not a regular file (char/block devices, FIFOs, sockets, directories). The fd-based check also closes the stat→open TOCTOU. Watchdog-thread regression test proves no hang. |
| M1 | Medium | Output-path failures surfaced only after the expensive run; the completed result was discarded with it. | Fixed: the CLI claims the output directory (via new `prepare_report_dir`) before backend init; on any failure before the report is saved the empty dir is released so retries still see a fresh path. Regression tests cover init failure and path-through-file. |
| L1 | Low | Empty `expected` answers are trivially satisfiable (a backend emitting only the boundary passes) with no warning. | Fixed: `inspect` and `run` now warn on stderr naming the vacuous fixtures; documented in `docs/USAGE.md`. |
| L2 | Low | `candidate_fingerprint` was syntactic: `repeat_bos=True` with `bos=""` fingerprinted differently from `repeat_bos=False`, contradicting `local_repairs`' own dedup notion of identity. | Fixed: the fingerprint payload is normalized exactly like the dedup key. |
| L3 | Low | Intermediate report parent dirs were 0o755, overstating the "readable only by the invoking user" claim. | Fixed: `prepare_report_dir` chmods every created path component to 0o700; regression test asserts all components. |
| L4 | Low | `doctor`'s `tokenizer_deep` failure interpolated raw dependency exception text into machine-readable output — the one hole in the sanitized-error discipline. | Fixed: maps to the fixed code `tokenizer_deep_check_failed`. |

The red team also verified dynamically (socket firewall raising on any
`connect`) that `doctor`, backend init and generation perform zero network
access — this retires residual risk #4 below. A regression test
(`test_no_network_access_during_doctor_and_backend_init`) now guards it.

`pip-audit` raw results: 6 vulns in `pip 24.0` and 2 in `setuptools 78.1.0`
(install-time tools only; the package has zero runtime dependencies) —
resolved by upgrading (`pip install -U pip setuptools`); post-upgrade audit is
clean. `transformers 5.19.0`, `safetensors 0.8.0`, `tokenizers 0.23.3` audited
clean.

### Red-team round 2 (2026-10-13)

A second adversarial round probed novel vectors only (round-1 vectors were not
re-tested). 9 of 10 vectors came back defended with PoC evidence: path
traversal variants (`../`, absolute, `..\`, URL-encoded, null bytes — IDs never
reach the filesystem); symlink TOCTOU (16,731 file↔symlink swaps: 6,480 clean
loads, 14,791 sanitized `ValueError`s, zero unexpected exceptions, zero hangs);
malicious fixtures (200k-deep nesting, duplicate keys, `NaN`/`Infinity`, 50 MB
strings, invalid UTF-8 — all rejected; control chars and lone surrogates flow
safely via `ensure_ascii` JSON and HTML escaping); HTML injection round 2 (12
hostile payloads through the full pipeline: zero raw payloads in `report.html`;
CSP verified byte-for-byte; `frame-ancestors` cannot be expressed via meta tag
— noted limitation); concurrent runs (atomic `mkdir(exist_ok=False)` + `O_EXCL`
prevent corruption; loser fails fast); resource exhaustion (caps exact,
cooperative cancellation measured at 0.41 s into a ~18 s run, flat memory);
CLI edge cases (`/`, `/dev/null`, dangling symlinks, fullwidth digits, 5000-digit
ints — all clean argparse errors); tempfile hygiene (zero `tempfile` usage;
reports written directly with `O_EXCL`). Two genuine findings, both fixed:

| ID | Severity | Finding | Resolution |
|----|----------|---------|------------|
| U1 | Low–Medium | Unicode normalization evasion: NFD/NFC variants of the same visual string (e.g. `café` vs `café`) evaded the fixture-ID uniqueness and cross-split identical-message checks, allowing silent held-out contamination. | Fixed: `Split.__post_init__` compares NFC-normalized keys for IDs, groups and message contents; stored fixture data stays byte-exact so the exact-token-sequence principle is preserved. Homoglyph/confusable detection is out of scope (no normalization form unifies those) and is documented in `core.py`. Regression tests cover ID, message and group variants. |
| T1 | Low | Terminal escape injection: `inspect`/`run` interpolated raw fixture IDs into stderr warnings, so a hostile fixture file could rewrite the operator's terminal title or clear the screen. | Fixed: control characters (C0/C1) are stripped from IDs before display in both warnings (`cli._display_id`). Regression test asserts no ESC bytes on stderr. |

`doctor`'s machine-readable output was additionally reviewed: checkpoint-controlled
strings there are always emitted through `json.dumps` (`ensure_ascii=True`),
which neutralizes terminal escapes — no change needed.

### Red-team round 3 (2026-10-13)

A third adversarial round targeted the five new round-3 capabilities plus
re-verification of every documented command. Novel vectors only; round-1/2
vectors were covered by the regression suite. Five genuine findings, all
fixed with regression tests:

| ID | Severity | Finding | Resolution |
|----|----------|---------|------------|
| H3-1 | High | `_hf_overhang_match` (the `StopStringCriteria` port behind the stop matrix) missed the tensor implementation's end-overlap class where the stop string ends *inside* the final token (e.g. token `" world"`, stop `"or"`; token `"xstop"`, stop `"stop"`). The port only tried prefix overhangs (`stop[-i:] == token[:i]`), so the stop matrix systematically under-reported HF stops. Found by differential testing against the real `transformers` criterion (18/300 random trials diverged, all lab-miss-real-fire). | Fixed: the port now mirrors `_stop_string_get_matching_positions` exactly (every end-overlap from dropping `k` trailing chars of the final token, then the valid-position walk backwards). Re-verified: 1500/1500 random trials agree on a byte-level BPE tokenizer, plus an exhaustive 256-combination scan on a second vocab with zero divergences. Residual (documented): token texts come from per-token `decode` while HF matches on cleaned vocab strings / raw bytes, so UTF-8-fragment tokens can still diverge — unfixable through the `Backend` protocol. |
| H3-2 | Medium | `template_diff` is super-quadratic on adversarially fragmented inputs: an alternating equal/divergent token pattern of just n=2000 takes ~45 s (≈cubic scaling — ~6 min at n=4000), hanging `template_conformance` per (format, fixture) pair. Reachable via a hostile checkpoint template + hostile fixture. | Fixed: the difflib matching-blocks loop is replicated with a 10 s wall-clock budget checked between `find_longest_match` calls (each call is linear, so the total is bounded); on expiry it raises `ValueError("template_diff_too_fragmented")`, which the existing per-pair handler degrades to `"unavailable"`. Output is byte-identical to unbounded difflib on 400 randomized inputs; ordinary 20K-token diffs still complete in ~0.1 s. |
| H3-3 | Medium | `doctor`'s reference-model path (`_portability_check`) and `template_conformance` loaded `tokenizer.json` through `PreTrainedTokenizerFast` with **no** 128 MB pre-load cap — the round-1 fix applied only to `LocalHFBackend`. A swapped-in oversized `tokenizer.json` in a reference checkpoint is parsed into memory uncapped (PoC: 200 MB sparse file triggered a real loader call). | Fixed: new `_tokenizer_file()` helper enforces the cap before every HF loader call site (reference portability, primary deep check, conformance); oversized files degrade to the fixed `"skipped"`/`"unavailable"` codes without parsing. Sparse-file regression tests assert the loader is never invoked. |
| H3-4 | High | A hostile Jinja `chat_template` in `tokenizer_config.json` renders unbounded text: `{{ 'x' * 100000000 }}` OOM-killed the `template_conformance` worker (exit 137) during render/encode — no exception, the process dies. | Fixed: the template source is capped at 1 MB chars (`"unavailable"` / `"chat_template_too_large"`) and every rendered output at 1 MB chars (pair degrades to `"unavailable"` instead of encoding the bomb). Regression tests assert both degradations and that the loader/encoder never sees the bomb. Residual: CPU burn *inside* the Jinja render itself is the same exposure as HF's own `apply_chat_template` — run unfamiliar checkpoints with resource limits (see trust boundaries). |
| H3-5 | Medium | The round-3 test file broke the `[dev]`-only suite: 7 test classes import `tokenizers`/`transformers` at test time with no skip guard, so the README quick-start path (`pip install -e ".[dev]"`) errored instead of skipping. (Round 2 had validated that path green before `test_round3.py` existed.) | Fixed: `HAS_HF` module guard + `@unittest.skipUnless` on the seven HF-dependent classes, restoring `[dev]`-only to skip-clean. |

Probed and verified defended (PoC evidence, no change needed):

- **XSS via hostile candidate names:** 5 hostile payloads (`<script>`, `<img onerror>`, `<svg onload>`, entity/quote breaking, `{{7*7}}`) through `run_experiment` → `save_report` → `render_html`, plus hostile names injected into all four new sections (conformance, stop matrix, sweep, taxonomy banner): zero raw payloads in `report.html`; `{{7*7}}` renders as inert text (no HTML metacharacters). New regression test pins this.
- **`doctor --reference-model` traversal/symlink:** the asset name is the fixed literal `"tokenizer.json"` (`_member` rejects `..`/separators/symlinks); a symlinked `tokenizer.json` → `"skipped"`; a symlink loop → `"skipped"` (no hang); a symlinked *directory* resolves per operator choice and works. No traversal possible by construction.
- **`truncate_text_tail`:** 20 adversarial cases (multi-byte splits, emoji, flag grapheme clusters, combining marks, empty/negative/bool inputs, lone-surrogate input): never emits lone surrogates (decode either succeeds to a valid `str` or the cut degrades to `None`); lone-surrogate input raises `UnicodeEncodeError`, a `ValueError` subclass, consistent with the contract. Grapheme-cluster splits stay at codepoint granularity as documented.
- **`prompt_sensitivity_sweep`:** compute bounded (`max_drop_bytes` 1–8 enforced in CLI and function; depth count == bound); pre-cancelled sweep returns in 0.00 s (cancellation honored through every `run_experiment`); codepoint-splitting depths record the documented `"failed"` decision.
- **`failure_taxonomy`:** 17 adversarial observation shapes (backend-error priority, cancelled grouping, mismatch-before-EOS priority, corrupt `output_ids`, empty dict, falsy non-bools) all classify as documented; non-dict input rejected.
- **`check_boundary_portability`:** raising/lying `secondary_encode` callables degrade to the fixed `secondary_encode_failed` / `secondary_encode_invalid` codes, never raise.
- **vLLM emulation vs the real `vllm/v1/engine/detokenizer.py`:** the `find` window, earliest-completion selection, `bisect_left` truncation and `stop_buffer_length` semantics all match the fetched upstream source; the `new_char_count == 0` early-return is now ported too -- the old "cannot observably diverge" claim was wrong: for single-character stops (e.g. `"\n"`) the window start `1 - len(stop)` is 0 on a zero-new-char step, so a stop completed during the `min_tokens` gate was refound where upstream stays silent (found by the `tests/test_cycle14_holdback.py` differential harness, fixed 2026-10-15). Approximation documented: per-prefix batch decodes vs incremental `DecodeStream` (can differ on UTF-8 fragments), `min_tokens=0` assumed.
- **Old surfaces:** fixture-loading hostile inputs, report-dir permissions and the sanitized error vocabulary re-verified via the full suite (361 tests); new code paths emit only fixed-vocabulary details (int step counts, int ID lists) — no raw checkpoint/backend text.

#### Red-team round 4 — final pre-release sweep (2026-10-16)

Three parallel adversarial agents probed novel surfaces only (rounds 1–3
vectors were covered by the regression suite): the `model-protocol-lab debug` REPL + CLI
input handling, `doctor`/`examine_model` hostile checkpoints, and the
scoring / report-diff / backend-emulation modules. Eight genuine findings,
all fixed with regression tests in `tests/test_cycle96_redteam_sweep.py`:

| ID | Severity | Finding | Resolution |
|----|----------|---------|------------|
| R4-1 | Medium | Lone surrogates (`\ud800`) in hostile `results.json` / fixture content crashed strict stream writes: `model-protocol-lab diff-reports` died with uncaught `UnicodeEncodeError` on stderr, and the debug REPL session died (violating its "never die" invariant). The `_CONTROL_CHARS` sanitizers did not cover `\ud800–\udfff`. | All four `_CONTROL_CHARS` regexes (`debug.py`, `cli.py`, `diffreports.py`, `fixtures.py`) now strip lone surrogates; astral characters (single codepoints) are unaffected. |
| R4-2 | Medium | `BaseException` from a misbehaving backend escaped the sanitization boundary: `core.evaluate` (`except Exception` around `backend.generate`) and `scoring.score_target_logprobs` (`except Exception` around `forward_logits`) propagated, turning an hours-long run into a total loss instead of one failed observation. | Both sites now catch `BaseException` and map to the fixed codes (`generate_failed` / `forward_failed`), with explicit re-raise of `KeyboardInterrupt`/`SystemExit` so Ctrl+C keeps working. |
| R4-3 | Medium | Raw `RecursionError` escaped `examine_model` via a deeply-nested safetensors header (`doctor._check_weight_headers`): `json.loads` was wrapped in `except (UnicodeDecodeError, json.JSONDecodeError)` only, unlike `_read_json` which also catches `RecursionError`. | Added `RecursionError` to the except tuple, mirroring `_read_json`. |
| R4-4 | Medium | FIFO-swap hang: `_read_json`, `_manifest` (backends.py) and `_check_weight_headers` (doctor.py) used plain blocking `open()` after validation, so a FIFO swapped in for an asset hung the opener forever. The race window spans the whole weight-hashing phase. | New shared `_open_regular_read()` helper: `O_NONBLOCK` open + `fstat` `S_ISREG` check on the fd (the `datasets.py` pattern); `_manifest` now fstats the opened fd for its before-snapshot. All three call sites fail closed with fixed vocabulary. |
| R4-5 | Medium | Jinja chat-template memory bomb: `template_conformance` called `apply_chat_template` which materializes the full rendered string *before* the 1MB `_RENDERED_MAX_CHARS` check -- a 26-byte `{{ 'x' * 500_000_000 }}` template grew RSS by 1.9GB first (larger multipliers OOM-kill). | The render now runs under a transient `RLIMIT_AS` (current virtual size + 256MB headroom): a bomb raises catchable `MemoryError` -> `"unavailable"` with zero RSS growth; legitimate renders unaffected. Falls back to unbounded render on non-Unix platforms. |
| R4-6 | Low–Medium | `portability_matrix` raised raw `OSError` on an unreadable second checkpoint (`_read_json` wrapped in `except ValueError` only), breaking its "never raises for checkpoint problems" contract for direct API users. | Now catches `OSError` -> `"unavailable"` / `"missing_or_unsafe_asset"`. |
| R4-7 | Low | Unbounded checkpoint-controlled `model_type` interpolated into machine-readable output (`f"unsupported model_type: {model_type!r}"`): a 5MB `model_type` produced a 5MB detail string, breaking the fixed-vocabulary discipline. | Preview truncated to 200 chars. |
| R4-8 | Low | Quadratic transcript accounting in the debug REPL: `onecmd` re-summed the entire transcript on every command (~20s for a 10k-line script at the advertised caps). | Running `self._transcript_chars` counter, recomputed only on truncation. |

Probed and verified defended (PoC evidence, no change needed): `.read`
recursion/nesting (14 sub-probes), hostile renders (escape stripping at
byte level), `.save` path handling, `_parse_id_list` strictness, the 128MB
tokenizer cap on the debug path, argparse edges on all subcommands,
`_build_primary_tokenizer` hostiles, symlink/special-file games,
`examine_dataset` hostiles, scoring NaN/inf/empty/shape edges,
`diffreports`/`diffbackends` hostile inputs (40MB files, 10k nesting,
duplicate keys, FIFOs), SGLang/HF/vLLM emulation bounds, and
`experiments.py` cancellation/corruption handling.

#### Red-team round 5 — wave-2 adversarial audit (2026-10-18)

Six read-only specialists (security red-team A, adversarial red-team B
tasked with *disproving* A's findings, cross-verifier, perf, researcher,
docs-coherence) audited the cycles 134–144 feature code with a mandatory
cross-check protocol. 10 CONFIRMED findings; the builder re-verified
each against the current tree before fixing (cycle 145):

| ID | Severity | Finding | Resolution |
|----|----------|---------|------------|
| C1 | High | `margin_trajectory` still O(B·C) quadratic: the point cap bounds total points, not candidates — C candidates × 1 point each projected to ~1–2h per `diff-reports` pair on a hostile few-MB payload (measured ~4.1× per doubling by two agents). | Restructured to an O((E+B) log (E+C)) event sweep with a lazily-deleted leader heap; 0/1400 differential mismatches vs the old sweep; C=2000 in 0.008s (was ~1.4s). Perf regression test pins subquadratic scaling. |
| C2 | Low | Raw `old_decision`/`new_decision` interpolation injected terminal escapes into stderr in the transfer/robustness/perturbation drift renderers, falsifying `render_summary`'s sanitization comment. | All three wrapped in `_display_id`; sanitization tests pin escape-stripping. |
| C3 | Low | Non-string decision/winner/tier values crashed `render_summary` with `TypeError` (`_display_id` regex-sub on non-str), contradicting the degrade-gracefully contract. | `_display_id` is now total (None → "(none)", others via `str()`); non-string payloads render instead of crashing. |
| C4/C5 | Low | `diff_transfer`/`diff_contamination` `changed` flags had unpinned disjuncts (cell-drift-only, tier-escalation-only mutants survived the suite); same gap class in `diff_perturbation`. | Single-cause pinning tests for every disjunct; all five mutants re-run and killed. |
| C6 | Cosmetic | `checkpoint_drift` renderer uncapped. | Capped at 10 with "... and N more", like `cell_drift`. |

Disputed as security findings (real patterns, proven unreachable —
JSON keys are always strings; in-repo callers pass str-keyed data):
non-string dict keys in HTML sections, missing key-type check in
`diff_boundary_audit`. Template firewall note (F5): the static AST
scan misses concatenated-dunder subscripts by construction; six bypass
payloads were thrown at the stack and all died in
`ImmutableSandboxedEnvironment` + jinja2 3.1.6 — the "denies the RCE
primitives" docstring now describes the static layer's actual scope.

New security-relevant features since round 4, all covered above and by
their own test suites: the **template conformance firewall** (cycle
136: static Jinja AST scan denying dunder access, `|attr`, dangerous
globals before any render; `doctor.template_conformance` refuses
denied templates fail-closed), **chat-marker isolation conformance**
(cycle 135: hostile marker strings must not become control tokens),
and the **cycle-141 hostile-input hardening** (three `TypeError`
crashes on non-string dict keys fixed fail-closed).

## Proven safe (adversarial PoCs, observed not inferred)

- **XSS:** hostile payloads in every dynamic `render_html` field render fully
  neutralized (`html.escape`, `quote=True`), including inside `data-sort`
  attribute values; CSS classes from internal dicts; CSP `default-src 'none'`
  with `script-src` allowlisting only the SHA-256 hash of the single fixed
  inline table sorter; no external assets, no other `<script>`.
- **Path traversal:** `_member` rejects `..`/separators/symlinks (regex
  `^[A-Za-z0-9_.-]+$` + `is_symlink`/`is_file` checks); shard names constrained
  to `[A-Za-z0-9_.-]+\.safetensors`; `save_report` writes only fixed filenames.
- **ReDoS:** the two regexes are linear char classes (100 kB near-miss in ~1 ms);
  no nested quantifiers or alternation.
- **Deserialization:** `NaN`/`Infinity`/duplicate keys rejected; 2 MB cap before
  `json.loads`; no `pickle`/`yaml`/`marshal`/`eval` in the package. The
  package's one subprocess use is its own render worker
  (`render_worker.py`), which spawns the package's own interpreter to
  render checkpoint templates under a parent-enforced deadline; its
  containment contract is recorded in this file.
- **Supply chain:** the checkpoint-loading path's only calls are two `from_pretrained`
  (`local_files_only=True`, `trust_remote_code=False`, `token=False`), one
  `PreTrainedTokenizerFast(tokenizer_file=…)` (local file), and
  `importlib.metadata.version()` (local). No `hf_hub_download` or
  `snapshot_download` anywhere, and the loading path opens no sockets.
  The package's one network surface outside that path is the serving
  measurement's HTTP client, pinned to a loopback llama.cpp server the
  operator runs (`servingbackends.py`); the vLLM arm runs in-process,
  and the repository tooling under `tools/` talks HTTPS to GitHub and
  DeepSource as operator tooling, never in the measurement path. For
  the loading path, this is the
  structural defense against the CVE-2026-80047 class (transformers writing
  remote repository code to the local module cache before the trust-consent
  check): the lab never loads remote repositories and never enables
  `trust_remote_code`, so the vulnerable code path is unreachable. Pinned by
  `tests/test_cycle117_local_loading_invariant_audit.py` (AST guards:
  no `trust_remote_code=True`, every `from_pretrained` passes
  `local_files_only=True`, no download helpers, no truthy `token=`).
  **Deserialization:** the model-weight `from_pretrained` additionally passes
  `use_safetensors=True` (transformers never touches the pickle unpickler)
  and `weights_only=True` (defense in depth if a fallback ever engaged),
  and no `torch.load` / `pickle.load(s)` appears in the package. This is the
  structural defense against the CVE-2025-32434 (torch <2.6.0) and
  CVE-2026-24747 (torch <=2.9.1, fixed 2.10.0; CVSS 8.8 — the
  `weights_only=True` unpickler itself was bypassable) classes. The
  installed torch 2.14.1+cpu is not affected by either, but the lab's
  defense does not depend on that: pinned by
  `tests/test_cycle119_pickle_deserialization_invariant_audit.py`
  (AST guards: no `torch.load`/`pickle.load(s)`; every model-weight
  `from_pretrained` passes `use_safetensors=True` and `weights_only=True`).
- **TOCTOU:** `_manifest` hashes every asset before and after HF loading and
  compares size/mtime/ino + sha256; swaps fail closed.
- **Cancellation:** the generate `Event` is checked before lock acquisition, in
  the lock-retry loop, and between forward steps; all public caps are hard.

### Residual risks (accepted)

1. torch's `+cpu` local tag stays invisible to `pip-audit`; its CVE posture
   needs manual re-verification on every bump.
2. No hash-pinned lockfile: fresh installs trust PyPI within the declared
   ranges; mitigated by the CI `pip-audit` gate. Partially tightened
   2026-10-23 (cycle 201): the `hf` extra now caps `torch` below its next
   major (`torch>=2.6,<3`, matching the existing `transformers<6` cap), so
   the largest dependency can no longer cross a major release silently;
   the lockfile gap itself remains accepted as recorded here.
3. ~~`_manifest` reads every weight file twice per run (before/after init) —
   hundreds of GB of I/O on very large checkpoints; documented, not a defect.~~
   **Retired 2026-10-17 (cycle 115):** the backend now hashes each weight
   file once and verifies a cheap stat fingerprint
   (`st_size`, `st_mtime_ns`, `st_ino`) after the load; the double full-hash
   is gone. Documented trade-off: a content swap preserving size,
   nanosecond mtime *and* inode inside the load window would evade the
   stat check — catching it needs the full re-hash.
4. ~~Runtime network isolation of the adapter has not been verified by test
   (code review only).~~ **Retired 2026-10-12:** verified dynamically under a
   socket firewall (zero `connect` attempts across `doctor`, backend init and
   generation); guarded by
   `test_no_network_access_during_doctor_and_backend_init`.
5. The HF stop emulation matches on per-token `decode` strings while real HF
   matches on cleaned vocab strings / raw bytes: UTF-8-fragment tokens can
   make real HF fire where the emulation does not (verified: no divergence
   on 1500 random byte-level trials or an exhaustive 256-combination scan
   outside the fragment case). Unfixable through the `Backend` protocol;
   documented in `docs/USAGE.md` §8.2.
6. A hostile Jinja chat template can burn CPU inside the render itself
   (transformers' sandbox restricts code execution, not resource use).
   Template source and rendered output are capped at 1 MB each (round-3
   fix). Since W4 (audit RR-10), renders execute in an owned worker
   process (`model_protocol_lab.render_worker`), never in the CLI's own
   process: the parent enforces a 10 s per-render deadline on every
   platform and from every thread, the worker renders under the same
   address-space cap as before (now worker-local), the rendered cap is
   enforced before the text leaves the worker, and a worker that
   cannot start — or dies three times in a row — fails the section
   closed with detail `render_worker_failed` instead of falling back
   to an in-process render. The pre-W4 design (a SIGALRM watchdog,
   cycle-116 fix) degraded silently off the main thread and off Unix —
   re-verified dynamically in the 2026-10-22 oversight audit — which
   is why it was replaced rather than patched. Honest residual: on
   platforms without `resource`/`/proc` the worker's own allocation
   is uncapped, so a memory bomb can kill the worker (the pair
   degrades to `"unavailable"`); it cannot kill the parent. Run
   unfamiliar checkpoints with resource limits anyway.
7. `template_diff` degrades (not hangs) after a 10 s budget per
   (format, fixture) pair on adversarially fragmented inputs; a fully
   hostile checkpoint can still cost ~10 s per pair before each degrades.
8. Invisible format characters (zero-width space, BOM, soft hyphen, word
   joiner, ...) survive the terminal sanitizers by design: they cannot
   reorder text or inject controls, so they are preserved for diagnostic
   fidelity. Residual: lookalike fixture IDs (`admin` vs `admin\u200b`)
   render identically in listings and diffs -- verify IDs byte-wise before
   acting on them.
9. Unicode bidi controls survive into `report.html` text: HTML-escaping
   keeps them inert (no tag breakout, no script execution; verified
   byte-level), so at most the operator's own local report could
   visually spoof ordering. The terminal path strips them. Accepted.

## Data disclosure

No network reporting or telemetry is implemented in this package. Dependency behavior has not been audited. Default report JSON excludes raw observation arrays, but names, format strings, fingerprints, counts and decisions remain. Evidence mode retains answer text and input/output token IDs. Token IDs are not anonymization.

Do not publish actual prompts, outputs, datasets, weights, local paths, credentials, account configuration or dependency diagnostic logs without reviewing them. The source archive contains synthetic examples only. `.gitignore` is a convenience, not a secret scanner or access-control boundary.

The report renderer escapes displayed strings and uses a restrictive content-security policy. Browser behavior and hostile-content rendering still require testing. Do not expand it to render model output as HTML or execute supplied JavaScript. The one inline script is fixed, author-controlled and hash-pinned in the CSP; it never touches model-derived text.

## Operational limits

Current safeguards limit fixture size, candidate count, token output and configured context. They do not guarantee bounded memory, runtime or GPU utilization. Model loading can be expensive before evaluation starts. Cancellation does not preempt a running native operation.

Do not expose the library or CLI directly as a multi-user network service. Authentication, tenant isolation, safe job scheduling, audit logging and resource enforcement are not implemented.

## Supported versions

Security fixes ship on the latest release line only; older lines are
not backported. Supported Python versions are those in
`pyproject.toml`'s `requires-python` that CI exercises (currently
3.11, 3.12, 3.13). No response-time commitment is made for reports;
the private reporting route below is the channel, and fixes land on
the latest line.

## Verifying a release

The release procedure uses reproducible builds and attaches GitHub
build provenance to the wheel, sdist, manifest and SBOM. PyPI
Trusted Publishing supplies PEP 740 attestations for the distributions.
Verify each downloaded GitHub release asset with the following command.

```sh
gh attestation verify <artifact> --repo strmt7/model-protocol-lab
```

To reproduce the artifacts, check out the tag and install the pinned
build stack in a fresh virtual environment. The build tool runs twice
using the tagged commit's timestamp. Compare the resulting SHA-256
hashes with the published distributions.

```sh
python -m pip install --require-hashes -r tools/requirements/pip.txt
python -m pip install --require-hashes -r tools/requirements/pip-setuptools.txt
python -m pip install --require-hashes -r tools/requirements/build.txt
EPOCH=$(git log -1 --format=%ct)
python tools/release_build.py --source . --output dist --epoch "$EPOCH"
```

The base wheel installs zero dependencies. Its METADATA shows that
every `Requires-Dist` line is gated on an extra (`hf`, `serve` or `dev`).

### Artifact manifest and SBOM

The build produces `artifact-manifest.json` and `sbom.cdx.json`.
The manifest binds the distribution hashes to the reproducibility
record, the wheel smoke and executed sdist tests. Run
`python tools/artifact_manifest.py verify --dist dist --source .`
with the downloaded files and matching checkout to check those bindings.
Check the GitHub attestations separately to verify their provenance.

The CycloneDX SBOM inventories the application, the locked development
dependencies and the optional HF dependency metadata available from
PyPI at build time. For the versions actually installed with `[hf]` or
`[serve]`, capture the resolved environment with `python -m pip freeze`.
[Release workflow](https://github.com/strmt7/model-protocol-lab/blob/main/.github/workflows/release.yml)

### Workflow security and dependency review (cycle 215)

The workflows hold the OIDC grants (PyPI publishing, Codecov,
Pages), so their own hygiene is enforced, not just practised.
Workflow permissions are job-scoped: a top-level block grants at
most `contents: read`, and every write grant sits on the one job
that needs it, with a comment saying why. A dedicated lane lints
`.github/workflows/` with zizmor (pinned at 1.31.1, pedantic
persona, lowest severity and confidence floor, offline) on every
push and pull request that touches a workflow; run locally with
the exact CI command over the tree this cycle fixed, it reported
no findings — the fourteen findings the same command produced
before the fixes (five workflow-level write grants, five
undocumented grants, one template expansion inside a run script,
two unnamed jobs, one missing concurrency limit) were each fixed
in the workflows themselves, with no suppressions: there is no
zizmor config file and no inline ignore anywhere in the tree.

Dependency changes get a second, separate gate: a dependency
review runs on pull requests only (never on pushes, so it cannot
block the push pipeline) and fails the check when a pull request
would introduce a vulnerability of severity high or above in the
runtime or development scopes, or a dependency under a copyleft
license (the GPL, AGPL and LGPL families). The shipped package has
zero runtime dependencies, so in practice the gate watches the
dev/docs tooling and any future dependency. Two limits are the
action's own, stated here so the gate is not over-read: a
dependency whose license cannot be detected is reported but does
not fail the check, and the deny-licenses option is deprecated
upstream in the pinned v5.0.0 (functional there; a future major
bump must re-decide the license posture rather than inherit it).

### DeepSource analysis (cycle 217)

The [DeepSource GitHub integration](https://app.deepsource.com/gh/strmt7/model-protocol-lab)
analyzes commits and pull requests through the `deepsource-io` GitHub
App. The connection is app-only. Through cycle 221 there was no
DeepSource config file in this repo and analyzer settings lived in
the DeepSource dashboard; since cycle 222 the repo carried a
`.deepsource.toml`, but it held only the few settings the
remediation below adjudicated — an exclusion for two prose files
and two analyzer meta pins, each justified in the file itself. (The
file was withdrawn later in cycle 222 — see the remediation record
below; the repo carries no DeepSource config file today.) It is
not a copied configuration: do not copy another repository's
analyzer set into this repo's docs or audits. The enabled set for
this repo is whatever its own DeepSource configuration says, and
the inventory tool below surfaces that configuration (`configJson`)
with every capture. Read it before asserting coverage.

Retrieve the complete active default-branch inventory with
`tools/deepsource_inventory.py`, ported verbatim from the reference
implementation (cycle 217) except for its user-agent identity. It
calls the documented repository occurrence API directly, needs only
the standard library, and binds its findings to the exact commit:

```sh
python tools/deepsource_inventory.py --repository strmt7/model-protocol-lab --commit FULL_MAIN_SHA --output out/deepsource-review
```

Use a new output directory and the full main SHA. Authenticate with
the official CLI (`deepsource auth login`, config at
`~/.deepsource/config.toml`) or set `DEEPSOURCE_TOKEN`; the
environment token takes precedence. Never put a token in a command,
a report, or Git. The tool refuses redirects, bounds each page to
4 MiB and 45 seconds, rejects duplicate occurrence IDs, count drift,
changed repository/commit/configuration, and unfinished analyses,
and reconciles the collected count against the native `totalCount`
with a final re-observation. Inspect `manifest.json` first: it must
say `complete: true` for the intended repository and commit.
`findings.json` is the full list; the native pages stay alongside
it with their digests. A failed run keeps its pages and an
incomplete manifest — that is evidence, not a zero.

Two readings of DeepSource state that have already misled this
project (2026-10-27, corrected the same evening): the absence of a
config file does not mean the app is not installed, and the absence
of check *runs* does not mean the app is absent — the app registers
a check *suite* on each commit that may sit queued with zero runs.
Read app presence from check suites, never from runs alone.

**GitHub-only availability diagnostic.** The DeepSource GitHub App is
already connected to this repository; installing a second integration,
adding a repository configuration file, or supplying a DeepSource
token is not required to observe its check status.

```sh
python tools/deepsource_github.py --commit "$(git rev-parse HEAD)"
```

The diagnostic lists the exact commit's check suites and the provider's
latest check runs. Public repository checks are readable without any
token; for private repositories use existing GitHub authentication
(`GITHUB_TOKEN` or `GH_TOKEN`) authorized for Checks read. Actions uses
its built-in token with `checks: read`. GitHub's documented
[check suites](https://docs.github.com/en/rest/checks/suites?apiVersion=2022-11-28#list-check-suites-for-a-git-reference)
and [check runs](https://docs.github.com/en/rest/checks/runs?apiVersion=2022-11-28#list-check-runs-in-a-check-suite)
endpoints identify the app independently of any DeepSource API login.

The response distinguishes two independent dimensions:

| Observation | Meaning |
| --- | --- |
| `access: observed`, `app_observed: true`, `analysis: quota-exhausted` | The exact DeepSource App (ID 16372) reported a completed, skipped analysis with the provider's quota message. Wait for the provider's refill; this is not an authentication problem. |
| `analysis: pending` | A suite or analysis is queued/in progress; even a suite with no runs is evidence of app presence. |
| `analysis: mixed` | Multiple source-matched signals disagree; the receipt retains their outcomes and does not assert quota as the current sole blocker. |
| `access: observed`, `app_observed: false` | No DeepSource suite was observed for this commit, not proof of a missing installation. |
| `access: denied`, `not-found`, `rate-limited`, or `unavailable` | GitHub could not supply a complete observation. A verified suite can still establish app presence if run retrieval fails. A GitHub rate limit is separate from the provider's analysis quota. |
| `analysis: completed` | A non-quota terminal check outcome, not a finding inventory or release verdict. |

A successful diagnostic is an observation, not release approval. It
never counts findings or claims that zero check annotations means
zero active issues. Retain the exact SHA, observation timestamp and
suite/run IDs; re-observe when a new commit or provider retry runs.
The DeepSource [analysis-run API](https://docs.deepsource.com/docs/developers/api/analysis-run)
reports run-specific introduced/resolved counts; the
[GraphQL API](https://docs.deepsource.com/docs/developers/api#authentication)
documents its separate inventory authentication.

The findings guard (`.github/workflows/findings-guard.yml`) fails on
any DeepSource finding for the audited commit and on more than two
open CodeQL alerts on `main`. It waits up to 12 minutes for GitHub to
process the exact commit's Python CodeQL analysis. It checks the main
tip and analysis identity around the paginated alert read and records
the analysis and observation time. GitHub serves the open inventory as
a live branch view. The release policy requires the successful guard
step that performs these checks. [Code scanning API](https://docs.github.com/en/rest/code-scanning/code-scanning?apiVersion=2022-11-28)

For DeepSource, acceptance requires successful analysis and a complete,
source-matched inventory manifest. GitHub-only observation occurs
first. An explicit quota skip is QUOTA-EXHAUSTED; no inventory query
is attempted, the findings count remains unknown, and the guard
fails closed. On 2026-12-06 a credential-free GitHub read confirmed
this repository's quota skip at `9913ec7` (suite 128641894948,
run 145845792563). This independently verifies the owner's
2026-11-10 quota report. RR-05 stays blocked-external pending refill.
When no quota skip is established and the inventory credential is
absent, the guard reports inventory NOT-CONFIGURED, independently
of GitHub App presence. The optional Actions `DEEPSOURCE_TOKEN`
secret or official CLI login is for the complete inventory only.
A completed traversal of a failed analysis with zero reported
occurrences is not a successful zero-finding result.

### DeepSource remediation (cycle 222)

Cycle 222 drove the active DeepSource inventory to zero and recorded
the adjudication of every occurrence. The working baseline was the
complete inventory at `4cf8e0f5` (3,546 occurrences, 64 rules),
independently cross-checked before any fix: manifest integrity and
the recount reproduced exactly, and a 105-occurrence source sample
verified 102 citations and refuted 3 analyzer claims. The cycle's
Phase-0 capture at the cycle-221 head (`0e4ee685`) reported 3,775
occurrences; the delta was the new record-notation surface plus
line-shifted occurrences of the same rules — no rule appeared or
vanished. Both analysis runs ended in the provider's FAILURE status
(partial analysis); the captures are complete traversals of what
the provider reported for those commits, and the zero below is
stated against the final head's complete capture on the same terms.

Every occurrence was adjudicated into exactly one class:

- **Fixed in code.** The bulk: missing docstrings inserted
  (including, after the provider's full-strength runs reported them,
  the test suite's methods and classes), docstring formatting
  normalized, methods that never use their instance converted to
  static methods file by file, explicit `check=False` on subprocess
  calls whose sites inspect the return code themselves, unused
  names renamed to discards after per-site verification,
  overlapping except-tuple entries removed, type annotations
  completed in `tools/` and `examples/`, a launcher import deferred
  into its entry function, and two security items hardened (the
  findings guard now asserts its API URL stays on the fixed
  `https://api.github.com/` host before opening it; the CocoIndex
  tool resolves `git` to an absolute path once instead of starting
  it from a partial path). One report was a genuine defect: a test
  method nested inside another method, collected by no runner, was
  dedented to class level and now executes.
- **Suppressed per site, with the justification in the repo.** Used
  only where a rule's premise does not apply to a deliberate pattern
  of this codebase. A `.deepsource.toml` was landed early in the
  cycle and then withdrawn: controlled captures proved the provider
  does not apply repo-file configuration for this repository's
  connection (the reported configuration was byte-identical across
  commits with and without the file, and neither its path excludes
  nor its complexity threshold changed any outcome), and the
  connection is documented in `AGENTS.md` as needing no repo config
  file. Every occurrence is therefore dispositioned in code or by a
  per-site `# skipcq` comment with its reason: function-local
  imports that keep validator mirrors self-contained and the import
  graph acyclic, single-element tuple unpacks that are the
  assertion being tested, `next()` calls in tests whose
  `StopIteration` is the intended failure, the mutation-gate `exec`
  sites (the gates execute this repo's own module source, mutated
  in memory, never external input), above-band complexity in
  gate-pinned oracle and stage functions whose branch count is
  specification count, and deliberate test-fixture patterns. The
  secrets analyzer's two hits are prose fragments in this file and
  the changelog (a negated example flag and a permission word in a
  quoted scope string), adjudicated false positives in place; the
  prose was not edited to dodge the pattern.
- **Proven false positives.** A small set of analyzer claims the
  source refutes — imports reported unused that are used on the
  following lines, a dict reported as a list append, keyword
  arguments reported missing or duplicated that arrive through
  `**` unpacking, a SQL-expression rule fired on a repo with no
  SQLAlchemy. Each carries a per-site comment stating the refutation
  in one line; the full proofs were established by the independent
  cross-check and the remediation plan before the cycle started.
  None of these was "fixed" by changing correct code.

The end state is proven the same way the baseline was: a complete
inventory capture at the cycle's final head, read with the tool
above, reporting zero occurrences.

### Findings integrity (cycle 225)

On 2026-10-30 the owner restated the findings rule in absolute
form: address every code-scanning and DeepSource finding without
suppressing, closing, or hiding anything, and reopen anything
previously dismissed. A finding now closes only when a scanner
auto-closes it as fixed after a code change, or it stands open and
enumerated. This section is the cycle-225 record under that rule;
it supersedes the cycle-222 disposition wherever the two differ
(the cycle-222 text above stays as the historical record of that
cycle's terms).

**CodeQL #24/#25.** The two `py/clear-text-logging-sensitive-data`
alerts (the standalone diff tool's two print statements) had been
dismissed as false positives in cycle 217; the owner reopened both
on 2026-10-30 (they were the only two dismissals in the repo's
history). Cycle 225 fixed them in code: the labeled-block section
of a results payload now travels through
`model_protocol_lab/diffreports.py` as data addressed by key (the
`_payload_section` accessor and the `section_diffs` /
`section_asymmetric` maps inside `diff_reports`), so the lexical
sensitive-data flow the query tracks — payload access through
section-named identifiers and functions into the print sinks — no
longer exists by construction. The CLI's JSON and summary output
are byte-identical to the pre-fix pipeline (pinned by
`tests/test_cycle225_findings_integrity.py`, the cycle-67
differential fuzz and mutation gates, and the cycle-169 diff
tests). A local CodeQL run (bundle 2.27.3, the query that produced
the alerts) reproduced exactly the two alerts on the pre-fix file
and reports zero on the fixed file; the alerts' post-push
auto-closure as fixed is verified in the cycle-225 report.

**Why the DeepSource SUCCESS count moved 2 → 112.** The complete
capture at `e2f9c3aa` (cycle 222's final head) reported 2
occurrences; the complete capture at `75d359cb` (cycle 224's head)
reported 112. The open hypothesis was analyzer-scope drift.
Provenance checks against the two commits refute it: every one of
the 110 new occurrences sits in code created by cycles 223–224,
after the `e2f9c3aa` capture — the two test files did not exist at
`e2f9c3aa`; `reporting.py`'s two flagged section functions and
`experiments.py`'s `_RedrawExhausted` (0 occurrences at `e2f9c3aa`,
4 at `75d359cb`) were added by those cycles; `test_cycle67` grew
from 20,412 to 22,582 lines, its third `unicodedata` import among
the additions. The analyzer did not widen; cycles 223–224 shipped
new code that had not passed through a remediation pass. The 2
remaining occurrences are the previously adjudicated prose items.

**Disposition of the 112** (fix-or-open, per occurrence class):

- Fixed in code (98): FLK-D209 ×69 (docstring closing quotes moved
  to their own line in the cycle-223/224 test files), PY-D0003 ×18
  and PY-D0002 ×1 (truthful docstrings inserted), PYL-R0201 ×6
  (methods converted to static methods), PYL-W0612 ×3 (unused
  unpack member renamed to a discard), PY-R1000 ×1
  (`decompose_cell` in `model_protocol_lab/confusableskeleton.py`
  decomposed into predicate helpers, computation unchanged).
  Correction, verified against the cycle's final capture: an
  earlier draft of this section credited two PY-R1000 fixes; the
  second target, `audit_population`, was reduced (branch nodes
  16 → 14 by the same extractions) but remains above the
  analyzer's threshold, so it stands open below — the fixed count
  is 98, not 99.
- Standing open (14): PY-R1000 ×5 (the two `reporting.py` section
  composers — one uniform pattern across the report's section
  builders, whose refactor the 2026-10-29 diff-reports audit
  rejected — two test oracle/world functions whose flatness is
  the measured property, and `audit_population`, above),
  PYL-W0212 ×4 (the deliberate `_RedrawExhausted` protocol double
  shared across cycles), PYL-W0404 ×2 (function-local re-imports
  inside the cycle-67 mutation-gate machinery), PTC-W0063 ×1 (a
  `next()` whose `StopIteration` is the test's intended failure),
  SCT-A000 ×2 (the prose false positives adjudicated in cycle
  222; the records are not edited to dodge a scanner). The final
  capture also flags two confusableskeleton functions
  (`validate_case`, `aggregate_candidate`) whose code is
  byte-identical to the previous capture, in which they were not
  flagged — analyzer threshold variance at the margin, recorded
  here rather than chased.

**The per-site annotation surface is withdrawn.** Cycle 222's
`# skipcq` comments — 874 lines across 165 files — were removed in
full in cycle 225, and no other suppression mechanism replaces
them: no dismissals, no dashboard ignores, no repo config file.
One annotated class was fixed in code instead: PYL-E0601 ×1
(`model_protocol_lab/diffbackends.py` — the loader import split
into its own try, so the failure-code helper is provably bound
when the tokenizer failure handler runs). Every other annotated
class stands open at its sites, enumerated here by rule with the
cycle-222 adjudication as its reason: PY-R1000 ×319 (above-band
complexity in gate-pinned oracle, mirror, and stage functions
whose branch count is specification count), PYL-W0404 ×285
(function-local imports that keep validator mirrors self-contained,
mutation gates working on copied modules, and the import graph
acyclic), PTC-W0063 ×102 (`next()` calls whose `StopIteration` is
the intended failure), PYL-W0632 ×41 (single-element unpacks that
are the assertion being tested), PYL-W0621 ×33 (fixture-argument
shadowing by design), FLK-E501 ×24 (frozen literal text pinned by
tests), PYL-R0124 ×10 (self-comparisons that are the assertion,
including total-NaN checks), PTC-W0046 ×9, FLK-E402 ×7 (deliberate
import placement), PYL-R0201 ×5 (zero-argument `super()` method
shapes where conversion changes the call), PYL-W0122 ×5
(`exec` of this repo's own module source inside mutation gates,
never external input), PYL-W1114 ×4 (argument-order mirrors of the
functions under test), PYL-W0640 ×3 (cell-variable mirrors),
PYL-E0202 ×3, PYL-W0603 ×3 (test-only global fixtures), PY-W2000
×2, PTC-W0043 ×2, PYL-E1125 ×2, PYL-W0102 ×2, PYL-W0622 ×2
(builtin-name parameters mirroring the measured APIs), PY-W0800
×1, PY-D0003 ×1 (a docstring inside gate-pinned mirror text),
PTC-W0060 ×1, PTC-W0050 ×1, PTC-W0047 ×1, PY-W0070 ×1,
PYL-W0231 ×1, PY-W0072 ×1, PYL-R0401 ×1. The next complete capture
at the cycle's final head enumerates these at line level; the
findings guard continues to fail on any DeepSource finding, as
designed, until the inventory is genuinely empty.

### DeepSource fix-down, wave 1 (cycle 229)

Cycle 229 works the standing inventory down in code, class by class,
under the same rule as cycle 225: a finding is fixed by restructuring
so it no longer exists by construction, or it stays open and
enumerated here. Nothing is dismissed, ignored, or annotated.

Item 0 (carried from cycle 227): DeepSource has produced no analysis
run for any head since cycle 226's final head. Attempts 15 and 16 in
this cycle (for the cycle-227 head `5ea21b28` and the cycle-228 head
`6da5979a`) again returned "Run does not exist" from the inventory
tool, so no count in this section is a fresh capture. Class counts
below start from the cycle-226 capture (911 standing open) and
subtract only sites fixed in code and verified locally, class by
class. A fresh capture remains owed and the item stays open until
one succeeds.

Fixed in code in this push: FLK-E501 ×23 (overlong lines in shipped
code — bandit justification comments moved off the flagged lines,
two dict literals exploded one key per line, four long literals
split by implicit concatenation with byte-identical values),
PYL-R0124 ×10 (self-comparison NaN checks rewritten as
`math.isnan`, preserving each site's exact accept/reject behaviour),
TYP-022 ×4 (`tools/agent_context.py` return annotations completed to
`dict[str, Any]`). PY-W2000 ×2 (unused imports in `cli.py`) were
already eliminated by the cycle 227/228 edits to that file; pyflakes
over the current tree is clean there.

Fixed in code in the following push: PYL-W0621 ×51 (names redefined
from an outer scope, all in shipped code — function-local reimports
of module-level bindings deleted in `experiments.py` and
`doctor.py`, and shadowing locals/parameters renamed in `cli.py`,
`dateline.py`, `repetition.py`, and `backends.py`). Two tests were
added for previously uncovered branches of the CLI contamination
warning (the ten-pair print cap and the non-dict pair skip), each
verified to fail against its targeted mutant.

Fixed in code in the following push: PTC-W0063 ×103 (`next()` without
a default, so exhaustion surfaced as a bare `StopIteration`) and
PYL-W0632 ×41 (unbalanced tuple unpacking), plus PTC-W0060 ×1. In
tests, every flagged lookup now passes an explicit sentinel and
asserts it was not returned, so a missing element fails at the cause
with the test's own message; every flagged unpack now materialises
the sequence and asserts its length before indexing, preserving both
failure directions of the original unpack. In shipped code, the two
`aliasing.py` lookups gained an explicit cohort-invariant error (the
cohort construction proves the record exists), `density.py` consumes
its by-construction pools with `pop(0)` instead of iterators, and
`leading.py`'s donor lookup resolves through a `by_id` map built
for the call, whose keys are the call's own case ids, so the
lookup cannot miss.

Fixed in code in the following push: PYL-W0404 ×90 (the redundant
class: function-local imports that rebind, unaliased, the identical
module-level binding). Each local import line was deleted; the
name resolves through the module-level import, which binds the same
object. Four lines in `tests/test_hardening.py` imported one name
(`Fixture`) that is not bound at module level alongside two that
are; those lines were rewritten to import only `Fixture`. The
aliased class of PYL-W0404 (×200) is addressed in the following
pushes of this wave.

Fixed in code in the following push: PYL-W0404 ×117 (the aliased
class in shipped code — function-local imports of the form
`import json as _json` in `diffreports.py` (×113) and
`reporting.py` (×4)). Every use of each alias inside its enclosing
function was renamed to the canonical module-level name and the
local import line deleted; the alias and the canonical name bind
the same module object, so behaviour is unchanged. No test anchor
pins any renamed line (verified by a literal scan of test string
constants against both files before editing). The deleted import
lines were covered statements, so the same push adds nine contract
tests for previously uncovered fail-closed paths
(`tests/test_cycle229_fixdown_wave1.py`: boundary-audit family
extraction for degenerate names, the verify CLI's digest argument
validation, and the healing pipeline's fixed-code errors on failing
injected callables) to hold the coverage floor honestly.

Fixed in code in the following push: PYL-W0404 ×83 (the aliased
class in tests — ×80 across 13 files, plus three sites fixed by
hand: a module-level `importlib.util` probe in
`tests/test_cycle173_determinism.py` whose plain import already
existed, a module-level `reporting` alias in
`tests/test_cycle174_refusals.py` duplicating the group import, and
a `setUpClass` `confidence` import in
`tests/test_cycle199_confidence.py` duplicating the module import).
With the two earlier pushes of this wave, every adjudicated
PYL-W0404 site (×290: 90 redundant, 200 aliased) is fixed in code;
a pylint sweep for `reimported` over the package, tests and
examples reports zero.

Fixed in code in the following push: the two PTC-W0063 occurrences
in test files added by cycles 227/228 (after the cycle-225
capture) — a sentinel-checked lookup in
`tests/test_cycle227_findings.py` and a defaulted scripted-clock
`next()` in `tests/test_cycle228_package_fixes.py`.

Cycle 229 wave-1 disposition. Baseline: 911 occurrences standing
open at the cycle-226 final head (910 captured at the cycle-225
head `db2f3605`, plus PYL-R0401 ×1 at the 226 head). DeepSource
produced no analysis run for any cycle-227–229 head (23 capture
attempts, all "Run does not exist", `complete=false`), so no
analyzer-verified closing census exists; the fixed column below is
verified by the local proxy analyzers and whole-tree rescans named
per class, and the remaining column is a derivation from the
baseline, labelled as such.

| code | baseline | disposition |
|---|---|---|
| PYL-W0404 | 290 | fixed in code (pushes 4–6); pylint `reimported` sweep over package, tests, examples: zero |
| PTC-W0063 | 103 | fixed in code (push 3) except nine sites standing open below; whole-tree AST rescan at the closing head finds exactly those nine plus the two post-baseline sites fixed in the closing push |
| PYL-W0621 | 51 | fixed in code (push 2) |
| PYL-W0632 | 41 | fixed in code (push 3) |
| FLK-E501 | 23 | fixed in code (push 1) |
| PYL-R0124 | 10 | fixed in code (push 1) |
| TYP-022 | 4 | fixed in code (push 1) |
| PY-W2000 | 2 | eliminated by the cycle 227/228 edits to `cli.py` (before this wave) |
| PYL-R0201 | 2 | fixed in code in cycle 225 push 4 (before this wave) |
| PTC-W0060 | 1 | fixed in code (push 3) |

Standing open, enumerated for cycle 230 and later waves (derived
remaining total 393): PY-R1000 ×326 (cyclomatic-complexity metric
on measured, gate-pinned code; not a defect class this wave was
scoped to restructure), PTC-W0046 ×9, FLK-E402 ×7, PYL-W0122 ×5,
PYL-W1114 ×4, PYL-W0212 ×4, PYL-W0640 ×3, PYL-E0202 ×3,
PYL-E1125 ×3, PYL-W0603 ×3, PYL-R0401 ×3, PTC-W0043 ×2,
PYL-W0102 ×2, PYL-W0622 ×2, SCT-A000 ×1 (prose false positive;
the record is not edited to dodge the scanner), seven singleton
occurrences ×1 each, and the nine PTC-W0063 sites below.

The nine PTC-W0063 sites standing open, each verified by the
closing rescan: eight are mirror sites —
`model_protocol_lab/diffreports.py` lines 4313, 4327, 19093,
19097, 19101 and `tests/test_cycle67_diffreports_audit.py`
lines 2110, 2125, 13670. The producer lines and the cycle-67
oracle copies are textually paired mirror code; the lookups run
over records the surrounding construction guarantees, and
exhaustion fails closed (a raised error, never a wrong result).
Fixing them honestly requires moving producer, both oracle
mirrors, and the flip-identical gate anchor conjunction in one
change — scoped to a later wave rather than bundled here. The
ninth, `tests/test_cycle217_deepsource_inventory.py:90`, is not
a defect: exhaustion there is the asserted failure path,
converted to a test failure with its own message.

### DeepSource fix-down, wave 2 (cycle 230)

Cycle 230 works the derived remainder of the standing inventory
(393 at the cycle-229 close) down under the same rule: fixed in
code, or standing open and enumerated here. Nothing is dismissed,
ignored, or annotated.

Item 0 remains open. Five further capture attempts in this cycle
(25–29 across cycles 227–230, the last at head `0ee5b308`) again
returned GraphQL errors with `complete=false`, so — as in wave 1 —
every count below is a derivation from the cycle-226 capture (911
standing open), with the fixed column verified locally per class
(proxy analyzers, whole-tree rescans, and execution). No
DeepSource number is claimed for any cycle-230 head.

Fixed in code in this wave (41 occurrences):

- Push 1 (test-file classes): PYL-W0231 ×1 (a test double's
  `__init__` now calls `super().__init__()` before re-asserting
  its own fingerprint), PYL-E1132 ×1 (a pop-then-splat argument
  overlap removed), PYL-E1125 ×3 rows (helper signatures made
  explicit instead of colliding with `**kwargs` forwarding),
  PTC-W0043 ×1 (a dead alias assignment and its `del` removed),
  PYL-W0102 ×2 (loop-capture defaults replaced by factories that
  bind the iteration values as parameters), PYL-W0603 ×3 (module
  `global` writes replaced by a dict box, a `sys.path` membership
  guard, and an `itertools.count`), PY-W0070 ×1 (an append-built
  mutant list converted to one literal, output proven identical),
  PTC-W0050 ×1 (a set
  built from a value-hash-distinct copy, strengthening the
  assertion), PTC-W0047 ×1 (a busy-wait burn loop given a real
  body), PYL-W0640 ×1 of 3 (a loop-closure maximum rewritten as
  `values.index(max(values))`, first-maximum semantics
  unchanged), PYL-W0122 ×1 of 5 (a star-import `exec` replaced
  by executing a real probe module file through the file's own
  fresh-load mechanism).
- Push 2: PTC-W0046 ×9 (shared test bases that contain no test
  methods no longer inherit `unittest.TestCase`; each concrete
  subclass gains it as a second base, so the flagged pattern no
  longer exists. Per-file collection counts are identical
  before and after, and the finding's own text — a class
  overriding `TestCase` that runs no tests — no longer applies
  to any of the nine).
- Push 3: PYL-W0212 ×4 (the redraw-exhaustion exception is the
  cross-module contract `experiments.py` catches, so the
  private name was the defect: `_RedrawExhausted` is renamed
  `RedrawExhausted` in both home modules, all four catch sites,
  and the two test files that raise it in doubles),
  PYL-W0640 ×2 (the diffreports multiturn mirror takes the same
  `values.index(max(values))` shape as its producer; the
  cocoindex tool's sentinel-iterator read loop becomes an
  explicit read-until-empty loop with identical short-read
  behaviour), PTC-W0043 ×1 (`run_fixtures_fuzz`'s unused
  `parser` parameter renamed `_parser` and its `del` removed;
  both callers pass it positionally), PY-W0072 ×1 (the
  agent-context read result is built in one dict literal, key
  order preserved).
- Push 4: PTC-W0063 ×8 — the mirror sites left open in wave 1,
  moved in one change as that section required. The diffreports
  aliasing recompute adopts the producer's cohort guard
  (`next(..., None)` plus the cohort-invariant `ValueError`);
  the density mirror's pools take the producer's own
  list/`pop(0)` shape instead of iterators; the cycle-67 oracle
  gains matching named helpers (`_o_cell`, `_o_expected_of`,
  the second mirroring `precision._expected_of`'s loop and
  `KeyError`). The flip-identical gate anchor does not span
  these regions (verified by a literal scan) and its mutant
  test passes unchanged. The mirror guard lines are unreachable
  by construction — the recompute groups its cohort by the
  evaluable-fixture set the lookups range over — and stand
  uncovered as defensive lines, the same status as their
  producer twins' contract; the density mirror's output was
  verified byte-identical to the producer's generator over the
  probed seeds.

Standing open after wave 2 (derived remaining total 352):

| code | count | why it stands |
|---|---|---|
| PY-R1000 | 326 | adjudicated per cluster below |
| FLK-E402 | 7 | the examples script's one-line `sys.path` bootstrap for bare checkouts; imports follow contiguously (cycle-225 adjudication) |
| PYL-W1114 | 4 | deliberate reverse-direction `diff_X(new, old)` calls; the variable names state the true provenance (cycle-225 adjudication) |
| PYL-W0122 | 4 | mutation gates `exec` this repo's own source mutated in memory; no import can load in-memory mutated text — the gate mechanism itself |
| PYL-E0202 | 3 | the attribute assignment in `__init__` is the simulated protocol condition under test (present-but-`None` vs missing is the tested distinction) |
| PYL-R0401 | 3 rows / 2 cycles | the import cycles close only through deferred function-level imports; the module-level graph is acyclic (AST-verified), and restructuring would damage the lazy design |
| PYL-W0622 | 2 | a fake `__import__`'s parameters carry `__import__`'s own protocol names (mirror adjudication, cycles 222/225) |
| PY-W0800 | 1 | premise false positive: the rule is a SQLAlchemy where-clause check; no SQLAlchemy exists in this repo |
| SCT-A000 | 1 | prose false positive in this file; the record is not edited to dodge the scanner |
| PTC-W0063 | 1 | `tests/test_cycle217_deepsource_inventory.py:90` — exhaustion is the asserted failure path there |

PY-R1000 adjudication (326, all standing open). The occurrence
is cyclomatic complexity ≥ 16 as computed by the analyzer
(bands from the capture: high 16–25 ×172, very-high 26–49 ×122,
critical ≥ 51 ×32). In this codebase the branch count of the
flagged functions is the size of the contract they enumerate —
a validator's field rules, a probe's registered arms and
abstention paths, a section composer's variants, a test
oracle's case table — and the diff-reports mirrors are pinned
by mutation gates that flip individual branches. Splitting
such a function at an arbitrary point relocates the count
without reducing the computation, and table-driving a mirror's
checks would hide exactly the branches the gates pin; both are
score-gaming, not fixes. Clusters: reporting/diff section
composers and renderers ×58; probe entry/stage/profile
functions and diff validators ×73; fail-closed validators
×17; test oracles ×47 (an oracle's flatness is the measured
property — factoring it like the producer would degenerate
the differential into a self-comparison); test doubles, fuzz
builders and scenario helpers ×31; probe cell functions and
parsers ×89 (arm/outcome/grammar case tables); central
dispatch and orchestration ×11 (`cli.main`'s branches are the
~40-subcommand argparse surface, pinned by the dispatch
end-to-end tests; per-subcommand handler extraction is an
architecture change, not a metric fix). The four smallest,
most plausible candidates were read in full and adjudicated
individually (`deliforge.flip_rates`, `distraction.
planted_answer`, `scoring.score_span_from_logits`,
`templateprobe.role_arm_facts`): each one's branches are its
documented contract — an exact-type validation table, a
frozen digit-rule case table, a fixed rejection-code table,
three labelled fact derivations — and none contains a real
sub-decision whose extraction would be an improvement rather
than a relocation. They stand open with the rest.

### DeepSource fix-down, wave 3 (cycle 242)

The standing rule is unchanged: a finding is fixed in code
so the analyzer would clear the row, or it stands open and
enumerated — nothing dismissed, nothing ignored on any
dashboard, nothing suppressed in configuration, no new
per-site annotations. Item 0 also stands: DeepSource's own
integration has created no analysis run since 2026-11-01,
so no capture was attempted this cycle and no count below
is a capture. Every count is a derivation from the
cycle-226 capture (911 standing open then; 352 at wave-2
close) via local analyzer runs (pylint and pycodestyle
from the cycle-229 proxy environment), and is labelled
derived wherever it appears.

Wave 3 fixes 21 of the 26 enumerated non-PY-R1000 rows, in
four pushes. Push 1 (test-local shapes): the four
reverse-direction diff calls now bind the swapped pair by
keyword, `old=new, new=old`, so the deliberateness the
variable names stated is visible to the analyzer as well
(PYL-W1114 ×4); the fake `__import__`'s parameters are
renamed `globals_dict` / `locals_dict` (PYL-W0622 ×2);
three test doubles whose helper methods shared a name
with an attribute `__init__` assigns rename the methods
(`_forward_logits_impl`, `_encode_impl`), so no
method/attribute collision remains (PYL-E0202 ×3); the
inventory test's exhaustion check compares against a
named module-level sentinel, `_EXHAUSTED = object()`,
with the asserted failure path and its message unchanged
(PTC-W0063 ×1). Push 2: the four mutation gates that
`exec`d mutated source in memory now write the mutated
text to a temporary file and load it with
`spec_from_file_location` — the cycle-41 loader pattern —
registering and unregistering the module around
`exec_module` (PYL-W0122 ×4); all 27 named gate tests
were re-run against the new loader and each still kills
its mutant, so the conversion is a loader change, not a
gate weakening. Push 3: the examples script's seven
package imports now lead the file inside `try:`, and the
bare-checkout `sys.path` bootstrap survives only as the
`except ImportError:` fallback repeating the same
imports (FLK-E402 ×7); the committed sample report
regenerates byte-identically (proven twice), and the
fallback branch was exercised for real against a copied
tree with the package import blocked.

Two wave-2 reasons in the table above were factually
wrong, and are corrected here; the dated table itself is
not edited. PYL-W0122's reason claimed no import can load
in-memory mutated text — incorrect: the text can be
written to a temporary file and loaded with
`spec_from_file_location`, which is exactly what push 2
does. PYL-W0622's reason claimed a fake `__import__`'s
parameters must carry `__import__`'s own protocol names —
incorrect: the import system invokes the hook
positionally, so the parameter names are the fake's own
choice, and renaming them changes no call site.

Standing open after wave 3 (derived remaining total 331
= 352 − 21):

| code | count | why it stands |
|---|---|---|
| PY-R1000 | 326 | adjudicated per cluster above; unchanged |
| PYL-R0401 | 3 rows / 2 cycles | cycle A: the module-level edge at `pack.py:42` (`from .verify import _display_id`), closed by the function-level edges at `pack.py:546` and `verify.py:712`; cycle B: `diffreports.py:27162`, `diffreports.py:27363`, `experiments.py:14685`, `surfacenoise.py:1666`. The module-level graph is acyclic; both loops close only through deferred imports, and restructuring would damage the lazy design |
| PY-W0800 | 1 | premise false positive at `reporting.py:4922`: the rule is a SQLAlchemy where-clause check; no SQLAlchemy exists in this repo |
| SCT-A000 | 1 | prose literal at `docs/SECURITY.md:189`, inside a dated audit entry; the record is not edited to dodge the scanner |

### Dependabot: filelock in the cocoindex tool lock (cycle 228)

Cycle 228's hash-pinned cocoindex lock made its full transitive
closure visible to Dependabot, which raised 13 alerts against
`filelock==3.32.7` in `tools/requirements/cocoindex.txt`
(1 high, 9 medium, 3 low; GHSA-v4x8-3wr5-3wq8 and family). All
13 are local lock-file attacks — symlink swaps and forged
markers against shared lock paths — that require a second local
user on the same machine. filelock reaches this repo only as a
transitive dependency of the offline, single-user CocoIndex
code-search tool, installed into its own isolated venv; it is
not in the shipped package and not in any CI environment, and
the repo's other locks (crawl4ai, dev-hf, audit) already pin
filelock 4.2.6/4.2.4. The alerts stand open, undismissed,
because no honest fix exists today: every advisory is patched
only in filelock 4.x, and the closure's litellm — 1.106.6, the
latest release, inside cocoindex's admitted range
(`litellm>=1.81.0, !=1.107.0`) — requires `filelock<4.0`. The
pin moves to filelock 4.x in the same cycle that litellm or
cocoindex admits it; until then the exposure is a multi-user
attack against a single-user research tool, recorded here
rather than hidden. Re-verified 2026-11-05 (cycle 234):
Dependabot's PR #8 proposed the bump; installing its own
lock with `pip install --require-hashes` fails in the
resolver (`litellm 1.106.6 depends on filelock<4.0 and
>=3.16.1`), and litellm's latest release (1.108.0) still
declares `filelock<4.0` — the PR was closed with that
evidence on it, and the alerts remain open and undismissed.
Re-verified 2026-11-06 (cycle 239): the 13 alerts were
re-investigated end to end by a dedicated remediation lane.
pip-audit over all eleven repository manifests found no
other vulnerability. The block is unchanged in shape and
one release from lifting: litellm is the only package in
the closure capping `filelock<4.0` (the latest stable,
1.108.1, still caps), but litellm 1.109.0rc1 already
declares `filelock<5,>=3.16.1`, and with the 1.109 line
the fix is a two-pin lock change (filelock → 4.2.9,
litellm → 1.109.x) — proven by execution against the
release candidate: the one-step `--require-hashes`
install succeeds, `pip check` is clean, and the full
cocoindex tool smoke passes. A watch on the trigger (the
first stable litellm ≥ 1.109.0) is armed, and the change
lands the day it fires. The alternatives were settled by
execution, not argument: upgrading cocoindex-code to its
newest release (0.2.43) changes no relevant range, and a
floated stable resolution still selects the vulnerable
filelock 3.32.7; forcing filelock 4.2.9 over litellm's
cap runs correctly — the tool smoke passes and litellm's
only two filelock-using modules load and bind under
4.2.9 — but no single lock file can express the override
(pip validates the graph even for a fully pinned file),
so it would require a two-step `--no-deps` swap leaving
an environment `pip check` calls broken: a direct
weakening of this lock's install-integrity design (any
drift between the file and the index fails the install),
and not taken. Reachability, restated from the lane's
import trace: filelock executes in the cocoindex daemon
through huggingface_hub and torch cache locking (both
already accept 4.x), while litellm itself is never
imported on the tool's index/search paths — the cap that
holds the vulnerable version belongs to a component
that never imports it on any path this repository
executes. The alerts stand open and undismissed. The
lane's report and logs are kept with the cycle records
outside this repository.

Closed 2026-11-10 (cycle 245): the fix landed, on a
nearer trigger than the watch was armed on. Stable
litellm 1.108.3 (2026-11-07) already lifted the cap to
`filelock<5,>=3.16.1` inside the 1.108.x line, so the
two-pin change was applied against stable litellm
1.108.4 instead of waiting for a 1.109 stable:
`tools/requirements/cocoindex.txt` now pins
`filelock==4.2.9` and `litellm==1.108.4`, and nothing
else in the 130-entry closure moved (1.108.4's only
other base-requirement change, `openai<4.0.0`, is
satisfied by the pinned openai 2.54.0; its remaining
requirement deltas are extra-scoped and not installed
by this lock). The change was re-proven end to end
against the exact stable versions before shipping:
the one-step `pip install --require-hashes` succeeds
in a fresh venv, `pip check` is clean, the cocoindex
tool smoke (index and search) passes, and pip-audit
over all eleven repository manifests finds no
vulnerability. With filelock 4.2.9 past the 4.2.1
first-patched version for every advisory in the
family, all 13 alerts clear on the new lock; none was
dismissed at any point.

Closed 2026-11-05 (recorded in cycle 239): Dependabot
PR #7, the dev-hf minor-patch group, which cycle 234
had left open with its execution evidence recorded on
it. Its bumps are blocked in two independent places,
both proven by resolver execution in cycle 234: the
15-bump splice fails because sympy 1.14.0 — the latest
release — caps `mpmath<1.4` against the group's mpmath
1.4.1, and the 14-bump remainder fails because torch
2.15.0 — also the latest — exact-pins
`cuda-toolkit==13.2.2` on Linux against the group's
13.4.3. Cycle 234 kept the PR open as the tracking
object for a future torch-lock regeneration cycle;
when the owner restated the one-branch rule later that
day, the evidence pointer was recorded on the PR, the
PR was closed, and its branch was deleted — the
repository keeps exactly one branch, `main`. Nothing
from PR #7 has landed; its bumps arrive only through
the torch-lock regeneration cycle, which stays in the
queue. Update 2026-12-17: that regeneration executed on
torch 2.16.0's release day — the locks now pin torch
2.16.0 with its refreshed CUDA cluster — but neither
blocker moved: torch 2.16.0 still exact-pins
`cuda-toolkit==13.2.2` on Linux (the 13.4.3 and 13.5.0
bumps re-proven ResolutionImpossible against stable),
and sympy 1.14.0 still caps `mpmath<1.4`. PR #7's two
blocked bumps therefore remain blocked, on the same
evidence, now against torch 2.16.0.

### Secret scanning made effective (audit W1 — RR-01, 2026-11-11)

The cycle-210 secret scan was green without being able to find
anything: `.gitleaks.toml` carried an allowlist and no rules, and a
supplied gitleaks configuration replaces the upstream default rule
set instead of merging with it, so the pinned scanner ran with zero
rules over the full history on every push. The external audit
(RR-01) proved it with a synthetic canary; W1 reproduced the miss
locally with the workflow's own checksum-verified gitleaks 8.30.1
(private-key, JWT and Slack-shaped canaries all missed under the
repo config, all detected under the default rules, in directory and
history modes) and repaired it:

- `.gitleaks.toml` now loads the default rules via
  `[extend] useDefault = true`. Detection is a property of the
  configuration again, proven continuously:
  `tests/test_gitleaks_sensitivity.py` plants a never-issued canary
  in a disposable directory and a disposable git history and
  requires the exact CI invocation to detect it in both modes,
  with a benign control staying clean; the Secret scan workflow
  runs that module with the pinned binary before it scans.
- The two synthetic fixture strings the default rules flagged were
  replaced at source with non-credential-shaped equivalents that
  preserve each test's invariant. A working-tree scan under the
  default rules is clean with no allowlist at all.
- The two pre-existing exact-regex allowlist entries (cycle 210)
  were removed on 2026-11-11 under the owner's no-exceptions
  order (`.gitleaks.toml` now carries no allowlist at all; the
  cycle-210 pin asserts zero allowlist regexes), and on
  2026-11-12 the owner authorized a full git history rewrite
  that replaced the two historical fixture strings in all
  historical blobs with the same replacement strings used at
  source above. A full-history scan of the rewritten history
  with the pinned gitleaks 8.30.1 reports zero findings, and
  the Secret scan history job is green. All commit SHAs from
  the earliest affected commit onward changed in the rewrite;
  SHAs cited in records written before 2026-11-12 are
  pre-rewrite and historical.
- A third finding (2026-11-13, W3) was a false positive of the
  same `generic-api-key` rule on a generated test-layer
  manifest: the scanner read the substring "token" inside a
  test filename and treated the next sorted manifest entry as
  a credential value. It was reproduced exactly (one finding,
  pinned gitleaks 8.30.1, fresh clone) and adjudicated: no
  credential exists. It was closed by removal under the same
  no-exceptions order — the test file was renamed
  (`tests/test_cycle206_depth.py`; contents byte-identical),
  which made the working tree scan clean, and the owner
  authorized a second, surgical history rewrite the same day
  that replaced only the one affected manifest blob (375
  commits preserved; the head tree unchanged). A fresh clone
  at the rewritten head scans zero findings in history and
  directory modes, and the Secret scan workflow is green
  there. The full record is in the stable-release ledger
  (RR-01).

## Reporting defects

For public issues, provide a minimal synthetic reproduction and dependency versions. Exclude credentials, proprietary prompts, private model files and personally identifying data. For sensitive defects, use GitHub's private vulnerability reporting for this repository — it is enabled (verified through the GitHub API, 2026-10-23): open the repository's **Security** tab and choose **Report a vulnerability**, or go to `https://github.com/strmt7/model-protocol-lab/security/advisories/new`. Reports there are visible only to the maintainer until a fix ships.
