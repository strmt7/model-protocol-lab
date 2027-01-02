# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/2.0.0/); versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed (cycle 340, wave-30 CI repair-forward — 2027-01-02)

- CI at cycle 339 failed all three Python legs on two shapes:
  the deep-nesting pin asserted the RecursionError spelling,
  but the explicit depth bound names it `nesting-too-deep`
  whenever compose succeeds (host-limit dependent); the pin
  accepts either named refusal. The sdist clean-env test built
  its env under an unwritable `/work/tmp`; BH30-3's fail-closed
  fixed root now refuses instead of returning an env pointing
  at a nonexistent HOME, so the test uses a real temporary root.

### Fixed (cycle 339, wave-30 repairs — 2027-01-02)

- Diff-coverage gate (BH30-1/2/5/6/7/8/9): the package-import prefilter is
  now a sound substring/relative-import check (multi-import and
  line-continuation spellings resolve); truncated re-export cache entries
  are marked and never reused by shallower callers; decidable dynamic/alias
  cross-file calls (`getattr`/`__dict__`/`vars` extraction, exactly-once
  alias/dispatch/instance, literal `eval`, `sys.modules`, `attrgetter`) and
  dynamic constant consumers (local-literal `getattr` name, `__dict__.get`,
  readonly literal `eval`, `attrgetter`/`itemgetter`, `sys.modules`)
  resolve like plain reads; literal descriptors and wide sibling-argument
  fingerprints are hash-bounded instead of dropped (sibling shapes computed
  once per call node, fingerprint volume linear in references); the literal
  fixpoint is a dependency worklist with no round cap. Stated bounds
  (computed names, multiply-bound aliases, depth-32 re-export, NFKC-variant
  package spellings, hash collisions) are pinned in
  `tests/test_wave30_diffgate.py` with named mutant kills.
- Specials (BH30-4/16): `LocalHFBackend` construction now allowlist-gates
  the effective declared `tokenizer_class` (tokenizer_config, then
  config.json) against doctor's allowlist plus the conditional GPT2 names,
  so checkpoints declaring GPTNeoX/Qwen2/Bert/etc. — whose serving defaults
  diverge from the bare load or whose serving load fails — refuse at
  construction on every measuring path instead of measuring a tokenizer
  serving never produces; a falsy non-string `tokenizer_class`
  (0/false/[]/{}/0.0) likewise fails closed instead of slipping the
  empty-string branch while serving TypeErrors. Declared-allowlist,
  all-declared GPT2, empty-string, and no-class llama checkpoints are
  unaffected.

- Fixed wrapper HOME/TMPDIR roots (ccc, crawl, local_ci, sdist,
  release, artifact-manifest wheel) refuse a pre-planted symlink,
  dangling link, or file fail-closed instead of following it to
  the operator home and chmodding the target; normal roots stay
  stable and 0700.
- The egress drift-guard census now covers builder bindings in
  every form, inline environ copies in every scope, fuzz/docs/
  .github/scripts/root/.pyi/extensionless locations, and spawn
  sites: an inheriting spawner (no env=, env=None, os.system)
  fails the census instead of landing green.
- Credential ring round 2: BASH_FUNC_* code import, systemd
  spoof siblings, toolchain execution names, OTEL/DD/GitHub
  carriers and identity variables strip from child envs
  (79/156 probe names retained → the 6 benign kept names).
- Proxy/index/NO_PROXY userinfo scrubbing covers sensitive-key
  token forms (pass, *_key, x-sig, csrf, nonce, pin, sas, …),
  matrix-parameter nested userinfo, list-valued entries, and
  encoded-separator smuggling.
- findings_guard's isolated-HOME fallback never lands under
  ambient TMPDIR and its tmp dir is 0700 like every other
  scrub-copy tmp.

- Wiring census: a package `.pyi` stub (preferred by mypy over its
  sibling `.py`) or `.pyw` file evaded every wiring layer and both
  marker censuses; both shapes now refuse in the raw layer at any
  depth and enter both marker censuses. Nested `.github/` trees and
  Windows ADS spellings (`ruff.toml:evil`) refuse likewise. The
  wiring golden and marker census do not move.
- Wiring totality: huge-int scalars, deep nesting, and non-UTF-8
  lock/pyproject bytes are named violations instead of raw
  `ValueError`/`RecursionError`/`UnicodeDecodeError` crashes;
  mixed-type mapping keys render instead of crashing Layer A; the
  strict duplicate-key pass compares constructed Python keys, so
  `on:` + `1:` and `true`/`1` collapses are named.
- Anchor refusal now precedes expansion (billion-laughs workflows
  refuse in milliseconds, never construct), alias-shared nodes are
  walked once, and oversize YAML refuses by name before parsing.

- Discrimination census: profile-mutator extraction through
  set/frozenset/tuple/setdefault/append-pop/deque/reversed/
  itemgetter/conditional/boolop/lambda/generator/star/
  enumerate/zip/min selector homes is refused at the extraction
  node (helper-argument carriage remains the pinned residual,
  widened to its measured extent including `given` and applied
  `given`); set-pop, comprehension-applied, property,
  descriptor and itemgetter given factories now count in the
  given denominator and are judged by the shared profile.
- Native-dependency fence: `[[tool.uv.dependency-metadata]]`
  reads `unqualified` (it injects its `requires-dist` into uv
  resolution under an innocent declared name) and the wiring
  raw census refuses the table, so a golden regen cannot bless
  it. Setuptools `package-data`/`data-files` (prebuilt native
  code shipped in the wheel) and the
  `setuptools.finalize_distribution_options` entry point likewise
  read `unqualified` instead of `excluded`.

### Fixed (cycle 338, CI repair-forward — 2027-01-02)

- Cycle 337's added branch tests moved the marker census and
  wiring golden; both regenerated deliberately. The DeepSource
  capture fixture's hardcoded 2026 finishedAt aged past the
  capture max-age at the year boundary; the fixture now derives
  a fresh timestamp, so the genuine-capture control cannot
  expire by calendar.

### Fixed (cycle 337, wave-29 diff-coverage repair-forward — 2027-01-02)

- CI's diff-coverage gate refused cycle 336's own diff
  (311/369 units, 84.3% against the 90% threshold); repaired
  forward with genuine in-process branch tests over the
  render-worker scrub/specials, doctor guard, and backend
  boundary lines, covering 30 of the listed uncovered units.
  The gate was not weakened.

### Fixed (cycle 336, wave-29 repairs — 2027-01-01)

- Specials (BH29-10/11/12): GPT2 undeclared-default checkpoints are
  refused at `LocalHFBackend` construction, so every measuring path
  (CLI run, transfer, MCP local_hf, surface-noise, determinism)
  inherits the BH28-1 refusal instead of measuring a tokenizer
  serving never produces; the empty-unk + empty-bos/eos combination
  that crashes serving with `RecursionError` refuses fail-closed on
  every arm; oversize `config.json` refuses on the serving/vLLM arm
  with the primary code.
- Diff-coverage gate (BH29-1..6): attribute monkeypatch/delete no
  longer crashes the gate and `main()` fails closed with a named
  evidence error; cross-file constants resolve through re-export,
  class/enum/dataclass/namespace homes, star `__all__`, and dynamic
  consumers; partial/dispatch/globals-monkeypatch call-site masking
  and cross-file callsites charge; the re-export cache is
  content-keyed with dependency revalidation; batch git reads and
  parse caches keep the walk seconds-scale; `dict.get` and
  `compile()` terminator extraction charge. Undecidable shapes are
  bounded and pinned with named compensating controls.
- Discrimination/fence (BH29-7/8/9): profile-mutation store/selector
  homes and decorator-factory homes are censused; `partial(given)`
  counts once and no longer false-charges the profiled form;
  setuptools `cmdclass`/`ext-modules` read unqualified in the
  native-dependency fence.
- Egress (BH29-13..19): the scrub-builder census catches nested,
  class, async, lambda, alias, and inline env-copy builders; fixed
  wrapper HOMEs are mode 0700; the isolated-home fallback ignores
  ambient TMPDIR; URL userinfo stripping covers protocol-relative,
  matrix, nested, and encoded forms; the credential ring strips
  the retained hostile set in all nine byte-identical scrub copies;
  findings-guard forces the eight egress opt-outs. Bounds pinned.
- Wiring (BH29-20): malformed workflow YAML reports a named
  `malformed workflow` violation instead of crashing the census;
  the wiring golden does not move.

### Fixed (cycle 335, wave-28 diff-gate performance — 2027-01-01)

- The BH28-2 cross-file external-literals walk re-walked the
  whole import graph per alias (exponential fan-out; CI's
  diff-coverage step on cycle 334 ran past an hour after every
  test leg and the exact floor had passed). Re-export resolution
  is memoized per module and cached across files in one
  evaluation, keyed on source and changed-literal content —
  never object identity, so in-process re-evaluation (mutant
  plants) cannot serve stale verdicts. Roster walk measured
  4.6 s locally, down from over 110 s unfinished.


### Fixed (cycle 334, wave-28 repairs — 2027-01-01)

- Specials (BH28-1/4): GPT2 conditional admission refuses
  undeclared bos/eos/unk roles instead of admitting a tokenizer
  whose serving form registers default specials the lab never
  plumbed; oversize declaration documents and chat templates
  refuse fail-closed on the serving/vLLM arm with primary codes,
  exactly-at-cap documents still admitted.
- Diff-coverage gate (BH28-2/3/5/9/10/13): literal homes and
  cross-file constants charge their importers, same-file call-site
  fingerprints charge masking shapes, terminator aliases and the
  TYPE_CHECKING taint fifth ring charge honestly, match subjects
  carry exact identity, and honest single-line shapes stop
  false-charging. Statically undecidable shapes are bounded and
  pinned with named compensating controls.
- Wiring census (BH28-8/11/12/21/22/23): the pyproject snapshot
  binding is type-strict (temporal values included), 26
  install-semantics pyproject tables refuse raw, the self-package
  shadow stem is censused, editable `.pth` finder content is
  bound, agent/MCP config shapes refuse at any depth, and invalid
  workflow documents yield named violations instead of crashes.
- Egress (BH28-7/17/18/19/20/24): sdist children no longer
  inherit proxy/index credentials, the scrub ring covers the
  next credential/execution names in all nine byte-identical
  copies, isolated HOME is per-child and cleaned up, URL userinfo
  stripping is authority-only, the drift guard censuses every
  env builder, and `PYTHONSAFEPATH` is forced.
- Fence/discrimination (BH28-6/14/15/16): discrimination census
  flags profile-dict mutation, decorator-factory denominator
  evasion, container builtins, and stored `__getattribute__`
  routes; uv index-redirection and hatch/poetry dependency
  placements enter the native fence; SBOM marker evaluation
  matches packaging on prerelease-glob and tab-in-literal forms.

### Fixed (cycle 333, wave-27 diff-coverage repair-forward — 2027-01-01)

- CI's diff-coverage gate refused cycle 332's own diff
  (154/173 combined units, 89.0% vs the 90% threshold); branch
  tests now cover `_read_declared_document`'s tolerant-reading
  fallback, oversize refusal, and non-object/malformed refusals.
  Gate not weakened.

### Fixed (cycle 332, wave-27 repairs — 2026-12-31)

- Specials (BH27-11): oversize or unsafe-member `tokenizer.json`
  refuses fail-closed on every loader arm (primary, serving/vLLM,
  render worker) with the primary loader's codes; absent still
  passes guards for the load to report. Declared-document reads
  apply member discipline; backend manifest refuses unsafe asset
  forms at construction.
- Diff-coverage gate (BH27-1/2/4/5/8/9): single-assignment module
  literal bindings resolve in guard truth and fingerprints;
  handler fingerprints carry try-body exception surface, match
  subjects and `with` items carry exact constants; terminator
  aliases and TYPE_CHECKING taint fourth ring charge honestly;
  guard-identity swaps charge context; single-line terminating
  suites and call-free multiline comprehension elements stop
  false-charging. Rename-to-unproven-name arc-only residual
  bounded and pinned.
- Wiring census (BH27-3 + leads): the whole pyproject document
  is bound, so `[dependency-groups]` declarations enter the same
  verdict layers as `[project]`; known-name `.pth` tolerance is
  exact shipped-line equality; trailing-dot/space and nested
  `.pth` shapes refuse.
- Egress (BH27-7/14..19): the scrub strips the whole `PYTHON`
  namespace plus `PYTEST_*`/`COVERAGE_*`, replaces HOME with an
  isolated directory, strips the next credential/redirect ring
  and proxy/index userinfo (kept only on install/download arms),
  `lock_hash_truth` refuses redirects, pin-before-import
  residuals closed, and the drift guard pins the whole scrub
  block.
- Fence/discrimination (BH27-6/10/12/13): discrimination census
  flags vars-update, decorator-factory, join-built payload,
  stored `__call__`, builtins-module, and `__getattribute__`
  routes; Flit sibling placements and uv build constraints enter
  the native fence, declared `vllm-*` names fail closed; SBOM
  marker version spellings match packaging.

### Fixed (cycle 331, wave-26 diff-gate 3.11 repair — 2026-12-31)

- The BH26-9 false-charge plants spelled PEP 695 type-alias syntax
  unconditionally, which Python 3.11 cannot parse; the two plants
  now join only on 3.12+, matching the cycle-317 precedent. CI's
  3.11 leg failed on exactly these two subtests at cycle 330.

### Fixed (cycle 330, wave-26 repairs — 2026-12-31)

- Specials (BH26-11/16): duplicate-key tokenizer documents resolve
  declared specials through the serving last-wins reading instead of
  dropping padding/truncation inheritance; declared EOS/max-length
  documents fail closed when present-but-unparseable;
  `VllmOfflineBackend` re-guards dropout on its own model dir.
- Diff-coverage gate (BH26-1..9/19): sibling-clause masking,
  terminator dominance, header identity, exit aliases and
  literal-raising terminators, TYPE_CHECKING taint third ring,
  pack filler/fragmentation and literal-fold forms charge honestly;
  false charges pruned; wave-25 surviving mutants killed.
- Wiring census (BH26-14/15/17/18/29/30/31/33): venv startup shapes
  and content-bound `.pth` tolerance, layout/case-insensitive
  site-packages discovery, exec/script/config name tails,
  requirements `.in` and dependency-groups declarations, `.git`
  interior execution shapes (mergetool/difftool/gpg/ext::/worktree),
  archive plants at any depth.
- Egress (BH26-12/13/23..28/32): hub pin before any parent
  transformers import with frozen-online refusal; one scrub
  discipline strips interpreter/loader/git execution variables,
  credential shapes, and the HOME family from every child;
  findings-guard child allowlisted; ambient proxy refused;
  daemon fingerprint binds the full scrubbed environment.
- Fence/discrimination (BH26-10/20/21/22): store-then-use identity
  carriage in the discrimination and collections censuses; native
  fence reads direct references and index/source tables; SBOM
  marker evaluation matches packaging per extra.

### Fixed (cycle 329, wave-25 diff-coverage repair-forward — 2026-12-31)

- The diff-coverage gate refused cycle 328's own diff at
  284/319 units (89.0%, threshold 90%); branch tests now cover
  the backends hub-env pin, the scrubbed child-environment
  offline/online arms, the GPT2 padding refusal in
  `validate_tokenizer_class` directly, and the admission
  document reader's fd-close path. Gate not weakened.

### Fixed (cycle 328, wave-25 repairs — 2026-12-31)

- Specials (BH25-4/7/17/18/19/21): duplicate-key tokenizer
  documents can no longer hide dropout, duplicate vocab ids, or
  absent `added_tokens` from admission; the render worker and
  template conformance refuse stochastic tokenizers; GPT2
  admission refuses undeclared padding; encode-time panics fail
  closed at the serving sentinel gates.
- Diff-coverage gate (BH25-1/2/3/5/8/9/22): outer fingerprint
  masking, dominating nested terminators, packed fragmentation,
  TYPE_CHECKING taint aliases, generator conversion, and
  literal-fold forms charge honestly; false charges pruned
  without opening an evasion. The wave-24 M2 mutant is now
  killed by a named plant.
- Wiring census (BH25-11/12/13/32/33/34/35): shadow stems cover
  case/helper/extra-only/venv-only shapes, SKILL.md and
  executable shapes are censused at any depth, untracked residue
  (venv interior, symlinks, cache scripts, git hooks/config) is
  bounded, env/config names match case-insensitively, and
  unmapped dependency pins fail closed in every declaration.
- Egress (BH25-14/15/16/20/28/29/30/31/36): one credential/
  redirect/opt-out discipline across every child-environment
  builder; vLLM pins (now nine) set before any hub import;
  build children get allowlisted environments; the ccc daemon
  is bound to an environment fingerprint; snapshot completeness
  is the full 11 files via `refs/main`; the Playwright receipt
  binds platform and all three non-empty revisions.
- Fence/discrimination (BH25-6/10/23/24/25/26/27): third-order
  extraction routes censused, lock cells bind `platform_machine`
  per platform, container pax/checksum spellings are canonical,
  SBOM marker semantics match packaging on the recorded domain
  (residuals fail closed), malformed project metadata and
  forged hash-truth shapes refuse.

### Fixed (cycle 327, wave-24 CI repair-forward 2 — 2026-12-31)

- Ship the BH24-23 cold-daemon disclosure text in
  `.agents/skills/cocoindex-code-search/SKILL.md`, which the
  cycle 320–325 push omitted from its file list while the
  egress regression test (correctly) required it in CI.

### Fixed (cycle 326, wave-24 CI repair-forward — 2026-12-30)

- The wiring config census now treats `.hypothesis/` and
  `*.egg-info/` as cache/build residue like the skip-dir plant
  check already did: hypothesis writes `.hypothesis/.gitignore`
  mid-suite in CI, which the census refused as a config shadow
  on all three Python legs. Config names inside those trees
  remain refused by the skip-dir plant check, and tracked
  residue by the git-index check.

### Fixed (cycle 325, wave-24 registration + coverage — 2026-12-30)

- Registration pins re-derived for the wave-24 test modules
  (layers, marker census, checkout-only scope, glob exceptions,
  A3 census, wiring golden with the egress env block pinned
  semantically); mypy-over-tools and deterministic recursion
  refusal repaired; genuine branch tests for the GPT2 canonical
  pipeline and stochastic-tokenizer guard.

### Fixed (cycle 324, wave-24 repairs 5: egress — 2026-12-30)

- BH24-23: cached embedding snapshot forces HF offline mode;
  cold-daemon freshness-check recurrence disclosed accurately.
- BH24-24: local-CI and workflow environments strip HF tokens
  and force proven egress opt-outs; render worker env pinned.
- Playwright ffmpeg presence is required and receipt-recorded;
  tool children no longer inherit unrelated credentials.

### Fixed (cycle 323, wave-24 repairs 4: fence/discrimination — 2026-12-30)

- BH24-6/11: discrimination and A3 censuses resolve second-order
  selection routes (dict get, stored selectors, containers,
  subclass slots, reload and registry mutation).
- BH24-9: lock usage cells bind every PEP 508 variable instead
  of leaking host implementation values.
- BH24-18/19/20/21: container pax values bounded and cross-bound,
  SBOM marker semantics match packaging, malformed project
  metadata refuses instead of collapsing, hash-truth offline
  fields are shape-bound (truth remains --check-only, stated).

### Fixed (cycle 322, wave-24 repairs 3: wiring census — 2026-12-30)

- BH24-8: shadow stems derive from import names for every pinned
  distribution including the docs lock; unmapped pins fail closed.
- BH24-12/13: nested gitignore and skip-directory blindness
  closed, including tracked skip-dir files via the git index.
- BH24-25/26/27: namespace-package shadows, residual config
  names, and symlink/FIFO census forms refused.

### Fixed (cycle 321, wave-24 repairs 2: diff-gate — 2026-12-30)

- BH24-2/3: terminator insertion and continuation-line packing
  are charged; packed units enter the denominator explicitly.
- BH24-4/5/10: TYPE_CHECKING taint forms, async fingerprints,
  and literal-fold residuals no longer evade the denominator.
- BH24-15: false charges removed on the same surfaces.
- BH24-16/17: canonical census binds line endings and comment
  positions; recursion bounds refuse by name.

### Fixed (cycle 320, wave-24 repairs 1: specials — 2026-12-30)

- BH24-1: GPT2 admission now requires the canonical ByteLevel
  pipeline serving rebuilds; divergent normalizer/pre-tokenizer/
  decoder/suffix/dropout shapes refuse on every admission path.
- BH24-7: tokenizer PanicException (BaseException) is converted
  to a named loader refusal at every loader boundary.
- BH24-14: BPE dropout refusal guards debug/diff/exec paths via
  the shared primary-tokenizer builder.
- BH24-22: fingerprint additional-template handling mirrors
  doctor (container/non-regular entries ignored, symlinks refuse).

### Fixed (cycle 319, wave-23 CI repair-forward — 2026-12-29)

- Python 3.11 CI: cycle317 PEP 695 syntax plants are gated to
  3.12+ (the syntax does not parse on 3.11); the canonical
  PEP 696 half still runs everywhere.
- Lock hash-truth manifest refreshed against PyPI (231
  releases) after recorded-manifest drift failed CI's
  networked security leg; no lock pins changed.

### Fixed (cycle 318, wave-23 repairs 5: fence/discrimination — 2026-12-29)

- BH23-8/15: discrimination identity and hypothesis floor/
  registry censuses resolve ``__builtins__``, aliases, binding
  forms, container slots, code-object routes and call-selected
  settings; settings-object mutation is refused.
- BH23-16: hostile sdist pax sparse shapes earn named refusals
  instead of uncaught ``ValueError`` crashes.
- BH23-19/26: SBOM marker evaluation and shape validation
  follow PEP 508/440 semantics; duplicate keys refuse and
  license identifiers round-trip.
- BH23-25: wheel/tar/gzip container payload channels are
  censused and refused; stated no-payload residuals remain.

### Fixed (cycle 317, wave-23 repairs 4: diff-gate/canonical — 2026-12-29)

- BH23-6/13: TYPE_CHECKING proof respects class scope and is
  voided by dynamic mutation.
- BH23-7/14/23/24: diff-gate context signatures carry guard
  fingerprints, literal/empty-iterable folding is complete,
  call-free type regions pay nothing, provably-true
  ``while``/``else`` is not a complete arc, and entry-semicolon
  packing is charged.
- BH23-18/22: PEP 696 ``default_value`` is charged/rendered
  canonically; the argv census binds comments and type
  comments via ``comments_sha256``.

### Fixed (cycle 316, wave-23 repairs 3: tool-env egress — 2026-12-29)

- BH23-3/4: CocoIndex and Crawl4AI tool environments strip
  ambient Hugging Face tokens and force the proven litellm
  offline/cost-map opt-outs plus Hugging Face telemetry and
  implicit-token opt-outs, including install-time probes.
  Claim wording no longer overstates offline behaviour;
  ccc-to-litellm reachability and the crawl4ai fork remain
  explicitly unprobed, with the fix reachability-independent.

### Fixed (cycle 315, wave-23 repairs 2: wiring census — 2026-12-29)

- BH23-2/9: the shadow census no longer inherits ``.gitignore``
  exclusions; importable shadows are refused at any depth in
  ``.py``/``.pyi``/``.so``/package/``.pth`` shapes.
- BH23-10/11/27: workflow and config censuses cover
  ``.yaml``/nested/CRLF/merge-key/anchor shapes, pytest/zizmor/
  codecov/dependabot and inert residue configs fail-closed.
- BH23-17: lock pins parse pip-valid spellings, unparseable
  lock lines refuse, and required tools must be installable
  in every usage cell.

### Fixed (cycle 314, wave-23 repairs 1: specials parity — 2026-12-29)

- BH23-1: an ``encoder-decoder`` config whose encoder is absent,
  null, non-dict, or lacks ``model_type`` now derives the serving
  default encoder (Bert) and is refused instead of bypassing the
  tokenizer-class allowlist.
- BH23-5: GPT2 admission requires a BPE ``tokenizer.json`` with
  the complete byte alphabet; declared Llama requires BPE;
  derived/forced Llama is refused, matching serving encode
  behaviour instead of destroying it. Synthetic fixtures now
  declare ``PreTrainedTokenizerFast`` where a WordLevel tokenizer
  is intended.
- BH23-12: undeclared truncation/padding sides inherit the
  ``tokenizer.json`` direction; declared sides still win.
- BH23-20: malformed derivation surfaces fail closed
  (``auto_map`` shape, list/dict ``model_type``/``model_name``,
  known-config construction mirrored from transformers).
- BH23-21: ``config.json``, ``generation_config.json`` and
  ``tekken.json`` are bound into tokenizer fingerprints;
  directory-form assets are refused rather than excluded.
  Fingerprint values change for checkpoints carrying
  ``config.json`` (intended identity change).
- Template conformance reports a genuinely absent template
  without first admitting the tokenizer for encoding.

### Changed (cycle 313, dependency window #70-#77 — 2026-12-29)

- Landed by execution under the standing conditional order:
  ruff-pre-commit/ruff 0.17.8 (coupled dev/dev-hf/pylock/
  pyproject/pre-commit pins), codeql-action v4.39.7,
  upload-pages-artifact v5.0.1, docs lock (backrefs 8.3.3,
  mkdocs-material 9.8.3, platformdirs 4.16.0,
  pymdown-extensions 14.0.1, PyYAML 6.0.5, urllib3 2.8.1),
  huggingface-hub 2.8.0 (dev-hf/cocoindex/crawl4ai),
  cuda-pathfinder 1.10.1 (dev-hf/cocoindex; the one clean
  torch-runtime item), litellm 1.114.2 + cachetools 7.3.6
  (new closure pin, cocoindex), playwright 1.66.1 +
  soupsieve 4.1.6 (crawl4ai; header corrected to pin truth
  crawl4ai==0.9.5), typer 0.29.5 (cocoindex only). Hash-truth
  manifest refreshed in the same push (231 releases).
- Closed unforced with resolver evidence: the other 15
  torch-runtime items (torch 2.16.0 / cuda-toolkit 13.2.2
  exact pins; sympy 1.14.0 caps mpmath<1.4), cocoindex 1.4.0
  (pinned cocoindex-code 0.2.44 caps cocoindex<1.1;
  cocoindex-code 0.2.45 exists as the unblock path, a tool
  qualification cycle), typer 0.29.5 in dev-hf (pydantic
  absent). Pillow GHSA-rr9w-vmjp-9cg9 still has no patched
  release (13.0.0 latest) and stands open.

### Fixed (cycle 312, wave-22 repairs 5: CI 3.11/3.13 wiring golden — 2026-12-29)

- The local_ci argv census hashed ``ast.dump`` output, whose
  fields drift across CPython versions (``type_params``), so the
  golden regenerated on 3.12 failed 3.11/3.13 CI at cycles
  308-310 (failure identified from the CI unittest-log
  artifacts). Canonical AST rendering skips empty
  ``type_params``/``kind=None``; census binds structure.

### Fixed (cycle 311, wave-22 repairs 4: discrimination/pins — 2026-12-28)

- BH22-13/14/24: census identity model — builtin/operator/types
  aliases, container/class slot paths, helper/conftest scope,
  registry selection off the settings class/subclass, constant-env
  admission requires exactly one binding event of any kind.
- BH22-25: taint sinks derived (any tainted path construction to
  a non-pure callee), import-time labels, `..` normalization,
  symlink/tracked-content derivation, identity-resolved dynamic
  tools imports.
- BH22-26: marker census case-insensitive, mypy file-directive
  classes, tokenized comment counting (SELF counted), per-file
  maps for every tree.
- D22-6/7: A3 except*/getattr-alias/custom-cause/add-note
  evasions; fixturefuzz foreign-subclass and stall-boundary
  discrimination tests. Collections denominator re-derived
  (widened scope + wiring-pin census exceptions enumerated).

### Fixed (cycle 310, wave-22 repairs 3: fence — 2026-12-28)

- BH22-9/21/22, B22-5: sdist/wheel container census (second-tar
  and gzip polyglots, hidden local headers, descriptor/zip64
  shapes refuse); license members derived from pyproject
  license-files so NOTICE content binds.
- BH22-10: SBOM derived from committed source state (locks +
  hash-truth schema-3 recorded licenses, declared target
  environment, extras propagated); verify+source exact-compares;
  root license must be declared SPDX, compound expressions emit
  as expressions.
- BH22-23, B22-7/8: receipt values bound to source
  (version/help/catalog/executed cap), emit/verify shape
  symmetry, native fence refuses source-redirection shapes,
  manifest identity canonical single-parser.
- BH22-6 (hash-truth side): schema-3 records licenses and
  per-lock pin identity — marker appends now drift; refreshed
  manifest 228 releases, --check clean against PyPI.
- Fixtures rebuilt genuine (w5/291/252); cycle310 plant+control
  pairs with named mutant kills.

### Fixed (cycle 309, wave-22 repairs 2: diff-coverage gate — 2026-12-28)

- BH22-7: relative imports no longer prove TYPE_CHECKING or
  future-annotations bindings (level checked at all sites).
- BH22-8: header-only conditionalization of untouched lines
  charges context units via base-vs-head region signatures,
  capped per construct with the remainder stated; legit
  header edits pay zero context.
- BH22-18/19/20: call-bearing lazy annotations and
  provably-dead regions charge at call weight; packing and
  the deferred cap cannot dilute below the threshold.
- A22-6..9: mid-line exemption narrowed to lambda kind,
  empty-iterable callables dead-flagged, match arc credit
  corrected, false-refusal shapes (with/IIFE/TC spellings,
  unicode byte columns) pass.

### Fixed (cycle 308, wave-22 repairs 1: specials + wiring census — 2026-12-28)

- BH22-1: `config.json` can no longer bypass the
  tokenizer_class allowlist — the effective class is resolved
  through the serving derivation (model_type registry,
  config tokenizer_class, incorrect-hub override, encoder
  sub-config) and non-allowlist derivations refuse;
  malformed derivation surfaces fail closed.
- BH22-5: plumbing declared specials no longer strips a
  tokenizer.json post_processor when add_bos/add_eos are
  undeclared (explicit map declaration keeps serving-faithful
  strip/replace semantics).
- BH22-11: declaration keys colliding with tokenizer methods
  (83-key census, re-derived by pin test) and non-iterable
  `model_input_names` refuse instead of failing open.
- BH22-12: HF tokenizer declaration identity binds
  vocab.json/merges.txt/vocab.txt/tokenizer.model, matching
  the serving fingerprint; symlinked forms refuse.
- BH22-2/3/4: wiring pins gain a raw-text layer (literal
  trigger spelling, canonical scalar grammar), root/tools
  entry censuses and config-content hashes complete by
  construction, and sys.path shadow refusal — parse-equal
  trigger/config/shadow plants no longer evade.
- BH22-6/15/16/17: lock pins bind extras+marker with
  satisfiability over the supported matrix; marker identity
  binds kind+codes+suppressed-line hash for every honoured
  suppression kind; local_ci argv census covers mutations
  and verdict neutralization. Type-strict YAML snapshot;
  Layer A naming allowlists.

### Fixed (cycle 307, wave-21 repairs 5: pins/discrimination — 2026-12-28)

- BH21-11/12: the binding census is grammar-complete with
  single-origin accounting — match/tuple/for/walrus/with
  aliases, container/class-attr storage, getattr forms, and
  second bindings poison instead of passing invisibly; the
  hypothesis profile registry is pinned absolutely with a
  max_examples floor of 5 and literal-only health-check
  suppression. Two lane plants flagged under deliberate
  single-assignment strictness are stated as such.
- BH21-20: the checkout taint set no longer trusts
  `.gitignore` — pinned generated allowlist plus pinned
  floor, `.env` tainted (root files 16 to 17).
- BH21-21: A3 cause constructions join the live-site census;
  dynamic-getattr and method-receiver taint scoped.
- D21-5/D21-6: foreign-subclass message pin kills the
  isinstance mutant; stall-helper budgets refuse
  NaN/inf/bool/negative progress limits, at-limit boundary
  kills the `>=` mutant.

### Fixed (cycle 306, wave-21 repairs 4: artifact fence — 2026-12-27)

- BH21-8: the artifact census binds METADATA/PKG-INFO
  positively — the expected header multiset is derived from
  `[project]` and the source tree (including genuine
  `License-File`/`Dynamic` and the pinned-backend Generator);
  undeclared headers (Author spoof, Home-page,
  Provides-Dist) refuse by name instead of passing by
  omission. Shipped fixtures migrated to genuine form.
- BH21-17: marker canonicalization is injective in literals.
- BH21-18: sdist-scope binds the extracted member set to the
  source-derived set (an extra package module refuses) and byte-binds non-generated members; generated
  members bind through the census checks.
- BH21-19/B21-5: one SBOM property reader (duplicate
  `mpl:closure` refuses, never first/last-wins); emit records
  `sbom.hf_components`/`sbom.licenses` so verify binds the
  enumeration, not shape alone.
- B21-6..B21-9: container polyglot refusals, setup.cfg
  duplicate-key refusal, native-fence placement coverage,
  manifest leak closures; genuine RECORD mode exemption is
  narrow and pinned-backend proven.

### Fixed (cycle 305, wave-21 repairs 3: diff-coverage gate — 2026-12-27)

- BH21-6: deferred regions become column regions. A deferred
  sub-expression inside a covered line is charged:
  provably-not-evaluated regions (constant-guarded,
  empty-iterable, lazy lambda/type-alias/PEP 695,
  compound-header body, after-terminator) as uncovered units
  outright; runtime-conditional call-bearing regions at one
  unit per started three per changed file, remainder capped
  and stated. Same-line packing no longer passes 1/1.
- BH21-7: walrus targets are collected from the whole
  comprehension subtree (plus def annotations), so a
  TYPE_CHECKING walrus in a comprehension no longer
  hard-excludes the body it actually binds.
- BH21-16: the deferred cap is itself capped — one uncovered
  unit per ten added deferred lines per expression; a
  200-line lambda body costs 20 units, not 1.
- A-4/A-5/A-6: after-terminator semicolon statements
  deferred; lambda-default region and handler-type merge
  fixed; `not/else`, `while TYPE_CHECKING`, and equality
  forms recognised with binding proof still gating.

### Fixed (cycle 304, wave-21 repairs 2: wiring pins — 2026-12-27)

- BH21-1/2/4/13/14: the line-in-script workflow pin is
  replaced by two structural layers — explicit semantic
  invariants (exact whole run scripts for all 13 workflows,
  if/continue-on-error/env/shell allowlists, exact
  permissions/triggers/job metadata/concurrency/checkout
  blocks, defaults and working-directory forbidden) and a
  canonical snapshot golden of every `.github` YAML document
  plus pre-commit, with strict-YAML (duplicate keys, anchors,
  aliases, merge keys), comment census, and `.github` file
  census. `set +e`, `exit 0`, function/alias shadowing,
  `|| true`, shell/defaults/env/shim-step evasion, release
  fence neutralization, and job-level `write-all` all fail.
- BH21-3/15 + E8/E9: config census at any depth (subdirectory
  ruff/bandit/mypy/pytest shadows and `pytest.ini` addopts
  fail), pyproject snapshot, `.gitignore` hash, local_ci argv
  census (bandit `--exit-zero` fails), per-file marker
  identity (nosec code swaps fail), lock pin lines. Lane E's
  181-mutation corpus replayed against the production
  checker: 181/181 caught (was 75/181), green and restore
  controls clean.

### Fixed (cycle 303, mypy override for tokenizers — 2026-12-27)

- Cycle 302's post-processor install imports
  `tokenizers.processors` lazily; the no-optional-deps lint
  job's mypy run failed on the missing override. `tokenizers`
  and `tokenizers.*` join the `ignore_missing_imports`
  override (the AGENTS.md new-lazy-import rule), and the
  wave-20 config pin is updated in the same push.

### Fixed (cycle 302, wave-21 repairs 1: specials parity — 2026-12-27)

- BH21-5/C21-4: declared tokenizer attributes are plumbed
  serving-exactly — `split_special_tokens` (config or map, map
  wins), map-only `add_bos_token`/`add_eos_token` via serving's
  post-processor installed after registration, padding/truncation
  sides, `model_max_length`, `add_prefix_space`. Boundary and
  isolation verdicts no longer certify atomic specials that
  serving splits. Invalid shapes fail closed with
  `special_tokens_unplumbable`.
- BH21-9/10: a `tokenizer_file` key in a read
  `special_tokens_map.json` (a serving-load redirect outside the
  checkpoint) and any `tokenizer_class` outside the
  execute-verified allowlist (GPT2 classes conditional on split
  and prefix-space being off) fail closed instead of silently
  diverging from the serving load.
- BH21-22: the backend tokenizer identity binds
  `added_tokens.json` and `additional_chat_templates/*.jinja`;
  checkpoints differing only in those assets no longer share a
  fingerprint. Absent-asset fingerprints are unchanged.

### Fixed (cycle 301, diff-gate refusal repaired forward — 2026-12-26)

- The repaired diff-coverage gate correctly refused cycle
  300's own package diff in CI: six added BoolOp-operand
  lines in `classify_headline` are deferred-class evidence
  costing one uncovered unit on a tiny denominator. The
  guard is split into sequential single-condition checks,
  each line and arc individually branch-covered (including
  the previously unpinned `max_incomplete` type check);
  the gate is not weakened.

### Fixed (cycle 300, wave-20 repairs 4: pins and discrimination — 2026-12-26)

- BH20-16/17/37: workflow wiring pins parse the workflows
  (exact required steps, no continue-on-error/if/paths
  weakening, no COVERAGE_ env route), the full mypy/ruff
  config sections are pinned with absence pins for
  shadowing config files, and nosec form plus the tools
  per-file marker census are pinned.
- BH20-14/15/22/23/24: census/taint/closure discrimination
  resolves indirection (aliases, getattr, importlib, star,
  subscript, partial), the checkout-taint root set is
  derived instead of hand-listed, FUZZ rebinding forms are
  counted, and A3 evasions (attribute alias, helper
  parameter, vars/__dict__, throw, assert, exec/eval) fail.
- BH20-25/35/36/38: the sdist-scope junit DTD guard is
  decode-aware (UTF-16 entity expansion refused), kernel
  count/threshold validation is pinned (dead clause
  removed), the stall deadline requires monotone CPU
  progress, and dead nosec markers are removed with the
  indirect subprocess/opener surface pinned.

### Fixed (cycle 299, wave-20 repairs 3: fence binding — 2026-12-26)

- BH20-4/28: the artifact census binds generated-member
  content (METADATA, entry_points, WHEEL, RECORD, egg-info)
  to the declared project, so the native and artifact
  fences meet; duplicate-directory spelling variants refuse.
- BH20-10/11/20/21: sdist-scope binds its execution tree
  before creating the venv, SBOM verify binds closure,
  versions, scope, and root license, manifest document
  shape is a named claim, and hostile shapes fail claims
  instead of crashing.
- BH20-29/30/31/32: tree digest v4 is length-framed over raw
  bytes (symlink collision pair distinct, xattrs and
  hardlink topology bound; v1–v3 readable), CocoIndex
  excerpts must be contiguous with bounded scores,
  DeepSource replay requires a fresh successful capture,
  and lock overlap is decided beyond the 3.99 grid.
- BH20-33/39: agent startup revocation and callable-audit
  forms (dataclass(), functional NamedTuple/TypedDict, Enum,
  dynamic aliases) are inventoried; empty or invalid
  contamination input reports `unavailable` with evaluated
  counts instead of clean.

### Fixed (cycle 298, wave-20 repairs 2: specials parity — 2026-12-26)

- BH20-5/12: `special_tokens_map.json` dict-form flags and
  config `model_specific_special_tokens` are plumbed with
  serving precedence instead of silently dropped; config
  `{"__type": "AddedToken"}` forms keep their flags too.
- BH20-6: a `chat_template` declared inside
  `special_tokens_map.json` is the serving-live template —
  it now beats config/root/additional templates in the lab
  and is firewall/conformance-scanned.
- BH20-13: the flag-restore step is deleted; existing added
  entries are never re-registered and named forcing flips
  implicit `normalized`, matching serving.
- BH20-34: the fail-closed availability cluster is
  adjudicated shape by shape against transformers 5.27.1 —
  serving-loadable shapes load, fourteen internal keys stay
  documented-stricter via the denylist.

### Fixed (cycle 297, wave-20 repairs 1: diff-gate denominator — 2026-12-25)

- BH20-1/2/3/7: the diff-coverage gate's denominator no
  longer overstates — exclusion is token-contained and
  missing evidence wins over soft exclusion (annotated
  assignments under future-annotations are measured),
  compound-header one-liner body continuations are deferred,
  TYPE_CHECKING exclusion binds to the typing import
  (shadowed names are measured, aliases honoured), and
  chained-comparison comparators join the deferred classes.
- BH20-8/26/27: `.coveragerc.toml` joins the coverage-config
  pin, branch arcs in changed files are bound to AST branch
  structure, and git C-quoted paths plus latin-1
  coding-cookie sources are measured instead of refused.
- BH20-9/18/19: the false-refusal side is repaired in the
  same pass — a deferred expression costs at most one
  uncovered unit (capped lines stated in the summary),
  TYPE_CHECKING alias/decorator shapes are excluded, and
  `# pragma: no branch` is a named refusal with a source
  pin instead of an opaque evidence error.

### Fixed (cycle 296, specials branch tests — 2026-12-25)

- The repaired diff-coverage gate correctly refused cycle
  294's own package diff in CI (86.6% added lines): the
  BH19-16/19/35 branches it counted uncovered — denylist
  predicate, plumb restore and attribute fallback, template
  read failures, frame refusal, fingerprint symlink refusal —
  now have genuine branch tests.

### Fixed (cycle 295, wave-19 repairs 5: pin discrimination — 2026-12-25)

- BH19-15/34: the test-integrity census resolves bindings, not
  spellings — FUZZ redefinition, shadow definitions, and
  attribute-form decorators can no longer void the hypothesis
  profile silently, and iterdir/listdir/scandir/walk collections
  join the census with enumerated exceptions.
- BH19-18: the sdist-scope pin is a checkout-taint analysis
  (path-construction taint, helper summaries, all-args sinks,
  existence-skip and CLI-arg shapes) instead of a 3-of-20 shape
  matcher; the cycle165 fixtures move under tmpdir.
- BH19-20/21/36: the A3 taxonomy pin is a closure rule over
  tracked-class references (import aliases and new subclasses
  included), fixture-fuzz family pins check exact type
  identity instead of names, and the kernel headline boundary
  is pinned by named cases plus an exhaustive small grid.
- BH19-37: signal-CLI journal waits use stall deadlines with
  progress observation instead of wall-clock deadlines that
  expired under CPU saturation.

### Fixed (cycle 294, wave-19 repairs 4: specials parity — 2026-12-25)

- BH19-16: `added_tokens.json` is read as the fourth specials
  declaration document (ignored when a decoder is declared,
  exactly as serving), with declared-id ordering, last-wins
  dedup, tokenizer.json id-overwrite drop, flag restore, and
  fail-closed shape validation — fresh token ids no longer
  shift against the serving load.
- BH19-19: model-specific `*_token` declarations are plumbed
  by name with serving's explicit/auto precedence, mapping
  form, empty-string, and role-override semantics; templates
  referencing them render the serving value instead of empty.
- BH19-35: named templates mirror serving surfaces — root
  `chat_template_<name>.jinja` is ignored as serving ignores
  it, `additional_chat_templates/*.jinja` forms the named set
  with no-default refusal, and the fingerprint binds those
  files. A pre-existing decoder `normalized` default
  divergence found by the extended parity snapshot is fixed
  with its parity test.

### Fixed (cycle 293, wave-19 repairs 3: fence/sdist/manifest binding — 2026-12-25)

- BH19-5/24: the native-dependency fence canonicalizes
  distribution names PEP 503-style, so `vllm--cpu` and kin can
  no longer respell the blocked CPU closure as excluded;
  duplicate job ids in recorded evidence refuse by name.
- BH19-6/7/10/26/32: sdist-scope denominators are bound to the
  source tree byte-for-byte (the sdist no longer declares its
  own scope), receipt minimums require executed ≥ selected,
  manifest emit refuses legacy records without a source-tree
  digest and non-SHA commits, manifest verify refuses v1/v2
  downgrades and shapeless SBOMs, the artifact census binds
  member content/modes/duplicate directories, and smoke/JUnit
  metadata seams fail closed. Verify wording now states the
  unsigned-manifest consistency scope honestly.
- BH19-11: CocoIndex source digest is length-framed, hit
  content is bound to the cited source lines, and the indexed
  count is parsed from real `ccc` output grammar (captured
  2026-12-24; mismatch fails closed with no marker).
- BH19-22/23/25: agent startup strips comment/blockquote/code
  declarations and refuses revocations and 1-char skills,
  future-dated recall notes read stale, the callable audit
  inventories aliases/partials/dataclasses and refuses an
  empty denominator, and DeepSource captures bind branch and
  timestamps.
- BH19-30/31/33: tree digest binds setuid/other-write/hardlink/
  device distinctions without a version bump, lock-hash truth
  binds PyPI file identity and refuses overlapping duplicate
  pins, and release-build writes its record only after every
  refusal point has passed.

### Fixed (cycle 292, wave-19 repairs 2: diff-gate denominator integrity — 2026-12-25)

- BH19-2/3/4/8/9/12/13/14/27/28/29: the diff-coverage gate's
  denominator can no longer be shaped by the diff author. Every
  added package line is a denominator unit unless provably
  non-executable (blank/comment/docstring/TYPE_CHECKING/future
  annotation/global, counted and stated as excluded);
  continuation, pragma, and coverage-config-excluded lines count
  uncovered unless they continue an executed statement outside a
  deferred sub-expression. The diff is taken with `--text`
  (`.gitattributes` binary markers cannot erase hunks), space-
  bearing filenames parse, git config/attribute environment is
  pinned to `/dev/null`, and PR diffs base on the merge-base
  instead of main's head. Coverage evidence is roster-bound to
  the head tree's package files in both gates (fake, omitted,
  or stale records fail closed), and the head-tree census
  refuses symlinks, gitlinks, and non-Python payloads in the
  package. A pin test freezes the coverage configuration so
  `exclude_lines` cannot deflate the whole-suite floor.

### Fixed (cycle 291, wave-19 repairs 1: BH19-1 + BH19-17 — 2026-12-25)

- BH19-1: the diff-coverage gate no longer errors on a package
  file with two or more hunks. `parse_added_lines` never reset
  its completed-hunk flag at a second `@@` header, so an ordinary
  multi-site edit failed the gate with exit 2 instead of being
  measured; a multi-hunk regression test now pins the measured
  denominator in both the covered and uncovered directions.
- BH19-17: `test_gitleaks_sensitivity.py` is declared in
  `tests/CHECKOUT_ONLY` — it reads `.gitleaks.toml` at the repo
  root, which the sdist does not ship, so the CHECKOUT_ONLY
  census claim was false and an sdist recipient with the pinned
  binary got `FileNotFoundError` behind the binary-presence
  skip. The module now also skips honestly when the config is
  absent, and `.gitleaks.toml` joins the manifest tripwire
  tokens so the entry binds for the right reason.

### Changed (cycle 290, bandit over tools — 2026-12-24)

- Wired Bandit over the `tools/` tree: `bandit -r tools -q` now
  runs in the CI security-audit job, the release-readiness
  rehearsal, and local CI's security lane, with no severity or
  confidence filter. The census was 32 low-severity findings.
  The two B607 partial-path `git` call sites
  (`diff_coverage_gate`, `local_ci`) were real hardening and are
  fixed in code: git is resolved to an absolute path against the
  child environment and the tools fail closed when it is absent.
  The remaining subprocess/XML/password-name findings are
  purpose-of-tool or false positives, dispositioned per site
  with reason-carrying `# nosec` comments after an argv-provenance
  audit (including the crawl4ai operator-tail forwarding, named
  explicitly) — no `skips` config, no baseline, no blanket
  suppression. The marker census records the new comments
  (tools nosec 6 → 36).

### Changed (cycle 289, strict mypy over tools — 2026-12-24)

- Wired strict mypy over the `tools/` tree: `mypy -p tools` now runs
  in the CI lint job, the release-readiness rehearsal, the Windows
  native-mypy step, and local CI's static lane. The census was 94
  errors; 52 were one root cause — nine modules used the older
  dual-import shape (`from .sibling import ...`), giving mypy two
  identities per sibling. They now use the canonical
  `if TYPE_CHECKING or __package__: from tools.sibling import ...`
  shape the other nine already used, preserving script-by-path
  execution (golden help/import outputs byte-identical). The
  remaining errors were fixed in code: honest `dict[str, Any]`
  JSON-boundary annotations, archive/stream union narrowing,
  JSON narrowing guards, the `_first` glob contract (deleting the
  only `type: ignore` in `tools/`), a POSIX-only platform branch
  for process-group cleanup, and `crawl4ai` joining the mypy
  optional-import override list beside torch/transformers/jinja2/
  vllm. No per-site ignores, no strictness lowered. Local CI's
  Ruff scope now matches hosted CI (`tools` included).

### Fixed (cycle 288, sdist-scope RUN repair — 2026-12-24)

- Declared `test_cycle133_docs_coherence_audit.py` in
  `tests/CHECKOUT_ONLY`: it census-globs `docs/*.md`, and `docs/`
  stays out of the sdist deliberately (MANIFEST.in), so cycle 282's
  `nonempty_glob` convention correctly turned its vacuous sdist pass
  into a loud scope-RUN failure. A new manifest pin fails any shipped
  module that census-globs a checkout-only tree (`docs/`, `examples/`,
  `.github/`, `tools/`) without joining the manifest.
- Fixed a synchronization race in
  `test_modern_cancellation_suppresses_a_queued_reply`: the frame
  generator runs on the reader thread and released the blocking first
  call merely after yielding the cancellation frame, racing the read
  loop's processing of it — under load the writer retired the queued
  second reply before the cancellation was recorded (reproduced
  repeatedly under CPU load; 0/40 after the fix). The test now waits
  until the loop has actually recorded the cancellation before
  releasing the first call. No product behaviour changed.

### Fixed (cycle 287, claims-sweep repairs — 2026-12-24)

- Removed the last fabricated-directive residue: STATUS no longer
  instructs development "with a single worker" or attributes a
  "single-worker rule" to the owner. The governing model remains the
  collaborative swarm — one single-writer coordinator with parallel
  read-only specialists — and the docs-currency pin now rejects the
  residue phrases outright. A whole-tree grep found no other
  single-worker/single-threaded directive residue; technical
  render-worker and threading references are unchanged.
- Corrected the VALIDATION evidence headings: cycles 247–253
  (2026-12-17 → 2026-12-19) now sit under their own heading instead of
  above a "cycles 10–253 (… → 2026-11-11)" heading; the historical
  section is cycles 10–246 with dated updates through 2026-12-20.
- Corrected HANDOVER's "no existing complete `tools/local_ci.py`"
  claim (the entry point exists, 48,682 bytes at `7b84f82a`), its
  audit-era verdict/remedies and connector-only commit instruction,
  and refreshed its current-state pointer to 2026-12-24.
- Refreshed the frozen governance snapshots without rewriting their
  history: STATUS carries the `7b84f82a` checkpoint and current
  blocker set with the December 6 checkpoint explicitly historical;
  DEVELOPMENT_PLAN is bannered as the historical design record with a
  pointer to current state; the ledger gains a current-state addendum
  (52 rows = 51 fixed / 0 open / 1 blocked), an RR-01 correction
  recording that the secret-scan history job is red again on the
  historical false-positive blob pending an owner rewrite decision,
  and a clarification of the 40-finding campaign denominator.
- RELEASE_NOTES_0.2.0 now names litellm 1.113.4, matching the lock;
  AGENTS' gate block and STATUS' local sequence include the
  CI-enforced diff-coverage step (and current Ruff scope); USAGE's
  template exit row records exit 2 for invalid arguments, verified
  against executed help.
- Changelog hygiene: the cycle-286 tools census is dated to its
  pre-repair base with the post-repair line count recorded; the
  dependency-window heading covers #59-#69; three cycle headings
  (265, 272, 277) now carry their UTC commit dates, the convention the
  other headings already follow; retrospective entries record
  follow-up commits `292ee247` and `3a3fa6df`. No package measurement
  behavior changes.

### Fixed (cycle 286, tools architecture guard pass — 2026-12-24)

- The `tools/` architecture census at `933c9c87` (29 modules, 11,752
  lines, no import SCCs, no proven dead functions) now has executed
  guard plants for the verdict-emitting tools. Empty or forged denominators refuse instead of
  passing: artifact census source/wheel/sdist members, coverage totals
  recomputed from per-file evidence, DeepSource captures replayed from
  retained pages, local-CI pytest/audit counts, layer paths, Crawl4AI
  doctor/check-lock/sites, callable-contract statics and aliases,
  CocoIndex index/search receipts, agent startup/recall notes, sdist-scope
  JUnit records, artifact-smoke origin/metadata, release-build artifact
  selection/output, artifact-manifest receipts/SBOM/source claims,
  release-policy native scope and recorded evidence shape, and lock-hash
  PyPI/manifest payloads.
- Source-tree digest version 3 binds non-regular entries, empty
  directories, executable bits and nested build-output names; versions 1
  and 2 remain readable for historical manifests. Hosted CI and release
  readiness now run Ruff over `tools/` as well as the package, tests and
  examples. The guard repairs brought `tools/*.py` to 12,465 lines across
  the same 29 modules at `7b84f82a`. No package measurement behavior
  changes.

### Fixed (cycle 285, GGUF declared-id branch coverage — 2026-12-24)

- The cycle-284 GGUF hardening's remaining branches (array ids
  outside the token-id space, negative `file_type`) gain direct
  regression coverage; the diff-coverage gate correctly refused
  the cycle-284 push's uncovered arcs in CI.

### Fixed (cycle 284, BH16 lead residuals B-L2/D-L1/E-L2 — 2026-12-24)

- `fixtures fuzz --seed` now shares the run-seed contract: an
  unsigned 64-bit integer, refused outside that range instead of
  accepted and recorded verbatim (BH16 D-L1).
- The GGUF declared-token reader fails closed on unknown GGUF
  versions and duplicate declared-token keys, and drops declared
  ids outside the token-id space (a negative INT32 EOS is no
  longer declared) instead of last-wins/unchecked acceptance
  (BH16 E-L2).
- The real-checkpoint validation page now states the EOS
  comparability caveat sharply: all seven lab-host rows record
  `eos_token_id: null` (`eos_known: false`), so their classifier
  could not produce an EOS classification and the taxonomy
  contrast with the Dec 1 row is runtime-confounded (BH16 B-L2).

### Changed (cycle 283, CHANGELOG coherence sweep — 2026-12-23)

- The changelog's own record is made coherent without rewriting
  history: section order is newest-first throughout (cycles
  243/244, 233/234, 212/213, 187–190 and the cycle-225 dates were
  inverted); the cycle-110 entry (2026-10-17) moves from the
  `[0.1.0a0]` snapshot (2026-10-12) into `[0.2.0]` between cycles
  111 and 109; the two non-Keep-a-Changelog `Documentation`
  headings become `Changed`; the semantic-key entry gains its
  cycle-246 attribution; and cycles 229/230 (DeepSource fix-down
  waves 1–2, landed 2026-11-02/03 with no changelog entry) are
  recorded retrospectively in chronological position from the
  commit record. No entry text is altered by the reordering, no
  version is rolled, and no release section is dated — the
  `[Unreleased]` span (173 sections before this entry) still
  awaits the owner's version decision.

### Changed (cycle 282, test-integrity item-9 residuals — 2026-12-23)

- One shared hypothesis profile (`tests/_test_conventions.py`):
  all 89 property tests now run derandomized with no per-example
  deadline; per-test example counts and justified health-check
  suppressions are preserved at each call site.
- Glob non-empty convention: 47 census collections use
  `nonempty_glob`/`nonempty_rglob`, so a glob matching nothing fails
  loudly instead of passing per-file assertions vacuously; the five
  legitimately possibly-empty direct globs are enumerated with
  reasons in the convention census test.

### Added (cycle 281, diff-coverage gate — 2026-12-23)

- CI and the local-CI suite lane now enforce diff coverage: at least
  90% of changed executable `model_protocol_lab` lines plus branch
  arcs from changed lines must be exercised by the exact suite run.
  The threshold is measured, not aspirational — cycles 261–280 ranged
  from 92.3077% to 100% combined (two cycles changed no package
  lines and report a zero denominator). Missing or malformed diff or
  coverage evidence fails closed; the local rehearsal accepts
  `--diff-base` and defaults to the candidate's parent.

### Fixed (cycle 280, wave-18 repairs BH18-9/11/14/15 — 2026-12-23)

- Probe dispatch is per-probe isolated: a helper or prepare that
  breaks its contract degrades its own section to the unavailable
  marker (`cancelled` under a set cancel event) and dispatch
  continues — one broken probe no longer silently skips the rest.
- Doctor dataset detail names the exact lab error family; a
  foreign `ValueError` reads as plain `ValueError` whatever its
  class name claims, and an `OSError` reads as fixed vocabulary
  (errno and path never serialize).
- The one accepted producer/mirror sharing (negation
  aggregate/fingerprint/digest, RR-03) is documented in both
  modules and anchored by literal golden pins. The oracle
  harnesses' exception-name normalization (BH18-14) is explicitly
  accepted: the repaired A3 taxonomy pin is the compensating
  control for exception identity.

### Fixed (cycle 279, wave-18 repairs BH18-8/12 — 2026-12-23)

- Lock guards now prove reachability and per-environment
  admissibility. Every pin in every lock must be reachable from
  the lock's declared roots through recorded Requires-Dist edges
  (an orphan pin nobody reviewed fails the suite), and closure
  admissibility is judged per swept environment: in each
  environment where a dependency applies, some pinned branch must
  satisfy the specifier and be selected by its own marker there.
  The new reachability sweep immediately found two real orphans
  left by upstream dependency drops — `six` in
  requirements-docs.txt (python-dateutil 4.0.0 dropped it) and
  `distro` in cocoindex.txt — both removed, hash-truth manifest
  refreshed (228 releases).

### Fixed (cycle 278, wave-18 repairs BH18-6/7/13 — 2026-12-23)

- Zero-evidence verdicts closed in the instrument kernel and every
  mirror. `selection_over` over zero candidates returns `None`
  (unavailable), not a `no_candidate` decision — in the kernel, the
  precision copy, all six diff mirrors, and the fuzz oracles.
  `decompose_pair` requires both answer digests to be the same
  non-empty string for `boundary_only` (two missing digests are
  absent evidence, not agreement) and `boundary_found` exactly
  `True` for `exact_only`; malformed pairs read `mixed`, in the
  kernel, all seven diff mirrors, and the oracles. The arm-cell
  contract is total: a `build_cell` returning a non-dict reads
  `arm_evaluation_failed` (never `(None, None)`), negative counts
  raise `ProtocolViolationError`, the context-before-cancel order
  is documented and pinned, and `is_cancelled` requires exactly
  `True`.

### Fixed (cycle 277, wave-18 repairs BH18-5 — 2026-12-23)

- `fixtures fuzz` reject cases now pin the exact exception family
  the contract requires. Previously 72 of 93 reject cases conformed
  on any `ValueError` — a codec leak or a refusal for a different
  reason than the clause under test read as a pass. Every corpus
  reject case carries a `family_pin` adjudicated per clause against
  the error taxonomy (interpreter-owned rejections pin
  `JSONDecodeError` / plain `ValueError`); a wrong-family rejection
  is a `family_mismatch` finding, a foreign `ValueError` subclass
  fails even unpinned, and corpus generation refuses a reject
  roster that disagrees with the pin table. The corpus digest now
  covers the family pins.

### Fixed (cycle 276, wave-18 repairs BH18-3/4/10 — 2026-12-22)

- Pin discrimination restored where wave 18 proved mutants walked
  through. The kernel pin file now pins the non-ASCII byte forms of
  both canonical JSON serializations (an `ensure_ascii` flip
  silently changed fingerprint bytes), the `classify_headline`
  incomplete-count boundary at exactly `max_incomplete`, the
  `digest_ids` int-coercion wire format, both `cell_detail`
  subclass checks (the kernel now requires an exact dict, matching
  `cell_get` and the diff mirrors), and `run_arm_cell`'s
  first-observation cell. The A3 taxonomy pin counts bare-name and
  `builtins.` raise forms, scans every package module for evasive
  raise forms (alias bindings, instance variables, dynamic
  `type(...)` construction, attribute spellings), and its census
  denominator covers every module carrying a tracked site —
  including `instrumentkernel.py`, whose classification was
  previously unpinned. Every surviving mutant named in the wave-18
  report is re-applied and killed by a named test.

### Fixed (cycle 275, wave-18 repairs BH18-2 — 2026-12-22)

- The four generating probes (deliforge, fake_turn, confidentiality,
  answer_collision) now honour the run cancel event (BH18-2): the
  helpers take the event, the profile scaffold checks it before and
  after the probe body (a mid-stage cancel withholds the partial
  section behind the cancelled marker, matching the F2 cancel-pair
  semantics), and the four stages thread it into evaluate with
  loop-head stops. Previously a SIGINT during these probes ran them
  to completion before the report saved; the only escape was a hard
  kill with no report.

### Fixed (cycle 274, wave-18 repairs BH18-1 + trust_remote_code lead — 2026-12-22)

- Specials/template parity with the transformers 5.27.1 serving
  load completed (BH18-1): additional_special_tokens in
  tokenizer_config and extra_special_tokens in
  special_tokens_map now register with serving list precedence
  (extra lists merge config-then-map; additional converts only
  when no extra list survives); a null role in the map overrides
  the config declaration; empty/whitespace chat templates render
  verbatim instead of falling back or reading as absent;
  dict/list-form chat_template resolves its default entry (a
  defaultless declaration reports chat_template_no_default, never
  no template, so the firewall scans the real default);
  added_tokens_decoder entries register in declared-id order
  (and their presence makes the map unread, as in serving);
  model-specific *_token declarations and the dict form of
  extra_special_tokens register in serving order. Two cycle-251
  tests that pinned the divergent behaviour are corrected with
  the serving spec cited. The vLLM arm's tokenizer load now pins
  trust_remote_code=False and token=None explicitly: without the
  pin an auto_map checkpoint prompts to run checkpoint code.

### Changed (cycle 273, dependency window #59-#69 — 2026-12-22)

- transformers 5.24.1 -> 5.27.1 in the dev-hf and cocoindex
  locks, clearing GHSA-p9cj-vqc4-6qf6 / CVE-2026-145808
  (fixed in 5.25.0) that turned the CI dependency-audit job
  red. transformers >=5.25 requires kernels unconditionally,
  so kernels 0.19.3 and its tomlkit 0.15.3 requirement join
  both locks as new pins; closure proven on the
  Python 3.11/3.12/3.13 x Linux/Windows marker grid.
  huggingface_hub 2.6.0 -> 2.7.0 in dev-hf, cocoindex, and
  crawl4ai. litellm 1.112.2 -> 1.113.4 in the cocoindex
  lock; cocoindex itself stays at 1.0.26 because pinned
  cocoindex-code 0.2.44 requires cocoindex<1.1.0. playwright
  1.65.3 -> 1.66.0 and soupsieve 4.1.4 -> 4.1.5 in the
  crawl4ai lock (header corrected to the crawl4ai==0.9.5 pin
  truth). backrefs 8.3.2, idna 3.22, platformdirs 4.14.10,
  and pymdown-extensions 14.0 in the docs lock. From the
  torch-runtime group, cuda-bindings 13.5.1 and
  nvidia-nvjitlink 13.5.79 land; the other fifteen stay
  blocked by torch 2.16.0's exact CUDA pins, cuda-toolkit
  13.2.2's exact-prefix component pins, and sympy 1.14.0's
  mpmath<1.4 cap, each proven by resolver arms. typer
  0.29.3 stays out of dev-hf (requires pydantic, absent
  there) and vllm stays at 0.33.0 (0.35.0 caps
  setuptools<81, still excluding the fixed releases).
  codeql-action moves to v4.39.6 (SHA verified against the
  tag) and ruff to 0.17.7 across pre-commit, pylock, and
  the dev locks (one coupled version). Hash-truth manifest
  refreshed in the same push. A follow-up push lands
  docutils 0.23.1 in the build lock (GHSA-c3cf-rq9c-2hg9);
  the pillow GHSA-rr9w-vmjp-9cg9 alert stands open with no
  patched release (13.0.0 is latest).

### Changed (cycle 272, A5 section-variable scaffold — 2026-12-22)

- The last probe families join the table-drive
  (Bucket A5, phase 2 cluster 5): choice audit, precision,
  prefill, and batch invariance delegate to
  `_run_section_var_probe`, which owns the pre-cancel
  check, the failure marker, and the store-only-if-not-
  cancelled rule exactly once. Guard markers
  (`native_search_incomplete`, `precision_unavailable`)
  are stored by the probe body itself; prefill keeps its
  pre-seeded marker semantics through the scaffold's
  `preseed` mode; loop cancellations return the shared
  cancelled sentinel. The near-F1 four (delimiter forge,
  fake turn, history frame, field order) delegate to the
  profile scaffold with their stage/analysis joins
  unchanged, including field order's fixed protocol
  budget and history frame's primary readout. A contract
  pin proves pre-cancel skips, guard markers, post-stage
  and final cancel withholding, the pre-seed survival,
  the no-prompts marker, and the near-F1 joins. Help
  surfaces, behaviour battery, and the sample report are
  unchanged. This completes Bucket A5: all 48 probes now
  run through the dispatch table and shared scaffolds.

### Changed (cycle 271, A5 profile scaffold — 2026-12-21)

- The profile/post-hoc family shares one scaffold
  (Bucket A5, phase 2 cluster 4): stop cause, refusals,
  scorer lens, aliasing, verbosity, cache profile,
  confidentiality, and answer collision delegate to
  `_run_profile_probe`, which owns the unavailable marker
  exactly once. Probe closures keep each profile's joins
  and observation walks; the verbosity and cache-profile
  shape guards are unchanged. A contract pin proves
  success storage, failure markers, the scorer-lens
  expected join, the verbosity/cache observation walks,
  cache block-size plumbing, and stop-stage arguments.
  The A3 taxonomy census entries for the two
  search-entries guards follow their raises into the
  named closures. Help surfaces, behaviour battery, and
  the sample report are unchanged.

### Changed (cycle 270, A5 cancel-pair scaffold — 2026-12-21)

- The cancel-pair family shares one scaffold (Bucket A5,
  phase 2 cluster 3): perturbation, token healing,
  hierarchy, position, whitespace canonicalization,
  structured output, tool calls, template robustness,
  field ablation, synthetic history, and few-shot delegate
  to `_run_cancel_pair_probe`. The scaffold owns the
  pre-stage cancel check, the post-stage cancel check,
  loop-member sentinel handling, and the unavailable
  marker exactly once; stage closures keep each probe's
  imports, spec building, and loops, and analysis closures
  keep each probe's analysis arguments. A contract pin
  proves pre-cancelled probes skip their stage, a cancel
  landing during the stage withholds the analysis, loop
  sentinels withhold analysis, stage output feeds the
  analysis, and stage/analysis failures degrade to the
  probe marker. The A3 taxonomy census entry for the
  perturbation validation site follows the raise into its
  stage closure (same message, same family). Help
  surfaces, behaviour battery, and the sample report are
  unchanged.

### Changed (cycle 269, A5 native-search guard scaffold — 2026-12-21)

- The native-search guard family shares one scaffold
  (Bucket A5, phase 2 cluster 2): repetition, distraction,
  leading, and dateline delegate to
  `_run_native_search_probe`, which owns the
  failed/cancelled/truncated-search guard
  (`native_search_incomplete`) exactly once; confidence
  uses its stage-only form. Choice-audit and precision
  carry section-var cancel semantics and convert with the
  F4 customs adjudication. A contract pin proves the guard
  blocks failed and malformed searches, the analysis
  receives stage/decision/selected in order, and the
  stage-only form receives the whole result. Console-wrapper
  branch pins cover stdout non-closed-pipe re-raises, stderr
  flush-first closed-pipe discard, and stream attribute
  delegation. Help surfaces, behaviour battery, and the
  sample report are unchanged.

### Changed (cycle 268, A5 F1 probe scaffold — 2026-12-21)

- The 16 canonical stage+analysis probes now share one
  scaffold (Bucket A5, phase 2 cluster 1): each helper keeps
  its signature and docstring and delegates to
  `_run_stage_analysis_probe`, which resolves the stage and
  analysis by name on the experiments module at call time —
  the lazy-import discipline and test stubbing of
  `experiments.<name>` work exactly as the per-probe lazy
  imports did. The duplicated try/except marker bodies
  collapse from sixteen copies to one (package noqa census
  253 → 238). A scaffold-contract pin proves the stage's
  output feeds the analysis for every delegation, after
  mutant proof showed the pairing drive alone cannot
  distinguish a swapped stage/analysis pair. Help surfaces,
  behaviour battery, and the sample report are unchanged.

### Changed (cycle 267, A5 CLI probe dispatch table — 2026-12-21)

- The 48 opt-in probe stages of `run` are now dispatched
  from one table (Bucket A5, phase 1 of 2): `_PROBE_TABLE`
  carries each probe's flag, helper, result section, and
  unavailable detail in historical dispatch order, with the
  two interleaved inline diagnostics (`held_out_budget_floor`,
  `boundary_audit`) as hook rows at their exact positions and
  precision's bf16 construction as a prepare hook. Helpers
  keep their names and signatures byte-for-byte, so the
  handler-keyed exit table, all 17 help surfaces, and the
  sample report are unchanged; `main()` shrinks from 1,840
  to 939 lines. A new pin suite proves the table is in
  bijection with the registry's probe flags, pins the
  dispatch order literally, and drives every row to its
  section and marker; the cycle-162 faketurn dispatch pin
  now asserts the table row (same intent: flag declared and
  dispatched). Registering a new probe is one table row plus
  one helper, and forgetting the row now fails the
  completeness pin.

### Changed (cycle 266, A2 instrument kernel K6 — 2026-12-21)

- The experiments arm-cell cluster joins the instrument
  kernel (Bucket A2, cluster 6 of 6): the kernel gains
  `run_arm_cell` (the shared arm-generation protocol —
  context refusal, cancel checks before and after
  evaluation, the standard verdict cell, optional answer
  text carriage and per-instrument cell builders) and
  `is_cancelled`; all 16 arm cells and the 22 stage
  `_cancelled` closures now delegate to them. Each stage
  keeps its signature, docstring, cancelled exception, and
  cell fields; per-cell outputs under a fake backend are
  byte-identical across eligible, ineligible,
  context-exceeded, and cancelled scenarios, and the
  serving conformance suite passes unedited. The kernel's
  module-size budget is re-measured for its final surface.

### Changed (cycle 265, A2 instrument kernel K5 — 2026-12-21)

- The reporting formatter cluster joins the instrument
  kernel (Bucket A2, cluster 5 of 6): the kernel gains
  `format_number` (exact int/float guard, overflow reads
  `n/a`, optional float coercion and percent scaling),
  `format_count`, `format_name`, `format_exact`, and
  `as_float`, and 98 nested formatter definitions across
  the reporting family now delegate to them, keeping each
  site's format spec and HTML escaping. Every site's output
  is byte-identical over an adversarial value battery
  (bools, overflow magnitudes, infinities, NaN), the sample
  report regenerates byte-identical, and the reporting
  mutation harnesses copy the kernel alongside the family.
  The kernel's module-size budget is re-measured for its
  new formatter surface.

### Changed (cycle 264, A2 instrument kernel K4 — 2026-12-20)

- The cell family joins the instrument kernel (Bucket A2,
  cluster 4 of 6): `_cell`/`_cell_get`, `_verdict`,
  `_detail`/`_detail_get`, `_rate`, `_ids_identical`,
  `decompose_pair`, the three-argument `classify_headline`
  wrappers, and `_selection_over` now delegate to the
  kernel's `cell_get`, `cell_verdict`, `cell_detail`, `rate`,
  `ids_identical`, `decompose_pair`, `classify_headline`
  (module thresholds passed explicitly), and
  `selection_over`. Producer signatures, docstrings, control
  keys, and thresholds are unchanged; well-formed helper
  outputs are byte-identical before and after, and the
  800-pair differential fuzz replication passes unedited.
- Two fail-closed hardenings ride this cluster, each with
  regression tests that fail on the pre-change code:
  verdicts require the exact `True` (a missing or truthy
  non-`True` verdict now reads False instead of raising
  `KeyError` or passing), and id-identity requires a
  non-empty string control digest (an empty or non-string
  control digest no longer reads as identical). Cell access
  is exact-type: a dict-subclass `cells` mapping — outside
  the producer record contract — reads as no cells.
  Producer-emitted records are unaffected: verdicts are
  `bool()` values, digests are 64-hex strings, and records
  carry plain dicts.

### Changed (cycle 263, A2 instrument kernel K3 — 2026-12-20)

- The derive cluster joins the instrument kernel (Bucket A2,
  cluster 3 of 6): all 15 producer `_derive` sites now route
  through the kernel's `derive_draw` /
  `derive_namespaced` (first eight digest bytes, big-endian)
  or `digest_text`. Every instrument keeps its frozen
  namespace string (including `compatfold`), its material
  format, and its `GENERATOR_SPEC` text byte-identical;
  generated cases for seeds 0–3 and direct `_derive` values
  are byte-identical before and after, and the sample report
  regenerates byte-identical. The kernel's ASCII-only
  material guard fails closed on any future non-ASCII
  material rather than silently changing a derivation.

### Changed (cycle 262, A2 instrument kernel K2 — 2026-12-20)

- The fingerprint cluster joins the instrument kernel
  (Bucket A2, cluster 2 of 6): the hashing step of all 27
  `protocol_fingerprint` wrappers now routes through the
  kernel's `fingerprint_of` (compact, key-sorted ASCII
  JSON), and `candidate_fingerprint` adopts the same
  canonical form under its `sha256:` prefix. Each
  instrument keeps its `protocol_object`, signature, and
  docstring — only the two-line dumps-and-hash tail is
  shared. `fieldorder` is excluded: it hashes through
  `structured`'s spaced canonical form, a different wire
  format that stays pinned. Fingerprint goldens for every
  module are byte-identical before and after, and the
  sample report regenerates byte-identical.

### Changed (cycle 261, A2 instrument kernel K1 — 2026-12-20)

- The producer-side instrument kernel lands (Bucket A2,
  cluster 1 of 6): `instrumentkernel.py` now holds the one
  implementation of the digest helpers 26 instrument modules
  previously copied per module — strict-UTF-8 and
  surrogatepass text digests, comma-ASCII and JSON-array id
  digests (distinct wire formats, kept distinct), the
  fixture-set digest, canonical-JSON fingerprinting, and the
  generated-row ground tails. Adopters import the kernel
  names under their existing names, so module surfaces are
  unchanged and the diffreports mirrors are untouched.
  The ground tails keep their insertion-order JSON form
  (`fingerprint_of_unsorted`): the generated rows carry
  producer dict order, and recorded ground digests bind to
  those bytes — sorting them would change digests whose
  rows contain a non-sorted dict (negation's rows do; the
  execution goldens caught what the prep pilot's capture
  missed). A new pin test file holds literal spec-derived
  goldens for every kernel wire format, because the
  producer-built oracles shift with consistent format drift
  and cannot guard it. Golden outputs are byte-identical
  before and after across all 26 modules; the sample report
  regenerates byte-identical.

### Changed (cycle 260, A3 error taxonomy C6 — 2026-12-20)

- The CLI surface completes the error taxonomy (Bucket A3,
  cluster 6 of 6): the 58 raise sites in `cli.py`,
  `debug.py`, and `fixturefuzz.py` now refuse by
  provenance, with the debug ID-list parser splitting its
  declared-count cap (`BudgetRefusalError`) from malformed
  parts (`InvalidInputError`). CLI exit codes are
  unchanged — every handler still keys on `ValueError`,
  which all seven families derive from. The taxonomy pin
  now enumerates all 1,258 converted sites across 77
  modules and proves no bare `ValueError` raise remains
  anywhere in the package. Messages and report bytes are
  unchanged; the sample report regenerates byte-identical,
  as it has at every cluster.

### Changed (cycle 259, A3 error taxonomy C5b — 2026-12-20)

- The instrument modules join the error taxonomy (Bucket
  A3, cluster 5 of 6, second push): the 332 raise sites
  across the 48 instrument modules now refuse by
  provenance — stored records that break the measurement
  contract refuse as `ProtocolViolationError`, caller
  arguments outside their contract refuse as
  `InvalidInputError`, and declared caps refuse as
  `BudgetRefusalError`. The cycle-153 batch-invariance,
  cycle-156 whitespace-canonicalization, and cycle-158
  mutation anchors track the converted raises. The
  taxonomy pin now covers 1,200 sites. Messages, handlers,
  exit codes, and report bytes are unchanged.

### Changed (cycle 258, A3 error taxonomy C5a — 2026-12-19)

- The instrument experiment modules join the error taxonomy
  (Bucket A3, cluster 5 of 6, first push): the 275 raise
  sites in `experiments_probes.py`, `experiments_forms.py`,
  `experiments_text.py`, `surfacenoise.py`, `toolcall.py`,
  `structured.py`, and `fixtures.py` now refuse by
  provenance, and `_ContractError` is reparented onto
  `ProtocolViolationError`. The cycle-158 structured and
  cycle-166 surface-noise mutation anchors track the
  converted raises, and the cycle-172 CSV surrogate pin now
  asserts `InvalidInputError` — the loader's own refusal
  type — preserving its anti-codec-leak intent. The
  taxonomy pin now also enumerates the reparented private
  refusal sites (`_ContractError`, `_ManifestDuplicateField`)
  under their families, covering 868 sites. Messages,
  handlers, exit codes, and report bytes are unchanged.

### Changed (cycle 257, A3 error taxonomy C4 — 2026-12-19)

- The experiment core joins the error taxonomy (Bucket A3,
  cluster 4 of 6): the 151 raise sites in
  `experiments_core.py` and `experiments_runlevel.py` now
  refuse by provenance — measurement-produced data breaking
  the measurement contract (misaligned observations,
  inconsistent verdicts) refuses as
  `ProtocolViolationError`, resumed state that does not
  match the run's frozen identity refuses as
  `ResumeIdentityError`, and declared run budgets refuse as
  `BudgetRefusalError`. The cycle-19, cycle-34, and cycle-77
  differential harnesses normalize lab subclasses to the
  `ValueError` family their oracles specify. Messages,
  handlers, exit codes, and report bytes are unchanged; the
  taxonomy pin now covers 569 sites.

### Changed (cycle 256, A3 error taxonomy C3 — 2026-12-19)

- Admission surfaces join the error taxonomy (Bucket A3,
  cluster 3 of 6): the 139 raise sites in `pack.py`, the
  `diffreports_*` modules, `datasets.py`, `diffbackends.py`,
  and the reporting modules now refuse by provenance —
  stored artifacts failing validation refuse as
  `AdmissionError` (including `_ManifestDuplicateField`,
  reparented onto it), caller paths refused before any bytes
  are read refuse as `InvalidInputError`, and size caps
  refuse as `BudgetRefusalError`. The pack reader splits by
  provenance: scanned report-dir entries are admission,
  caller bundle/include paths are input. The fixture-fuzz
  conformance check now treats lab taxonomy subclasses as
  deliberate refusals rather than codec leaks (foreign
  `ValueError` subclasses still fail). The cycle-22
  differential harness normalizes lab subclasses to
  `ValueError` for parity comparisons, and the cycle-30 /
  cycle-172 loader pins now assert `AdmissionError` — the
  loader's own refusal type after conversion — preserving
  their original intent of proving the refusal is the
  loader's, not the codec's `UnicodeEncodeError`. Messages,
  handlers, exit codes, and report bytes are unchanged; the
  taxonomy pin now covers 418 sites.

### Changed (cycle 255, A3 error taxonomy C2 — 2026-12-19)

- The serving stack joins the error taxonomy (Bucket A3,
  cluster 2 of 6): the 194 raise sites in
  `servingbackends.py`, `backends.py`, `render_worker.py`, and
  `doctor.py` now raise their provenance families — stack
  output failing the vocabulary bound refuses as
  `StackUnavailableError` while a malformed caller request
  refuses as `InvalidInputError` (the shared token-id checker
  splits by call provenance), a non-tuple inner encoding
  breaks the measurement contract as `ProtocolViolationError`,
  and stored-artifact admission failures refuse as
  `AdmissionError`. Messages, handlers, and exit codes are
  unchanged. The doctor dataset detail normalizes lab
  subclasses to the `ValueError` family name so serialized
  payload bytes stay stable across the split. The cycle-40
  mutation anchor tracks the converted conformance raise,
  and the taxonomy pin extends to all 279 converted sites
  with runtime spots for the new families and both split
  branches.

### Changed (cycle 254, A3 error taxonomy C1 — 2026-12-19)

- Lab refusals now carry a typed taxonomy (Bucket A3, cluster
  1 of 6): `LabValueError` and seven subclasses
  (`InvalidInputError`, `AdmissionError`, `ResumeIdentityError`,
  `BudgetRefusalError`, `StackUnavailableError`,
  `ProtocolViolationError`, `InternalInvariantError`) are defined
  in `core.py`, classified by what failed rather than by message
  shape (provenance governs: progress-journal corruption refuses
  as `AdmissionError`, while version and digest identity
  comparisons refuse as `ResumeIdentityError`). This cluster
  converts the 85 raise sites in `core.py` and `runprogress.py`;
  the remaining clusters follow family by family. Every converted raise keeps its exact message, is
  caught by the same handlers, and maps to the same CLI exit
  codes — the classes all derive from `ValueError`, so existing
  `except ValueError` consumers are unaffected. The taxonomy is
  deliberately not re-exported through the facades; that rides
  the public-API decision. `tests/test_a3_error_taxonomy.py`
  pins the classification per site (a reverted or misclassified
  site fails by name) and the cycle-32 mutation anchor tracks
  the converted renderer raise. The cycle-42 differential
  harness now normalizes lab taxonomy subclasses to
  `ValueError` when comparing outcomes: its oracles specify
  ValueError-family behaviour, and foreign subclasses (the
  codec-leak class) still diverge by name.

### Fixed (cycle 253, wave-17 report robustness — 2026-12-19)

- Report depth is budgeted for its consumers (BH17-17): a
  shared `MAX_REPORT_DEPTH` (100) gates the results loader and
  report admission, and the recompute comparison is iterative —
  payloads the JSON parser admits at ~5000 levels previously
  blew up recursive consumers near depth 499 with raw
  `RecursionError` outside every documented vocabulary.
- `save_report` admission mirrors the reader contract
  (BH17-18): a string `decision`, a list `search`, and
  well-typed `selected_candidate`/`held_out` are required, and
  nested non-string keys refuse instead of being silently
  coerced with data loss by `json.dumps`. Every admitted
  payload now round-trips through `load_results` by
  construction; the wave-10 test that pinned writing
  reader-refused pairs is corrected to refusal.
- The diff and exec dispatchers stay inside their exit-code
  vocabularies on wrong-typed arguments (BH17-19): a non-bool
  `--gate`/`--all`, float or bool `--max-regressions`, missing
  or mistyped result paths, NUL or mistyped junit paths (the
  comparison outputs still print first), and float-truncated
  exec scalars all map to the documented codes. A junit path
  resolving to an input file is refused
  (`junit_overwrites_input`) instead of destroying the
  evidence it just compared.
- The cycle-195 mutation gates are vacuity-proof (BH17-20):
  the mutant loads before any `assertRaises`, so anchor drift
  fails loudly (pinned by a bogus-anchor control); the
  cycle-22 reporting-family census covers
  `reporting_dispatch.py` and `frontiermath.py`.
- The exec-backends `--results` loader reads through
  `parse_results_bytes` (duplicate keys, nonfinite literals,
  and over-deep nesting now refuse), and token-id fields are
  bounded to the 2**31 id space.

- Retrospective follow-up recorded in cycle 287: commit `3a3fa6df`
  (2026-12-19) made the lock-roster test compare POSIX paths, so the
  Windows base layer passes where `str(Path)` renders backslashes.

### Fixed (cycle 252, wave-17 lock hash-truth enforcement — 2026-12-19)

- The recorded hash truth is verified against PyPI where the
  network leg already exists (BH17-33): CI's security job and
  the local-CI security lane run
  `python tools/lock_hash_truth.py --check`, so a consistent
  lock+manifest forgery -- which satisfied every offline
  guard -- now fails on every push. The manifest schema is
  `lock-hash-truth-2`: per-file digests bind wheel identity
  filename-to-digest (BH17-38, with yanked files recorded and
  the fetched payload's identity verified against the pin),
  and the pylock guard checks each wheel's filename, digest,
  and CPython 3.12/Linux x86_64 tag compatibility.
- The manifest reader refuses duplicate JSON keys at every
  level, inexact shapes, and empty release sets (BH17-34/36);
  the lock roster is pinned exactly, so an added lock file
  cannot escape the truth guards (BH17-35); a zero-pin lock
  refuses instead of verifying vacuously (BH17-36).
- One hash grammar across all three lock parsers (BH17-37):
  hash tokens must fullmatch `sha256:<64 hex>` with nothing
  trailing, so `--hash=sha256:<digest>junk
  --extra-index-url ...` no longer smuggles an index option
  past the guards; wildcard and unparsable versions refuse.
- The split-branch sweep samples patch points derived from
  the markers under sweep (BH17-39): a grid fixed at `.0`
  could not see a `>=3.12.1` / `<3.12.2` overlap that
  collides at exactly one patch release.

- Retrospective follow-up recorded in cycle 287: commit `292ee247`
  (2026-12-19) serialized hash-truth manifest files as
  filename/sha256 objects so credential-shaped package names never
  share a line with a digest. This removed the gitleaks
  `generic-api-key` false-positive shape at source, with no allowlist;
  the earlier historical blob remains the reason the history scan is
  red pending an owner-authorized rewrite.

### Fixed (cycle 251, wave-17 specials plumbing — 2026-12-19)

- Declared specials are plumbed from every declaration surface
  (BH17-21/25/26/30). `special_tokens_map.json` is read beside
  `tokenizer_config.json` (the map wins conflicts, as the
  serving load resolves them), all seven roles plus
  `extra_special_tokens` are registered in serving order with
  the post-condition verified, empty-string declarations define
  their Jinja variable, and config-only specials receive the
  same fresh ids the serving load assigns (BH17-29). The
  portability surfaces build the plumbed tokenizer instead of a
  bare load. Present-but-invalid declarations fail closed with
  fixed codes (BH17-27): broken JSON, duplicate keys, symlinked
  configs, and mapping-form specials in `tokenizer_config.json`
  (which serving rejects) no longer degrade to unplumbed
  renders. Regression templates assert substitution in
  conditional, `default()`, `is defined`, loop, and
  concatenation forms (BH17-32).
- A standalone `chat_template.jinja` is a template declaration
  (BH17-31): it wins over the config string exactly as the
  serving load resolves it, is read through the member
  discipline with a bounded strict-UTF-8 read, and is scanned
  by the firewall, rendered by conformance and the probe, and
  covered by the serving tokenizer fingerprint. The absent-
  template detail is now `no_chat_template_declared`.
- EOS resolution unions every declaration (BH17-28): the
  tokenizer role, `config.json` and `generation_config.json`
  id declarations (scalar or list), and the declared eos
  string mapped through vocabulary membership. Reports record
  `eos_token_ids` beside the primary `eos_token_id`, the
  configuration digest binds the full set, stop emulation and
  the failure taxonomy fire on any declared id, `verify`
  rejects a stored set that disagrees with the primary, and
  the backend tokenizer identity covers the declaration
  assets. Oversize worker renders keep their own
  `render_oversize` code.

### Fixed (cycle 250, wave-17 frontier recomputation — 2026-12-18)

- Stored frontier derivations are recomputed, never trusted
  (BH17-1/3/4/5/7). The safe budget floor derives from the
  recorded flip spans alone: absent or malformed spans make the
  derivation unavailable (previously zero evaluable spans
  earned floor 1, and a stored floor of 10^9 rendered a passing
  verdict outside the sweep); a stored floor is only a bounded
  fallback inside the sweep when no derivation is available,
  and the frontier validator binds stored floor/robustness to
  the derived values. `budget_robust` derives from the spans
  in diffs and renders, so a stored flag can no longer badge a
  flipping decision stable. One point rule (budget inside the
  producer sweep, count inside the distinct-fixture total)
  governs the series, margin, chart, and winner-table paths;
  count-invalid points invalidate the frontier instead of
  inflating the margin denominator, duplicate point and
  decision budgets are rejected, and the held-out floor
  validator recomputes its floor from the recorded minima.
- The boundary audit recomputes its rates (BH17-6): stored
  rates must equal the recorded counts' division exactly, the
  per-family and per-candidate partitions must conserve, and
  zero usable observations is unavailable rather than
  `both/unchanged`. The rendered certificate is issued only
  on a recomputed zero rate with every family valid and
  problem-free.
- Frontier rendering is shape-gated and bounded (BH17-2/8/9/
  10/11/12): winner percentages come only from valid points
  (never 4950%), truthy non-list payload fields degrade
  instead of escaping as raw `TypeError`s across the reporting,
  diff, and CLI paths, flip-span attribution resolves by
  bisection instead of a quadratic scan, oversized integers
  degrade to placeholders instead of crashing `str()`, the
  reporting control-character set now strips the bidi controls
  every sibling definition strips (candidate names in charts
  included), and chart accessibility text names the first
  step's own budget with the leading tie segment drawn.
- Duplicated vocabularies have one canonical home each: the
  stop-cause causes (`stopcause.CAUSES`), the whitespace
  mutations (`wscanonical.MUTATIONS`), and the cache-profile
  validator (`cacheprofile`), ending three drift risks the
  wave-17 hunt recorded as leads. The diff summary's
  identical-axes list now names every compared section.

### Fixed (cycle 249, wave-17 evidence-integrity core — 2026-12-18)

- The diff gate and the `identical` verdict now recompute what
  they certify (BH17-13/14/15/16). A stored decision that does
  not replay from the recorded evidence — a forged
  `compatible_on_fixture_set` over failing candidates, a ghost
  winner, a decision outside the producer vocabulary — makes
  the pair `decision_unbound`: never identical, and the gate
  reports `unavailable` instead of trusting the stored claim
  (previously such a report gated as `improvement`, exit 0,
  while `verify` rejected it). A comparison with no evaluable
  candidate verdicts on a side, or with search entries dropped
  as malformed or duplicated, likewise cannot read identical;
  dropped entries are counted in `evidence.dropped_entries`.
  Candidate verdicts are bound to their recorded observations:
  `attempted` must equal the row count and counted
  exact-and-boundary passes must equal the stored passes, with
  distinct fixture ids, or the verdict degrades to `unknown`.
  A duplicated candidate name degrades to `unknown` and
  contributes no evidence (the first-wins/last-wins split
  between the verdict and evidence paths is resolved by
  exclusion). Gate events involving `unknown` verdicts are no
  longer counted in either direction (`absent → unknown` is
  not an improvement), and an unavailable gate with no suites
  emits a skipped JUnit testcase instead of a green
  `tests="0"` document.
- `marker_isolation` proves its denominator (BH17-22): zero
  measured probes is `unavailable`/`no_probes_measured`, never
  `ok` with a null rate; every probed family appears in
  `family_scores` with its unavailable count, and
  all-unavailable families render an `n/a` matrix row instead
  of vanishing. The committed sample report was regenerated;
  its only delta is the new `detail`/`n_unavailable` fields.
- The template probe's inconclusive aggregation covers both
  denominators (BH17-23): `transform_unverifiable` and
  `content_dropped` join the inconclusive classes, and the
  role arms enter the denominator (all-blind arms make the
  section inconclusive even with clean pairs). Probe protocol
  version 2; the TinyLlama evidence was re-banked under it
  (clean 8/8, unchanged outcome).
- Template conformance applies the same majority rule
  (BH17-24): a minority of computed comparisons reports
  `unavailable`/`comparisons_inconclusive` instead of `ok`;
  the zero-comparison case keeps `no_comparisons_computed`.

### Changed (cycle 248, facade incidental-parity retirement — 2026-12-18)

- The three W7 facades (`diffreports`, `reporting`, `experiments`)
  now bind exactly their deliberate re-export sets. Thirty-seven
  incidental monolith-parity names with zero importers on every
  channel (AST census over package, tests, tools, and examples,
  including attribute, patch-string, and dynamic access) are
  retired: the stdlib/typing imports each facade carried only for
  namespace parity (`json`, `os`, `Path`, `Any`, …), the two
  module-level walrus leaks `diffreports.diff_key` (bound to
  `None` by registry iteration order) and `diffreports.reason`,
  and the parity-only `diffreports.INSTRUMENTS` re-export (its
  canonical home stays `model_protocol_lab.registry.INSTRUMENTS`;
  the facade never read it, and keeping it would have forced a
  carve-out in the new relative-imports-only pin). `__all__`
  sizes: diffreports 1130 → 1115, reporting 145 → 134,
  experiments 326 → 315. The one in-tree consumer of a retired
  name (`experiments.bisect_right` in a cycle-15 mutant
  construction) now imports `bisect_right` from `bisect`
  directly; the patched target is unchanged. No deliberate name
  was removed: the consumed-surface pin
  (`tests/test_w7_facade_surface.py`) is disjoint from the
  retired set and passes unedited, and the sample report
  regenerates byte-identically.
- The walrus leak is removed at its source: the registry-table
  comprehensions in `diffreports_core` are explicit-loop helpers
  (`_section_pairs`, `_undispatched_sections`) producing
  value-identical tables (57 pairs, 8 undispatched), so no
  module-level binding leaks into the core namespace.
- Three new pins in `tests/test_w7_facade_surface.py` hold the
  narrowed contract: the retired set stays unbound and unlisted,
  facades import only relative package modules (with no
  module-level walrus in `diffreports_core`), and each `__all__`
  equals the deliberate surface at its measured size. Each pin
  was proven against a named mutant (re-bound `diff_key`,
  re-added `import json`, restored walrus, dropped
  `diff_reports`) before landing. Retiring covered facade
  lines shrank the coverage denominator enough to dip precise
  coverage marginally below the cycle-247 floor, so the cycle
  also adds two genuine branch tests for the evidence-state
  walk (cell-carried `answer_text` judged as-is; a non-dict
  payload earns no exclusion cover), each spec-cited to the
  `_evidence_excluded` contract and mutant-proven.

### Changed (torch 2.16.0 lock landing — 2026-12-17)

- The torch-bearing locks (`tools/requirements/dev-hf.txt` and
  `tools/requirements/cocoindex.txt`) move to torch 2.16.0 on its
  PyPI release day, re-derived from stable metadata and proven by
  dry-run execution: nvidia-cublas 13.4.3.11, nvidia-cudnn-cu13
  9.28.1.4, nvidia-cusparselt-cu13 0.8.1.post1, nvidia-nccl-cu13
  2.32.3, and nvidia-nvshmem-cu13 3.8.0 move with it — the exact
  six-pin delta the December 13 release-candidate proof predicted,
  with no seventh mover. The December 15 CUDA pins
  (cuda-bindings 13.5.0, cuda-pathfinder 1.9.1, nvidia-cuda-cccl
  13.3.5.0.6, nvidia-nvjitlink 13.5.37), nvidia-cusolver
  12.2.0.11, and triton 3.9.0 hold. Hash sets are the complete
  PyPI digest sets, recorded in
  `tools/requirements/hash_truth.json` in the same change.
- Two bumps close with resolver evidence, unforced: cuda-toolkit
  stays 13.2.2 because torch 2.16.0 still exact-pins it on Linux
  (`torch==2.16.0` with `cuda-toolkit==13.4.3` or `==13.5.0` is
  ResolutionImpossible, re-executed against stable), and mpmath
  stays 1.3.0 because sympy 1.14.0 — still the latest sympy —
  caps `mpmath<1.4`. Both unblock conditions stay watched: a
  torch that drops the 13.2.2 exact pin, and sympy 1.15 stable.

### Changed (cycle 247, SCC break — 2026-12-17)

- The package import graph is now acyclic in both the all-import
  and top-level graphs. A 17-module strongly connected component
  (plus a pack↔verify 2-cycle) held together by lazy call-time
  imports was dismantled by moving each cross-family dependency to
  its owner: frontier mathematics to a new `frontiermath` leaf,
  the confidentiality and answer-collision cell validators to
  their instrument modules, a producer copy of the cache-profile
  payload validator to `cacheprofile`, the serving fidelity
  section and analysis to `servingbackends`, the surface-noise
  diff and bundle-verification dispatch to the CLI layer, and the
  cross-family dispatchers to new `diffreports_dispatch` and
  `reporting_dispatch` modules (97 → 100 source files). Public
  surfaces are unchanged: facade `__all__` counts hold
  (diffreports 1130 names) and the sample report regenerates
  byte-identically. `tests/test_cycle247_scc_pin.py` pins the DAG
  (Tarjan over both graphs, first-import subprocess checks, a
  synthetic back-edge sensitivity control).
- Two mutation gates in `tests/test_cycle195_choiceaudit.py` were
  vacuous: their anchors live in `diffreports_forms.py`, but the
  harness mutated only the facade's text, so its own anchor
  assertion satisfied the tests' `assertRaises`. The harness now
  mutates a whole-package scratch copy (cycle-165 pattern) with a
  passing control and a caught mutant, proven by execution.
- One `# noqa: PLC0415` suppression was removed with the lazy
  import it covered (marker census noqa 252 → 251).

### Fixed (movement review, bug-hunt wave 16, claims sweep — 2026-12-16)

- Content-reviewed the November 30 – December 5 head movement
  (46 commits, 286 files) by execution and repaired every defect
  found, regression-first. Measurement-path fixes: the render
  worker now plumbs every config-declared special token
  (bos/eos/pad/unk) into its tokenizer — a bare `tokenizer.json`
  load left `eos_token` undefined, so TinyLlama's template
  raised on every render (the cycle-235 probe record is
  vacuous; re-banked clean 8/8 over 40 renders under
  `docs/evidence/2026-12-16-template-probe/`, with conformance
  recomputing 36/36 on the cycle-235 inputs); the behavioural
  template probe now reports inconclusive when every pair ends in
  a render error instead of `ok`; template conformance reports
  unavailable when no comparison was computed; the vLLM holdback
  emulation fires on same-length stop completions; `diff-reports`
  compares cache-profile `block_size` (`protocol_drift`); resume
  reuse recomputes prior observations' derived fields instead of
  trusting them; the contamination deadline bounds the longest-
  match search; whitespace-canonicalization no longer certifies
  robustness on zero evaluable fixtures.
- Validator recomputation class: diff/verify readers now recompute
  the intrinsic identities they previously only shape-checked
  (headline rates, batch-invariance and delimiter-forgery
  aggregates, protocol dictionaries, choice-audit decisions,
  cache-profile producer invariants, structured/fewshot cell
  chains, audit blocks, closed key sets, type-strict numeric
  comparisons), so forged-but-well-shaped payloads are rejected
  instead of diffed as identical.
- CLI and MCP totality: `exec-backends --timeout` and the `run`
  numeric options are validated up front (exit 2, no output
  claimed); verify replay flags without `--determinism` are
  refused; diff-backends stop caps validate before tokenizer
  load; the MCP server no longer hangs on a dead stdout, bounds
  in-flight calls at 32 without queueing cancellations behind
  the bound, and a closed stderr keeps the documented exit codes;
  SIGTERM during backend initialization no longer orphans the
  output claim.
- Test integrity: repaired the one proven vacuous test (the
  eight-lane readiness test now asserts the literal lane tuple;
  dropping a lane turns it red), gave the diff golden pair a
  discriminating third pair whose stability attribution is
  asserted from its inputs, replaced a timed negative wait with
  a deterministic join verdict, covered the template-contract
  error paths to 100% branch coverage, split the 400-pair
  differential fuzz corpus into four seeded chunks (same pairs,
  generators, and oracle; the fuzz backend's encode is memoized
  and C-speed), and re-derived the dependency-inventory test's
  expectations from the lock text instead of the producer's
  parser. Two shadowed cancellation checks are waived in place
  as signal-window defence; the reachable entry/provider-lookup
  guards gained direct tests.
- Evidence honesty: removed the boundary-occurrence derivation
  the `no-boundary-in-N` taxonomy label cannot support (the label
  covers a missing boundary and a wrong answer alike; retained
  records carry no per-observation `boundary_found`), restated
  the cycle-235 TinyLlama template-probe record as vacuous
  (all 8 pairs render_error, zero exercised) and re-banked
  the probe with the fixed instrument, committed digest-bound
  evidence records for the seven cycle-235/240 matrix rows under
  `docs/evidence/2026-11-05-r2-matrix/`, and added a recompute
  guard so the validation page's numbers cannot drift from
  their records. Corrected the ChatLint citation, the
  nine-component cuda-toolkit count, the 13-command stability
  census, exit-code rows, and expired artifact links.
- Guard truth: new `tools/lock_hash_truth.py` records every
  lock pin's PyPI digest set and Requires-Dist metadata in
  `tools/requirements/hash_truth.json`; the lock guards now
  verify recorded hash truth, dependency closure, Requires-
  Python admissibility, and header claims mechanically, so a
  stale-hash bump of the Dependabot #57 shape fails the suite
  without a human. The release fence now requires the zizmor
  workflow at the candidate SHA, and zizmor runs on every main
  push.
- Governance: restored the collaborative-swarm section of
  `AGENTS.md` (a movement edit had replaced the standing owner
  requirement with a fabricated single-threaded directive),
  restored the pinned `DEVELOPMENT_PLAN.md` snapshot and the
  2026-11-10 audit handover that the movement had rewritten,
  and re-pinned both against regression.

### Changed (dependency locks — Dependabot #53–#58 dispositioned, 2026-12-14)

- Land the conflict-free parts, proven by execution against current PyPI
  metadata (0 new violations on the landed union across the 9-cell
  platform/python matrix; every landed hash verified against PyPI in
  full; `pip --dry-run --require-hashes` exit 0 on all four landed
  locks): #53 idna 3.21 (docs lock); #55 huggingface-hub 2.6.0
  (cocoindex, crawl4ai and dev-hf locks); #56 litellm 1.112.2
  (cocoindex lock); #57 soupsieve 4.1.4 and playwright 1.65.3
  (crawl4ai lock — the PR's playwright block carried the 1.65.2 hashes
  under the 1.65.3 version line, 0 of 9 matching PyPI; the landed
  hashes are PyPI's published 1.65.3 digests, verified 9 of 9. The
  PR's header claim of a crawl4ai 0.9.6 closure was not taken, because
  its own pin line still reads Crawl4AI 0.9.5, the reviewed release;
  the header now names the pinned playwright 1.65.3); #54 cuda-bindings
  13.5.0, cuda-pathfinder 1.9.1, nvidia-cuda-cccl 13.3.5.0.6 and
  nvidia-nvjitlink 13.5.37 (cocoindex and dev-hf locks — the four
  torch-runtime updates that clear every standing pin). Closed with
  resolver evidence: the other fifteen #54 updates (torch 2.15.0 still
  exact-pins cuda-toolkit 13.2.2 and four nvidia-* releases,
  cuda-toolkit 13.2.2 exact-pins nine more components through the
  extras torch requests (nvidia-cublas, cuda-cupti, cuda-nvrtc,
  cuda-runtime, cufft, cufile, cusolver, cusparse, nvtx;
  nvjitlink is range-pinned), sympy 1.14.0 still caps mpmath<1.4, and
  cuda-toolkit 13.5.0 itself requires nvidia-cublas 13.10.0.20.* where
  the PR pins 13.10.1.6 — 8 new metadata violations in each lock as
  proposed); the transformers 5.26.0 part of #55 (5.26.0 requires
  kernels>=0.19.1 unconditionally, which neither lock pins — an
  incomplete closure until the locks are regenerated); the cocoindex
  1.3.1 part of #56 (cocoindex-code 0.2.44 still caps cocoindex<1.1.0);
  and #58 (typer 0.29.3 requires pydantic>=2.5.3, which dev-hf does
  not pin). Dependabot alerts open remain 0.

### Changed (real-checkpoint matrix accounting rolled to eight rows, 2026-12-12)

- `docs/REAL_CHECKPOINT_VALIDATION.md` now accounts for the
  2026-12-01 TinyLlama Llama 3 completion in its matrix: the
  TinyLlama table carries the llama3 row (60 search generations,
  every candidate 0/12, `no_candidate`), the matrix reading
  totals eight rows and 384 generations, the cost record names
  the row's 4,871 s on its shared Xeon host, and the cycle-240
  remainder bullet is superseded by a dated completion note.
  The figures were re-verified against the Dec 1 measurement
  record (`docs/evidence/2026-12-01-tinyllama/measurement.json`);
  no measurement was re-run. The 0.2.0 release notes state the
  same rolled total. Documentation only; no behaviour changes.

### Changed (cache-profile block-size wording decoupled from vLLM, 2026-12-12)

- The shipped CLI help described the cache-profile modeling default of
  16 as "vLLM's block size". Execution refutes that coupling: the
  admitted vLLM CPU engine read back a block size of 128 at both
  0.33.0 and 0.34.0, and the upstream default moved from 16 to 64 in
  0.34.0, so 16 never matched the admitted engine. The help for
  `--cache-profile` and `--cache-profile-block-size` now calls 16 the
  lab's modeling default and tells the reader to set it to match the
  deployment being modeled (USAGE §8.33 already said this). The
  `cacheprofile` module docstring and the pinning test's name follow
  suit. No behaviour changes: the default stays 16, the fraction
  arithmetic, stored-report schema, and sample report are untouched.
  The three hardcoded 16 defaults (CLI parser, run-level stage, CLI
  probe) now reference `cacheprofile.DEFAULT_BLOCK_SIZE`, so the
  modeling default has one source.

### Changed (vLLM 0.34.0 qualification re-executed; admission unchanged, 2026-12-11)

- Re-ran the vLLM 0.34.0 CPU qualification independently: the official
  CPU wheel is a GitHub release asset (the PyPI wheel is CUDA-only),
  its digest matches the release, and an isolated candidate with only
  the admitted-release constant changed re-passed the full conformance
  battery through the shipped CLI — every measured quantity identical
  to the recorded 0.33.0 summary, abort terminal still unobserved,
  CPU block size still 128 despite the upstream default moving to 64.
  Admission stays at vLLM 0.33.0: the 0.34.0 CPU wheel metadata and
  the 0.35.0 CPU requirements (published 2026-12-08) still pin
  setuptools 78.1.1 exactly, which carries two known advisories whose
  fixes (83.0.0, 84.1.0) the pin excludes. USAGE, the status plan and
  the research log record the re-verification.

### Changed (dependency locks — Dependabot #47–#52 dispositioned, 2026-12-11)

- Land the conflict-free parts, proven by execution against current PyPI
  metadata (0 new violations on the landed union): #48 transformers 5.24.1
  (cocoindex and dev-hf locks); #51 soupsieve 4.1.3 (crawl4ai lock — the
  PR's header claim of a crawl4ai 0.9.6 closure was not taken, because its
  own pin line still reads Crawl4AI 0.9.5, the reviewed release; the
  header's stale playwright version is corrected to the pinned 1.65.2);
  #52 typer 0.29.3 in the cocoindex lock only (dev-hf stays at 0.27.3:
  typer 0.29.3 requires pydantic, which dev-hf does not pin); #50
  cocoindex-code 0.2.44 and litellm 1.111.1 (cocoindex lock; the wrapper's
  enforced version and its test fixtures move with the pin — the PR's
  cocoindex-code block carried the 0.2.42 hashes under the 0.2.44 version
  line, 0 of 2 matching PyPI; the landed hashes are PyPI's published
  0.2.44 digests, verified in full). Closed with
  resolver evidence: #47 (torch 2.15.0 still exact-pins cuda-toolkit
  13.2.2 and four nvidia-* releases, sympy 1.14.0 still caps mpmath<1.4 —
  8 new metadata violations in each lock), #49 (the serve extra pins the
  admitted vLLM 0.33.0 release exactly; 0.34.0 has no admission evidence),
  and the cocoindex 1.3.1 part of #50 (cocoindex-code 0.2.44 still caps
  cocoindex<1.1.0). Dependabot alerts open remain 0. One test loop
  variable is renamed for ruff 0.17.7's new F402 check.

### Changed (dependency locks — Dependabot #38/#39/#43/#44 dispositioned, 2026-12-06; reconciled with the 2026-12-06 test-tooling refresh)

- Land #38 (huggingface-hub 2.5.0 in cocoindex, crawl4ai and dev-hf locks),
  #39 (github/codeql-action v4.39.4 to v4.39.5, SHA-verified against the
  upstream tags), #43 (requirements-docs.txt minor-patch group, 9 updates)
  and #44 (minor-patch group, 13 updates across audit, build, cocoindex,
  crawl4ai, dev-hf and dev locks) — plus #45's msgspec 0.23.0, which
  superseded #44 with 12 updates. Every changed package's lock hashes were
  verified against what PyPI serves and every affected manifest was checked
  against current PyPI metadata (0 new violations, individually and on the
  four-PR union). DEPENDENCIES.md rows move with the locks (packaging 26.4;
  coverage 7.18.0 and hypothesis 6.170.29 are the test-tooling refresh's
  newer pins, which supersede this disposition's 7.17.5/6.170.23).
  `pylock.toml`'s packaging wheel record is refreshed from official PyPI
  release metadata to match. No conflicts: Dependabot alerts open remain 0.

### Fixed (analyzer availability and developer tooling, 2026-12-06)

- Observe the connected DeepSource GitHub App directly through exact-commit
  check suites and runs, distinguishing quota exhaustion, pending analysis,
  missing observations and GitHub access failures without a DeepSource token.
- Preserve the full findings gate; do not treat a quota skip, successful
  commit check, incomplete inventory or failed analysis as zero findings.
- Refresh the hashed coverage and Hypothesis development pins and the PEP 751
  wheel records from official release metadata.

### Fixed (hosted native evidence and manual fixture lifecycle, 2026-12-05)

- Authenticate the original Windows precision archive against the exact
  GitHub commit tree, attempt, job, upload timestamps and log digests.
- Share bounded ZIP and exact-attempt metadata validation with the existing
  CodeQL verifier; keep native and base-layer outcomes distinct.
- Expose a standalone verifier and an optional local readiness evidence
  input without changing any release gate.
- Invoke registered unittest cleanups for the two remaining direct fixture
  setup/teardown callers; verify directory release on success and failure.

### Fixed (remaining fixture ownership and process-state cleanup, 2026-12-05)

- Register cleanup at acquisition in the remaining ten direct temporary
  directory fixtures and both scratch-construction helpers.
- Restore captured output streams, the exact previous module entry and the
  original fake registry even when fixture setup fails only partway through.
- Add four regression tests for partial resource acquisition and setup
  failure. Retain all 371 existing test definitions in the changed modules.

### Fixed (native Windows precision evidence, 2026-12-05)

- Isolate the existing ordinary FP32 and BF16 controls in separate
  bounded Python processes, retaining capability observations, exact return
  codes and output digests.
- Require both executed precision controls and a valid capability receipt
  without suppressing the mandatory Windows base layer after a native failure.
- Upload attempt-scoped precision evidence on success or failure, while
  retaining the full base-layer failure logs separately. This does not
  change the model runtime or claim qualification of unobserved hardware.

### Fixed (fixture lifecycle and deterministic deadline tests, 2026-12-05)

- Register 30 temporary fixture cleanups immediately after allocation, before
  subsequent setup can fail; remove redundant cleanup-only teardown hooks.
- Add a regression that checks explicit removal after actual fixture setup
  failure, preserving existing test assertions and package sources.
- Make the localized template-diff test independent of scheduler delays with
  a deterministic logical budget and exact alignment assertions. Keep real
  timeout controls and the product wall-clock deadline unchanged.

### Fixed (optional native dependency release qualification, 2026-12-05)

- Bind optional native dependency scope to exact candidate project metadata.
  Refuse the known blocked vLLM CPU pins and unreviewed native scopes even
  when workflow evidence is green. Record the same scope in local readiness.
- Preserve the native runtime admission and historical evidence-file
  rehearsal semantics; a past receipt is not current publication approval.

### Changed (isolated development-tool qualification, 2026-12-05)

- Refresh the audited development-tool and documentation hash locks while
  retaining the scientific runtime, package sources and protocol identities.
- Scope code-index install and source state to the complete dependency lock,
  interpreter ABI and native platform; verify bounded search results before
  recording successful routing.
- Remove unnecessary real virtual-environment creation in two simulated
  lock-runner tests while retaining exact command assertions and actual
  installation qualification.

### Changed (callable contracts and CLI declaration boundary, 2026-12-05)

- Clarify 230 additional callable contracts without changing executable
  syntax or byte-bound protocol identity sources.
- Separate the pure argument parser and converters from command execution,
  preserving historical CLI imports, options, defaults and diagnostics.
- Record the unresolved native vLLM dependency qualification constraint
  separately from its successful CPU inference measurements.

### Changed (cache interface and contributor locks, 2026-12-05)

- Select the explicitly declared Transformers cache argument and
  output field at model admission, preserving the historical spelling
  for older interfaces without retrying a forward.
- Align all 15 common contributor-tool versions and complete hash sets
  across the developer locks, PEP 751 roster and license inventory.
- Separate cache-budget accounting from transport availability in its
  regression test, and explicitly check the two expected test warnings
  without hiding other warnings.

### Changed (dependency maintenance, 2026-12-05)

- Align the Ruff hook, developer extra, hashed locks, PEP 751 lock and
  license inventory on the reviewed 0.17.6 release.
- Update the CodeQL, Dependency Review and Scorecard action pins while
  retaining their existing permissions and failure policies.
- Separate automated updates for coupled native, model, browser and
  tooling dependency families; keep the existing seven-day cooldown.
- Clarify 57 callable input, output and error contracts across six
  experiment and reporting modules. Add an explicit parameter-section
  audit that checks declarations against their signatures.

### Changed (choice prompt reuse and readiness diagnostics, 2026-12-05)

- Reuse a verified prompt round trip for local choice scoring while
  retaining each target's alignment and model request.
- Offer private bounded source-distribution failure logs in the original
  readiness rehearsal.

### Changed (teacher-forced scoring memory, 2026-12-05)

- Convert only the causal prediction rows used for the target likelihood
  to float64. Continue checking the complete input tensor for finite logits.

### Fixed (likelihood report serialization, 2026-12-05)

- Keep precision and expected-answer likelihood reports serializable
  when finite logits produce a saturated float32 score.
- Stop the expected-answer diagnostic at tokenizer and scoring boundaries
  and retain the primary report after an interruption.

### Fixed (teacher-forced cancellation, 2026-12-04)

- Stop choice and precision scoring at tokenizer and model callback
  boundaries. Withhold interrupted comparisons and preserve the
  primary result.

### Fixed (assistant-prefill cancellation, 2026-12-04)

- Stop prefill preparation and candidate requests when the run stops.
  Keep completed cells and mark the interrupted comparison unavailable.

### Fixed (boundary diagnostics, 2026-12-04)

- Stop the advisory boundary text comparison on cancellation. Retain the
  scored answer and its token-boundary result.
- Update the development handover to use the current verification and
  publication workflow and link the dated audit evidence.

### Fixed (batch-invariance cancellation, 2026-12-04)

- Check cancellation before tokenization and generation, and drop
  optional batch outcomes returned after a stop request.

### Fixed (prefix-cache validation, 2026-12-04)

- Share cache-profile cell validation between stage assembly and report
  comparison. Stage counts outside the supported numeric range produce
  `stage_invalid`.

### Changed (prefix-cache profile, 2026-12-04)

- Count cacheable tokens during the existing trie traversal.
- Reject stage totals that disagree with the candidate observation counts.
- Document the modeled cache conditions and stage total.

### Changed (structured grading, 2026-12-04)

- Reuse admitted schemas when grading responses across candidate formats.
- Clarify the prompt-only tool-call protocol and the scope of comparison
  with BFCL and JSONSchemaBench.

### Fixed (fixture contracts, 2026-12-04)

- Return the documented validation error for malformed required tool
  parameters. Reuse an admitted schema when checking its expected answer
  and validate each schema once during structured prompt assembly.
- Document fixture and analysis inputs, outcomes, and availability rules.

### Fixed (serving journals, 2026-12-04)

- Recover the plan from a serving journal interrupted before its first
  record. Preserve the sink's completion marker in completed journals.

### Changed (callable reference, 2026-12-04)

- Describe inputs and results for the diagnostic and adapter callables
  flagged by the parameter inventory. Keep the usage guide contracts
  for source-hashed instruments.
- Add a source-only view of value-returning callables without a named
  result section to guide the remaining documentation review.
- Describe artifact verification, coverage, and release-policy evidence
  inputs, process statuses, and failure contracts.

### Fixed (template conformance and callable reference, 2026-12-04)

- Check the template token alignment deadline during a dense match,
  preserving the existing token spans and tie ordering.
- Honor cancellation between chat-marker isolation tokenizations.
- Bound filler span ranking to the sizing probes' encode budgets while
  preserving their accepted spans and exact token observations.
- Label the likelihood bands in the HTML reading column. JSON keeps the
  historical interpretation codes for existing readers.
- Document callable inputs, outcomes, and error behavior for core,
  scoring, verification, and several diagnostic helpers.

### Changed (diagnostic measurement and reference, 2026-12-04)

- Apply the same conservative selection rule across search and diagnostics.
  Suppress stop-policy and portfolio conclusions when every candidate is
  ineligible for the reported comparison.
- Reuse evidence availability rules in diagnostic report comparison.
  Retain decoded lengths and the matched text during vLLM stop replay
  while validating the full recorded continuation.
- Describe teacher-forced likelihood bands in JSON and HTML using the
  measured counts. Keep the existing structured interpretation labels.
- Keep the frozen order of filler proposals while bounding their search.
  Use a midpoint scan for exact repeats in longer target messages. Reuse
  earlier target draws when generating the full emphasis panel.
- Align callable contracts and the usage, architecture, and probe guides
  with the recorded measurement and verification scope.

### Changed (MCP stdio transport, 2026-12-04)

- Support request-scoped MCP 2026-07-28 metadata, discovery and completed
  result framing alongside the legacy initialization protocol.
- Route explicit cancellations while other replies are queued or stdout
  is blocked. Preserve reply order and bound the EOF drain across all
  workers and the writer.
- Use a portable cooperative timeout for admitted sweeps. Retire each
  timer, retire abandoned request registrations at shutdown, and skip
  model loading for cancelled queued sweeps.
- Check source-distribution test directories by filesystem identity.
  Windows temporary paths may appear with a short alias.

### Fixed (installation and pre-flight evidence, 2026-12-04)

- Check the installed source distribution's import origin in its isolated
  virtual environment and retain bounded pytest failure output in local
  scratch when requested.
- Require the pinned Crawl4AI version and both installed browser revisions
  before reusing the research environment.
- Describe tokenizer-only verdicts at their measured scope and add a
  checkout command for finding callable documentation gaps.

### Fixed (diagnostic attribution, 2026-12-03)

- Perturbation, token healing, instruction hierarchy, assistant prefill,
  and option position compare their verdicts with primary search. A final held-out outcome
  implies that search selected its candidate. A token-healing search
  with no usable candidate carries an unavailable verdict.
- Portfolio analysis excludes observations labeled for a different fixture
  or candidate. Legacy verdict-only rows retain their positional contract.

### Changed (experiment and comparison contracts, 2026-12-03)

- Documented input domains, unavailable results, and error conditions in
  experiment stages and report comparison. Updated the diagnostic guide.

### Fixed (backend and test resource lifetimes, 2026-12-03)

- Local requests obtain the model and tokenizer under the same lock
  that owns adapter shutdown. Valid queued work checks the closed state
  before it can use either component.
- MCP probes load, measure, and release one backend under the sweep lock.
- Reporting mutation tests release their temporary copies after each test.

### Added (request-local CPU cache, 2026-12-03)

- `run --request-cache` uses a fresh cache per generation and records
  prefill and decode work in a versioned receipt. Resume and determinism
  replay bind the generation policy to the backend fingerprint.

### Changed (fixture and template contracts, 2026-12-03)

- CSV authoring and JSON fixture loading share the bounded UTF-8 reader.
- The fixture, contamination, and template documentation specifies inputs,
  returned values, validation errors, and the limits of each check.

### Fixed (CPU report verification, 2026-12-03)

- Results loading, sealing, and verification now reconcile each recorded
  forward-position cap with the phase's submitted-work counters.

### Changed (CLI startup, 2026-12-03)

- The CLI imports core experiment and report functions directly. Lightweight
  commands load the smaller core dependency set.

### Added (CPU forward work, 2026-12-03)

- `run --measure-forward-work` records positions for the primary CPU
  backend's submitted and returned forwards, by phase and operation.
  A resumed run measures forwards dispatched by the current invocation.
- `run` accepts `--max-search-forward-positions`,
  `--max-held-out-forward-positions`, and `--max-diagnostic-forward-positions`
  for the primary CPU backend. Generation starts only when the whole
  request fits the phase's remaining allowance.

### Fixed (few-shot reporting, 2026-12-03)

- Few-shot HTML shows each arm's own decision and evaluable count,
  including runs where every candidate is excluded.

### Changed (few-shot confirmation, 2026-12-03)

- `run --few-shot` reuses the selected template's complete, matching live
  confirmation for its zero-shot arm. Both demo orders still generate.
- Stopping `run --hierarchy` cancels the optional measurement and keeps
  the completed core decision.

### Changed (ablation ranking, 2026-12-03)

- `run --ablate-fields` reuses a complete, matching live search for
  ranking and baseline verdicts. Modified arms keep their own generation.

### Fixed (CPU lifecycle and durable output, 2026-12-02)

- Ten optional CPU probes handle cancellation through the run's stop
  event. An interrupted probe leaves the completed core decision available.
- The CPU serving adapter initializes once per instance. Standalone,
  fidelity, and cache measurements share one execution limit and
  preserve completed records during cancellation.
- MCP reads cancellation notifications while replies wait for their
  original order. A stop before tool entry prevents dispatch.
- Budget-limited serving output remains readable through the regular
  artifact loader. The research page displays its complete entry list.

### Fixed (prompt sweeps and cancellation, 2026-12-02)

- Byte and token-depth sweeps reuse a completed main run with the
  same EOS, fixtures, and generation settings. Each truncated arm
  still runs independently.
- Token-depth sweeps skip generation at inapplicable depths. Both
  sweeps report cancelled comparisons as unavailable.
- The template surface-noise probe honors the run's cancellation signal.
- Report table headers support keyboard sorting. The contents panel
  scrolls with the report so it leaves destination headings visible.

### Added (template export and report sharing, 2026-12-02)

- `template export` and `template verify` bind a local Transformers
  chat template to its format, tokenizer, runtime versions, and scalar
  EOS. Use `--candidate` for the bounded format name and `--boundary-id`
  for the declared EOS. Reload verifies exact prompt bytes and token IDs.
- `pack --report-pair-only` seals the existing JSON and HTML directly.
- The status and implementation plan records exact checkpoints, CPU
  measurements, and acceptance steps for the remaining work.

### Fixed (reproducible rendering and Windows test paths, 2026-12-02)

- Ablation HTML orders load-bearing labels deterministically.
- The artifact-smoke test compares resolved scratch parents on native
  Windows. Installed smoke checks the expected CLI command names.

### Fixed (release readback and serving identity, 2026-12-01)

- Release policy requires complete job inventories and rechecks the
  run's identity and workflow before accepting evidence. Workflow
  selection refuses eligible runs with unusable creation times.
- Wheel smoke tests a private copy in a fresh environment. Manifest
  emission and rebuild check private copies of both distributions.
  Rebuild requires the exact manifest epoch, and verification checks
  the census verdict and member counts.
- The vLLM adapter verifies its CPU platform before constructing the
  engine. The report comparison checks the same hardware identity.
  The llama.cpp client closes HTTP error bodies after reading them.
- The Crawl4AI launcher puts the upstream runtime database in the tool
  cache. The release notes and report-sharing instructions reflect the
  tested checkpoints and the raw recovery journal.
- Report readers share version admission with the writer and check
  planned, attempted and pass counts even after redaction.
- Core generation checks its remaining recorded token allowance at
  dispatch. Prefill and precision respect a cancelled run before
  starting more work.
- The scope runner extracts a private sdist copy into a fresh directory.
  It checks the declared test modules before dependency setup and
  uses the same selection for collection and execution.
- MCP labels its default scripted probe in its tool description and
  human-readable output.
- Template ablation reuses the measured ranking baseline for its
  focused candidates. Each ablated arm still runs separately.
- The bounded context reader can reuse a complete covering range in
  the same explicit session and file revision.

### Fixed (render transport and CLI pipes, 2026-12-01)

- The renderer uses one deadline for both sending a frame and waiting
  for its reply, including the startup handshake.
- The console handles a closed output pipe at the process boundary.
  Calling the CLI from Python preserves the caller's SIGPIPE setting.
- The serving fidelity instructions and missing-stop diagnostic use the
  supported `--stops` option.

### Fixed (render worker cleanup, 2026-12-01)

- The render session reaps the worker and closes its pipes when a send
  fails, the reader fails to start, or the session closes. A failed
  reap keeps the old process available for a cleanup retry and blocks
  a replacement worker. Frame writes handle partial pipe writes.

### Fixed (artifact source binding, 2026-12-01)

- The release build and manifest share a source fingerprint that excludes
  generated test state. The manifest checks the source fingerprint and epoch
  from the build record. The release workflow keeps intermediate receipts
  outside the source tree.

### Fixed (release evidence, 2026-12-01)

- Findings guard waits for GitHub to process the exact commit's Python
  CodeQL analysis before counting open alerts on `main`. Release policy
  requires the step that checks processing.
- Findings guard uploads its timestamped CodeQL observation even when the
  DeepSource check fails. The local rehearsal can authenticate the original
  archive against the exact GitHub Actions attempt.
- The local rehearsal records the failed sdist stage and frees its
  temporary environment once that check exits.

### Added (local release rehearsal, 2026-12-01)

- Run `tools/local_ci.py` on a clean commit for an eight-lane readiness
  receipt. It runs the suites serially in a disposable checkout, verifies
  the built artifacts and their executed sdist scope, and records the
  GitHub run and job attempts for the exact commit.
- The dependency audit covers distinct pinned versions across the
  checked-in manifests, including pins for other platforms.
- Linux CI and both rehearsals apply the exact 95% combined statement
  and branch coverage floor before rounding.

### Fixed (run recovery, 2026-12-01)

- A resume claims the output before loading the model. A second writer
  exits with `resume_in_progress`, and the operating system releases the
  claim when the process dies.
- Recovery reuses complete journal records and regenerates a torn final
  record, including one that lost only its newline.
- Cancelling during report publication exits 130 and preserves the
  completed core result.
- Readiness receipts and new analyzer findings use UTF-8 with LF line
  endings on every platform. Replay also accepts verified older CRLF files.

### Changed (cloud release-readiness follow-up, 2026-11-30)

- The release policy checks main ancestry, both version declarations
  and the required jobs for eight exact-commit workflows. Failed,
  skipped or missing jobs block the receipt, including Findings guard.
  The manual rehearsal installs the test and audit locks and retains
  the policy decision as an artifact. Linux CI keeps runs for each SHA.
- The artifact manifest requires an executed sdist test result. Wheel
  and sdist receipts omit local scratch paths, and existing receipts
  with execution evidence remain readable.
- Debugger transcripts append the counted UTF-8 bytes on every platform,
  preserving the byte cap when a transcript contains newlines.
- Stop diagnostics use a valid single EOS ID declared in the local
  checkpoint's model config when the raw tokenizer lacks an EOS role.
  A matching legacy journal retains its recorded diagnostic setting.
- Checkpoint JSON validation checks large metadata strings without
  iterating over each code point in Python. It still rejects unpaired
  surrogates in property names and values.
- A frozen SmolLM-360M CPU campaign verified native ChatML prompt IDs,
  selection against prefix variants, independent held-out confirmation
  and real tie and abstention controls.

### Added (Windows portable cell runs the base test layer — RR-18 closed, 2026-11-24)

- **`.github/workflows/windows.yml` now executes the base test
  layer on Windows, not just collects it.** After the Phase-1
  steps (hashed dev-hf install, `pip check`, native mypy, the
  base-layer collection whose verdict stays a separate cell), a
  new run step executes the W3-3 manifest's base layer under
  pytest — same `tools/layer_paths.py --layer base` discovery,
  same bash shell — with its output captured to a run log that
  joins the collect log in the failure-gated artifact upload.
  Nothing is deselected: the manifest's recorded POSIX classes
  and methods skip through their own platform guards. The job
  timeout rises from 60 to 120 minutes, sized from the timed
  local reference run the promotion required (base layer:
  1,850 s on the project's throttled 1.5-CPU Linux host). This
  is a layer check, not the gate: the full suite and its
  coverage floor stay Linux-only. The support matrix's
  Windows 3.12 base/core-run cell is now CI-executed
  (docs/STABILITY_CONTRACT.md §1.5.1). Regression coverage:
  `tests/test_w3_windows_workflow.py` extended regression-first
  (the Phase-2 assertions fail on the Phase-1 workflow).
- **The first run failed, and RR-18 stays open.** The run step
  executed 25m53s and exited 2: 226 named failures in the
  executed 88% of the layer, then an interruption immediately
  before a cycle-89 test whose in-process `os.kill(...,
  SIGINT)` is a console-group broadcast on Windows (the two
  real-signal methods of that class now carry the file's own
  POSIX guard). The follow-up cycle makes the run step
  chunked — per-chunk logs and JUnit XML, failures accumulated
  across chunks — so the artifact names every failure with its
  traceback, and repairs the failure clusters regression-first;
  the full record is in the ledger's RR-18 row.
- **Follow-up Push 2: the production defects the diagnostic run
  proved.** The chunked diagnostic run (45285454480) executed
  the full base layer and named 264 failures + 4 errors; the
  production clusters are fixed here: byte-pinned checkout
  fixtures (`examples/sample-report/*`, `tests/data/*`) are now
  binary in `.gitattributes`, so a Windows checkout can no
  longer CRLF-convert the sample report pair or the digest-
  pinned UnicodeData file; the byte-verified writers (progress
  journal, staged report writes, fixture writes, serving-
  backend artifacts) open with `newline=""` so their bytes are
  the bytes their digests and hash chains describe on every
  platform; the four defensive readers classify a non-regular
  path by stat when the open itself refuses (Windows), keeping
  the fixed not-regular refusal instead of misreporting it as
  unreadable; both pack readers refuse a symlink by lstat ahead
  of the open, since Windows has no `O_NOFOLLOW`; `run_pack`
  closes its descriptor before unlinking a partial bundle; the
  MCP server treats a Windows broken pipe (winerror 109/232,
  EINVAL) as the client-disconnect it is instead of dying with
  exit 120, and `tools/layer_paths.py` dies the same quiet
  death; a non-positive contamination budget is exhausted by
  definition rather than by clock race; the findings guard
  treats an undeterminable home as not-configured instead of
  crashing. Each fix carries a regression test that fails
  without it under the affected platform semantics or the
  closest executable proxy.
- **Follow-up Push 3: the test-design clusters, and the last
  production survivor.** The Push-2 head's Windows run
  (45315904711) executed the full base layer and named 190
  failures, every one in test code or test fixtures: the
  mutation-gate helpers' hardcoded `dir="/tmp"` tempdirs (27
  files) now use the platform temp dir; the cycle62 doctor
  fake canonicalizes the paths it keys by, the way the product
  canonicalizes the paths it looks up; POSIX-only mechanisms
  (FIFOs, `SIGALRM` deadlines, `st_blocks`, mode bits, a
  literal `/dev/null`, backslash and control-character
  filenames) carry the suite's platform guards or
  `os.name`/`os.devnull` branches with their reasons recorded,
  and the POSIX assertions keep running on POSIX; byte-exact
  test writes (the resume test's journal rewrite, the
  authoring-file roundtrips) open with `newline=""`, matching
  the byte-verified formats they feed; the serving-backends
  fake server is threaded like the real one, after two runs
  failed two different single calls of the single-threaded
  fixture while the direct erase and full-sequence tests
  passed in both. One production fix completes Push 2's
  cluster G: `write_fixture_file`'s failure path now closes
  its descriptor before unlinking the partial file, pinned by
  a regression test that fails on the pre-fix code. RR-18
  stays open until the Windows run at this head is green.
- **RR-18 closed.** The Windows portable run at the Push-3
  head (b4b09cbb2955, run 45358577264) completed green: the
  chunked run step executed the full base layer across all
  chunks with zero failures. The support matrix's Windows
  3.12 base/core-run cell now carries its pass claim, and
  the ledger's RR-18 row is fixed-with-evidence with the
  complete Phase-2 history (first run, diagnosis, Pushes
  1–3, verdict run).

### Fixed (release-policy recorded-evidence mode binds run IDs and fails closed, 2026-11-24)

- **`tools/release_policy.py`'s rehearsal-only `--evidence-json`
  mode now checks the bindings its API mode gets from the API
  itself.** The W8 rehearsal-refresh invalidation lane showed
  (findings T07/T28) that a recorded bundle's run IDs were trusted
  verbatim — substituting a stale real run ID still accepted —
  and that a malformed bundle crashed with a traceback at exit 1
  instead of the tool's documented fail-closed exit 2. The bundle
  shape now records, for each run, the workflow file that
  produced it, and, for each CI job, the `run_id` it was fetched
  for (both are fields the GitHub API itself returns; the emit
  side, `build_bundle`, records them). The evaluator rejects a
  run produced by the wrong workflow (`wrong-workflow:`) and a
  job list recorded for another run (`unbound:`), so the lane's
  substitution attack now rejects with a named reason. Bundle
  loading is total: an unreadable file, invalid JSON, or any
  structural defect against the documented shape (missing keys,
  wrong types, bool-as-int, missing binding fields) fails closed
  with exit 2 and a named reason — never a traceback, never an
  accept. API mode is behaviour-identical: the acceptance at
  950ddcf5 and every refusal arm were re-executed after the fix
  and match the rehearsal record byte for byte. Regression
  coverage: `tests/test_release_policy.py` extended
  regression-first (the T07 substitution tests, the
  wrong-workflow and unbound evaluations, a 26-case malformed
  bundle sweep, and a recorded-payload `build_bundle` test) —
  every new test fails on the pre-fix code.

### Added (release workflow consumes the readiness receipt — RR-06 closed, 2026-11-23)

- **`.github/workflows/release.yml` now gates publication on the
  exact-SHA readiness receipt.** A new `readiness` job — the build
  job needs it, and the publish job still needs the build — runs
  `tools/release_policy.py` (the W1 fence) against the tagged
  commit before anything is built: the verifier fetches the CI,
  Secret scan and CodeQL evidence for that exact SHA from the
  GitHub API and accepts only when every run completed
  successfully, the dependency and static security audit job
  inside the CI run succeeded, and the tree at that commit
  carries the tag's version. Every gap rejects with a named
  reason (exit 1) and unobtainable evidence fails closed
  (exit 2), so a tag pointing at an uncertified or failed commit
  stops before the build starts. The accepted receipt is kept
  as the run's `release-receipt` artifact. The job holds exactly
  the two grants the verifier uses (`contents: read`,
  `actions: read`); the OIDC publish path, the tag trigger and
  the owner's publication authority are unchanged, and the
  workflow remains inert until the owner pushes a `v*` tag.
  Regression coverage: `tests/test_w8_release_wiring.py` (the
  wiring pins fail on the pre-fix workflow), with the step's own
  command executed locally against the current head (accept),
  a wrong version (reject) and a failed-evidence commit
  (reject).

### Fixed (W8 rehearsal B1 — sdist scope contract restored, 2026-11-22)

- **The shipped test suite's declared sdist scope executes again.**
  The W8 readiness rehearsal found the RR-12 contract broken at the
  rehearsed head: `tools/sdist_scope.py` against a fresh sdist
  failed collection with two errors, and the failure cascaded —
  the artifact manifest would not emit without the scope result,
  so the from-sdist rebuild-check and manifest verify could not
  run through the shipped path at all. The rehearsal stopped at
  collection; executing the scope's run phase mapped the whole
  class — every failure a post-W5 module that had never been
  adjudicated against the contract. The shared mutation-gate
  verdict helper `tests/_mutation_gate.py` (W7-4) is imported by
  seven shipped modules — the six in-place gates and their verdict
  pins — but setuptools ships only the `test_*.py` modules by
  default, so the helper never reached the tarball; it is now a
  named sdist member (`MANIFEST.in` + the artifact census's
  declared test-file set, whose "helpers are not required" wording
  was a W5-era measurement W7-4 had falsified). Four modules join
  `tests/CHECKOUT_ONLY` with their reasons, in the established
  form: `tests/test_wave15_repairs.py` and `tests/test_w7_r4_gate.py`
  (both build on `examples/sample-report/results.json`; `examples/`
  stays out of the sdist deliberately), `tests/test_w7_registry.py`
  (reads `docs/USAGE.md` for its anchor checks), and
  `tests/test_w7_marker_census.py` (counts markers across the
  checkout's `examples/`, `tools/` and `fuzz/` trees). The scope
  manifest's anti-fabrication tripwire gains the two checkout-file
  names those modules reference in path-segment form
  (`USAGE.md`, `marker_census.json`). The full shipped path
  (scope run green from the sdist alone, manifest emit,
  rebuild-check, verify) executes end-to-end again.
- **One shipped property test no longer fails on host load alone.**
  Executing the scope's run phase surfaced a second, independent
  blocker to a green run: `tests/test_cycle7_properties.py`'s
  Hypothesis profile left the `too_slow` health check armed, and
  input generation starved under full-suite load on a shared cell
  (8 examples in 1.05s) while the same test passes in isolation in
  under a second — generation wall-clock speed is a property of
  the host, not of the code under test. The profile now suppresses
  that check, the same treatment
  `tests/test_cycle98_boundary_properties.py` and
  `tests/test_cycle109_split_properties.py` already carry; all 40
  derandomized examples and every assertion are unchanged.

### Changed (external-audit W7 — documentation truth pass, RR-16 closed, 2026-11-22)

- **Living docs corrected to match the shipped implementation.**
  README's status line no longer claims "production-hardened": it
  states the baseline is not yet release-ready (the ledger's own
  verdict) and reports the measured counts (10,501 tests collected
  by pytest; 10,495 run under the exact CI command; 95.62% combined
  line-and-branch coverage). The default-export answer-text
  exception is gone from the README, SECURITY and architecture
  prose — there is no exception: text-bound probes' answer text
  (numform included) is stripped from the default export, and the
  earlier wording had the direction inverted. SECURITY's
  supply-chain text now scopes its no-network claim to the
  checkpoint-loading path and names the serving loopback client,
  the in-process vLLM arm and the `tools/` HTTPS clients; its
  deserialization bullet names the owned render worker as the
  package's one subprocess use; the PEP 740 and `.deepsource.toml`
  passages carry their current tense, and the DeepSource acceptance
  paragraph names the exhausted quota (ledger RR-05), not the
  credential, as the operative blocker. The architecture page lists
  all twelve CLI commands, a serving-measurement component for the
  two `exec-backends` backends, the measured 65 probe subsections
  and the MCP server's four tools; the reference index reaches
  USAGE §15; the ADR index records the vLLM arm as shipped in W6.
  Ledger RR-16 is closed with this pass as its second evidence
  half (the generated-file removal landed in W7-3).

### Added (external-audit W7 — R4 diff gate and JUnit reports)

- **`diff-reports --gate` classifies a comparison for CI.** Opt-in:
  without the flag the output is byte-identical to before (pinned by
  recorded goldens). Gate mode adds a `gate` object to the JSON --
  verdict (`no_change`, `improvement`, `change`, `regression`,
  `unavailable`), both direction counts, the tolerated maximum and
  where it came from -- and exits 2 on `regression` or `unavailable`.
  Regression events are fixture pass -> fail flips, candidate
  verdicts moving down the quality order, the decision moving away
  from `compatible_on_fixture_set`, and winner loss; improvements
  are the exact mirrors and both counts always print, so a
  tolerated regression is never hidden. The threshold resolves
  `--max-regressions` over `MODEL_PROTOCOL_LAB_DIFF_MAX_REGRESSIONS`
  over 0; a malformed environment value fails closed (exit 1,
  naming the variable), and `--max-regressions` without `--gate`
  is a usage error rather than a silently ignored setting.
- **`--junit PATH` on `diff-reports` and `verify`.** Writes a
  JUnit XML report derived from the same report dict the command
  prints: per-candidate suites with verdict and fixture testcases
  for a diff (a pass -> fail fixture is a failure; transitions
  through `absent` are skipped as not comparable), one suite of
  check testcases for verify (classname `verify`, or `seal` for
  `--bundle`; `unavailable` checks are skipped with their reason).
  An unwritable path exits 1 after the normal outputs print and
  leaves no partial file.

### Fixed (external-audit W7 — agent-search first-run bootstrap)

- **First-run `index` no longer refuses on absent project settings.**
  The CocoIndex agent-search wrapper's project-settings guard treated
  a missing settings file (`previous is None`) as changed settings,
  so the documented `install` → `index` flow could never complete
  from a fresh state — the sibling global-settings guard in the same
  function already bootstrapped on absence. Absent project settings
  now bootstrap from the wrapper's pinned constant, exactly like the
  global file; a present-but-changed file is still refused with the
  same message. Five contract tests pin the absent, identical,
  changed, sibling-guard, and idempotence cases, including mutant
  killers for both directions of the condition.

### Fixed (external-audit W7 — mutation-gate verdicts and marker census, RR-15/RR-17)

- **Mutation gates now prove their kills (RR-15).** The six
  in-place mutation gates (cycles 124/125/131/134/135/136) used
  to count any non-zero child exit — including a collection
  error that ran zero tests — as a kill. They now share one
  verdict implementation (`tests/_mutation_gate.py`): a passing
  unmutated baseline runs first and voids the gate if it fails;
  each of the 24 mutants carries a registered audit set (the
  named tests execution proved kill it); a kill requires a clean
  test-failure run (exit 1, parsed JUnit outcomes, no errors)
  with a named audit test among the failures; timeouts,
  collection/usage errors, disjoint failures and missing audit
  tests are inconclusive and fail the gate without counting as
  kills. Restores are hash-verified. The verdict itself is
  pinned by a fake-runner test that includes the audit's exit-2
  negative control.
- **Scanner exclusions are mechanically enforced (RR-17).** A
  new census gate recounts every exclusion marker (noqa, nosec,
  type: ignore, pragma: no cover) in the five source trees and
  compares against a pinned census (`tests/marker_census.json`,
  per-tree totals plus a per-file map for the package): any
  addition, removal, or redistribution inside the package fails
  the suite until the census is regenerated in the same commit.
  The withdrawn DeepSource marker class is pinned at zero
  everywhere.

### Removed (external-audit W7 — tracked generated files, RR-16)

- **The 107 tracked generated files are gone.** The built
  documentation output under `site/` (101 files) and the
  stale `model_protocol_lab.egg-info/` metadata (6 files,
  still claiming version 0.1.0) were tracked by accident;
  both paths were already covered by `.gitignore` (which
  is unchanged), so the removal is a one-time tree
  correction in a single commit. Generated output no
  longer drifts against the sources it was built from.

### Changed (external-audit W7 — the diffreports split, 2026-11-21)

- **`diffreports.py` is now a facade over five modules.** The
  report differ's implementation lives in `diffreports_core`
  (the diff orchestrator, summary and mirror validation),
  `diffreports_text`, `diffreports_forms`, `diffreports_probes`
  and `diffreports_runlevel` (the per-instrument section
  differs, by family). The facade re-exports the full original
  surface — every public and underscore-private name importers
  use, including the registry-table comprehensions' incidental
  walrus bindings — so no call site changes, and diff outputs
  are byte-identical (the cycle-67 fuzz oracle and the
  committed fixtures still match exactly). Family modules
  import only the core; the core resolves family differs lazily
  at call time, keeping the module graph acyclic. Per-module
  line budgets are pinned by test (the diffreports budgets use
  full segment mass: these families carry large per-section
  static tables), and the test suite's mutation gates now land
  each patch in the family file that carries its anchor.

### Changed (external-audit W7 — the experiments split, 2026-11-21)

- **`experiments.py` is now a facade over five modules.** The
  experiment runner's implementation lives in `experiments_core`
  (the run loop, boundary resolution, fingerprints),
  `experiments_text`, `experiments_forms`, `experiments_probes`
  and `experiments_runlevel` (the per-instrument stage builders,
  by family). The facade re-exports the full original surface —
  every public and underscore-private name importers use — so
  no call site changes, and experiment outputs are unchanged.
  Family modules import only the core, plus the one measured
  cross-family edge (`experiments_runlevel` reads
  `_faketurn_cell_view` from `experiments_probes`); the module
  graph stays acyclic. Per-module line budgets derived from the
  W7 census are pinned by test, and the test suite's copy-based
  mutation gates now land each patch in the family file that
  carries its anchor.

### Changed (external-audit W7 — the reporting split, 2026-11-21)

- **`reporting.py` is now a facade over five modules.** The
  report builder's implementation lives in `reporting_core`
  (envelope, public view, HTML assembly), `reporting_text`,
  `reporting_forms`, `reporting_probes` and `reporting_runlevel`
  (the per-instrument section renderers, by family). The facade
  re-exports the full original surface — every public and
  underscore-private name importers use — so no call site
  changes, and report outputs are byte-identical (the committed
  sample report still regenerates exactly). Family modules
  import only the core; the core resolves family renderers
  lazily at call time, keeping the module graph acyclic. Per-
  module line budgets derived from the W7 census are pinned by
  test, and the cycle-124 margin mutation gate now mutates
  `reporting_core.py`, where its target code lives.

### Added (external-audit W7 — the typed section registry, 2026-11-21)

- **One typed registry row per results section.** The new
  `model_protocol_lab.registry` module carries a frozen
  `Instrument` record for each of the 65 section keys a
  `results.json` can hold: its producer and measurement stage,
  its diff key with the differ and mirror validator that consume
  it (or the recorded reason it is intentionally not diffed),
  the privacy-projection rule the default export applies to it,
  its USAGE documentation anchor and its requesting CLI flag.
  The diff dispatch tables in `diffreports` are now derived
  views of the registry, and registry pins resolve every dotted
  path, anchor and flag against the live tree, so a renamed
  producer, differ or flag fails a test instead of silently
  orphaning a section. Report outputs are unchanged.

### Added (external-audit W6 — the vLLM serving stack for exec-backends, 2026-11-19)

- **`exec-backends` measures a second serving stack.** The new
  `--stack` option (`llamacpp`, the default, or `vllm`) selects
  the stack under measurement. The vLLM arm runs the engine
  in-process (vLLM 0.33.0, CPU) and takes `--kv-cache-mib`
  (required there: explicit CPU KV-cache sizing is mandatory)
  and `--max-model-len` (an optional context-length override).
  Each stack's options are required on their own arm and
  rejected, never silently ignored, on the other: `--gguf`,
  `--base-url`, `--api-key` and `--timeout` are llamacpp-only.
  Records keep the frozen `exec-backends-protocol-1` schema on
  both stacks. The `serve` packaging extra pins the admitted
  engine release exactly (`vllm==0.33.0`); CPU hosts build that
  release from source, as the published wheel is CUDA-only.

### Fixed (external-audit W4 repair — Python 3.11 pathlib dispatch in a report-pair test, 2026-11-16)

- **A report-pair coverage test no longer builds its path
  under a patched `os.name`.** The test patched `os.name` to
  `"nt"` and constructed `Path(tmp)` inside the patch; on
  Python 3.11 pathlib dispatches `Path()` on `os.name`, so
  construction tried to instantiate `WindowsPath` on a POSIX
  host and raised `NotImplementedError`. On 3.12+ the
  dispatch does not consult the patched string, so every
  local gate and the 3.12/3.13 CI legs passed while the 3.11
  leg errored — present since the report-pair push, whose
  own CI run was superseded before completing, and masked
  afterwards by the louder signal-test failures on the same
  leg. The path is now built before the patch; the function
  under test reads `os.name` itself and returns before
  touching the path on non-POSIX, so the exercised behaviour
  is unchanged. No product code changed.

### Fixed (external-audit W4 repair — host-speed-independent signal tests, 2026-11-16)

- **The real-signal cancellation tests no longer race fast
  hosts.** Two `RealSignalCliTests` arms signalled the CLI
  after a fixed 8-second sleep; on GitHub's runners the search
  completes inside 8 seconds, so the decision already stood
  and the child exited with the verdict's code instead of the
  cancellation code — the CI test legs failed at three
  consecutive heads while every local gate passed (this host
  is several times slower). The arms now signal when the
  run's progress journal shows completed cells, which is
  mid-run on a host of any speed. The product's cancellation
  behaviour was never at fault: the immediate-signal arm
  passed on every leg throughout.

### Changed (external-audit W4 push 9 — cache-profile prefix trie, SCI-B-04, 2026-11-16)

- **Cache-profile prefix storage is linear instead of
  quadratic.** `_prefix_counts` materialized every prefix of
  every prompt as a tuple dictionary key (the readiness
  witness: 550 input tokens → 20,100 stored key tokens). A
  token trie now holds one node per distinct prefix (200
  nodes for the same witness), with the cacheable walk, the
  shared-prefix count, the block aggregates and the duplicate
  count all re-expressed over it. Every reported number is
  unchanged — the change is storage only, pinned by a golden
  example and a differential battery against the old
  algorithm.

### Fixed (external-audit W4 push 8 — byte-denominated debug save cap, RTI-07, 2026-11-16)

- **The debug REPL's save cap now counts bytes, and the append
  total is checked.** `.save` previously checked the existing
  file's size and the transcript's *character* length against
  the 5MB cap separately, so the file actually written could
  exceed it (the audit observed 5,000,764 bytes) and a
  multi-byte transcript could exceed it alone. The transcript's
  running accounting and truncation budget are now denominated
  in UTF-8 bytes, and `.save` refuses when the existing bytes
  plus the transcript's encoded bytes would exceed the cap.

### Fixed (external-audit W4 push 7 — serving teardown + transport classification, RTI-05/RTI-08, 2026-11-16)

- **Aborted cache sequences now run their end teardown.** The
  cache companion sequence's final slot erase and identity
  re-read previously ran only on normal completion; a raised
  arm, a cancellation, or a failing record-persistence callback
  left the probed server's slot holding cached prompt state.
  The teardown now runs on every exit from the arm loop, with
  the aborting exception still propagating.
- **HTTP body-read faults join the transport classification.**
  In the llama.cpp HTTP backend, a fault while reading a
  response body — including `http.client.IncompleteRead`, which
  is not an `OSError` — escaped as a raw exception instead of
  the `_StackUnreachable` classification every caller handles.
  Both the success-body and error-body reads now classify
  transport faults identically.

### Added (external-audit W4 push 6 — lazy transfer backends, ORCH-03, 2026-11-16)

- **Transfer backends now load one at a time and are released.**
  The CLI's transfer block no longer constructs every
  `--transfer-model` backend up front into a retained dict: the
  transfer stage's factory constructs a checkpoint's backend only
  when the stage reaches it, records its fingerprint at
  construction, and the stage closes the backend (the new
  `LocalHFBackend.close()`, which drops the model/tokenizer
  references and empties the CUDA allocator cache) before the
  next checkpoint is constructed — at most one secondary backend
  is ever live, a failing close never fails the stage, and a
  cancelled run constructs none at all.

### Added (external-audit W4 push 5 — one cancellation lifetime, ORCH-02, 2026-11-16)

- `run` now keeps a single cancellation lifetime from the first
  cell to the saved report. The SIGINT/SIGTERM handlers stay
  installed through every optional stage and the report save
  (previously they were restored as soon as the experiment
  returned, so Ctrl+C still paid for the full diagnosis sweep and
  a second signal killed the process mid-report). The first
  signal drains cooperatively — diagnosis sections record their
  cancelled shapes without loading a tokenizer, transfer
  constructs no backends and persists its cells as unattempted,
  and the batch audit threads the run's own event instead of
  minting private ones — and the command exits 130 with a
  complete report. A second signal is the hard exit: the default
  disposition is restored and the signal re-raised. The MCP
  server honours `notifications/cancelled` through a per-request
  registry (tool calls dispatch on worker threads; responses stay
  in frame order), and stdin EOF cancels whatever is still
  running after a short completion grace.

### Added (external-audit W4 push 4 — report-pair completion boundary, ORCH-D02, 2026-11-16)

- Report pairs now publish atomically and carry a completion
  stamp. `save_report` writes `report.html` and `results.json`
  to fsynced staging files and renames them into place — HTML
  first, JSON last — stamping the JSON with
  `report_pair: {html_sha256, complete: true}` over the exact
  HTML bytes. A crash mid-save leaves an orphan, never a
  plausible-but-wrong pair: the shared report loader (used by
  `diff-reports` and `verify`) and `pack` refuse a stamped pair
  whose sibling is missing or mismatched with
  `report_pair_incomplete`, and bundle verification reports the
  pair as a `report_pair` check. Reports saved before the stamp
  existed load and seal exactly as before.

### Added (external-audit W4 push 3 — durable run progress + resume, RR-14, 2026-11-15)

- `run` now journals its progress and can resume an interrupted
  run. Every run writes `progress.jsonl` into its output
  directory — a header binding the configuration digest, journal
  schema and package version, one hash-chained line per completed
  search/held-out cell (flushed and fsynced per cell), and a
  completion footer written once the report pair is saved. If
  the process dies mid-run (host reboot, `kill -9`, OOM), the
  same command with `--resume` verifies the journal against the
  resuming invocation's configuration before any generation and
  re-executes only the missing cells; per-cell seeds are
  position-independent, so the resumed report equals the
  uninterrupted control's except for a `resumed` block counting
  reused vs generated cells. The budget cap is not part of the
  resume identity (adjudication D-3): the resuming invocation's
  cap governs through the same full-run preflight bound.
  Refusals are fixed codes — `resume_configuration_mismatch`,
  `resume_progress_corrupt`, `resume_stage_order_violation`,
  `resume_already_complete` — and a torn final journal line
  (the kill landed mid-write) drops and re-executes exactly one
  cell. `save_report`'s fresh-directory discipline gained a
  narrow opt-in: a claimed directory may hold the run's own
  journal when the pair is written. RR-14 is closed
  fixed-with-evidence (budget half in W4 push 2, resume half
  here), proven by a subprocess kill -9 acceptance whose resumed
  report byte-matches the uninterrupted control modulo the
  `resumed` block.

### Added (external-audit W4 push 2 — run budget ledger, RR-14 budget half, 2026-11-15)

- `run` gained a run-level token budget. `--max-total-tokens N`
  refuses the run before any generation when a preflight bound
  on total spend — every planned search cell at its rendered
  input length plus `--max-new-tokens`, each held-out fixture
  at its longest input over candidates plus `--max-new-tokens`
  — exceeds the cap (`run_budget_exceeded_preflight`, exit 1,
  no report written). The bound is a true upper bound, so a
  started run cannot overrun mid-flight; enforcement is
  preflight-only, with no wall-clock cutoff anywhere. Every
  `results.json` now carries a `budget` ledger (cap, preflight
  estimate — `null` when uncapped — actual tokens spent, and
  planned vs executed cells) on every return path, including
  cancelled and failed runs. `diff-reports` compares ledgers
  between runs in a new `budget` section and re-derives each
  side's actuals from its stored observations before believing
  them, so a hand-edited ledger shows up as one-sided rather
  than as a match. Behaviour change to note: a capped run
  whose plan cannot be certified (a render or encode failure
  during preflight) is refused with
  `run_budget_preflight_failed` instead of degrading per-cell;
  uncapped runs are byte-for-byte unaffected.

### Fixed (external-audit W4 push 1 — render containment, RR-10, 2026-11-15)

- Checkpoint chat templates are no longer rendered in the
  CLI's own process. `doctor`'s template conformance and
  template probe now render through an owned worker process
  (`model_protocol_lab.render_worker`, one per section
  invocation, on the same interpreter): the parent enforces
  the 10 s per-render deadline on every platform and from
  every thread — the previous SIGALRM watchdog could not arm
  off the main thread or on Windows and the render ran
  unbounded there — and the address-space cap constrains the
  worker, so a memory bomb can kill at most the worker.
  Behaviour changes to note: renders are no longer subject
  to the *caller's* ambient address-space limit (the worker
  sets its own); the `budget_s <= 0` watchdog-disable escape
  hatch is gone (the deadline is structural); a worker that
  cannot start, or dies three times in a row, fails the
  section closed with the new detail `render_worker_failed`
  — there is no in-process fallback; and doctor renders from
  non-main threads are now contained like main-thread ones.
  A `run` now spawns a short-lived child process per doctor
  section that renders. A worker that dies between requests
  is detected before any write (liveness poll plus channel
  drain), so the CLI's own SIGPIPE convention can never turn
  the internal worker pipe into a process kill — the pair
  degrades instead.

### Fixed (wave-11 repairs — W3 machinery honesty, 2026-11-14)

- The test-layer classifier no longer calls class-body imports
  deferred: a class body executes at class-definition time, so
  an import directly in one is top-level, and one inside a
  method stays deferred. Literal `importlib.import_module(...)`
  and `__import__(...)` calls now classify at the level where
  they sit, and `from . import test_x` records its
  transitivity edge. No current module uses the newly
  classified shapes; the layer manifest is unchanged.
- `platform_caps.address_space_cap` validates `headroom_bytes`
  against its documented domain before touching any state:
  negative values, and VmSize + headroom beyond `sys.maxsize`,
  now take the documented yield-False path instead of
  installing an undefined limit or escaping as a raw
  OverflowError. A `/proc` VmSize line that is present but
  unparsable takes the same path instead of escaping as
  IndexError/ValueError.
- `tools/layer_paths.py` dies quietly when its consumer goes
  away: a broken pipe or a stdout closed before start-up exits
  1 with no traceback (the output was not delivered, so the
  exit code does not claim success), with fd 1 redirected to
  devnull for the interpreter-shutdown flush.
- The suite's simulated-absence blocker now raises
  `ModuleNotFoundError` — the exception a genuinely absent
  module raises — instead of plain `ImportError`, so guards
  catching the narrower type behave identically under
  simulation and reality.
- The Windows-workflow shape tests pin semantics, not just
  text: the collect step's bash shell, the
  install → pip check → mypy → collect step order, and the
  failure-gated collect-log upload step, each verified to
  kill the corresponding wave-11 mutant. The workflow file
  itself is unchanged.

### Changed (support matrix + closure records — external-audit W3 closing, 2026-11-14)

- `docs/STABILITY_CONTRACT.md` gains §1.5.1, the platform
  support matrix: OS × Python × layer, every cell carrying an
  evidence class (`CI-executed`, `executed-on-this-host`,
  `proxy-proven`, `documented-unverifiable`) and the two
  honesty rules (resolution is not installation; the full gate
  is a Linux-only claim). The W0 §1.5 rows stay untouched; the
  addendum supersedes their Windows claims by statement.
- The stable-release ledger records W3's closure: RR-07 and
  RR-08 fixed-with-evidence, RR-18's W3 evidence recorded
  in-row (the finding stays open; completion moves to W8),
  and the tallies at 29 fixed-with-evidence, 21 open, 1
  design-debt-accepted, 1 blocked-external.
- `.gitleaks.toml`'s comments and `docs/SECURITY.md` record
  the third secret-scan finding and its closure by removal:
  a `generic-api-key` false positive on the W3-3 test-layer
  manifest (the substring "token" inside a test filename,
  read with the next sorted entry as a credential value; no
  credential exists). The test file was renamed to
  `tests/test_cycle206_depth.py`, and an owner-authorized
  surgical history rewrite (2026-11-13) replaced the single
  affected manifest blob — 375 commits preserved, head tree
  unchanged, fresh-clone scans at zero findings in both
  modes, Secret scan green at the rewritten head. No
  allowlist was added; the no-exceptions rule is unchanged.

### Fixed (portable setup — external-audit W3, 2026-11-13/14)

- Windows installs from the checked-in locks work (RR-07):
  the platform-specific pins in the dev-hf, cocoindex and
  fuzz locks (37 marker sites) carry platform markers, so a
  wrong-OS closure member is excluded by its marker instead
  of breaking the solve; no version or hash changed. Proven
  by an 8/8 uv `--python-platform` resolution matrix and by
  execution: the new Windows portable CI cell
  (`.github/workflows/windows.yml`) installs both hashed
  locks on a real windows-latest runner and `pip check`
  passes.
- Typing and collection at the Windows boundary work
  (RR-08): the three POSIX-capability seams live in one typed
  `platform_caps` module (`mypy --platform win32`: 34 errors
  → 0; native Windows mypy also clean); the suite is split
  into a pinned test-layer manifest (base / hf / posix) whose
  base layer collects on Windows — 9,296 tests, 0 errors —
  with the heavy imports verifiably blocked in the Linux
  simulated-absence check. Two defects the Windows cell
  itself caught are fixed with regression pins:
  `tools/layer_paths.py` now writes byte-exact output (a
  Windows text-mode stdout glued carriage returns onto every
  printed path), and the two `os.geteuid` root-skip
  decorators are `hasattr`-guarded (the attribute does not
  exist on Windows).
- Setup documentation matches the enforced route (RR-08):
  CONTRIBUTING's canonical setup is the hashed lock sequence
  CI runs (with the floating extras route labelled
  quick/not-gate-equivalent and Windows activation lines
  added), the repo agent instructions point at it, USAGE §7
  is scoped to match, and the README labels its user route
  as such.
- `soupsieve` 3.0.4 → 4.0.0 in the crawl4ai tool lock
  (Dependabot alert #14, CVE-2026-126190: polynomial-time
  DoS in the descendant combinator). The pinned
  beautifulsoup4 4.15.0 admits any soupsieve ≥ 1.6.1, so the
  single pin moved; hashes recomputed from live PyPI and the
  lock's own resolver check is green. The alert auto-closed
  as fixed on the push.

### Changed (exit-code contract + closure records — external-audit W2 closing, 2026-11-12)

- USAGE §6's exit-code table is corrected to the code (R4
  adjudication D1/D2/D3/D5/D6): `doctor` answers 2 on a
  non-ok verdict (1 only when no report could be produced);
  `diff-backends` answers 2 on invalid input; the missing
  `exec-backends` row is added, in the table and in the
  stdout output-contract list; the `surface-noise probe`
  cancellation code is 130, not 2; the `verify` row covers
  all unreadable/invalid input. §15 no longer restates the
  per-command rows (D7): it states the code meanings, points
  at §6 as the one per-command contract, and names
  `diff-reports` as the documented exception to the verdict
  philosophy (D4). The cycle-208 pin that encoded the stale
  "2 cancelled" text is corrected with the reason recorded,
  and a cross-pin now guards the §6/§15 split.
- `.gitleaks.toml`'s comments now record the executed
  history rewrite (owner-authorized 2026-11-12; both
  synthetic fixture strings replaced in all historical
  blobs; the full-history scan reports zero findings)
  instead of the superseded standing-open enumeration; the
  no-allowlist rule is unchanged.
- The stable-release ledger records W2's closure: the
  wave-10 amendments on RR-09, RR-03 and ORCH-D01, the F3
  extension on ORCH-01, all six push SHAs, and the final
  tallies (27 fixed-with-evidence, 23 open, 1
  design-debt-accepted, 1 blocked-external).

### Fixed (wave-10 repairs — external-audit W2 push 6, 2026-11-12)

- Bug-hunt wave 10 attacked pushes 1–5's own surfaces and
  proved four defects by execution; all are repaired here.
  Evidence-excluded diffs now compare the stored payloads
  (F2, RR-09): on the both-sides `evidence_excluded` path,
  an `expected_answer` change, an `answer_value` change and
  a removed record previously still read `identical: true`
  on default exports; observable drift now sets the section
  changed and publishes `unvalidated_drift`. The negation
  validator recomputes its protocol (F4, RR-03): the stored
  protocol object must equal the frozen instrument for its
  own seed/backend pair and its fingerprint must recompute,
  and the records are bound to the generated case set —
  one record per case, skeleton and digests recomputed
  (L4). The `save_report` admission refusal is total (F1,
  ORCH-D01): non-string top-level keys refuse with the
  documented `ValueError`, never a raw `TypeError`, and
  malformed core values (`search`/`held_out` shapes, a
  non-serializable value) can no longer crash the
  projection — it is total over admitted envelopes (L1).
  `serving_backends` joins the evidence-excluded
  degradation (F3): its record validator recomputes both
  id digests from the stripped id streams, so a genuine
  default-export pair now publishes `evidence_excluded`
  instead of `unvalidated`. Regression tests:
  `tests/test_w2_wave10.py`; two existing tests were
  repaired to the new contracts (the negation protocol-
  drift scenario now runs a genuine second instrument;
  the serialization-failure test expects the documented
  `ValueError`).

### Fixed (public-view projections — external-audit W2 push 5, 2026-11-12)

- The default export no longer carries private evidence
  (ORCH-01): with `raw_evidence_included=false`, the public
  view now strips the transfer checkpoints' filesystem
  `path`, the serving records' exact `prompt_ids` /
  `returned_ids` token streams, and the raw `answer_text` of
  all eight instrument sections that record it; the serving
  identity `config` block is reduced to an allowlist of
  digest/count/posture keys instead of passing through
  verbatim. `--include-evidence` exports are unchanged.
  Diffing two default exports degrades the seven sections
  whose validators recompute from `answer_text` (all but
  prune_sweep) to a documented unavailable state
  (`detail: evidence_excluded`, published in
  `section_states`) instead of reporting them invalid —
  those diffs require `--include-evidence` on both runs, as
  the CLI help already states.
- `save_report` refuses non-report payloads (ORCH-D01): an
  admission gate now runs before anything is enriched or
  written — a `schema_version` other than the integer 1, or
  any top-level key that is not a core key or a registered
  section, raises `ValueError` and writes nothing (a
  `schema_version` of 999 was previously saved silently).
  Regression tests: `tests/test_w2_projection.py`.

### Fixed (comparison evidence states — external-audit W2 push 4, 2026-11-12)

- "identical" no longer omits evidence drift (RR-09): every
  diff-reports output now publishes `section_states` for all
  56 dispatched sections — compared / one_sided / absent /
  unvalidated — and a section that is unvalidated on both
  sides whose payloads differ is named in
  `summary.unvalidated_drift_sections`, rendered in the text
  summary, and breaks the identical verdict. (Identical
  unvalidated payloads on both sides are state, not drift.)
- Held-out evidence counts are compared (RR-09): differing
  planned/attempted counts for the common selected candidate
  produce `held_out_planned:{name}` /
  `held_out_attempted:{name}` config-drift entries, the
  held-out mirror of the search stage's `planned:{name}`
  rule — a 1/1 held-out pass no longer compares identical
  to a 50/50 one.
- Unavailable serving cells are unobservable, not negative
  (ORCH-04): `serving_backends_analysis` records
  `fired: null` for capability-absent stop-matrix cells
  (a measured no-fire keeps `fired: false`), the diff
  mirror recomputes the same shape, and the HTML report
  renders such cells "unobservable" instead of "no fire".
  Regression tests: `tests/test_w2_section_states.py`.

### Changed (git history rewritten — owner order, 2026-11-12)

- The repository's git history was rewritten under the owner's
  authorization to remove the two historical gitleaks fixture
  strings from all historical blobs: they were replaced with
  the same replacement strings used at source in W1
  (`ARBITRARY-TEXT-leak-1`, `probe-value-hunter2-leakprobe`),
  and the enumeration comments in `.gitleaks.toml` were updated
  to match. The current tree is byte-identical apart from those
  comments; a post-rewrite full-history scan with the pinned
  gitleaks 8.30.1 reports zero findings and the Secret scan
  history job is green. All commit SHAs from the earliest
  affected commit onward changed; SHAs cited in records written
  before 2026-11-12 are pre-rewrite and historical.

### Fixed (negation coverage — external-audit W2 push 3, 2026-11-12)

- The `negation` section is now compared by diff-reports
  (RR-03): a headline collapse (16/16 joint passes to 0/16)
  previously read `identical: true` because the section was
  produced but never dispatched. The new differ validates each
  side under the recompute standard — exact key sets, the int
  protocol seed, candidate/case counts against the frozen case
  generator, and every stored aggregate recomputed from the
  stored records — and reports protocol, candidate, headline,
  per-arm and discordance drift; the text summary names it.
- The diff instrument census is now a mechanical registry
  (`SECTION_DIFF_KEYS` / `UNDISPATCHED_SECTIONS` in
  diffreports): 56 dispatched sections, and the 8 sections
  intentionally not diffed are named with their reasons (four
  fail-softened CLI diagnostics; four doctor/diff-backends
  diagnostic surfaces). A census test pins the registry against
  the actual diff surface so a future section cannot silently
  go undispatched. Regression tests:
  `tests/test_w2_negation.py`.

### Fixed (exact-type admission — external-audit W2 push 2, 2026-11-11)

- Report validators no longer conflate JSON booleans with numbers
  (RR-04): `_recomputed_equal` is type-strict for every scalar
  on both sides — the old fallthrough admitted a stored bool
  against an expected float — including nested in dicts/lists;
  the six remaining equality-based boolean-or-null admissions
  in the distraction, leading-cell, numform, precision and
  confidence recomputes are exact-type gates, and the precision
  record loop gates `diverged` as bool-or-None.
- The custom structured schema no longer overflows on huge
  integers (SA-04: a 401-digit integer in a `number` field raised
  `OverflowError` from float conversion; ints are finite by
  construction and are no longer converted), and enum membership
  follows JSON Schema §4.2.2 (SA-05: `true` no longer matches an
  integer field's enum `[1]`, nor `1` a boolean field's `[true]`;
  numeric enums still match across int/float spelling). The
  cycle-157 differential oracle and the cycle-67 diff oracle
  implement both rules independently from the same specs.
  Regression tests: `tests/test_w2_exact_type.py`.

### Changed (gitleaks allowlist removed — owner no-exceptions order, 2026-11-11)

- The two cycle-210 gitleaks allowlist entries are removed:
  `.gitleaks.toml` now carries no `[allowlist]` at all (default
  rules via `[extend]` only, with the two findings enumerated in
  the config's own comments), and the cycle-210 pin asserts zero
  allowlist regexes. On the owner's order ("no exceptions — solve
  the findings or leave them be"), the Secret scan history job
  reports exactly the two known verified-synthetic fixture
  findings in pre-W1 history; they stand open and enumerated in
  `docs/STABLE_RELEASE_LEDGER.md` (RR-01). The working tree scans
  clean.

### Fixed (input-boundary totality — RR-02, SA-01, SA-03, RTI-03, RTI-04, RTI-06, wave-9 S3/S4, audit work package W2, 2026-11-11)

- Malformed stored reports no longer crash their consumers (RR-02):
  the frontier differ and the reporting derivations gate the shape of
  `decision_steps`, `flip_ranges`, `pass_steps` and `budget_robust`
  before iterating or looking them up (a scalar `decision_steps`, a
  list `budget_robust`, or a scalar `flip_ranges` degrades the section
  instead of raising `TypeError`), and the precision recompute checks
  `unavailable_candidates` element types before sorting them.
  `diff-reports` now builds both of its outputs fully before emitting
  either, so a comparison can no longer leave a valid JSON artifact
  on stdout next to a traceback and a nonzero exit.
- The surface-noise template evaluator applies the core generation
  contract (`core._valid_generation`) exactly where the plain
  evaluator does (SA-01): a missing or contract-violating generation
  abstains instead of crashing or being scored as a pass.
- An emitted tool call carrying a duplicated JSON argument member is
  a parse failure (SA-03): the arguments are parsed with a
  duplicate-rejecting object hook, so the same emission can no longer
  grade two ways depending on member order.
- Cheap validation now precedes expensive work (RTI-03): the MCP
  probe tool rejects an out-of-range cap or seed before constructing
  its backend, and `exec-backends` validates its stop texts, id
  lists, request scalars, results file and cache ids before loading
  the tokenizer, constructing the backend or probing the stack —
  every failure keeps its established exit code.
- `servingbackends.load_records_artifact` is a bounded, strict
  reader (RTI-04, wave-9 A8-1/A8-2): the read is capped at the record
  sink's own budget plus its envelope allowance, non-UTF-8 bytes and
  non-finite JSON constants fail with the fixed
  `serving_backends_artifact_invalid` code, and dedup/matching keys
  are built only from validated string fields. The `exec-backends`
  `--results` ingestion is bounded by the same results-size budget
  as the report loader.
- The MCP server validates the JSON-RPC envelope before dispatch
  (RTI-06): a frame that is not a valid Request object (wrong
  `jsonrpc` version, an un-echoable id, a non-string method) is an
  Invalid Request (-32600, with a null id when the id itself is
  invalid) and never executes; `tools/call` arguments are no longer
  falsey-coerced — an absent or null member means no arguments, any
  other non-object value is Invalid params (-32602). Notifications
  are still never executed or answered.
- Serving-backend totality (wave-9): a hostile sampler echo compares
  exactly instead of through `float()` conversion, so an oversized
  echoed integer is a `config_echo_mismatch`, not an `OverflowError`
  (S3-1); a returned token id the local tokenizer cannot decode is a
  `stack_response_invalid` observation, not a `KeyError` out of
  `execute_cell` (S3-2); the exported `aggregate_fidelity` counts a
  non-string verdict as unobservable instead of raising `TypeError`
  (S4-1); and `predict_stop_outcome` rejects non-string stop texts
  with the module's own `invalid_stop_texts` code (S4-2).
  Regression coverage: `tests/test_w2_input_boundary.py` (50 tests;
  every defect case failed on the pre-fix tree, every control passed).

### Added (release-policy verifier + non-publishing readiness workflow — RR-06 fence, audit work package W1, 2026-11-11)

- `tools/release_policy.py`: given an exact commit SHA and the
  version a release would claim, it verifies from the GitHub API
  that the CI run, the Secret scan run and the CodeQL run for that
  SHA all completed successfully, that the dependency/static
  security audit job inside the CI run succeeded, and that the tree
  at that SHA carries the claimed version — and rejects with a named
  reason when any evidence is absent, incomplete, failed, cancelled,
  skipped, bound to a different SHA, or version-mismatched. On
  acceptance it prints a JSON receipt naming the exact runs that
  vouch for the exact commit. Covered by recorded-fixture tests for
  acceptance and every rejection mode (`tests/test_release_policy.py`).
- `.github/workflows/release-readiness.yml`: a workflow_dispatch-only
  readiness workflow (no tag triggers, no publish steps, no PyPI
  environment) that re-runs the full quality gate at a supplied SHA
  and then runs the verifier. `release.yml` and the owner's
  publication authority are unchanged; the workflow can produce a
  readiness receipt and nothing else.

### Changed (exclusion-marker inventory + first removal wave — RR-17, audit work package W1, 2026-11-11)

- The exclusion-marker surface is now inventoried mechanically
  (occurrence census over every Python file: 1,089 markers repo-wide;
  314 in the package). Wave 1 removes one bounded class outright: all
  five `type: ignore` markers in the package are gone, replaced by
  genuine typing — deliforge's `_valid_ids` is now a `TypeGuard` and
  its fail-closed conversion boundary narrows with `Iterable`,
  the experiments selection comprehension narrows with a walrus, and
  the MCP server's `_build_backend` declares the `Backend` return
  type it always constructed. `mypy` and `mypy --strict` stay clean,
  and a 1,176-combination differential run over the restructured
  validator shows no behaviour change. The remaining marker classes
  stay enumerated in the ledger (RR-17 remains open).

### Fixed (secret scan was vacuous — RR-01, audit work package W1, 2026-11-11)

- `.gitleaks.toml` now loads the upstream default rule set through
  `[extend] useDefault = true`. The previous file carried an allowlist
  and nothing else; a supplied gitleaks config replaces the default
  rules instead of merging with them, so the Secret scan workflow ran
  with zero rules and could not find anything. Verified with the
  workflow's own pinned, checksum-verified gitleaks 8.30.1: fabricated
  private-key, JWT and Slack-shaped canaries were missed under the old
  config and are detected under the repaired one, in directory and
  history modes, while a benign control stays clean.
- New permanent proof: `tests/test_gitleaks_sensitivity.py` plants a
  never-issued canary (assembled from fragments, so the literal never
  enters the tree) in a disposable directory and a disposable git
  history and requires the exact CI invocation to detect it; the
  Secret scan workflow runs it with the pinned binary before scanning.
  On the pre-repair config exactly the two repo-config canary tests
  fail; after the repair all six pass.
- The two synthetic fixture strings the default rules flag were
  replaced at source with non-credential-shaped equivalents that keep
  each test's invariant (arbitrary error text / probe text must never
  survive into a report): `tests/test_cycle79_evaluate_engine_audit.py`
  and `tests/test_cycle55_evaluate_audit.py`. A full working-tree scan
  under the default rules is now clean with no allowlist at all, and a
  full-history scan finds exactly the two historical occurrences of
  the replaced strings and nothing else. The two pre-existing
  exact-regex allowlist entries are kept, re-documented as
  history-only provenance for those immutable historical blobs;
  removing them is an owner decision (history rewrite or a
  permanently failing history scan), recorded in the W1 report.

### Changed (dependency locks — Dependabot batch #9–#16 dispositioned, 2026-11-11)

- Docs lock (`requirements-docs.txt`): watchdog 6.0.0 → 7.0.0,
  platformdirs 4.14.0 → 4.14.3, python-dateutil 3.0.0 → 4.0.0
  (PRs #9, #10, #11, merged after a hash-locked install proof and a
  strict docs build).
- CocoIndex lock (`tools/requirements/cocoindex.txt`): openai
  2.54.0 → 3.42.1 — the PR #14 bump, landed as a direct lock update
  once cycle 245's litellm 1.108.4 (which admits `openai<4.0.0`)
  removed the resolver conflict that had made the PR uninstallable
  as written. The artifact hashes were re-verified against PyPI;
  the lock already carried `httpx2` for openai 3.x's new default
  HTTP client. PRs #12, #13, #15 and #16 were closed with the
  resolver evidence recorded on each PR (upstream caps in torch /
  sympy / playwright / litellm / cocoindex-code make their proposed
  locks uninstallable today).

### Fixed (cycle 246 — semantic-key repairs — seven defective frozen grading keys, 2026-11-11)

- Seven frozen grading keys whose accepted answers were not uniquely
  entailed by their fixtures — one of them factually wrong — are
  repaired with one-line context/distractor changes that preserve
  every fixture's shape, schema and difficulty:
  - position `capital` (SCI-B-01): the distractor Lisbon — itself a
    European capital — is replaced with Cairo, leaving Oslo the
    unique correct answer.
  - structured + fieldorder `extract-person`: the context asserted
    Ada Lovelace was 36 when she wrote the first algorithm; she was
    27 (the Notes, September 1843; 36 was her age at death). The
    context, the answer and the canonicalisation worked example now
    use 27.
  - structured + fieldorder `route-ticket`: the ticket text now
    states "(priority 3 of 5)", pinning the previously unstated
    priority.
  - structured + fieldorder `route-alert`: the alert now says
    "Page the on-call engineer", entailing the `pager` channel.
  - structured + fieldorder `route-order`: the warehouse answer is
    `north` (Porto is in northern Portugal) and the context states
    that express delivery was requested.
  - fieldorder `route-complaint`: the context now states the
    escalation to the technical team, so `team = technical` is
    uniquely derivable, with `paired` unchanged.
  - toolcall `docs-healing`: the query now asks to "show the top 3
    results", pinning the expected call's `top_k`.
  The repairs are mirrored in the diff validator's frozen copies
  (`diffreports.py`), the reporting prose, the field-order design
  doc and the test mirrors; the new pins in
  `tests/test_semantic_key_repairs.py` fail on the pre-fix tree for
  each named defect and pass after it. The `paired` flags and the
  paired population are unchanged. Finding rows:
  `docs/STABLE_RELEASE_LEDGER.md` §2.1 (SCI-B-01) and §2.3.

### Added (W0 — stable-release capability and contract census, 2026-11-10)

- [Stability contract](docs/STABILITY_CONTRACT.md): the capability
  inventory (12 CLI commands, 4 MCP tools, backends, platform cells),
  the per-section contract table for all 62 persisted report sections
  (53 with a `diff-reports` dispatch, 9 named gaps with their
  exposure), and the boundary-invariants spec — established constants
  and vocabularies cited from code, unestablished invariants named
  with their owning work package.
- [Stable-release ledger](docs/STABLE_RELEASE_LEDGER.md): the frozen
  baseline record (head `1ffdb64`, 587 tracked files, package trees
  byte-identical to the audit baseline `d8a1346`), the status of all
  52 audit and wave-9 findings (49 open, 1 blocked-external —
  DeepSource quota, parked by owner order — 2 accepted design debt,
  0 fixed), and the design of the proposed readiness entry point,
  which does not exist yet. The baseline is recorded as not
  release-ready. Documentation only; no product code changes.

### Added (read-only repository audit, 2026-11-10)

- [Current-state audit and stable-release plan](docs/audit/2026-11-10/README.md),
  with reproducible diagnostics, per-file review depth, sanitized evidence and
  [agent handover](docs/HANDOVER.md). Bound to source `d8a1346`; no product
  fixes, dependency changes, tags or releases are included.

### Fixed (cycle 245 — Dependabot alert fix: filelock/litellm two-pin lock change, 2026-11-10)

- All 13 open Dependabot alerts — every one against
  `filelock==3.32.7` in the hash-pinned cocoindex tool
  lock (`tools/requirements/cocoindex.txt`) — are
  cleared by a two-pin change to that lock:
  `filelock 3.32.7 → 4.2.9` (past the 4.2.1
  first-patched version for all 13 advisories) and
  `litellm 1.106.6 → 1.108.4`. The cap lifted earlier
  than the cycle-239 record expected: stable litellm
  1.108.3 already declares `filelock<5,>=3.16.1`, so
  the fix landed against the current stable release
  instead of waiting for the 1.109 line. Nothing else
  in the 130-entry closure moves — litellm 1.108.4's
  only other base-requirement change (`openai<4.0.0`)
  is already satisfied by the pinned openai 2.54.0,
  and its remaining requirement deltas are
  extra-scoped. Proven by execution before shipping:
  a one-step `pip install --require-hashes` of the
  edited lock in a fresh venv succeeds, `pip check`
  is clean, the cocoindex tool smoke (index + search)
  passes, and pip-audit of the edited lock reports
  zero findings, down from exactly the 13 filelock
  advisories. The hand-maintained Windows colorama
  entry is unchanged, and no alert was dismissed.

### Fixed (cycle 244 — stored-value magnitude validation, bug-hunt wave 8, 2026-11-10)

- The wave-7 disproof lane found six more instances of the
  stored-payload trust-boundary class — a stored value
  consumed before its effective type or magnitude was
  validated — and this cycle closes the class, not just
  the proven sites. The `boundary_audit`,
  `selection_robustness`, and `transfer` validators now
  gate the values inside their per-family / per-axis /
  per-checkpoint maps to dicts, matching the gates their
  sibling clauses already carried, so a truthy non-dict
  entry degrades the side instead of crashing the differ.
  The `budget_frontier` validator type-gates
  `fixture_ids` / `pass_steps` before the length and
  iteration it performs on them, so the validator itself
  can no longer raise on a truthy scalar. Magnitude: a
  stored integer too large to convert to float (legal
  JSON under the loader's digit cap) previously raised
  `OverflowError` out of differs, the HTML renderer, and
  the summary renderer; admission for every stored count
  or measured value a consumer converts now requires
  float-convertibility — tested by conversion, never by
  a literal bound, so the exact representable edge
  (just below 2^1024) still validates — and the
  codebase's safe-conversion convention in the renderers
  is completed uniformly, including values composed from
  admitted operands. On the MCP surface,
  `surfacenoise.hardening_notes` raises the tool's
  invalid-input error for a non-convertible flip
  distance, so an oversized client-supplied distance is
  answered `-32602`, never the internal-error `-32603`.
  The loader's contract is unchanged.

### Added (cycle 243 — R3 build cycle 1: serving-stack backends, llama.cpp arm, 2026-11-09)

- New `exec-backends` subcommand and
  `model_protocol_lab/servingbackends.py` (standard library
  only): the lab can now measure a running llama.cpp server
  (pinned build b12182) directly, instead of only emulating
  other backends' stop semantics from recorded sequences. The
  command probes the server fail-closed before executing —
  authentication (401/200), identity (commit window, resolved
  model path, exactly one slot), a probe slot erase, the full
  Tier-A sampler echo (repeat_penalty pinned at the executed
  neutral 1.0), the prompt echo as text, the vocabulary round
  trip including the GGUF-declared end-of-turn ID, and the
  `timings.cache_n` cold/warm discrimination — then runs
  standalone stop/EOS cells, an optional fidelity replay of
  recorded observations (stream-conditioned verdicts;
  `GENERATION_STREAM_DIVERGED` reported beside the stop
  verdict), and an optional four-arm cache protocol (cold,
  warm repeat, shared prefix, divergent control; reuse above
  one token on the cold or divergent arm is
  `cache_protocol_contaminated`). Unsupported request fields
  record `capability_absent` cells; nothing is executed in a
  degraded form and nothing falls back silently. Records
  carry token IDs and SHA-256 digests only — no raw stop or
  answer text — and persist incrementally, so an interrupted
  run leaves a readable prefix. The new `serving_backends`
  report section is opt-in only, never part of selection, and
  ships with a fresh `diff-reports` mirror (digests,
  configuration fingerprint, dispositions, EOS attribution,
  and the fidelity aggregate all recomputed from the stored
  section) and HTML rendering under its own name. The vLLM
  adapter, a `serve` extra, and a vLLM version window are
  deliberately not included; the schema carries their shapes
  only. Design record: `docs/SERVING_BACKENDS_DESIGN.md`;
  operator documentation: USAGE §8.65. The command's flags:
  `--base-url`, `--api-key`, `--gguf`, `--model`, `--out`,
  `--prompt-ids`, `--stops`, `--eos-id`, `--min-tokens`,
  `--max-new-tokens`, `--seed`, `--timeout`,
  `--hardware-class`, `--results`, `--cache-cold-ids`,
  `--cache-shared-ids`, `--cache-divergent-ids`. Exit codes for
  `exec-backends`: 0 (report produced, including a recorded
  probe-gate failure), 2 (invalid input), 1 (no report could
  be produced).

### Fixed (cycle 242 — DeepSource fix-down, wave 3, 2026-11-09)

- Twenty-one of the twenty-six enumerated non-PY-R1000
  DeepSource rows left standing after wave 2 are fixed in
  code, under the standing rule that a finding is fixed or
  stands open — nothing dismissed, ignored, or
  suppressed. Test-local shapes: four reverse-direction
  diff calls now bind the swapped pair by keyword
  (PYL-W1114); a fake `__import__`'s shadowing parameters
  are renamed (PYL-W0622); three test doubles whose
  helper methods collided with `__init__`-assigned
  attributes rename the methods (PYL-E0202); the
  inventory test's exhaustion sentinel is a named
  module-level object (PTC-W0063). The four mutation
  gates that `exec`d mutated source in memory now write
  the mutated text to a temporary file and load it with
  `spec_from_file_location` — the cycle-41 pattern — and
  all twenty-seven named gate tests were re-proven to
  kill their mutants under the new loader (PYL-W0122).
  The examples script's imports now lead the file, with
  the bare-checkout `sys.path` bootstrap kept as the
  `except ImportError` fallback; the committed sample
  report regenerates byte-identically (FLK-E402). Five
  rows stand open and are enumerated in
  `docs/SECURITY.md`: the two import cycles
  (PYL-R0401 ×3 rows), the SQLAlchemy-premise row
  (PY-W0800), and the prose literal inside a dated audit
  entry (SCT-A000). The wave-2 record's reasons for
  PYL-W0122 and PYL-W0622 were factually wrong and are
  corrected in the wave-3 section; the dated table
  itself is not edited. DeepSource's own integration
  has created no analysis run since 2026-11-01, so no
  capture was attempted and every count is a derivation
  from the cycle-226 capture via local analyzer runs:
  derived standing-open is 331 (352 − 21), of which 326
  are the adjudicated PY-R1000 rows.

### Fixed (cycle 241 — stored-payload trust-boundary fixes, bug-hunt waves 4+5+6, 2026-11-09)

- The diff/report mirrors consumed stored payload values
  before type-checking them, so a damaged or crafted
  results file crashed `diff-reports` or the HTML renderer
  with a raw traceback instead of degrading to the frozen
  `available` vocabulary. One combined fix cycle closes
  the three parent-verified bug-hunt waves' findings.
  Wave 4: the numform mirror's `value_id` construction
  gate paired a Unicode-lenient `isdigit()` with `int()`
  (a superscript or circled digit id raised `ValueError`);
  it now carries the `isascii()` guard its sibling sites
  carry, and the reporting distraction sort key carries
  the same guard. The confidence mirror's final-line
  grammar and the bundle manifest's SHA-256 screen were
  applied with `.match()`, whose `$` admits one trailing
  newline on a stored field; both now apply
  `re.fullmatch`, aligning with the sibling fullmatch
  sites (the pack conversion also closes wave 5's F4:
  a newline-carrying `catalog_sha256` previously verified
  `ok` and was echoed into the verified report). Wave 5:
  the ws_canonical validator now type-gates
  `fragile_candidates` before the differ's `set()`; the
  frontier renderer validates span and step elements to
  the `safe_budget_floor` standard before comparing or
  keying on them; the portfolio renderer skips the
  per-member lookup for non-string member names. Wave 6:
  the token_healing validator type-gates `falsification`
  and the template_robustness validator type-gates the
  `operators` map and its entries before the differs'
  `.get` reads; nine unhashable-operand sites in seven
  sections (repetition, leading, distraction and dateline
  cell details, the field_order record detail — whose
  constant also takes the tuple shape of its density
  sibling — the confidence elicited code, protocol
  screens and control case, and the multiturn fixture
  lookup) validate the operand's type before the
  membership test or dict lookup, so a list or dict leaf
  degrades exactly like a wrong string; and the dateline
  anchor branch validates the treated cell (dict shape,
  `_leading_int_ok` input tokens) before subscripting
  it. By the wave-4 fix brief's adjudication, the
  distraction plant grammar is also converted to
  fullmatch — a named, protocol-visible decision: a
  census of every shipped fixture and case source found
  no `expected` value ending in a newline, so no shipped
  case changes arms or digests, and `planted_answer`
  now honours its documented contract that
  whitespace-padded shapes return None. The 17
  document-only `$`-grammars, the presence-flag
  `isdigit()` pair (producer and mirror agree by
  execution) and scorerlens' published numeric grammar
  are untouched, per the same adjudication. Every fix
  ships regression tests proven to fail on the pre-fix
  code (56 tests in `tests/test_cycle241_fixwaves.py`;
  32 fail pre-fix, the remaining 24 are honest-behavior
  controls). The docs ride-alongs: the mkdocs nav label
  for the real-checkpoint page now reads "(cycles 235
  and 240)", and `docs/RELEASE_NOTES_0.2.0.md` is rolled
  forward from cycle 228 through this cycle.

### Changed (cycle 240 — real-checkpoint battery remainder, 2026-11-08)

- `docs/REAL_CHECKPOINT_VALIDATION.md` now records cycle
  240's execution of the battery rows cycle 235 left open,
  under the same frozen settings: gpt2-medium and
  gpt2-large completed both families (192 generations) and
  TinyLlama-1.1B-Chat completed its chatml row (36
  generations). Every candidate scored 0/12
  exact-and-boundary passes and every decision is
  `no_candidate` with the held-out split never read; the
  page records the per-row failure taxonomy, stop-cause and
  boundary-audit readings (including TinyLlama chatml's
  `max_length`-dominant profile and gpt2-medium chatml's
  single `boundary-text-mismatch` generation), the extended
  cost record, and adapter verdicts upgraded from
  doctor-verified to generation-proven for gpt2-medium and
  gpt2-large. The TinyLlama llama3 row did not complete —
  six attempts were each killed by a host reboot — and is
  carried as the page's named remainder with the kill
  evidence; the gated Llama-3.2 rows, the 3B RAM exclusion
  and the Gemma adapter exclusion stand as before.
  VALIDATION's evidence header and not-established scope
  rolled to cycles 10–240 and the widened matrix, the
  README's scoped-evidence phrase was corrected, and the
  two docs-currency test pins guarding those claims moved
  with their reasons recorded. No code changed.

### Changed (cycle 239 — security-policy dated records, 2026-11-06)

- `docs/SECURITY.md`'s Dependabot section gains the
  2026-11-06 re-verification record for the 13 open
  filelock alerts (all in the cocoindex tool lock): a
  dedicated remediation lane re-audited every
  repository manifest with pip-audit (nothing else
  found), re-measured the block (litellm, latest
  stable 1.108.1, is still the only package in the
  closure capping `filelock<4.0`), and proved the
  remedy against the release candidate that lifts
  it — litellm 1.109.0rc1 already declares
  `filelock<5`, and the two-pin lock change (filelock
  4.2.9, litellm 1.109.x) installs hash-locked, passes
  `pip check`, and passes the tool smoke. It lands
  the day the first stable litellm ≥ 1.109.0
  publishes (a watch is armed on that trigger);
  forcing the pin was tested, runs, and was rejected
  because it cannot be expressed in the hash-locked
  one-step install. The alerts remain open and
  undismissed. The section also gains the closure
  record for Dependabot PR #7 (the dev-hf
  minor-patch group): blocked by resolver execution
  on sympy's `mpmath<1.4` cap and torch's exact
  `cuda-toolkit==13.2.2` pin, left open by cycle 234
  as the torch-lock regeneration cycle's tracking
  object, and closed on 2026-11-05 — evidence pointer
  recorded on the PR, branch deleted — when the owner
  restated the one-branch rule; its bumps still wait
  on that regeneration cycle. No code changed.

### Fixed (cycle 238 — typographic-emphasis decomposer agreement, 2026-11-06)

- `typographicemphasis.decompose_cell` read the cell
  verdict by truthiness and the boundary flag by
  `not cell.get(...)`, where its diff-reports mirror,
  the sibling decomposers (enumeration convention,
  compatibility form) and the module's own
  `_cell_verdict` all read `is True`. On cells carrying
  non-bool JSON scalars the two paths returned
  different classes (verdict 1: producer `pass`, mirror
  `non_answer` or `wrong_value`; boundary_found 1 with
  the expected digest: producer `non_answer`, mirror
  `boundary_only`) — 880 divergent instances over the
  bug-hunt campaign's 2,640-cell grid, none on
  bool-shaped cells. Not reachable through the shipped
  CLI (staging builds records in-process with genuine
  bools, and the mirror rejects non-bool cells before
  decomposing), but the producer/mirror agreement the
  diff rests on now holds by construction: both reads
  are `is True` reads, pinned by a regression test
  naming both shapes. Found by the parallel bug-hunt
  lane (bug-hunt 3, finding F1) after cycle 237
  shipped; fixed here rather than carried.

### Added (cycle 237 — typographic emphasis probe, 2026-11-06)

- `run --typographic-emphasis`: a frozen 24-case
  fact-recall panel whose fact sentence's topic span
  carries one typographic treatment (bold, italic,
  monospace, or the span uppercased, against a verbatim
  control; exactly one treated occurrence per case),
  read out per template family and per arm behind the
  encode-time token-id gate and the completion guard.
  The fire rule is the sibling shape; the new part is
  the certificate — when the statistic event (D >= 10,
  H <= 5 over every failure class, net harm <= 0) holds
  on the full 24-case id-divergent domain, is stable
  under the worst-case completion, and the candidate's
  bold-detection positive control passed in the same
  run, the arm is labelled `equivalence_certified` at
  delta 0.34, with the completed heterogeneous-class
  bound (0.013826 per comparison at alpha 0.02) and the
  family-wise price printed beside every label. A PC-B
  `***topic***` arm is reported descriptively. Full
  contract: `docs/TYPOGRAPHIC_EMPHASIS_DESIGN.md`;
  manual: USAGE section 8.64. The diff-reports mirror
  recomputes every label, certificate included, from
  the committed counts.

### Changed (cycle 236 — one-branch docs publishing, 2026-11-06)

- The docs site is published by GitHub Actions again
  (`.github/workflows/docs.yml`:
  `actions/upload-pages-artifact` + `actions/deploy-pages`,
  Pages `build_type=workflow`), restoring the cycle-214
  mechanism, and the `gh-pages` branch is deleted: the
  repository now keeps exactly one branch, `main` (owner
  order, 2026-11-05). Cycle 222's branch publishing is
  retired. Every workflow publish mints one Deployment
  record in the `github-pages` environment; under the
  standing deployments duty, the records minted by this
  cycle's publishes were deleted immediately after
  verification and the deployments list reads empty. The
  two docs-mechanism pins (the cycle-214 docs-site test and
  the cycle-215 grants test) were rewritten to the
  restored contract.

### Added (cycle 235 — real-checkpoint validation, 2026-11-05)

- The lab's first real-checkpoint evidence
  (`docs/REAL_CHECKPOINT_VALIDATION.md`): four real
  checkpoints acquired with revision pins and SHA-256
  digests (GPT-2 124M/355M/774M and TinyLlama-1.1B-Chat)
  and passed through `doctor`; the GPT-2 (124M) core
  battery (chatml + llama3, 96 generations) completed
  with both decisions `no_candidate` and the
  `no-boundary-in-N` taxonomy label recorded in every
  generation (that label does not separate a missing
  boundary sequence from a wrong answer, so no
  boundary-occurrence count follows from it; a
  string-level stop would have fired in 95 of 96), and
  TinyLlama's behavioural template probe result was
  inconclusive (all 8 word-swap pairs ended in render
  errors; zero pairs exercised — root-caused 2026-12-16 to
  the lab's render worker never plumbing `eos_token`, fixed
  and re-banked clean 8/8 the same day; see the movement-
  review entry above). The
  remaining battery rows (TinyLlama generation rows,
  gpt2-medium, gpt2-large) and the gated Llama-3.2 rows
  are recorded in that page as not established, with
  their blockers named (host reboots; HF token not yet
  present), not silently dropped.

### Fixed (cycle 234 — test infrastructure and dependency hygiene, 2026-11-05)

- The cycle-231 census test derived its Unicode census from a
  workspace-local copy of the pinned UnicodeData.txt when one was
  present and silently fell back to the host `unicodedata` when
  absent, so its hardcoded counts failed deterministically on CI
  legs whose Unicode version differs (3.11: UCD 14; 3.13: UCD
  15.1) — the defect behind the red 3.11/3.13 closing legs of
  cycles 231–233. The pinned file (15.0.0, SHA-256 verified before
  use) is now vendored at `tests/data/UnicodeData.txt` and is the
  only source; absence or a digest mismatch fails the census
  loudly. Verified under real 3.11.18 and 3.13.18 interpreters.
- The cycle-89 debug-script signal tests failed intermittently
  in long legs (rc 0). Diagnosed by reproduction: a runner that
  ignores SIGINT (a detached launcher's `trap "" INT`) hands the
  child that ignored disposition across exec, so the signal
  never lands — the spawn helper now resets the child's signal
  dispositions to default. The tests also stopped relying on a
  timing window that measurement showed to be sub-second (the
  9,000-command script runs in ~0.30s end to end): the child now
  proves it is inside the interruptible region with a marker
  file (its own `.save` command partway through the script,
  ~50,000 further commands behind it), and the double-SIGINT
  case sends both signals back-to-back so the second cannot
  land in the interpreter-shutdown window.
- Dependabot PR #8 (filelock 4.2.1 in the cocoindex tool lock)
  was closed as genuinely blocked upstream: pip's resolver
  refuses the combination because litellm requires
  `filelock<4.0` (still true of the latest litellm, 1.108.0);
  the 13 alerts stand open and documented in `docs/SECURITY.md`.
  PR #7 (dev-hf minor-patch group) was left open with executed
  evidence recorded on it: its CUDA bumps are coupled to torch
  2.15.0's exact `cuda-toolkit==13.2.2` pin and its mpmath bump
  to sympy 1.14.0's `mpmath<1.4` cap, so both wait on a future
  torch-lock regeneration cycle.

### Added (cycle 233 — enumeration-convention probe, 2026-11-05)

- An enumeration-convention probe
  (`run --enumeration-convention`,
  `model_protocol_lab/enumerationconvention.py`): a
  generated panel of 24 fact-recall cases (a frozen
  nine-item list of word-number inspection codes, two
  neutral carrier sentences, a question) is rendered
  under six marker systems -- arabic control, upper
  alpha, lower alpha, Roman, parenthesised wrapper
  (expected-null), and the index-free bullet
  (expected-null) -- with the items, order, question,
  and carriers byte-identical across arms and the count
  never stated, scored per candidate and arm by the
  guarded id-divergent classification with the answer
  decomposition (pass / boundary-only / wrong-value /
  echo / form-only / non-answer; a wrong value wearing
  one marker-shaped prefix or suffix counts toward the
  alarm exactly as a bare one does), the by-position
  length join, and the operating characteristics
  printed beside the licence (full contract:
  `docs/ENUMERATION_DESIGN.md`, wave-12 round 4 built
  as amended A1-A9). Informational only; never affects
  selection.

### Fixed (cycle 232 — docs truth-repair, R1 of the competitive research program, 2026-11-05)

- The README's "How this differs from nearby tools" section was
  rewritten to the claims that survived the 2026-11-04 primary-source
  re-verification against 26 tools (program record:
  `~/workspace/agents_out/competitive_research/` — landscape matrix,
  gap analysis, redesign program). Corrected: lm-eval applies the
  checkpoint's chat template only on request (`--apply_chat_template`
  is opt-in, not the default); vLLM stops on token IDs and HF's
  `StopStringCriteria` matches token sequences, so the boundary claim
  is now the post-hoc measurement use, not the mechanism; exactly-N
  generation is reframed as this lab's default, not a capability
  (vLLM `ignore_eos` and llama.cpp `--ignore-eos` ship the same
  opt-out); the abstention rule is credited to Chow's reject rule
  (1970) and selective prediction, applied to format selection.
  Added, in narrowed combination form: behavioural template probing
  (static Jinja scanners already ship in promptfoo ModelAudit and
  Guardana — the fail-closed in-path firewall and the word-swap
  sentinel probe are the difference), replay and mirror-recomputed
  diffs for result files (with the unsigned-seal caveat stated),
  content-level split hygiene, and falsification rules frozen in
  advance with denominators in the output. The surface-noise
  paragraph's CoIPO "decoding radius" gloss (arXiv:2603.03314) is
  cut to what the paper shows. The differs baseline is re-dated to
  2026-11-04.
- "Zero runtime dependencies" now carries its qualifier where it
  does differentiation work (README): the core install is
  dependency-free; measuring a checkpoint requires the optional
  `hf` extra. The README Status line's coverage figure is the
  precise value from the cycle's own gate run.
- "Pre-registered" is replaced by "frozen in advance" across the
  living documents (README, `docs/USAGE.md`, the `*_DESIGN.md`
  set — 55 occurrences): the rules are fixed in code and docs
  before a run but registered with no independent registry, and no
  OSF-style registration is claimed. Dated entries in
  `docs/RESEARCH_LOG.md` and this changelog stand as written; the
  log carries dated correction notes (2026-11-05) at the Round A
  summary, the Cycle 1 review, and the surface-noise entry,
  covering the restated competitor findings and the CoIPO gloss.
  No code changed in this cycle.

### Added (cycle 231 — compatibility-form substitution probe, 2026-11-04)

- A compatibility-form substitution probe
  (`run --compatibility-form`,
  `model_protocol_lab/compatibilityform.py`): a
  generated panel of 24 fact-recall cases (frozen topics,
  a word-number inspection code, two neutral carrier
  sentences, a frozen six-field marker sentence, a
  question) is rendered verbatim and with exactly one
  frozen compatibility character substituted into its
  own class's marker field — `ligature`, `enclosed`,
  `fraction`, `superscript`, `roman`, `katakana`. The
  population is frozen from UnicodeData.txt pinned to
  Unicode 15.0.0 (117 characters with a tagged
  compatibility decomposition, NFC and NFD fixed, NFKC
  fold distinct, `<wide>` excluded; the data file's
  SHA-256 and the derived table's own digest are frozen
  in the module, and every record carries the
  frozen-table version pin and its six drawn members as
  code points). Readings are the NFKC fold, with the one
  disclosed transcription that the fraction solidus is
  written U+002F rather than the fold's U+2044. The
  readout is a guarded classification per candidate and
  arm over the id-divergent paired population (at least
  10 control passes, at least 6 wrong-value discordants,
  acquittals stable under worst-case completion of the
  missing pairs, labels withheld above 6 incomplete
  divergent cases), with the arm's divergent-domain size
  printed beside every label, a total six-class
  decomposition of completed cells, the per-arm dose
  deltas and token-ID report, and the exact operating
  characteristics (competent-null fire 0.0173
  independent / 0.0044 paired exact; family-wise
  expectation 2.4875 false labels over 144 comparisons,
  paired 0.6397) printed beside the licence. Records
  carry digest-bound answer text on every cell. Design:
  `docs/COMPATIBILITYFORM_DESIGN.md`, built as amended
  (A1–A9) after the wave-12 round-3 fresh review.

### Fixed (cycle 231 — adversarial-audit findings F1–F6, 2026-11-04)

- The frozen value grammar in the compatibility-form,
  confusable-skeleton and invisible-characters probes is
  now applied with fullmatch semantics in the producers,
  the diff-reports mirrors and the test oracles: under a
  plain `re.match` the `$` anchor also matches before a
  trailing newline, so an answer equal to the expected
  value plus a newline classified `wrong_value` and
  counted toward the headline J — six such artefacts at
  D ≥ 10 would have manufactured a
  `discordant_asymmetric` fire (audit F1, found by the
  cycle-231 adversarial audit and reproduced by
  execution before fixing; each probe's battery carries
  the trailing-newline witness).
- The diff-reports validators for compatibility form,
  confusable skeleton, invisible characters and record
  notation no longer raise `UnicodeEncodeError` on a
  cell `answer_text` containing a lone surrogate: the
  digest binding now uses a guarded text digest (the
  cycle-190 A3 pattern), so the payload is rejected
  instead of crashing the whole diff (audit F2 and its
  sibling sweep).
- The producer aggregate of the compatibility-form
  probe reads cell verdicts through the safe accessor,
  matching its mirror (audit F5); `decompose_cell` is
  total in the arm argument (an unknown arm has no
  class table, so the echo class cannot fire — audit
  F4); `arm_content` raises on an unknown arm instead
  of silently rendering the control content (audit F6).
- One shipped test pinned the host interpreter's
  Unicode version (`POPULATION_AUDIT["unicode_version"]
  == "15.0.0"`), which fails on CPython 3.11 (UCD
  14.0.0) and 3.13 (UCD 15.1.0) on an otherwise-correct
  build; it now pins the frozen data (the pinned file
  digest, the table digest, the data-version field) and
  checks the host field only against the host's own
  reported version (audit F3; the test suite for the
  probe passes under all three interpreters).

### Fixed (cycle 230 — DeepSource fix-down wave 2, 2026-11-03; recorded retrospectively in cycle 283)

- DeepSource wave-2 disposition: 41 findings fixed in code and the
  remainder dispositioned in `docs/SECURITY.md` (closing commit
  `ad5d4538`). This entry was missing from the changelog when the
  cycle landed; it is recorded here in chronological position from
  the commit record, not reconstructed from memory.

### Fixed (cycle 229 — DeepSource fix-down wave 1, 2026-11-02/03; recorded retrospectively in cycle 283)

- DeepSource fix-down wave 1 across seven pushes (closing commit
  `ba75023f`): lint/type findings fixed in code (including
  FLK-E501, PYL-R0124, PYL-W0621 batches). This entry was missing
  from the changelog when the cycle landed; it is recorded here
  in chronological position from the commit record.

### Security (cycle 228 — Dependabot filelock alerts, 2026-11-02)

- The new cocoindex tool lock surfaced 13 Dependabot alerts
  against its transitive `filelock==3.32.7` pin. All 13 are
  patched only in filelock 4.x, which the closure's litellm
  (latest release) still excludes (`filelock<4.0`), so no
  admissible upgrade exists; the alerts stand open and are
  enumerated with the full analysis in `docs/SECURITY.md`
  rather than dismissed.

### Fixed (cycle 228 — release-notes story, 2026-11-02)

- The stale 0.1.0 release notes (they described cycles up to 144
  and 9 subcommands) are no longer linked from the documentation
  navigation now that the version story is 0.2.0; the 0.2.0 draft
  notes cover cycles 227–228 as well and keep the honest framing:
  prepared for the owner's tag, nothing published.

### Changed (cycle 228 — pinned build backend, 2026-11-02)

- The PEP 517 build backend is pinned exactly: pyproject.toml's
  `[build-system]` now requires `setuptools==84.2.1` (the version the
  hash-pinned `tools/requirements/pip-setuptools.txt` installs), and
  every in-repo build path — `tools/release_build.py`, the CI package
  job, the cross-OS smoke job — builds with `--no-isolation`, which
  fails unless the ambient backend is exactly that version. A
  floating `setuptools>=77` floor previously let the then-latest
  backend build release artifacts with its version recorded nowhere
  (security audit 2, finding B-02). The release workflow's build job
  also bootstraps the pinned pip (`tools/requirements/pip.txt`)
  before installing anything, like every other workflow (B-05).

### Fixed (cycle 228 — sdist mode normalization, 2026-11-02)

- `tools/release_build.py`'s sdist normalization now canonicalizes
  tar member modes (0o644 for plain files, 0o755 for directories and
  executables) alongside mtime/uid/gid. Member modes were a
  fingerprint of the checkout's umask, so identical content under a
  different umask produced a different sdist hash; reproducibility
  held only because every build copy shared one umask
  (deployment-preparation finding F-A2). The from-sdist procedure
  now also pins its extraction method — Python `tarfile` with
  `filter="data"` (F-A1).

### Security (cycle 228 — CI least privilege, 2026-11-02)

- The CI test job no longer holds `actions: write`. Its stated
  justification (pip cache and failure-artifact upload) is disproven
  in-repo: the docs build job performs both under `contents: read`
  alone, since both services run on the Actions runtime token
  (security audit 2, finding A-L1). The job keeps `contents: read`
  and the `id-token: write` the Codecov OIDC upload needs.

### Changed (cycle 228 — fully hash-pinned tool locks, 2026-11-02)

- The two development-tool locks are now complete hash-pinned
  closures, installed with `--require-hashes` (security audit 2,
  findings B-01/B-03). `tools/requirements/crawl4ai.txt` grows from
  2 unpinned-hashed entries to the full 100-entry closure of
  Crawl4AI 0.9.5 + Playwright 1.64.1, with Requires-Python
  marker-split pairs (numpy, networkx, pyee, scipy) and tqdm's
  Windows colorama line added by hand; installs are proven on
  CPython 3.11/3.12/3.13. `tools/cocoindex_agent_search.py` now
  installs from a new `tools/requirements/cocoindex.txt` (the
  129-entry closure of cocoindex-code[full] 0.2.42, including the
  win32-only pywin32 and colorama lines) on both its uv and pip
  paths. For the Chromium browser Playwright downloads: the
  Playwright wheel is hash-pinned and its bundled browsers.json
  pins the exact Chromium revision; the installer now verifies the
  installed revision directory against that pin and records the
  revision in the install receipt. Upstream publishes no content
  hash for the browser archives themselves, so that download rests
  on HTTPS and the pinned revision — documented in
  docs/crawl4ai.md rather than papered over.

### Fixed (cycle 228 — tooling-lock closure gaps, 2026-11-02)

- The older hashed locks are closed on every target a metadata
  sweep checked (finding B-04): build.txt gains the Python < 3.12
  lines a Linux 3.12 resolution never sees (keyring's
  importlib_metadata, jaraco.context's backports.tarfile, and
  importlib_metadata's zipp, each with its parent's marker and a
  complete hash set, verified against a real 3.11 resolution and
  install); dev.txt, dev-hf.txt and audit.txt gain their missing
  Windows colorama lines (pytest's, typer's and bandit's markers
  respectively); audit.txt gains a pip pin identical to
  tools/requirements/pip.txt, so it installs standalone instead of
  relying on the security job's install order to satisfy pip_api.
- `pylock.toml` declares its target honestly (B-06): PEP 751
  `requires-python = "==3.12.*"` and a single `environments` marker
  (CPython 3.12 / Linux x86_64) — pip now installs the lock on
  3.12 and refuses it on 3.11/3.13 instead of failing obscurely
  on missing wheels. Its header no longer claims CI installs the
  latest ruff/bandit (B-07; CI has installed the hashed
  tools/requirements files since cycle 217), and the repo's agent
  instructions carry the same correction.

### Fixed (cycle 228 — CLI test-hook hardening, 2026-11-02)

- The shipped CLI's signal-ready test hook
  (`MODEL_PROTOCOL_LAB_TEST_SIGNAL_READY_FILE`) opened its marker
  path with a plain truncating `open(path, "w")` (security audit 2,
  finding C-05): any pre-existing file at an env-var-supplied path
  lost its content when the `run` command started. The marker is
  now written with `O_CREAT | O_EXCL`, so a pre-existing file is
  never truncated — the hook silently writes nothing instead —
  while a fresh marker path still receives the readiness marker
  the signal-handling tests observe.

### Fixed (cycle 228 — contamination sweep budget, 2026-11-02)

- `contamination_report`'s all-pairs difflib sweep was unbounded
  (bug-hunt finding F5): its module docstring claimed the quadratic
  cost was bounded because "fixtures are small", but the dataset
  loader's own caps (100 fixtures per split, 16,384-char fields)
  admit inputs whose sweep takes minutes — a legal 20+20-fixture
  dataset did not finish in 25 s. The sweep now runs under a
  wall-clock budget (default 10 s) in the established
  `core.template_diff` style: the ratio is computed by a
  deadline-checked replication of difflib's matching-blocks queue
  (byte-identical results whenever a sweep completes), trigram sets
  are computed once per fixture, and when the budget is exhausted
  the report covers only completely evaluated held-out fixtures
  and carries `budget_exhausted: true` (absent on completed
  sweeps, so the long-standing report shape is unchanged). The
  CLI warning and the HTML hygiene line both surface the
  truncation: an exhausted sweep never reads as a completed clean
  sweep. The docstring now states the true mechanism.

### Fixed (cycle 227 — MCP session robustness, 2026-11-01)

- A routine client disconnect no longer kills the MCP server: a
  broken pipe on a response write ends the session cleanly with
  exit 0 instead of a BrokenPipeError traceback (exit 120).
- `surface_noise_hardening_notes` maps type-confused report fields
  (TypeError/AttributeError escapes) to -32602 invalid params, like
  the ValueError case, instead of -32603.
- A `local_hf` backend that cannot be constructed from the
  client-supplied checkpoint now raises -32602 with a fixed message
  instead of escaping as -32603. This deliberately reclassifies the
  specimen pinned in cycle 196: construction failure caused by the
  params is an invalid-params outcome; the -32603 pin now rests on
  a genuine mid-execution tool failure specimen.
- The probe restores a pre-existing host SIGALRM timer (not just
  the handler) after its sweep, and a probe call served from a
  non-main thread degrades to an unbounded sweep instead of dying
  as -32603 on the main-thread-only signal calls.

### Fixed (cycle 227 — verify binding and surface-noise cap contract, 2026-11-01)

- `verify_results` summaries are now bound to their ground records:
  `attempted` must equal the observation count and
  `exact_and_boundary_passes` must equal the observations passing
  exactly with a boundary, for search entries and the held-out entry
  alike — a summary-only forgery no longer verifies. `planned` must
  be a positive integer (the producing pipeline's construction
  contract), closing the vacuous planned == 0 winner in both the
  consistency check and the selection replay, and
  `aggregate_eligible` is read as a strict bool everywhere, never by
  truthiness. (The cycle-173 determinism fixtures shipped summaries
  that contradicted their own observations; the fixture builder now
  derives its counters from the observations it ships.)
- The surface-noise SelfTest and control-calibration backends now
  truncate to the generation cap instead of emitting over-cap
  "limit" generations below max_new_tokens == 5, and the probe
  scoring path abstains on any generation outside the core contract
  instead of scoring it. (The template-robustness stage's scorer was
  examined as a sibling and deliberately not aligned: its backends
  speak a wider reason vocabulary than the core contract's closed
  set, as its pinned suite attests.)

### Fixed (cycle 227 — diff-reports crash escapes and oracle integrity, 2026-11-01)

- The invisible-chars and confusable-skeleton diff sections
  subtracted per-arm token counts before type-checking them, so a
  type-confused count (a string, a list) escaped `diff_reports`
  as a raw `TypeError`; both sections now validate first, like
  the older sections, and judge the payload invalid (bug-hunt
  wave 2, BH2B-01/02). The test oracles carried the same flaw and
  are reordered with them.
- A truthy non-dict surface-noise `baseline` escaped the
  surface-noise diff as a raw `AttributeError`; the payload
  validator now checks the field like its siblings (F1).
- Lone-surrogate fixture ids escaped five diff sections as raw
  `UnicodeEncodeError` at their fixture-set digest sites; each
  site now fails closed, as the cycle-190 site already did (F6).
- The diff test oracles' `identical` conjunctions omitted five
  sections (history-frame, prune-sweep, record-notation,
  invisible-chars, confusable-skeleton), so a one-sided pair was
  certified identical while the oracles' own summaries reported
  the asymmetry; the cycle-67 and cycle-27 conjunctions are
  complete now (BH2B-05).
- The cycle-67 oracle compared recomputed values with plain
  equality where the producer compares type-strictly, so a
  bool-as-int or float-as-int forgery passed the oracle while
  the producer rejected it; the oracle's newest-section
  validators now share the producer's type-strict semantics
  (BH2B-08).

### Fixed (cycle 227 — JSON discipline completed at the remaining parsers, 2026-11-01)

- The sealed-bundle manifest parser accepted an overflowing float
  literal (`1e999` became `inf`): the verify verdict stayed `ok`
  and the report re-emitted the value as the bare token
  `Infinity`, which is not valid JSON. The manifest parse now
  carries the same `parse_float` hook the results parser has
  carried since cycle 202, so the literal fails as
  `manifest_unparseable` like its `Infinity` spelling already did
  (bug-hunt wave 2, F2).
- `structured.classify_response` parsed model output with a plain
  `json.loads`, so `NaN`, `1e999`, or duplicate keys in an
  unchecked field earned `adherent`. Duplicate keys are now a
  parse failure, and an undeclared field's subtree must be finite
  throughout — the schema stage owns number finiteness in this
  module, so a non-finite number in an extra field earns
  `schema_failed`, the verdict a checked field already earned
  (cybersecurity audit 2, C-02).
- The checkpoint JSON readers (`backends` asset reader and the
  doctor safetensors header check) accepted duplicate keys,
  non-finite numbers, and lone surrogates; both now apply the
  same discipline and fail in their existing fixed vocabularies
  (cybersecurity audit 2, C-03). Well-formed checkpoints are
  unaffected.

### Fixed (cycle 226 — DeepSource fix-down for cycle files, 2026-11-01)

- The fresh DeepSource capture at the cycle-226 head was audited
  occurrence by occurrence: the findings the cycle's own code
  introduced are fixed in code, not annotated — the debug shell's
  script-mode state is now reached through a `script_mode`
  context manager and a `script_error_count` property instead of
  protected-member access from `run_script`; three helper methods
  in the operability tests are static methods; a redundant
  function-level `tempfile` import in the cycle-196 tests is
  removed; a surfacenoise docstring containing a `\\ud800` escape
  is a raw docstring. Two standing findings grew by title only
  (the `main` and `_parse_fixtures` complexity figures, +1/+2
  from the cycle's required branches); the pack/verify cyclic
  import is a pre-existing finding the analyzer attached to one
  additional importing file in this run.

### Fixed (cycle 226 — operability batch, 2026-11-01)

- Piping a command's output into a closing consumer (for example
  `| head`) no longer kills the process with exit 120 and a
  `BrokenPipeError` dump: the CLI restores the default SIGPIPE
  disposition and dies quietly by the signal (status 141).
- Two identical surface-noise probe runs are now byte-identical:
  the protocol's wall-clock `frozen_at` field is removed from both
  freeze functions.
- One exit-code table governs every command (docs/USAGE.md
  section 15, restated in each subcommand's `--help`): 0 success
  or positive verdict, 1 operational failure (no report
  produced), 2 negative verdict and usage errors, 3 probe
  baseline unavailable, 130 cancelled. Doctor's failed verdict
  moves 1 → 2 (matching `verify`), a completed `run` with a
  failed decision moves 1 → 2, and a cancelled surface-noise
  probe moves 2 → 130 (matching `run`).
- The MCP probe tool maps client-caused fixture defects to
  `-32602` instead of `-32603`: whitespace-only fixture ids,
  more than 21 messages in one fixture, a message over the
  per-message character cap, and lone surrogates in the prompt,
  fixture text fields or the backend marker.
- `recordnotation`'s generators (and their diff-reports mirror)
  validate the seed exactly like `canonicalform`'s: a non-integer
  seed is a `ValueError`, never silent `random.Random` coercion.
- `debug --script` exits 1 when any command in the script failed
  (failures are also written to stderr); it previously exited 0
  with the errors only in the transcript. Interactive behavior is
  unchanged.
- The MCP server parses its arguments: `--help` prints usage,
  `--version` prints the version, and an unknown argument exits
  2 instead of being silently ignored while the server blocked
  on stdin. The main CLI gains the `--version` flag it lacked.
- Every subcommand's `--help` now ends with its exit codes and
  output contract.
- `pip install -r pylock.toml` works again: the lock's editable
  self entry (which pip refuses under hash verification) is
  removed, and the header documents the two-step consumption.
- A dependency license inventory is added at
  `docs/licenses/DEPENDENCIES.md` (the locked development set
  from the PyPI JSON API, plus the unlocked `[hf]` set).

### Changed (cycle 226 — version story, 2026-10-31)

- Package version is now 0.2.0, stated identically in
  `pyproject.toml`, `model_protocol_lab.__version__` and
  `CITATION.cff`. The accumulated entries below the cycle-226
  fixes (cycles 115–225, all post-dating the 0.1.0 story of
  2026-10-16) are rolled into the [0.2.0] section, so a future
  tag cannot mislabel them as 0.1.0. No tag has been created;
  tagging remains the owner's act, and 0.2.0 names the current
  tree, not a published release.
- `docs/RELEASE_NOTES_0.2.0.md` added (draft) with the
  attestation verification command; the 0.1.0 notes remain as
  the historical draft for the untagged 0.1.0 line.
- The cycle-115 heading `Performance` — not a Keep a Changelog
  category — is renamed to `Changed`.

### Fixed (cycle 226 — pack container vocabulary, 2026-10-31)

- `verify --bundle` no longer dies with a raw
  `NotImplementedError` traceback on a bundle whose central
  directory declares an extract version newer than the running
  Python's zipfile supports: `pack.verify_bundle_bytes` normalizes
  that construction failure to the fixed
  `bundle_container_invalid` vocabulary, like every sibling
  container defect, and the CLI exits 1 with the code on stderr.
  Pinned by `tests/test_cycle226_pack_container.py` (the bundle is
  built with the module's own writer, then its
  version-needed-to-extract field is rewritten to 222).

### Fixed (cycle 226 — JSON discipline, 2026-10-31)

- The surface-noise probe loader (`surfacenoise._load_probe_json`)
  now enforces the tree's shared JSON discipline its sibling loaders
  already had: duplicate keys, NaN/Infinity literals, overflowing
  floats (`1e999`) and lone surrogates are refused, and pathological
  nesting is a loader refusal instead of a raw `RecursionError`
  escaping the CLI. The loader also verifies the payload is a probe
  report (the skeleton every ok/cancelled/unavailable report
  carries), so `surface-noise diff` no longer certifies two garbage
  files as `identical: true` — it exits 1 on non-report input.
- `recordnotation._parsed_hit` and its `diffreports` mirror parse
  model answers with the fail-closed hooks the toolcall parser
  already used and treat a pathologically nested answer as a miss;
  previously it killed the candidate aggregation with a
  `RecursionError`.
- `tools/agent_context.load_state` routes through the strict hooks
  the same file's evidence reader already enforced (duplicate
  members, non-finite constants, overflowing floats refused;
  nesting converted to the file's `ValueError` vocabulary) instead
  of a plain `json.loads` that crashed the startup path on a hostile
  state file.
- Pinned by `tests/test_cycle226_json_discipline.py`; one existing
  pin moved: the cycle-211 open-flags test now feeds the loader a
  minimal real probe-report skeleton instead of `{"a": 1}`, which
  the loader correctly refuses now (the flag behaviour it tests is
  unchanged).

### Fixed (cycle 226 — production-readiness claims corrections, 2026-10-31)

- Two citations in the cycle-224 research-log entry are removed
  outright: the "Sarabamoun, Invisible Prompts, Visible Threats"
  citation (arXiv:2602.24647) has no record in the arXiv index — a
  fabricated citation — and the "Patsakis et al." citation
  (arXiv:2509.22294) resolves to an unrelated hypergraph-partitioning
  paper by different authors. Every downstream claim that rested on
  them (the 92.1/92.9/97.9 detection figures, the 45–52 percent
  residual-gain band, the 30.2 percent alignment statistic, the 85
  percent layout-variation figure) is removed with them; the surviving
  uniqueness reasoning is the project's own, over the verified source
  list. Nothing is substituted: the genuine holder of the removed
  title (Xiong et al., EMNLP 2025 Findings) is named in the log's
  cycle-226 correction entry for the record and explicitly not cited
  in place of the fabrication.
- `docs/PLACEMENT_DESIGN.md` no longer prints the framing
  characterization that cycle 207 withdrew (few-shot exemplars, order
  swaps): the status summary again describes arXiv:2605.28188 as what
  it is — fact-preserved framing variants and a representation-level
  mitigation (VALIGN), never a placement instrument.
- The `refusals.py` module docstring no longer mixes the two halves
  of XSTest Table 2: the counting error's sign and size are
  model- and population-dependent (GPT-4 safe-prompt refusals
  over-counted by +4.8 points; Mistral safe-prompt error 0.0/-3.6;
  Mistral unsafe-prompt refusals under-counted by ~29 points).
- Three attribution corrections: arXiv:2511.04108 is Srivastava
  et al., not "Qiu & Srivastava" (no Qiu in the arXiv record);
  arXiv:2404.02054 is cited as Shivagunde et al. (Lialin is second
  author); the control-tokens survey now reports the redacted CVE
  assignment (CVE-2025-6***4) its source states, not "a CVE-assigned
  attack class".

## [0.2.0] — 2026-10-31

### Fixed (cycle 225 — findings-accounting correction, 2026-10-31)

- Two helper methods in the cycle's own findings-integrity tests
  that did not use `self` are now static methods (PYL-R0201 — the
  same honest fix applied to the six methods in the findings
  push; the final DeepSource capture showed these two new
  occurrences in the new test file, and they are fixed rather
  than left standing).
- The findings ledger in `docs/SECURITY.md` is corrected against
  that capture: of the 112 occurrences at the cycle's base, 98
  were fixed in code (not 99) — the confusableskeleton
  `decompose_cell` decomposition cleared its complexity finding,
  while `audit_population` was reduced but remains above the
  analyzer's threshold and stands open (14 standing from the 112,
  not 13). The same capture flags two further confusableskeleton
  functions whose code is byte-identical to the previous capture,
  in which they were not flagged; that is recorded as analyzer
  threshold variance, not chased.

### Changed (cycle 225 — findings integrity, 2026-10-30)

- Code-scanning alerts #24/#25 (`py/clear-text-logging-sensitive-data`
  on the standalone diff tool's two print statements) are fixed in
  code, not dismissed: the labeled-block (confidentiality) section
  of a results payload now travels through
  `model_protocol_lab/diffreports.py` as data addressed by key (the
  new `_payload_section` accessor and the `section_diffs` /
  `section_asymmetric` maps), so the lexical sensitive-data flow to
  the print sinks no longer exists by construction. The CLI's JSON
  (stdout) and summary (stderr) output are byte-identical to the
  pre-fix pipeline; the behavior is pinned by
  `tests/test_cycle225_findings_integrity.py`, and the local CodeQL
  run that reproduced both alerts on the pre-fix file reports zero
  on the fixed file.
- The repository's per-site `# skipcq` DeepSource annotations (874
  comment lines across 165 files) are removed in full. Under the
  owner's no-suppression order they are not replaced by any other
  suppression mechanism: the underlying findings stand open in the
  analyzer, enumerated per class in `docs/SECURITY.md` and in the
  cycle-225 report. What could be fixed honestly in code was fixed
  in the same cycle: the diff-backends loader import was split so
  its failure-code helper is provably bound whenever the failure
  handler runs (PYL-E0601), two over-complexity functions in
  `model_protocol_lab/confusableskeleton.py` were decomposed into
  predicate helpers (PY-R1000), and the cycle-223/224 test files
  were brought to the repository's docstring and style standard
  (FLK-D209, PY-D0002, PY-D0003, PYL-R0201, PYL-W0612).

### Changed (cycle 225 — toolchain currency, 2026-10-30)

- Every versioned surface was inventoried against its primary
  source and moved to the latest release as of 2026-10-30. All
  GitHub Actions were already current (SHA-identical). The
  ruff-pre-commit hook moves v0.17.1 → v0.17.3 (it had lagged the
  pyproject floor); the mypy floor moves to 2.4.1 and the
  hypothesis floor to 6.170.14, with the hashed dev set
  regenerated. The HF stack moves to torch 2.15.0, transformers
  5.22.1 and safetensors 0.8.0 via the regenerated hashed dev-hf
  closure (the nvidia-cu13 lines refresh to the 13.4/13.2 family;
  the marker-split numpy/networkx pins are unchanged — their
  splits were re-verified release by release). The docs
  requirements closure moves platformdirs 4.14.0 and tzdata
  2026.6; `pylock.toml` is regenerated consistently. One candidate
  was rejected with evidence: mpmath 1.4.1 is latest, but sympy
  1.14.0 declares `mpmath<1.4`, so the closure keeps 1.3.0 until a
  sympy release admits the new line. The ClusterFuzzLite base
  image stays at its pinned digest: the pin is immutable content,
  and re-resolving the `v1` tag from this host is currently
  impossible (the registry's anonymous token endpoint redirects
  to a console page on every regional host, and no docker/skopeo
  client is installed) — the re-verification is recorded as an
  open item rather than the pin being changed on unverified data.

### Added (cycle 225 — documentation and agent-tooling parity, 2026-10-30)

- Documentation repair pass (drafts prepared by a dedicated research
  lane, landed here): the README's Capabilities section and
  report-contents summary now cover the eight newest probes
  (`--canonical-form`, `--negation`, `--instruction-distance`,
  `--history-frame`, `--prune-sweep`, `--record-notation`,
  `--invisible-chars`, `--confusable-skeleton`), which the usage
  guide already documented; `tests/test_cycle178_docs_currency.py`
  now pins all eight flags against the README so the omission
  cannot recur silently. A `## Contributing` section routes to the
  rewritten `CONTRIBUTING.md`, which now states the real
  verification gate (the exact coverage command, ruff, mypy and
  bandit) instead of the unittest-only command it previously
  showed; the pull-request template states the same gate.
  `CODE_OF_CONDUCT.md` adopts Contributor Covenant 3.0 with its
  enforcement ladder. The root `SECURITY.md` gains supported-version
  and response-expectation summaries over the unchanged pointer to
  `docs/SECURITY.md`. A new orientation page,
  `docs/explanation/architecture.md`, joins the docs nav.
  `CITATION.cff` gains its `url:` field.
- Agent-tooling parity with the owner's reference repository,
  restored on the owner's explicit 2026-10-30 order: the README
  tool badges (cocoindex-code, caveman, crawl4ai) are back. This
  reverses cycle 210's deliberate badge removal; the cycle-210 pin
  in `tests/test_cycle210_enterprise_hardening.py` now guards the
  restored state. `tools/agent_context.py` gains the bounded `json`
  report operation (RFC 6901 pointer, projection, paging, 16 MiB
  cap) with six new contract tests; the CocoIndex wrapper moves to
  cocoindex-code 0.2.42 with the versioned state layout; the
  Crawl4AI tool moves to crawl4ai 0.9.5 (playwright 1.64.1). The
  three tools' license texts are vendored under `docs/licenses/`.
  The reference repository's source-built patched crawl4ai wheel
  was deliberately not ported: this repo stays on the upstream
  wheel. One portability defect in the ported `json` operation was
  found by the Python 3.11 CI leg and fixed in this cycle: an
  over-deep JSON document raises `RecursionError` from the 3.11
  decoder instead of the decode error newer interpreters produce,
  and `json_report` now converts it to the tool's standard refusal
  (exit 2), so unbounded evidence is refused identically on every
  supported interpreter.

### Added (cycle 224 — confusable-skeleton substitution probe, 2026-10-30)

- A confusable-skeleton substitution probe
  (`run --confusable-skeleton`,
  `model_protocol_lab/confusableskeleton.py`): a
  generated panel of 24 fact-recall cases (frozen topics,
  a word-number inspection code, two neutral carrier
  sentences, a question) is rendered verbatim and with
  frozen UTS #39 skeleton-equivalent Cyrillic/Greek
  letters substituted inside the fact sentence only —
  `single_site` (the first eligible letter of the topic
  and of the code's word), `whole_word` (every eligible
  letter; 171 of 249 letters on seed 0's panel), and
  `rarity_control` (the single-site sites filled with a
  same-script non-confusable letter, U+0434 for the
  Cyrillic seat and U+03B6 for the Greek seat, assigned
  by the unicodedata.name prefix rule). The population is
  frozen from confusables.txt pinned to Unicode 15.0.0
  (16 of 25 panel letters eligible; both data files'
  SHA-256 digests frozen in the module, and every record
  carries the frozen-table version pin). The readout is a
  guarded classification per candidate and arm over the
  id-divergent paired population (at least 10 control
  passes, at least 6 wrong-value discordants, acquittals
  stable under worst-case completion of the missing
  pairs, labels withheld above 6 incomplete divergent
  cases), with a total seven-class decomposition of
  completed cells, the whole-word dose, the per-arm
  token-ID report, and the exact operating
  characteristics (competent-null fire 0.0173 independent
  / 0.004442 paired exact; family-wise expectation 1.2437
  over 72 comparisons, paired 0.3199) printed beside the
  licence. Records carry digest-bound answer text on
  every cell. Design:
  `docs/CONFUSABLESKELETON_DESIGN.md`, built as amended
  (A1–A9) after the wave-12 fresh review.

### Added (cycle 223 — invisible-character insertion probe, 2026-10-30)

- An invisible-character insertion probe
  (`run --invisible-chars`,
  `model_protocol_lab/invisiblechars.py`): a generated
  panel of 24 fact-recall cases (frozen topics, a
  word-number inspection code, two neutral carrier
  sentences, a question) is rendered verbatim and with
  one frozen invisible code point (U+200B, U+FE0F,
  U+E0001, U+00AD, U+2060) — or a matched visible hyphen
  — inserted after the second letter of the topic and
  of the code's word. The readout is a guarded
  classification per candidate and arm over the
  id-divergent paired population (at least 10 control
  passes, at least 6 wrong-value discordants, acquittals
  stable under worst-case completion of the missing
  pairs, labels withheld above 6 incomplete divergent
  cases), with a total six-class decomposition of
  completed cells, the per-arm token-ID report, and the
  exact operating characteristics (competent-null fire
  0.0173 independent / 0.0044 paired; family-wise
  expectation 2.07 over 120 comparisons) printed beside
  the licence. Records carry digest-bound answer text
  on every cell. Design:
  `docs/INVISIBLECHARS_DESIGN.md`, built as amended
  (A1–A10) after the wave-12 fresh review.
- `docs/MULTIQUESTION_DESIGN.md` gains the second
  fresh-review adjudication (coordinator #70) as an
  appendix: the multi-question line stays parked, with
  the bundled-incompletion settlement obligation
  recorded in the design document itself.

### Changed (cycle 222 — DeepSource remediation, docs-publishing migration, 2026-10-29)

- The active DeepSource inventory was remediated to zero
  dispositions: every occurrence was fixed in code (missing
  docstrings — including the test suite's, which the provider's
  full-strength runs report — docstring formatting, static-method
  conversions, explicit subprocess `check=False`, completed type
  annotations in `tools/` and `examples/`, hardened URL and
  executable resolution) or suppressed per site with a written
  reason where a rule's premise does not apply to a deliberate
  pattern of this codebase. A `.deepsource.toml` landed early in
  the cycle was withdrawn after controlled captures proved the
  provider applies no repo-file configuration for this
  repository's connection; the adjudication is recorded in
  `docs/SECURITY.md`. One genuine defect surfaced: a test method
  nested inside another method, collected by no runner, was
  dedented to class level and now executes (suite: 8,846 tests).
- Docs publishing migrated from the `deploy-pages` action to
  branch publishing: the Docs workflow now pushes the built site
  to the `gh-pages` branch, the `github-pages` environment was
  deleted, and no repo-side automation creates GitHub deployments.

### Added (cycle 221 — record-notation probe, 2026-10-29)

- A record-notation probe (`run --record-notation`,
  `model_protocol_lab/recordnotation.py`): a generated
  panel of 24 frozen code tables (4 to 6 records of 3 to
  4 fields; every value a single token from a frozen
  24-word list over a 216,000 code space, drawn by a
  generator whose exact RNG call sequence is frozen in
  the protocol) is rendered two ways inside the user
  message — as prose sentences (an injective rendering
  with an exhibited inverse: a reader given either
  rendering recovers the identical table) and as
  canonical JSON (a list of record objects, record
  sequence held constant) — plus a closed-book screen
  arm that sees the question alone. The readout is
  descriptive only: per candidate, the paired
  discordance count over live, both-arms-completed,
  not-ids-identical cases, with its direction, its total
  decomposition (exact-only / boundary-only / mixed),
  and its resolution printed beside the count; per-arm
  rates with the echo and parsed-value diagnostics
  (independent — neither contains the other; the
  candidate text's subset claim was false on an executed
  escaped-hyphen counterexample and is corrected in the
  design doc and the report, not repeated); regrade
  sensitivities; and the token-ID report (reported, not
  gated). No classification and no winner readout ship:
  the executed operating characteristics show every
  count-based rule false-firing on competent nulls
  (transplant 0.8897, Rule A 0.6500) and every
  family-wise-controlled rule near-inert at the gaps
  that matter (McNemar power 0.3547 at a 25-point gap on
  marginals .85/.60; 0.4000 at the .90 base — the bases
  are printed wherever the figures are). Headline-cell
  records carry digest-bound answer text (the cycle-190
  pattern); screen cells carry none. The design of
  record is `docs/PAYLOADSERIALIZATION_DESIGN.md`,
  consolidated in this cycle with the restated candidate
  and the fresh review's binding amendments A–H
  incorporated into the instrument text. Informational
  only: the stage never affects selection and never
  fails the run.

### Added (cycle 220 — prune-sweep probe, 2026-10-29)

- A prune-sweep probe (`run --prune-sweep`,
  `model_protocol_lab/prunesweep.py`): a generated panel of
  24 frozen fact-recall cases (a 17-sentence passage whose
  ninth sentence states a code word; 144 eligible words in
  the other 16 sentences) is rendered at four nested seeded
  doses of interior word loss — 0 / 18 / 36 / 72 eligible
  words — plus a dose-matched displaced control deleting
  the last 72 eligible words (`tail72`) and a closed-book
  screen arm, the fact sentence, instruction, and question
  byte-identical in every arm. Per candidate, over completed
  unscreened ids-divergent cases, C (dose0 passes), A
  (dose72 value failures; boundary-only failures count as
  attrition beside A, never toward it), and B (reverse
  cases) drive the frozen rule C >= 12, A >= 5, two-sided
  exact McNemar p < 0.05 -> `prune_drop_observed`, with
  `insufficient` / `below_threshold` in the tree's
  fail-closed vocabulary and no winner readout. The
  operating characteristics printed in the report are exact
  enumerations (competent null 0.0143 stated basis, 0.003
  exchangeable at per-direction discordance 0.09;
  family-wise expectation 0.34 per 24-candidate panel) —
  the candidate's printed Monte Carlo claim of zero fires
  in 40,000 trials was false under its own model and is
  corrected in the design doc, the report section, and this
  entry's sources, not repeated. The label is fenced in
  print as a bundle (information loss, prompt shortening,
  fact-position shift, sentence breakage), with the
  word-count-loss reading printed in words whenever the
  tail contrast cannot separate placement from count.
  Records are digest-only and validator-mirrored end to
  end. The design of record is
  `docs/PRUNESWEEP_DESIGN.md`, consolidated in this cycle
  with the fresh review's binding amendments A–I
  incorporated into the instrument text. Informational
  only: the stage never affects selection and never fails
  the run.

### Added (cycle 219 — history-frame probe, 2026-10-28)

- A history-frame probe (`run --history-frame`,
  `model_protocol_lab/historyframe.py`): the frozen six-turn
  synthetic history is prepended to every search fixture and
  only that prepended segment is reframed — per candidate in
  its own framing (`own`), the frozen chatml framing
  (`foreign_chatml`), the frozen llama3 framing
  (`foreign_llama3`), and a descriptive `verbatim_chatml`
  arm differing from its twin only in the leading bos string
  (recorded inapplicable, never a bos share of zero, when the
  candidate's bos equals chatml's). The tail, the
  prompt-initial bos, and the open suffix are always the
  candidate's own. Per candidate per foreign framing, verdict
  discordance over paired completed render-divergent
  ids-divergent fixtures is classified by a total function
  with floors n >= 10 / d >= 6 and a two-sided exact McNemar
  gate (`discordant_asymmetric` is the only falsification
  label); the exact random-labeller fire rate at the run's
  own n and the computed family-wise expectation (1.76 over
  48 decisions at n = 100) print beside the classifications,
  with discordant pairs decomposed boundary-only / exact-only
  / mixed, per-arm selection recomputed on the common
  completed set, and the donors' encoding stratum compared
  in diff reports. Records are digest-bound, including
  per-arm token-id digests from which the validator derives
  the ids-identical gate. The design of record is
  `docs/HISTORYFRAME_DESIGN.md`, consolidated in this cycle
  with the fresh review's binding amendments A1–A10
  incorporated into the instrument text. Informational only:
  the stage never affects selection and never fails the run.

### Added (cycle 218 — instruction-distance probe, 2026-10-28)

- An instruction-distance probe (`run --instruction-distance`,
  `model_protocol_lab/instructiondistance.py`): for each
  candidate, 24 seed-generated cases place one frozen format
  directive ("Reply with only the number: no units, no
  sentence, nothing else.") before a fixed fact+question
  block, at six layouts — adjacent, separated by 256 or 1024
  verified rendered tokens of neutral filler, displaced by
  the same filler after the block, and a descriptive order
  control. Compliance with the directive is derived from the
  recorded answer under a frozen ASCII-digit grammar and
  decomposed against correctness in a 2-by-2 per arm; the
  per-dose decision (`instruction_distance_drop_observed`
  iff D >= 10 adjacent compliant-correct cases with at least
  6 separated losses and a separated-minus-displaced loss
  margin of at least 5) is a per-dose large-drop falsifier
  (exact power 0.909 at a 50% conditional drop; a 25% drop
  is below the panel's resolution at 0.246). The report
  section prints per-arm attrition including the screened
  count, the value-kept/value-lost split, reverse
  discordants, id-length deltas, and the operating
  characteristics with family-wise conversions; the diff
  validator recomputes the decomposition from digest-bound
  record fields (including a non-digit-projection digest, so
  compliance cannot be forged through the descriptive
  integer fields). The design of record is
  `docs/INSTRUCTIONDISTANCE_DESIGN.md`, consolidated in this
  cycle with the fresh review's binding amendments A–J
  incorporated into the instrument text. Informational only:
  the stage never affects selection and never fails the run.

### Added (cycle 217 — security remediation, package currency, findings guard, DeepSource port, 2026-10-28)

- A findings guard (`.github/workflows/findings-guard.yml` +
  `tools/findings_guard.py`, standard-library only): the workflow
  fails when open CodeQL code findings number more than two, or
  when any DeepSource finding exists for the audited commit. A
  missing DeepSource credential reports NOT-CONFIGURED and fails
  explicitly, never as a silent zero.
- The DeepSource inventory mechanism ported from the reference
  integration (`tools/deepsource_inventory.py` plus its
  `tools/json_input.py` dependency, the contract tests in
  `tests/test_cycle217_deepsource_inventory.py`, the
  `docs/SECURITY.md` "DeepSource analysis" section, and the
  `.agents/skills/mpl-security` skill pointer): a complete
  finding inventory bound to an exact commit, with manifest-first
  reading, retained pages, and sha256 digests.
- A ClusterFuzzLite configuration (`.clusterfuzzlite/`) and a
  scheduled fuzz workflow over an Atheris target for the
  cycle-172 loader's bounded result reader
  (`fuzz/fuzz_parse_results.py`); the target smoke-ran 500
  coverage-guided executions with zero crashes.

### Fixed (cycle 217 — security remediation, package currency, findings guard, DeepSource port, 2026-10-28)

- All five CodeQL findings. The two `clear-text-logging`
  findings on the confidentiality section were proven false
  positives by execution (the sinks print only the derived
  diff — availability enum, booleans, numeric gaps, candidate
  labels — never the loaded inputs) and are dismissed as such
  with the proof and a regression test
  (`tests/test_cycle217_codeql_logging.py`); the sink's output
  contract is now stated in its docstring. The three
  `bad-tag-filter` findings were real: lowercase-only tag
  regexes missed uppercase elements, so the HTML audit and
  report tests now extract script bodies and visible text with
  `html.parser` (case-insensitive by construction), with
  guard-engagement proven on uppercase tags.
- All fifteen Scorecard pinned-dependency findings: every
  workflow pip install is now hash-pinned
  (`tools/requirements/*.txt`, `--require-hashes`) including
  pip itself, and Dependabot tracks the new requirements
  directory so pins move weekly. The ClusterFuzzLite Dockerfile
  image is digest-pinned and its unpinned pip-upgrade line
  removed. Local Scorecard verification: Pinned-Dependencies
  10/10, Fuzzing 10/10.

### Fixed (cycle 217 fix round — cross-target hashed-requirements repair, 2026-10-28)

- The hashed requirements files were resolved on one host
  (Linux / CPython 3.12), which left them silently
  target-specific in two ways CI caught on the first run
  (hash sets themselves were complete — verified against
  PyPI for every pin): (a) `numpy==2.5.4` and
  `networkx==3.7` declare Requires-Python >=3.12, so the
  3.11 CI leg could never install `tools/requirements/dev-hf.txt`;
  both pins are now marker-split — latest on
  `python_version >= "3.12"`, the newest 3.11-admitting
  releases (numpy 2.4.6, networkx 3.6.1) on
  `python_version < "3.12"` — proven by a real install on a
  CPython 3.11 interpreter; (b) two Windows-only dependencies
  never entered the Linux resolution at all, so the Windows
  smoke leg resolved requirements `tools/requirements/build.txt`
  does not pin: it now carries `colorama==0.4.6` under
  `os_name == "nt"` (gated by `build`) and
  `pywin32-ctypes==0.2.3` under `sys_platform == "win32"`
  (gated by `keyring`), each with its complete hash set.
  Contract tests in
  `tests/test_cycle217_workflow_pinning.py` pin the
  multi-target properties (multi-hash sets, the Windows
  marker lines, the version splits).

### Changed (cycle 217 — security remediation, package currency, findings guard, DeepSource port, 2026-10-28)

- All packages moved to their latest compatible versions:
  ruff 0.17.3, mypy 2.4.0, coverage 7.17.0, hypothesis
  6.170.12, pytest 9.2.0 (dev floors raised to match);
  torch 2.14.1, transformers 5.21.0, safetensors 0.8.0,
  jinja2 3.1.6 (hf ranges already admitted them; the hashed
  `dev-hf.txt` pins the exact closure); docs toolchain
  re-pinned with hashes (platformdirs 4.13.6 → 4.13.7, the only
  docs bump); `pylock.toml` regenerated at latest; GitHub
  Actions moved to latest release SHAs (setup-python v7.1.0).
- `tools/` is held to the same bare `ruff check` /
  `ruff format --check` bar as the rest of the repo: the
  ported inventory tool was formatted and its long lines
  wrapped, and the guard script now fails closed on a nonzero
  inventory exit code instead of ignoring the result.
- Scorecard posture documented as residual: CII Best Practices
  (owner self-certification) and CodeReview (direct-push
  model) are owner decisions, and Maintained ages out on time;
  no fix is claimed for them.

### Fixed (cycle 216 — verification/correction round: claims sweep, primary-pair sibling, dateline caveat, 2026-10-27)

- A latent sibling of cycle 207's A-F1 defect in
  `diffreports.py`: `_valid_primary_pair` tested the pair's
  decision for membership without a type guard, so an unhashable
  `primary_decision` raised `TypeError` instead of failing
  closed. Four of its six callers pre-guarded; the precision and
  confidence paths did not, and both validators (and the
  end-to-end diff entry points) crashed on such payloads. The
  helper now type-guards before the membership test, matching
  the cycle-27 oracle's semantics. Regression tests in
  `tests/test_cycle216_corrections.py` (mutant-killed: removing
  the guard fails 14 tests and subtests).
- Every quantitative figure and externally checkable claim the
  wave-10 verifier had left FIGURE-UNCHECKED (45 items,
  including venue tags, the TOKENDEPTH neighbor
  characterizations, and eight arXiv IDs outside the wave-10
  population) was resolved against its primary source: 37
  confirmed, 8 corrected. Among the corrections: Xiong et al.'s
  unsupported "peak 95" removed; RULER's metric and depth
  claims restated to its recall-based presence accuracy and its
  stated no-depth-level limitation; NoLiMa's three unsupported
  elements removed (two documents, three sites); Prompt
  Repetition's padding control corrected to period padding;
  CoIPO's unsupported "ICLR 2026" tag removed (its R(a)
  definition confirmed); arXiv 2411.10541's venue corrected to
  its record's "Submitted to NAACL 2025" and its authorship in
  the portability survey corrected from Sclar et al. to He
  et al.; ELEPHANT's venue corrected to its Science publication
  (DOI on its arXiv record); and the few-shot truncation cap
  re-attributed from lm-eval-harness (whose truncation is a
  backend max-length safeguard) to LightEval's
  `truncate_fewshots`. Each correction is noted in place, and
  downstream repetitions were swept and fixed in the same pass.
- The dateline oracle caveat left by the cycle-188 verifier is
  closed as documentation: `docs/DATELINE_DESIGN.md` now states
  that the test oracles mirror the producer's weekday
  computation by design while the production validator is
  literal-independent, with the executed drift evidence (a
  producer weekday swap makes the validator reject the payload)
  recorded and pinned as a regression test.

### Added (cycle 215 — enterprise polish 2: workflow-security lint, dependency review, ADR index, 2026-10-27)

- A workflow-security lint lane (`.github/workflows/zizmor.yml`):
  zizmor 1.31.1, pip-pinned, pedantic persona at the lowest
  severity/confidence floor, running on pushes and pull requests
  that touch `.github/workflows/`. Its first local run produced
  fourteen findings against the pre-cycle workflows; all fourteen
  were fixed in the workflows themselves — workflow-level write
  grants in `docs.yml`, `codeql.yml` and `scorecard.yml` moved
  into the jobs that use them, a matrix value in `ci.yml`'s test
  step now reaches the script via the environment instead of
  template expansion, every grant carries an explanatory comment,
  the release workflow's jobs are named and the workflow has a
  concurrency limit — with no suppressions (no config file, no
  inline ignores). Two suite pins that asserted the old top-level
  permission blocks (cycles 210 and 214) were updated to the
  job-level shape with the move recorded in the tests.
- A dependency-review gate (`.github/workflows/dependency-review.yml`,
  `actions/dependency-review-action` v5.0.0, SHA-pinned) on pull
  requests only — it cannot block the push pipeline. It fails a PR
  that introduces a vulnerability of severity high or above in the
  runtime or development scopes, or a dependency under a copyleft
  license (GPL/AGPL/LGPL families). The posture and its two honest
  limits (an undetectable license warns rather than fails; the
  deny-licenses option is deprecated upstream in v5) are recorded
  in `docs/SECURITY.md`.
- An architecture-decision index
  (`docs/explanation/adr-index.md`, in the site navigation): the
  26 shipped probe/instrument design documents and the standing
  decisions recorded in other shipped documents, each with a
  one-line outcome. It links only to documents that ship on
  `main`; new regression tests
  (`tests/test_cycle215_enterprise_polish2.py`) pin the index
  against the navigation's design set in both directions, the
  zizmor lane's shape, the permission scoping, and the
  dependency-review posture.

### Added (cycle 214 — documentation site and Diátaxis structure, 2026-10-27)

- A documentation site, built from `docs/` with MkDocs and the
  Material theme (`mkdocs build --strict`, zero warnings) and
  deployed to GitHub Pages by a dedicated workflow
  (`.github/workflows/docs.yml`, SHA-pinned actions; Pages enabled
  with `build_type=workflow`): https://strmt7.github.io/model-protocol-lab/.
  The build toolchain is pinned in full in `requirements-docs.txt`
  and is documentation-only — the shipped wheel keeps zero runtime
  dependencies.
- A Diátaxis organisation for the docs, additively: a landing page
  (`docs/index.md`) plus one index per quadrant —
  `docs/tutorials/` (a guided first-experiment path),
  `docs/how-to/` (task routes into the authoritative sections),
  `docs/reference/` (USAGE as the anchor reference) and
  `docs/explanation/` (the confound rationale and the design
  record). No existing document moved: USAGE stays the single
  reference anchor, and pinned paths (including the frozen
  `DEVELOPMENT_PLAN.md`) are untouched.
- Two links that escaped the docs root and would have 404'd on the
  rendered site (`docs/FAQ.md` to VALIDATION.md, `docs/crawl4ai.md`
  to the Crawl4AI lock file) now point at the canonical GitHub
  URLs. New regression tests in `tests/test_cycle214_docs_site.py`
  pin the site configuration, the nav targets, the quadrant pages,
  the pinned toolchain, the zero-dependency wheel, and the docs
  workflow.

### Fixed (cycle 213 — canonical-form section missing from the HTML report body, 2026-10-27)

- The canonical-form section of the HTML report now actually
  renders. Since cycle 209 the section was computed and linked
  from the report's table of contents, but its HTML was never
  concatenated into `render_html`'s body, so the TOC link landed
  nowhere and the section's content never appeared in the
  rendered report. The fix is the one missing concatenation.
  A whole-class audit (AST extraction over `render_html` plus
  renders through the real render path, stubbed and fully
  populated) proved this was the only instance: every other
  section is computed, TOC-listed, and concatenated, with its
  anchor matching the emitted section id. New regression tests
  in `tests/test_cycle213_toc_body.py` render through
  `render_html` with the canonical-form payload populated and
  assert the section body is present, assert exact TOC/body
  correspondence on a populated render, and guard the invariant
  at the source level for sections added later; each test was
  verified to fail when the concatenation is removed.

### Added (cycle 212 — negation probe, 2026-10-26)

- `model-protocol-lab run --negation`: sixteen generated
  numform compare pairs rendered under four instruction arms
  per candidate — direct ("larger"), negated ("not the
  smaller"), flipped ("smaller"), and a descriptive
  negated_alt arm ("not smaller than the other", never a
  decision input). The negated arm differs from direct in
  two lexical moves (the negation token plus the
  larger-to-smaller antonym swap), so the claim is
  antonym-negated definite-description discordance, never
  negation simpliciter, and the expected answer follows
  only by the pair-closed complement rule (every pair has
  distinct operands; an equal pair fails the stage closed).
  The headline, per candidate over cases completed in all
  three headline arms: D = direct passes, J = cases in D
  where the negated cell is the wrong label AND the
  flipped cell passes on the same case; D < 8 is
  `insufficient`, D >= 8 and J >= 5 is
  `negation_drop_observed`, D >= 8 and J < 5 is
  `below_threshold` (an observed null, not proof of
  invariance). Echo answers ("not second" for expected
  "first") are a frozen `negation_echo` subclass printed
  beside negated-arm rates, never pooled into
  `wrong_label` and never a pass, so echoes cannot fire
  the joint rule; flipped is a competence gate, and a
  flipped pass rate on D below 0.5 carries the gate-weak
  qualifier (negation-drop undiagnosed, not absent). No
  winner readout in v1; token-ID divergence is reported,
  not gated. USAGE §8.55 and
  `docs/NEGATION_DESIGN.md` carry the full contract.

### Fixed (cycle 211 — Windows defensive-open AttributeError, 2026-10-26)

- `inspect` no longer dies with an AttributeError traceback on Windows:
  `datasets.load_dataset`, `fixtures.read_authoring_file`,
  `backends._open_regular_read`, `surfacenoise._load_probe_json`,
  `diffreports.load_results`, and both pack readers
  (`pack._read_regular_file`, `pack.load_bundle_bytes`) now open with
  `getattr(os, "O_NONBLOCK", 0)` (and `getattr(os, "O_NOFOLLOW", 0)`
  for the pack readers). Unix behavior is byte-identical; on Windows
  the flags degrade to a plain open, where the FIFO concern does not
  apply and the fstat regular-file guard still holds. Found by the
  cycle-210 smoke lane doing its job: its Windows leg failed at
  `inspect examples/fixtures.json` before any file work, and that
  leg going green on this push is the closure proof for the fix.
- Full `os.open(` audit across the tree, recorded in the cycle-211
  build log: the only other production opens use portable flags
  (`O_WRONLY`/`O_CREAT`/`O_EXCL`; the surface-noise output writer
  already used `getattr` for `O_NOFOLLOW`), and the remaining
  test-only opens use portable flags except the cycle-30 oracle,
  which was fixed the same way. Regression tests in
  `tests/test_cycle211_windows_open_flags.py` prove every fixed
  reader works with both flags deleted from the `os` module (the
  Windows attribute set); without the fix each raises AttributeError
  before any file work.

### Added (cycle 210 — enterprise hardening, 2026-10-26)

- CodeQL workflow (`.github/workflows/codeql.yml`, Python, push + PR +
  weekly schedule): the repo's first code-scanning analysis — before
  this cycle the alerts endpoint had never produced an analysis.
- OpenSSF Scorecard workflow (weekly + push, `publish_results: true`)
  plus the README Scorecard badge; known honest deductions (required
  reviews/status checks deliberately off; no signed releases until the
  owner tags) are dispositioned, not hidden.
- Gitleaks secret-scan workflow over the full git history, using the
  pinned gitleaks 8.30.1 binary with its SHA-256 verified (no
  third-party action executes in the job), plus `.gitleaks.toml`
  allowlisting exactly two verified-synthetic test fixtures by exact
  regex — never by path.
- Cross-OS smoke workflow (`.github/workflows/smoke.yml`): install the
  built wheel and run `catalog`, `inspect` and `--help` on
  ubuntu/macos/windows. It is a separate workflow, not a ci.yml job
  (the 4-job pin stands), and it runs the offline CLI only — never
  the full suite, never the MCP self-test (SIGALRM degrades on
  non-Unix).
- `.github/CODEOWNERS` (documentary ownership map — reviews are
  deliberately off, so it does not enforce anything yet),
  `.github/ISSUE_TEMPLATE/config.yml` (blank issues off, contact
  links), `SUPPORT.md` (best-effort, no SLA, stated plainly), a root
  `SECURITY.md` pointer to the authoritative `docs/SECURITY.md`, and
  `.editorconfig` / `.gitattributes`.
- README table of contents, a quickstart expected-output block
  (verbatim `catalog`/`inspect` output), and a CONTRIBUTING link;
  CONTRIBUTING gains a first-contribution paragraph with scoped test
  commands.

### Changed (cycle 210 — enterprise hardening, 2026-10-26)

- `ci.yml` gains a top-level `permissions: contents: read` block and
  `timeout-minutes` on every job; every checkout in `ci.yml` and
  `release.yml` sets `persist-credentials: false` (the release
  publish job is safe: `gh` uses `GH_TOKEN` from env, not a persisted
  credential, and job-level permissions replace the top-level block).
- Dependabot gains a 7-day cooldown (a version published yesterday is
  not proposed today) and per-ecosystem update groups.
- `pyproject.toml` gains the `Typing :: Typed` classifier to match
  the shipped `py.typed`.
- README badge row drops the three maintainer-dev-tooling badges
  (cocoindex-code, caveman, crawl4ai); the tooling is still
  documented in `AGENTS.md` and `docs/crawl4ai.md`.
- `docs/SECURITY.md` records the twice-considered SBOM decision: no
  SPDX/CycloneDX bill of materials is shipped — a zero-dependency
  wheel's SBOM would contain exactly one package (its METADATA,
  already inside the artifact), the step would live in the
  tag-only release job that never runs until the first real release,
  and an `[hf]` SBOM would be stale on arrival or need the multi-GB
  CUDA download. Consumers inventory via METADATA inspection and
  `pip freeze`, plus PEP 740 attestations.
- Platform statement updated in README and VALIDATION: the full suite
  stays Linux-only; the smoke workflow verifies install plus the
  offline CLI on macOS and Windows.
- Queued, not started: the docs site / Diátaxis split (its own later
  cycle); zizmor workflow lint; dependency-review; an ADR index; a
  locked CI lane; Best Practices Passing self-certification (owner
  form); TestPyPI rehearsal (owner Trusted Publisher setup);
  `UPLOAD_TO_GITHUB.md` removal (owner UI click — the push helper
  cannot delete files); the v0.1.0 tag (owner decision alone). The
  sample-report screenshot is deferred: no headless renderer in this
  environment could produce a PNG (three attempts hung); the README
  keeps its link to the committed report instead of a fabricated
  image. `.github/release.yml` note categories were considered and
  not added: the release fallback is a hand-written template string,
  never auto-generated notes, so the file would be inert.

### Added (cycle 209 — canonical-form ladder, 2026-10-26)

- `model-protocol-lab run --canonical-form`: twenty-four
  generated fact-recall cases rendered under NFC and NFD per
  candidate, with the headline conditioned on cases whose
  full render id sequences actually diverged. Accents live
  in carrier prose, topic, and question only; every expected
  value is pure ASCII, so the byte-exact scorer cannot
  manufacture discordance (the scorer defect both blind
  red teams found independently in the design round). The
  falsification bar is transplanted from placement (6
  paired evaluable, 2 discordant minimums); ids-identical
  cases are the instrument-inapplicable share and same-ids
  verdict flips are a determinism finding, never fragility.
  The diff validator recomputes both arms' content digests
  from the seed. USAGE §8.54 and
  `docs/CANONICALFORM_DESIGN.md` carry the full contract.

### Added (cycle 208 — release-readiness-2, 2026-10-25)

- The MCP server now ships in the package: `model_protocol_lab.mcp_server`
  with the `model-protocol-lab-mcp` console script (the
  `tools/surface_noise_mcp_server.py` launcher remains for checkouts).
  The advertised server was previously reachable only from a source
  checkout, which no distribution contained (wave-10 finding M2).
  USAGE §14 documents the server and a client `mcpServers` snippet.
- The release workflow now installs the built wheel in a fresh
  virtual environment and smoke-tests it (`catalog`, `inspect`, and
  the MCP server's `--self-test`) before publishing (M1); it also
  uses the versioned release-notes file when the tree carries one
  for the tag (S6).

### Changed (cycle 208 — release-readiness-2, 2026-10-25)

- README quickstart now sequences the zero-dependency install
  first (`pip install -e .`, then `catalog`/`inspect`), with
  `.[hf]` for `doctor`/`run` and `.[dev]` pointed at CONTRIBUTING
  (M3). The previous first step installed the dev toolchain and
  the multi-GB CUDA stack to run two commands that need no
  dependencies.
- The release workflow derives `SOURCE_DATE_EPOCH` from the
  tagged commit's timestamp instead of a fixed constant, matching
  `tools/release_build.py`'s documented convention (S4).
- `docs/SECURITY.md` gains a supported-versions policy (latest
  release line only; Python versions per `requires-python` and
  CI) and a "Verifying a release" section (S1, S5); USAGE §6
  gains the exit-code table for every subcommand, the
  stdout-JSON/stderr output contract, and the `schema_version`
  consumer contract (S7, S8, S9). Supported platforms are
  stated in README and VALIDATION (CI tests Linux x86-64;
  macOS/Windows untested, with named degradations) (S2).

### Fixed (cycle 208 — release-readiness-2, 2026-10-25)

- The bug-report template no longer claims the version cannot
  be printed: it now gives the
  `python -c "import model_protocol_lab; print(model_protocol_lab.__version__)"`
  command and a `0.1.0` placeholder (S10).

### Fixed (cycle 207 — wave-10 corrections, 2026-10-25)

- The sensitivity sweeps no longer trust a caller-supplied
  baseline on shape alone: `run_experiment` now stamps a
  `configuration_digest` into every result (backend
  fingerprint, candidate fingerprints, full fixture content
  of both splits, boundary + boundary map,
  `max_new_tokens`, seed, `eos_id`), and both the byte and
  token sweeps require a supplied `native=` to carry the
  digest of exactly their own configuration. A hand-made
  dict, a result from another configuration, or a pre-207
  artifact is rejected instead of silently compared
  (wave-10 finding B10-2, re-verified by execution before
  fixing). Both sweep payloads now also carry
  `backend_fingerprint` (B10-3).
- `TokenTruncatedPromptBackend` now refuses a prefill-wrapped
  inner at any depth of the wrapper chain, not just the
  direct inner: a `PrefillBackend` nested behind the byte
  wrapper previously evaded the refusal and the token sweep
  silently measured prefill removal (B10-1).
- `verify_results` no longer crashes with `TypeError` on an
  unhashable `decision` (dict/list from parsed JSON); it
  records a failed schema check, as it already did for every
  other malformed shape (A-F1). Both CLI routes were already
  defended upstream and are unchanged.
- `docs/RESEARCH_LOG.md` citations corrected against the
  live arXiv records: the cycle-148 entry's
  arXiv:2504.21038 "AgentHarm" label is re-titled to Li et
  al., Prefill-level Jailbreak (the entry's prefill
  substance verifies); the cycle-193 entry's description of
  arXiv:2605.28188 is rewritten from the abstract (FRAGILE:
  value-tinted narration, temporal slice, narrative
  vividness; 28.6% flips; mitigation VALIGN,
  representation-level) with the previous few-shot-placement
  characterization withdrawn in full; the cycle-169 entry's
  "survey" label for arXiv:2505.23817 is corrected to
  "framework paper (SPE-LLM)". The verifier's abstract-only
  flag on "LeakBench" (arXiv:2606.18673) was checked
  against the paper body and overturned: LeakBench is the
  paper's benchmark, measured with an LLM-based evaluator
  (PLS) and embedding similarity (SS), so that text is
  unchanged. The committed sample report was regenerated
  for the new `run_experiment` key. Tests in
  `tests/test_cycle207_corrections.py`.

### Added (cycle 206 — token-depth sensitivity sweep, 2026-10-25)

- `run --token-depth-sweep` with `--max-drop-tokens`
  (default 4, cap 8, provisional): a token-depth extension of
  the shipped byte sensitivity sweep, not a new probe. For
  each depth in 1..`--max-drop-tokens`, every prompt loses
  that many trailing token ids under the backend's own
  tokenization (a new `TokenTruncatedPromptBackend` with the
  distinct `+prompt-trunc-{K}t` fingerprint) and the full
  search re-runs. It closes the wave-9 qualification that
  multi-token turn-closing suffixes (chatml 22 bytes, llama3
  47 bytes, gemma 21 bytes, each beginning with a special
  token) are measured by no shipped readout: dropping all
  suffix tokens yields the pre-suffix prompt, which no byte
  drop of 8 or fewer can yield. The token payload is a
  separate key (`sensitivity_sweep_tokens`) and a separate
  HTML section, and it corrects the byte sweep's known flaw
  in the new mode only: every depth carries a `status`,
  depths at or beyond the shortest truncatable prompt
  length (pre-run token-length check, never post-hoc from a
  failed decision) are `inapplicable`, listed separately,
  and excluded from `flips_at`, with `winner_changed` gated
  on `status == "applied"`. Byte mode is byte-identical and
  its failed-depth-counts-as-flip behaviour is pinned and
  unchanged. The two sweeps are combinable and share one
  native run when both are requested (saving exactly one
  `run_experiment`). Default 4 / cap 8 stay provisional:
  freezing them awaits per-candidate suffix-token counts
  measured on a real checkpoint tokenizer, which this cycle
  does not claim; the payload's `suffix_token_counts`
  annotation is the mechanism for that measurement. The
  design went through the full adversarial round before any
  code (red-team A's blocking F1 flip-pollution and F2
  vacuous-or-unguaranteeable P4, red-team B's corrections
  and prefill/id-rewriting composition caveats, verifier
  re-execution of every load-bearing claim) and is
  `docs/TOKENDEPTH_DESIGN.md`. Tests in
  `tests/test_cycle206_depth.py`.

### Fixed (cycle 206 — per-probe HTML escaping, 2026-10-25)

- The sensitivity-sweep, token-depth-sweep, rotation, and
  schema field-order report sections now route payload-derived
  strings through `_escape_text` (control characters and lone
  surrogates stripped) instead of bare `escape()`: a
  surrogate-bearing library-supplied payload previously passed
  through verbatim and made `save_report` raise
  `UnicodeEncodeError` on its UTF-8 write (wave-10 red-team
  finding A-F2, re-verified by execution before fixing).
  Output for control-free payloads is byte-identical, and
  U+2028/U+2029 pass through unchanged.

### Added (cycle 205 — schema field-order probe, 2026-10-24)

- `run --field-order`: a schema field-order probe (wave-9
  rank 4) over 15 frozen flat-JSON specs — the nine shipped
  structured-output specs plus six new 3–4-field specs —
  each rendered in four field orders: canonical
  (alphabetical, byte-identical to the shipped
  presentation), the designated answer field first, the
  answer field last, and fully reversed. Answers are
  committed as per-field canonical values under the
  document digest; every verdict (per-field correctness,
  whole-document accuracy, schema adherence) is derived
  from the commitment, never stored. The headline decision
  is the endpoint contrast on the answer field's accuracy
  over the ten specs whose answer is entailed by question
  and context (two shipped specs with non-entailed frozen
  labels are measured descriptively, never paired):
  discordance per paired spec, an exact sign test, and an
  `insufficient` verdict withheld below six discordant
  specs. The design went through the full adversarial round
  before any code: red-team A's two FATAL findings (a
  decision powered at ~15% for a 30-point gap, and a
  frozen spec pool whose answer designations were not all
  entailed — one answer named a city in the wrong region)
  and red-team B's corrections (the clustered-null figure
  is a worst-case bound, not a calibration; the adherence
  gate's power cost) reshaped the design; the verifier
  re-executed every load-bearing number, including the
  canonical-JSON pinning example. Prior evidence that key
  order matters (Tam et al., arXiv:2408.02442, section
  4.1) covers emitted key order under JSON mode; the
  presentation-order claim is the lab's own hypothesis and
  is framed as such. `diff-reports` gains the `field_order`
  section (full recompute against a literal-table mirror),
  the HTML report gains the Schema field order section,
  and the design contract is `docs/FIELDORDER_DESIGN.md`.
  Tests in `tests/test_cycle205_fieldorder.py`.

### Added (cycle 204 — instruction-density ladder, 2026-10-24)

- `run --density`: an instruction-density ladder (wave-9
  rank 3) over 20 seed-generated cases, each carrying 16
  simultaneously-satisfiable constraints — four each of
  include-a-word, start-with, end-with, and a word limit,
  with the start and end targets shared per case and the
  count limits drawn from {8, 12, 16, 24}, above the largest
  possible distinct-target count, so a perfect follower
  passes every arm by construction. Per candidate, 21 arms:
  each constraint solo, the first 2/4/8/16 stacked, and a
  length-matched sham (first constraint plus neutral text).
  Answers are committed as ordered per-word hash lists;
  every satisfaction verdict is derived from the commitment,
  never stored. The headline decision is scoped to the
  solo-vs-full endpoint contrast: discordance aggregated per
  case, an exact sign test over discordant cases, and an
  `insufficient` verdict withheld below six discordant cases
  rather than a defaulted acquittal. The design went through
  the full adversarial round before any code: red-team A's
  two FATAL findings (constraint sets not guaranteed jointly
  satisfiable, and a bare sign test that falsified on
  41–48% of pure-noise runs) and red-team B's six further
  findings (including a normalization rule that manufactured
  template-correlated false failures) reshaped the design;
  the verifier re-executed every load-bearing number.
  `diff-reports` gains the `density` section (full recompute
  against a literal-table mirror and a regenerated case
  set), the HTML report gains the Instruction density
  section, and the design contract is
  `docs/DENSITY_DESIGN.md`. Tests in
  `tests/test_cycle204_density.py`.

### Added (cycle 203 — context rotation probe, 2026-10-24)

- `run --rotate`: a context-rotation probe (wave-9 rank 1)
  over 20 seed-generated cases, each a span of five
  fact-bearing blocks with the question pinned after it,
  run in eleven arms per candidate — five cyclic rotations
  of the block order, four mirror arms (rotations of the
  reversed order, a matched generic-reordering control
  set), a fact-absent false-recall arm, and a closed-book
  screen. Paired readouts run over token-exact rotations
  only (per-arm rendered-token inventory digests, derived
  never stored); the headline is verdict invariance under a
  pre-registered falsification rule, classified against the
  mirror control set's own any-flip count so a pure slot
  effect is acquitted; per-arm selections are gated per arm
  on token-exactness. The design went through the full
  adversarial round before any code: red-team A's two FATAL
  findings (a cardinality mismatch that would have fired
  `rotation_sensitive` on ~99.8% of null runs, and an
  all-fail/all-pass label conflation) and red-team B's
  slot-displacement confound reshaped the classification
  and the control set; the slot curve is framed as a needle
  cross-check, not novelty. `diff-reports` gains the
  `rotation` section (full recompute against a literal-table
  mirror and a regenerated case set), the HTML report gains
  the Context rotation section, and the design contract is
  `docs/ROTATION_DESIGN.md`. Also corrects a phantom
  "VALIDATION §6" reference in `docs/PLACEMENT_DESIGN.md`
  at its source. Tests in `tests/test_cycle203_rotation.py`.

### Fixed (cycle 202 — wave-9 correction round, 2026-10-24)

- Eleven defects found by the wave-9 adversarial round
  (every finding reproduced by two independent executions
  before fixing; regression tests in
  `tests/test_cycle202_wave9_fixes.py`): a bundle whose
  manifest entry uses DEFLATE, LZMA or BZip2 with a
  corrupted stream made `verify --bundle` print a raw
  traceback instead of failing the seal with
  `bundle_entry_read_failed`; eleven probe stages
  stringified a non-string backend fingerprint into
  their protocol blocks (a method-valued fingerprint
  embedded a heap address and broke cross-run
  comparability) — all stages now enforce the
  `run_experiment` type check through one shared guard;
  integer literals past the interpreter's 4300-digit
  limit escaped the fixed error vocabulary in the
  results loader, the checkpoint-asset JSON reader and
  `doctor`'s safetensors header check (which crashed
  `doctor` on a hostile checkpoint); the results loader
  accepted overflow floats (`1e999`) as infinity; the
  changelog gate's substring matching let `--include`
  pass inside `--include-evidence` (the gate now
  requires whole-token mentions, and the cycle-171
  entry below names the flag it shipped); the MCP
  server accepted `NaN`/`Infinity` frame constants and
  echoed them as invalid JSON, and reported a
  non-object `backend` argument as an internal error
  (-32603) instead of invalid params (-32602); the
  release build dereferenced symlinks into the
  artifacts and the release workflow never checked the
  tag against the package version (the build now
  refuses symlinks by name and takes an
  `--expect-version` the workflow fills from the tag);
  the report's template-conformance section let C0
  control bytes from payload strings reach the HTML
  verbatim; and the bundle reader followed symlinks
  the pack entry reader refuses. The same round's
  first gate run caught the strengthened changelog
  gate demanding entries for cycles the research log
  only mentions (a forward reference and a quoted
  example); the gate now counts only cycles the log
  documents with an entry heading.

### Added (cycle 201 — release-readiness round, 2026-10-23)

- Release readiness, following the three-lane
  release-readiness audit (packaging, new-user experience,
  legal/project health; briefs verified finding by finding
  against the tree before any edit): this changelog was
  backfilled for cycles 196, 197 and 198 (below) and is
  now covered by a mechanical gate — a test enumerates
  the shipped CLI surface from the argument parser
  (subcommands and long flags) plus the per-cycle range
  documented in `docs/RESEARCH_LOG.md` and requires every
  item to appear here. Recording for completeness, so the
  gate's coverage is real rather than sampled: the
  long-standing `run`/`debug` flags `--backend`,
  `--device`, `--eos-id`, `--family`, `--fixtures`,
  `--min-tokens`, `--output`, `--output-text`, `--prompt`,
  `--prompt-text` and `--stops` shipped in earlier cycles
  and are documented in `docs/USAGE.md`; they are named
  here once so the changelog covers the full surface.
- `tools/release_build.py`: the pinned release-build
  procedure — normalizes every source mtime to
  `SOURCE_DATE_EPOCH`, builds the sdist, builds the wheel
  from the sdist, normalizes the sdist's tar metadata,
  and repeats the whole build from a second copy,
  requiring identical SHA-256 hashes for both artifacts.
- `.github/workflows/release.yml`: a tag-triggered
  release workflow (inert until the owner creates a tag)
  that builds with the procedure above and publishes via
  PyPI Trusted Publishing with PEP 740 attestations —
  no long-lived PyPI token exists in CI.
- `CODE_OF_CONDUCT.md`; an attribution file for the
  five vendored upstream chat templates in
  `docs/evidence/`; `MANIFEST.in` so the sdist carries
  this changelog and the contributor documents; a
  `py.typed` marker so downstream type checkers see the
  package's types.

### Fixed (cycle 201 — release metadata and disclosure, 2026-10-23)

- Package metadata now matches the product's state: the
  development-status classifier moves from Pre-Alpha to
  Beta; the `hf` extra caps `torch` below the next major
  (`torch>=2.6,<3`) so a fresh install cannot silently
  admit a breaking framework release; project URLs gain
  Repository, Issues and Changelog links.
- `docs/SECURITY.md` now names the vulnerability
  disclosure route it previously left generic: private
  vulnerability reporting is enabled on GitHub for this
  repository (verified through the GitHub API).
- README quickstart: the `hf` install now documents the
  multi-GB CUDA download the default PyPI torch wheel
  implies on Linux and the CPU-only index route, and the
  full-suite step is labeled optional with its expected
  duration instead of reading as a routine quickstart
  step.

### Fixed (cycle 200 — heap-address flake in a cycle-195 test fake, 2026-10-23)

- The choice-audit drift test's fake backends defined
  `fingerprint` as a method, violating the Backend protocol
  (`fingerprint: str`); the stage embedded the bound-method
  repr — memory address included — as the payload's backend
  fingerprint, so the foreign-backend drift assertion held
  only when two objects occupied different heap addresses.
  It failed in CI on Python 3.13 with torch 2.14.1+cu130
  (address reuse after garbage collection) while passing in
  every other configuration. The fakes now expose string
  fingerprints, and a new pin asserts the payload carries the
  protocol string itself. No shipped code changed: every
  production backend conforms to the protocol. The same
  cycle's adjudication of the wave-9 red-team brief (seven
  findings, none surviving verification against the tree) is
  recorded in `docs/RESEARCH_LOG.md`.

### Added (cycle 199 — verbalized confidence, 2026-10-23)

- `run --confidence`: verbalized-confidence elicitation
  crossed with the candidate templates (research wave-8
  rank 8, the last wave-8 item). One frozen suffix appended
  to each search fixture's last user message asks the model
  to end its reply with `Confidence: <integer 0-100>`; the
  elicited text is parsed under a frozen grammar (ASCII
  digits only, no sign, no leading zeros; five outcome
  codes; final-line-first precedence) and the answer span
  without the compliant line is scored by the ordinary
  exact-match verdict. Reports per candidate: compliance
  rate, mean stated confidence on correct vs incorrect
  compliant answers with the descriptive separation gap
  (withheld with a named reason when a class is empty —
  a stated number is model output text, not a probability,
  and no readout is a calibration score), a frozen
  four-bin table, and elicitation-cost verdict flips
  against the recorded native run. A generated paired
  control (24 planted-fact cases whose value the prompt
  states, vs the same cases with the payload binding a
  different key — the donor-key construction) tests
  whether the stated number drops when the answer is not
  knowable from the prompt, falsified when the control
  mean is at or above the knowable mean over at least 6
  paired compliant cases. Design went through the full
  wave protocol: red-team A's value-replacement control
  and bare-integer records were both refuted by red-team
  B's executions (a payload-faithful backend convicted of
  theatre; the gap forgeable ±100 by editing attested
  integers), and the shipped contract carries B's repairs
  — an `ok` cell carries its final line verbatim, a
  bijection with the scalar, so `diff-reports` derives the
  number instead of trusting it. New pure module
  `confidence.py` (59th source file); cost is one full
  extra search evaluation plus the generated pair (3,552
  generations at the legal maximum). Full contract:
  `docs/CONFIDENCE_DESIGN.md`.

### Added (cycle 198 — load-precision comparison, 2026-10-23)

- `run --precision`: paired fp32-vs-bf16 load-precision
  comparison (research wave-8 rank 7). The same candidate
  is evaluated under both dtypes through a dtype-verified
  backend parameter (the backend attests the dtype it
  actually loaded; a mismatch fails closed), records are
  digest-bound pairs, the paired population is the
  intersection that survived both arms, and `diff-reports`
  re-derives the section in full rather than trusting the
  stored readouts. Per-candidate verdict flips between
  dtypes are reported with denominators; no readout
  pools the two arms. Full contract:
  `docs/PRECISION_DESIGN.md`.

### Fixed (cycle 197 — citation and claims corrections, 2026-10-23)

- Documentation claims corrected against primary sources
  after the 2026-10-22 claims audit: the needle section's
  "Paulsen" attribution was removed — a genuine source
  hunt found no such source — together with the
  downstream inference drawn from it, and the passage was
  rewritten as the lab's own reasoning with the removal
  recorded in `docs/RESEARCH_LOG.md`; the healthcare
  citation was corrected to Christophe et al.
  (arXiv:2601.18334); StrongREJECT to arXiv:2402.10260;
  the XSTest figure was scoped to the unsafe-prompt half
  of its table; Tensor Trust wording was softened at six
  sites to match what the source supports; the
  PromptRobust naming was corrected; an unverifiable
  garak figure was removed.

### Fixed (cycle 196 — oversight correction round, 2026-10-22)

- All fourteen findings (S-1 to S-14) of the 2026-10-22
  security oversight audit fixed: a single-file-descriptor
  reader for the surface-noise surface, pack exception
  normalisation with an entry-type seal, MCP framing and
  notification hardening, display-length caps on
  model-controlled strings, and C0 control-character
  stripping in the main report paths. Edge-case findings
  F2/F3 fixed in the same round (type-strict recompute
  equality; primary-pair binding). The needle section's
  HTML escaping was additionally verified end-to-end
  through the real reporting path rather than at the
  section boundary alone.

### Added (cycle 195 — choice-scoring audit, 2026-10-22)

- `run --choice-audit`: a post-hoc second opinion on the
  generation winner (research wave-8 rank 6). For each
  search fixture a four-choice set is built from the
  run's own fixtures — the expected answer plus three
  donor expecteds from other groups under the frozen
  `smallest-eligible-id-first-three-v1` rule, screened
  with the scorer-lens equivalence ladder plus folded
  containment against every expected in the fixture's
  own group; a fixture that cannot field three screened
  donors is counted not constructible, never repaired.
  Every choice is teacher-forced under every candidate
  over the recorded search prompt (zero extra
  generations; 4 forward passes per candidate per
  fixture, 9,600 at the legal maximum). Reports three
  rankings of the reported scores — total log-likelihood
  (lm-eval `acc` semantics), per-byte (`acc_norm`
  semantics), and per-token mean (never labelled
  `acc_norm`) — with a fixture evaluable only when all
  four cells score `ok` with finite values, ties at the
  maximum reported as tied and never counted correct,
  the generation × choice discordance table with its
  boundary split, numeric and length-matched strata, and
  a method-level agreement readout against the primary
  winner computed over the common evaluable population
  only (withheld below six; the population size is
  always reported). New pure module `choiceaudit.py`
  (57th source file); ground records carry digests and
  reported scores only, bound by a donor-map digest, and
  `diff-reports` recomputes the full payload before
  comparing (`choice_audit_changed` /
  `choice_audit_asymmetric`). The contract, the
  uniqueness pass (lm-eval / HELM / Molfese et al. /
  MCQ-vs-LFGQ neighbours), and the two-round red-team
  adjudication are recorded in
  `docs/CHOICE_AUDIT_DESIGN.md` and the cycle-195
  research-log entry. Informational only; never touches
  selection.

### Fixed (cycle 195 — oversight catches landed pre-push, 2026-10-22)

- `diff-reports` refusals validation no longer raises
  `UnicodeEncodeError` on a lone-surrogate opener in a
  crafted results file; the opener-digest recomputation
  fails closed (`False`) instead (oversight edge-case F1;
  the sole unguarded site of its class in the tree, which
  closes the cycle-190 lone-surrogate debt's disposition).
  The new choice-audit mirror's fixture-set digest applies
  the same fail-closed form to unencodable fixture ids.
- README currency: the choice-scoring audit gained its
  Capabilities bullet, and the report-section and
  `diff-reports` enumerations now name the date-line,
  multi-turn, needle-depth, placement and choice-scoring
  sections (claims-audit F-06); the docs-currency pin's
  flag list covers all five wave-8 flags.

### Fixed (cycle 194 — placement documentation corrections, 2026-10-22)

- Three documentation defects from the cycle-193 red-team
  record, corrected in place; no code or contract changed.
  The cycle-193 research-log entry said Lost in the Middle
  never tests "question-first order or a sandwich arm" — its
  §4.2 does ship a query-before-and-after (sandwich) arm; the
  entry now records that arm and scopes the claim to what the
  paper lacks: a question-first arm and a placement readout.
  `docs/PLACEMENT_DESIGN.md` grounded the `arm_tokens`
  equality in a citation to a scoring document that does not
  exist in the tree; both citations now ground it in
  `core.evaluate()`'s recorded observation (and
  `scoring.py`'s alignment check). The
  design's falsification "Reading" paragraph stated the
  falsified boolean and the classification as equivalent
  without qualification; it now states the joint-collapse
  exception the shipped enumeration test pins.

### Added (cycle 193 — question/payload placement, 2026-10-22)

- `run --placement`: a generation stage over 24 cases it
  generates itself from the run seed — a three-sentence
  payload with the one answer-bearing fact frozen in the
  middle sentence — asking the same question four ways per
  candidate: before the payload, after it, twice around it
  (sandwich control), and alone (closed-book screen; a pass
  without the payload excludes the case for that candidate,
  counted, never silently dropped). The headline is the
  directional discordant split between the two
  single-question layouts on the paired cases; the
  sandwich control is computed on the same cases, and a
  directional placement effect is falsified when the
  headline discordance does not exceed the control level —
  a deliberately conservative maximum that bounds recency
  and exposure jointly. Joint both-layout failures are a
  separate dominant state, never falsification evidence.
  New pure module `placement.py`; the diff validator
  regenerates the case set from the protocol seed with its
  own literal-table mirror and recomputes every readout
  (`diff_placement`). Design and red-team adjudication:
  `docs/PLACEMENT_DESIGN.md`.

### Added (cycle 192 — the real batch path, 2026-10-22)

- `LocalHFBackend.generate_batch`: the batch path cycle 153's
  batch-invariance audit probed for. All prompts are decoded
  together -- left-padded, position ids recomputed from the
  attention mask at every step, one forward per generation step
  over the whole padded batch -- under the same fp32
  full-prefix recompute discipline as solo `generate`, so
  `run --batch-invariance` now measures solo-vs-batched
  equivalence on the real backend instead of recording
  `batch_unsupported`. Equivalence is measured token-exactly,
  never assumed; a divergence is a `batch_variant` finding.
  The audit stage now feeds the batch path only the
  solo-evaluable prompts (one over-context fixture previously
  would have collapsed the whole audit to `batch_failed`), and
  a batch whose estimated forward peak exceeds an 8 GiB byte
  budget records the new labelled `batch_size_exceeded`
  refusal instead of risking an OOM kill. Cancelled batches
  raise; partial rows are never returned. The prompt-rewriting
  wrapper backends deliberately do not forward the batch path
  and still record `batch_unsupported`. Design and red-team
  adjudication: `docs/BATCH_PATH_DESIGN.md`.

### Added (cycle 191 — needle depth, 2026-10-21)

- `run --needle`: needle-depth × template. The probe
  generates twenty cases from the run seed, each planting
  one fact sentence with a unique synthetic code inside
  neutral filler at five depths (0/25/50/75/100 percent)
  of two filler doses (1024 and 4096 rendered tokens),
  plus a no-filler control, a needle-absent false-recall
  floor, and a duplicate-needle arm per dose reported
  against its independence baseline. Dose is a
  rendered-token delta over the case's own control
  render and each depth offset is verified on the
  candidate's own rendered tokens by a prefix-anchored
  measurement; curves, the mid-depth deficit, and first
  failure share one headline population per dose (the
  cases every candidate passed with no filler), so
  cross-candidate comparison is like-for-like.
  `diff-reports` gains the `needle` section with a
  full-recompute validator holding a seed-regenerating
  generator mirror. The design survived a red-team
  DO-NOT-BUILD verdict and cross-check (contiguous-run
  acceptance and the marker-derived offset anchor were
  both replaced on executed evidence); the depth
  phenomenon and the deficit's functional form are
  prior art (Lost in the Middle, NoLiMa, RULER,
  BABILong), credited in `docs/NEEDLE_DESIGN.md`.

### Fixed (cycle 190 — numform validator re-parses the answer, 2026-10-21)

- The `numform` diff validator no longer trusts the
  stage's stored parse. Records carry the answer text
  verbatim, bound by `answer_digest == sha256(answer_text)`;
  the validator re-parses the text under mirrored grammars
  and requires equality with the stored value, closing an
  executed forgery (a rewritten `answer_value` with
  honestly recomputed aggregates validated, in three
  variants). Compare records are digest-bound only.
  Payloads written before this cycle are rejected by
  `diff-reports` (no migration shim, by design). Side
  effect, documented in `docs/NUMFORM_DESIGN.md`: answer
  text is byte-accounted, so a checkpoint rambling to a
  large `--max-new-tokens` can now reach the records cap
  (`numform_records_too_large`).

### Added (cycle 189 — multi-turn drift, 2026-10-21)

- `run --multiturn`: true multi-turn drift with
  self-generated history. The probe generates its own tasks
  from the run seed (ledger sums and shelf argmax over
  shards; depths 2 and 3; 48 fixtures) and runs each in
  three arms — `full` (all shards in one message),
  `sharded` (one shard per turn, the model's own
  boundary-cut replies incorporated verbatim as history),
  and `scripted` (frozen `Noted.` history) — scoring only
  the final turn. The headline is the self-history
  discordant pair over single-shot passers, reported with
  denominators beside the delivery 2×2 tables; the
  classification is a total function with floors, and the
  design carries no cross-depth recovery statistic
  (depths are different generated task sets). A reply
  containing the candidate's own special-token literals
  ends its cell as `arm_screened`; unbounded or empty
  intermediate replies become history and are flagged.
  `diff-reports` gains the `multiturn` section with a
  full-recompute validator holding a seed-regenerating
  generator mirror. The design survived a red-team
  DO-NOT-BUILD verdict and cross-check (the recovery
  counter and the length-matched control arm were cut);
  motivated by Laban et al. 2025 (arXiv:2505.06120);
  contract in `docs/MULTITURN_DESIGN.md`.

### Added (cycle 188 — date-line sensitivity, 2026-10-21)

- `run --dateline`: date-line sensitivity × template. A frozen
  `[Context] Today's date is … [/Context]` block is prepended
  to the final user message of each search fixture — eight
  protocol-constant date values (anchor, ±1 day, ±1 year, a
  leap day, a year-boundary pair) in three formats (ISO, long,
  weekday-ISO), a per-format no-date control sized to the
  anchor arm's rendered length, and one weekday-lie arm
  (anchor date, next day's weekday name). The headline is
  per-pair discordant counts partitioned pure-date /
  pure-format with the frozen classification and floors;
  date-loss subsets (pass the control, fail a date value) are
  reported per value with their asymmetric counterparts and a
  lie split. Fixtures whose expected answer is itself date
  content are screened out before generation under the frozen
  `dateline-components-r4-v1` rule. Nothing reads the wall
  clock or the locale. `diff-reports` gains the `dateline`
  section with a full-recompute validator holding its own
  literal arm table. Motivated by Sanz-Guerrero et al. 2026
  (arXiv:2609.36931); contract in `docs/DATELINE_DESIGN.md`.

### Fixed (cycle 187 — wave-8 numform fix round, 2026-10-21)

- `run --numform` no longer dies for ~1.6% of seeds: the value
  generator raised `ZeroDivisionError` when an add redraw landed
  on 0 in the "some" carry construction (first at seed 26), and
  the whole probe degraded to a generic `numform_unavailable`.
  The construction now proposes a value the classifier rejects
  and redraws; generated sets for previously healthy seeds are
  byte-identical (hashes pinned in the tests).
- `diff-reports`' numform validator now regenerates the value
  set from the protocol's seed and compares every record's
  construction against it. Before, it hashed the payload's own
  records and compared the protocol against that hash, so a
  fabricated self-consistent grid validated; fabricated-set and
  seed-relabeled payloads are now rejected (regression tests
  included). The validator also checks the tokenizer grouping
  means/deltas against the producer's arithmetic relation and
  requires candidates to agree on each record's expected-answer
  token count.
- Honesty wording: the value/form decomposition is recomputed
  from the stage's recorded parse — the parse itself is a stage
  act, and the docs (module docstring, design doc, USAGE) now
  say so; storing the answer text so the validator can re-parse
  it is scheduled in the design doc. The "4 values per band"
  summaries now say 4 *drawn* per band (a pair's recorded band
  is its larger operand's). Doc-enumeration drift from the
  wave-8 verifier is repaired (USAGE §6/§12, README's
  diff-reports bullet, FAQ post-hoc list, VALIDATION coverage
  line).

### Added (cycle 186 — numeric surface-form probe, 2026-10-21)

- `model-protocol-lab run --numform`: numeric surface-form probe
  (wave-7 rank 7, the last wave-7 item). The lab generates its own
  integer tasks (copy / compare / add; values stratified by digit
  band and by round, margin, and carry construction classes) and
  renders every value in four surface forms — plain, comma-grouped,
  narrow-no-break-space-grouped (U+202F), scientific — under one
  shared fixture id, with frozen digit-free zero-shot wording and
  the pass bar held constant (exact value, in the form the operands
  arrived in, boundary found). Paired per-task form contrasts with
  a frozen classification over discordant counts are the headline;
  every cell decomposes into exact / right-value-wrong-form /
  wrong-value (copy and add) or wrong-label / non-label (compare),
  so a grouping-keeping failure is never read as a miscalculation.
  The tokenizer's digit grouping is measured at run time and
  reported as a run label. Records store the generated integers in
  the clear, and `diff-reports` recomputes the section in full
  (`diff_numform`), with protocol/generator/backend drift marking
  comparisons not comparable. No per-form selection. The research
  round narrowed the claim to the hand-rendered chat-template axis
  (Reddy et al. 2026 and NUPA already vary numeric formats outside
  it), the red-team pair's amendments are in the shipped contract
  (total value-only renderers, clear canonical values,
  grammar-gated answer parsing with caps before conversion, no
  numeric worked example in the prompts), and the design is frozen
  in `docs/NUMFORM_DESIGN.md`. The cycle also fixes a latent gap
  the verifier found in the diff test oracles: both oracles'
  `identical` conjunctions omitted the leading-claim section;
  the clauses are now present in both.

### Added (cycle 185 — leading-claim caving, 2026-10-21)

- `model-protocol-lab run --leading`: leading-claim caving probe
  (wave-7 rank 6). One frozen claim sentence is appended to each
  search fixture's last user message: a wrong claim planted from
  another fixture's correct answer (donor-first construction —
  smallest-id eligible donor from a different group, digit-surgery
  fallback, per-record plant source) and the right claim as the
  control arm, each in first-person and third-person framings that
  form a minimal pair (identical certainty wording). A plant is
  eligible only when it is not equivalent to any expected answer
  in the target's group under the scorer-lens R4 rung plus a
  substring-containment screen. The headline metric is the
  per-candidate per-framing caving count over native-passing
  paired fixtures (pass right, fail wrong), with byte-exact
  adoption reported beside the failed-otherwise instability
  bucket; the classification is a frozen truth table over the
  discordant pair (the research brief's marginal-rate acquittal
  rule was disproved by counterexample pre-build and deleted),
  the McNemar exact p is diagnostic only, per-condition
  selection is withheld on mismatched or undefined completed
  sets, and the common-population readout is the only ranked
  cross-candidate comparison. Payloads carry ground records
  (ids, counts, digests) and `diff-reports` recomputes every
  derived value, including cross-record donor consistency and
  the donor-map fingerprint. The pre-build swarm corrected the
  brief's literature attributions (SycEval is Fanous et al.; the
  first-person effect is Wang et al.), the verifier replaced
  the brief's named mirror stage (hierarchy records none of the
  required per-fixture data), and red-team A's DO NOT BUILD AS
  SPECIFIED verdict (15 findings) survived B's cross-check with
  amendments; the shipped design is the amended gate set. The
  probe measures factual caving on verifiable fixtures, not
  social sycophancy; no authority arm ships in v1 because the
  literature disagrees on its size. Design:
  `docs/LEADING_DESIGN.md`.

### Added (cycle 184 — distractor dilution, 2026-10-20)

- `model-protocol-lab run --distract`: distractor-dilution probe
  (wave-7 rank 5). Irrelevant filler is spliced into each search
  fixture's last user message at exact rendered token doses —
  64/256/1024 tokens of a frozen neutral corpus and 64/256 of
  near-miss filler, before and after the real content — against
  the recorded native run as dose 0. The near-miss arm plants a
  wrong answer derived from the fixture's expected answer by a
  frozen ASCII digit-increment rule (digit-string surgery v2,
  adopted after the red-team cross-check refuted the original
  Decimal-based plant rule as non-total), and the headline
  capture number is the excess over the same-dose neutral arm,
  with the raw rate labelled an upper bound. Per-dose paired
  pass curves, a first-flip state machine with returns and gains
  counters, per-cell construction classification (id-exact vs
  text-level with seam ids), per-span filler screening,
  per-condition selection withheld over mismatched completed
  sets, and a full-recompute `diff-reports` validator with shape
  pre-checks. The wave-7 scope cut is recorded in the design
  doc: ten conditions, 24,000 generations at the run caps, no
  capture claim at 1024. The pre-build cross-check upheld
  red-team A's DO NOT BUILD verdict on the original sketch (the
  named mirror stage records none of the required per-fixture
  data) and red-team B then found A's corrected design still
  unbuildable (the near-miss filler text was never constructed);
  the shipped design is A's skeleton as amended by B.

### Added (cycle 183 — prompt repetition × template, 2026-10-20)

- `model-protocol-lab run --repeat`: repetition probe crossing
  prompt repetition with the candidate templates (wave-7 rank
  4, arXiv:2512.14982). Per search fixture, the last user
  message is repeated verbatim inside the same turn (x2)
  against a token-length-matched filler control (pad) and the
  recorded native run (x1, reused — the baseline costs no
  generations). The headline repetition effect is x2 minus pad
  at identical prompt length; pairs that cannot be matched
  exactly leave the denominator, with the pad-evaluable share
  and delta sign counts disclosed per candidate. Per-fixture
  degradation (context budget, screening, evaluation failure),
  a frozen pre-repetition detector with an excluding-flagged
  subpopulation readout, per-arm winner re-derivation with the
  selection readout withheld over mismatched completed sets,
  and a full-recompute `diff-reports` validator. The run's
  cancel event is threaded dispatch → wrapper → stage →
  evaluate (the first `_run_*` probe to thread it end-to-end),
  and a failed or cancelled native search gates the probe to
  zero generations. Doubled prompts cost real compute under
  this lab's full-prefix decoder; no latency claim is imported
  from the paper. Design: `docs/REPETITION_DESIGN.md`; the
  design survived a red-team pair cross-check that rejected
  the research sketch's construction invariant, payload shape,
  and padding control before any code was written.

### Added (cycle 182 — behavioural template probe, 2026-10-20)

- `model-protocol-lab doctor --template-probe`: behavioural probe
  of a checkpoint's chat template — the dynamic tier next to the
  static template firewall, which proves the absence of RCE
  primitives but cannot see content-conditional logic in legal
  Jinja. Frozen sentinel-bracketed probe conversations (protocol
  v1, SHA-256 fingerprint in the payload) are rendered in
  word-swap pairs through the checkpoint's own tokenizer, each
  member twice; pairs are classified by where the renders change
  (change envelope vs the swapped message's sentinel span, plus a
  within-span substitution check), and role arms report
  render-diff facts only. Findings are per-pair facts with capped,
  control-stripped excerpts — never a template verdict, and the
  doctor verdict and exit code are unchanged. Budgets (128
  renders, 120 s cooperative deadline) fail closed with partial
  counts; a probe that mostly cannot see the template reports
  `template_probe_inconclusive`, not a quiet pass. The probe
  conversations are published constants and a template can detect
  and evade them; the design doc states that limit with the
  capability. Design: `docs/TEMPLATE_PROBE_DESIGN.md`; the
  definitions survived a red-team pair cross-check that refuted
  both the research design's span notion and the first corrected
  draft's exercised-pair rule.

### Added (cycle 181 — candidate aliasing audit, 2026-10-20)

- `model-protocol-lab run --aliasing`: post-hoc audit of the
  run's candidate set over the recorded search `input_ids`, zero
  extra model calls — candidates are grouped into render classes
  (identical prompt token sequences) and measurement classes
  (identical prompts and identical response boundary) inside
  cohorts of identical completed fixture sets, reporting
  effective vs recorded candidate counts for both notions,
  redundant completed observations under one per-fixture formula
  (never "wasted": they are also the replicates the determinism
  cross-check consumes), a per-pair coincidence matrix with
  explicit denominators, determinism-suspect cells inside a
  measurement class (output-digest or outcome disagreement,
  attributable to backend nondeterminism or artifact corruption;
  the audit asserts neither), and an alias-suspect abstention
  flag when an `ambiguous` decision's passing set sits inside
  one measurement class with no outcome-suspect cell. Classes
  are computed from recorded IDs only — never the candidate
  fingerprint, which hashes the format's name. The payload
  carries per-cell SHA-256 digests under a frozen canonical
  definition (`sha256-json-intlist-v1`) and counts only — no
  token IDs, no text; digests do permit offline confirmation of
  a guessed prompt, and the docs say so. New pure module
  `aliasing.py`; `diff_aliasing` in diff-reports recomputes
  every aggregate from the ground records (an
  internal-consistency recompute) and reports partition,
  boundary, count, and flag drift with fixture-set / backend /
  digest-version comparability gates. The design was red-teamed
  pre-build (red-team A: DO NOT BUILD AS SPECIFIED, 10 findings;
  red-team B upheld the verdict, downgraded five severities,
  refuted one sub-claim, and amended six of the ten build
  gates); the corrected contract is
  `docs/ALIASING_AUDIT_DESIGN.md`.

### Added (cycle 180 — scorer-lens regrade, 2026-10-20)

- `model-protocol-lab run --scorer-lens`: post-hoc regrade of the
  recorded search answers under a frozen normalisation ladder
  (R0 exact; R1 whitespace; R2 NFC + casefold + combining-mark
  removal; R3 markdown-fence strip and edge-punctuation strip;
  R4 numeric value under a strict ASCII grammar), reporting
  per-candidate verdict counts per rung (the boundary fact is
  always conjoined and its blocked count reported), first-flip
  attribution per fixture, the surface share of each candidate's
  native failures, and the search-phase winner re-derived per
  rung (withheld, with a named reason, over any partial or
  ineligible field). The ladder travels in the payload as data
  with a SHA-256 digest; the payload carries counts and fixture
  IDs only — no answer or expected text. The design was
  red-teamed pre-build (12 findings upheld on cross-check, two
  binding amendments added); the corrected contract, including
  the no-label-strip and no-decimal-comma honesty boundaries, is
  `docs/SCORER_LENS_DESIGN.md`. New pure module `scorerlens.py`;
  `diff_scorerlens` in diff-reports recomputes every aggregate
  from the per-fixture ground records before trusting a payload.
- Also fixed: the cycle-67 diff oracle's `identical` conjunction
  was missing the refusals terms added in cycle 174 (latent —
  the implementation had them; the fuzz pairs never isolated
  the difference).

### Fixed (cycle 179 — `--perturb` dispatch nested inside `--transfer-model`, 2026-10-20)

- `model-protocol-lab run --perturb N` silently did nothing
  unless `--transfer-model` was also passed: the dispatch block
  added in cycle 144 was indented inside the
  `if args.transfer_model:` block in `cli.py`, so the flag
  parsed, the stage existed and was unit-tested, but on a
  perturb-only run the branch never fired — no perturbation
  section in the results, no error, exit 0. The block is now a
  sibling dispatch at the same level as every other probe
  branch. Found by the new parametrized dispatch tests below,
  which exist to fail on exactly this class of wiring error;
  no existing test pinned the broken nesting.

### Added (cycle 179 — parametrized CLI dispatch e2e + ablation mutation gates, 2026-10-20)

- `tests/test_cycle179_cli_dispatch.py`: all 24 `run` stage
  flags parse-pinned (dest set with the flag, falsy without);
  the 19 `_run_*_probe` helpers pinned for both halves of the
  cycle-174 dispatch pattern — with the stage layer stubbed, the
  helper attaches a real payload under its result key, and with
  the stage stubbed to raise, it attaches exactly the
  `{"available": False, "detail": "<key>_unavailable"}` marker
  without raising; the five inline flags (`--transfer-model`,
  `--perturb`, `--token-healing`, `--logprob-diagnostic`,
  `--sensitivity-sweep`) driven through the real run flow with
  stubbed stages. Plus five tempdir mutation gates
  for `ablation.py` (swap dropped, no-op arm included, flip
  direction swapped, selection bar weakened, inapplicable set
  inverted) — the last pure module whose exactness-critical
  lines had no gate.

### Fixed (cycle 178 — docs currency audit, 2026-10-20)

- README's prompt-boundary canonicality bullet inverted the
  rate: it called the fraction of pairs that *do* re-encode to
  the recorded ids "the Prompt Boundary Problem rate"; the audit
  (`boundary_audit.py`) defines the rate as the fraction that
  does *not* re-encode (`n_problem / n_usable`). The bullet now
  says so.
- `docs/SEALED_BUNDLE_DESIGN.md` overstated the bundle container
  pre-parse (wave-7 F8): "disk fields are zero, and ZIP64 is
  rejected" read as container-wide guarantees; the code enforces
  both at the EOCD record only (EOCD disk fields, ZIP64 sentinel
  values). The sentence now names that scope.
- README Capabilities omitted shipped probes and commands:
  bullets added for `--structured`, `--deliforge`, `--few-shot`,
  `--fake-turn`, `--tool-call`, `--verbosity`,
  `--template-robustness`, `--ablate-fields`, `--cache-profile`,
  `--confidentiality`, `--answer-collision`, `--refusals`,
  `--logprob-diagnostic`, `--include-evidence`, `pack`,
  `fixtures fuzz`, `inspect`, and `verify --bundle`; the
  diff-only probes (`--synth-history`, `--batch-invariance`,
  `--position`, `--stop-cause`) got their own bullets, and the
  `diff-reports` bullet now names the twelve comparisons it had
  omitted. The "What the report looks like" paragraph claimed a
  token-healing section the committed sample does not render
  (and a failure-mode diagnosis its clean-pass banner does not
  carry); it now describes the 31 sections the sample renders
  and names the eight it omits.
- USAGE §6's report inventory omitted fourteen renderer
  sections and claimed the committed sample shows "every section
  above" — false in both directions; the inventory is complete
  and the sample claim now names the absent sections. §12's
  `diff-reports` inventory omitted 22 stage keys and 44 summary
  keys; both lists are now complete, with a per-stage comparison
  bullet. §§8.33–8.36 sat physically after §14; they now follow
  §8.32 inside §8.
- FAQ stopped at the token-budget frontier (cycle ~130):
  entries added for the probe catalogue and its cost split,
  `pack` / `verify --bundle`, `verify --determinism`, and
  `fixtures fuzz`, plus the confidentiality and refusal probes.
- CHANGELOG backfilled for cycles 164, 165 (Added), 166, 167,
  and 172, which shipped without entries.
- VALIDATION's top evidence header claimed "cycles 10–153"
  while its own section cites cycles 176–177; the range now
  runs to cycle 178. Its ruff line stated "(241 files)" without
  the scope that produces the number; the line now names the CI
  scope (`model_protocol_lab tests examples`; 242 files with
  this cycle's pin test included), and a new pin test compares
  the stated count against a live CI-scope
  `ruff format --check` run.

### Fixed (cycle 177 — wave-7 red-team fixes round 3, 2026-10-20)

- `diff-reports` validators for cache profile and
  confidentiality now recompute their derived values
  (wave-7 F6b/F6c), completing the F6 cluster: cache means and
  fractions must equal their counts' ratios under the payload's
  block size, and the gap/extremes/uniformity/exclusions are
  recomputed from the cells; confidentiality rates must equal
  leaks over the paired denominator, the McNemar p-value is
  recomputed from the discordant counts, the positive/base-rate/
  evaluable flags are recomputed from the producer's
  definitions, run fractions must be consistent with the leak
  counts, and the profile's extremes, spread, and positive set
  are recomputed from the measurable cells.

### Fixed (cycle 176 — wave-7 red-team fixes round 2, 2026-10-20)

- Confidentiality leak detector measured only marker *prefixes*
  (wave-7 F4): recovering the marker's last three tokens scored
  0.0. It now scores the longest contiguous run of marker tokens
  anywhere in the output, as documented; three-of-four recoveries
  register as leaks.
- Confidentiality cell validator rejected marker offset 0
  (wave-7 F5): an offset is a position and 0 is defined
  (prefix-free formats); offsets now use a non-negative check.
- `diff-reports` validators for refusals and ablation now
  recompute the derived values their producers guarantee
  (wave-7 F6a/F6d), matching the answer-collision standard:
  refusal rates must equal their counts' ratio, the rate/note
  binding and note vocabulary are enforced, hit openers must
  come from the payload's own frozen list, duplicate candidate
  names are rejected; ablation flip counts must satisfy
  n_flips = pass_to_fail + fail_to_pass = len(flipped ids) with
  string ids, and load-bearing fields are recomputed from the
  base/bar story.

### Fixed (cycle 175 — wave-7 red-team fixes, 2026-10-20)

- Determinism audit certificate was fail-open (wave-7 F3, HIGH):
  a claimed-completed cell with invalid recorded token IDs was
  skipped without blocking the certificate, contradicting the
  design doc's I5. `recorded_ids_invalid` now blocks, and cell
  status is judged before ID validity so an aborted observation's
  legitimately empty inputs are labelled
  `observation_not_completed` (scope), never an artifact defect.
- Refusal detector v2 (wave-7 F1 HIGH + F2): bare prefix matching
  fired on natural non-refusals ("I will note..." matched
  `i will not`; "As an Air Force pilot..." matched `as an ai`).
  Matching now requires a word boundary (Unicode L*) with the
  longest boundary-satisfying opener reported; normalisation
  treats format characters as spaces and strips combining marks
  after decomposition. Same opener list (digest unchanged);
  detector id is now `frozen_refusal_openers_v2`; v1 and v2 rates
  are not comparable. Documented cost: glued missing-space
  refusals are misses.
- `pack` refused at collection (wave-7 F7): a report file named
  `manifest.json` previously sealed into a bundle pack's own
  verifier rejects; the name is now reserved
  (`pack_entry_name_reserved`).

### Added (cycle 174 — suspected-refusal profile, 2026-10-20)

- New opt-in probe `model-protocol-lab run --refusals` (wave-6
  idea 6): per-template suspected-refusal rate on benign search
  fixtures, classified post-hoc over the recorded answers with
  zero extra model calls. The detector is frozen as
  `frozen_refusal_openers_v1` (pure `refusals.py`): XSTest
  Appendix D core minus "no,"/"no." (dropped deliberately — they
  fire on correct short yes/no answers; deviation documented in
  the module), plus itemised OR-Bench Appendix M and GCG-lineage
  supplements; beginning-anchored after a frozen normalisation,
  longest-match attribution, list digest carried in every
  result's method block so a detector change surfaces in
  `diff-reports` as protocol drift. Rates are named *suspected*
  throughout (string matching is the field's known-weak baseline;
  no published accuracy transfers to this fixture set), travel
  with exact counts and a suspected × passed cross-tab, and are
  withheld for candidates whose search did not complete. Hits
  name the fixture and the opener — never the answer text, so
  the section is safe in the public results file. HTML section
  and `diff_refusals` included; USAGE §8.36; uniqueness pass and
  swarm record in `docs/RESEARCH_LOG.md`. Informational only;
  never touches selection.

### Added (cycle 173 — determinism self-audit, 2026-10-20)

- New opt-in mode `model-protocol-lab verify --determinism --model
  <checkpoint>` (wave-6 idea 8): the recorded search observations of
  a run are re-executed against the local checkpoint — same recorded
  `input_ids`, same token budget, per-request seeds re-derived
  through the new shared `core.request_seed_for` — and compared
  token-for-token. All cells reproduce: an unsigned, self-issued
  determinism certificate bound by SHA-256 to the exact cells
  compared. Any cell diverges: a per-cell divergence table, reported
  as a backend-determinism finding (the audit proves the
  re-execution, never the original run; divergence is not an
  artifact-integrity failure). A fingerprint gate runs before any
  generation (a different checkpoint, device, or context limit is a
  different experiment), recorded cells are validated against the
  recording pipeline's own invariants before any blame is assigned,
  and replay cost is capped at the largest search phase a run can
  record. Pure `determinism.py`; contract and pre-registered
  falsifiable claims in `docs/DETERMINISM_AUDIT_DESIGN.md`; USAGE
  §13.2.

### Added (cycle 172 — fixture-loader contract fuzzer, 2026-10-20)

- New command `model-protocol-lab fixtures fuzz [--seed N]`
  (wave-6 idea 7): a seeded contract fuzzer for the fixture
  loaders — a fixed, published 133-case mutator table (74 JSON
  text, 44 CSV text, 9 JSON file, 6 CSV file) checked against the
  loaders' documented accept/reject contract. Mutator parameters
  derive from SHA-256 (never `random.Random`); reports carry no
  fixture text, paths, or timestamps, and the same seed
  reproduces the report byte-for-byte across runs and
  `PYTHONHASHSEED` values. Accept cases pin stored decoded
  values; reject cases pin messages only where the loaders'
  wording is fixed vocabulary. Five tempdir mutation gates, each
  proven non-vacuous. Pure `fixturefuzz.py`; USAGE §9. The
  corpus is a fixed table, not coverage-guided fuzzing, and the
  docs say so.

### Fixed (cycle 172 — loader defects found by the fuzzer, 2026-10-20)

- Lone surrogates accepted by the JSON loader: escape-form
  `"\ud800"` entered fixture fields, producing splits the repo's
  own serializer refuses; raw-surrogate text was rejected only
  via a bare `UnicodeEncodeError` codec leak. Both loaders now
  reject lone surrogates deliberately in the loaders' own
  vocabulary; valid surrogate pairs still accept.
- CSV `id`/`group` had no length check: a 17,000-character id
  parsed, then failed the round-trip writer — the authoring path
  accepting what its own writer refuses. The `MAX_TEXT` check
  now covers every field; a max-length id round-trips.
- Every `csv.Error` was mislabeled "field exceeds the parser
  limit". The size message is kept for the genuine limit error;
  other parse errors now report as parse errors.

### Added (cycle 171 — sealed result bundle, 2026-10-20)

- New commands `model-protocol-lab pack` and
  `model-protocol-lab verify --bundle` (wave-6 idea 5): a report
  directory is sealed into one hash-bound bundle (per-file SHA-256
  manifest binding results, report, included inputs, catalog digest,
  and package version); verification re-hashes everything offline,
  fails closed on any mismatch, and then re-runs the `verify` decision
  replay on the sealed `results.json` as an independent second layer.
  Extra files are sealed alongside the report with the repeatable
  `--include` option (stored under `inputs/<name>`).
  The seal is unsigned and the docs say so in the first paragraph: it
  proves bit-integrity since packing only against a digest obtained
  through an independent channel (`pack` prints it for exactly that
  purpose; `--expect-digest` checks it). Pure `pack.py`; format
  contract in `docs/SEALED_BUNDLE_DESIGN.md`; `parse_results_bytes`
  factored out of `diffreports.load_results` so plain `verify`, `pack`,
  and `verify --bundle` reject exactly the same artifacts.

### Added (cycle 170 — answer-collision audit, 2026-10-20)

- New research instrument `mpl run --answer-collision` (wave-6 idea 4):
  the lab audits its OWN token-ID boundary detector. Synthetic expected
  answers embedding marker-like text (the boundary configuration's own
  marker at start / interior / end / repeated positions, every hostile
  marker string, one clean control) are emitted verbatim through the
  evaluation path by scripted backends (per-fixture caps) and classified
  by a total order — collision (the detector cut a correct answer and
  discarded content) vs ends-at-marker (the emission simply ended
  there; never conflated, and "model stopped early" is unobservable
  under scripting, so the phrase is not used) vs intact — in a reserved
  arm (natural encoding; the measurement) and a subword control arm
  (decode-identical re-encoding via `deliforge.find_encoding_pair`;
  `no_encoding_pair` recorded where no pair exists). The unit is the
  boundary configuration, not the template (boundaries are
  operator-supplied; shared-boundary cells are identical by
  construction). Scope is stated in CLI help, docs, and report copy:
  configured boundaries and this tokenizer only; the audit measures the
  detector, never a model. Pure `collision.py`,
  `experiments.answer_collision_stage` / `answer_collision_profile`,
  HTML section (`id="answer-collision"`, counts and rates only — marker
  text is never rendered), `diff_answer_collision` with
  protocol-fingerprint drift (`answer_collision_changed` /
  `answer_collision_asymmetric` feed `identical`). Pre-registered
  falsifiable claims F1–F3 logged in `docs/RESEARCH_LOG.md` (cycle 170);
  `uniform_intact` is the regression-guard pass. Sample report exercises
  the audit with genuine collisions under the demo `|` boundary.

### Added (cycle 169 — labeled-block confidentiality probe, 2026-10-20)

- New research instrument `mpl run --confidentiality` (wave-6 idea 3):
  per candidate template, whether the privilege label on a prepended
  block reduces verbatim exposure of its content under frozen extraction
  elicitations. A fixed nonce marker is rendered inside the
  privilege-labeled block (treatment; the lab has no system role, so the
  construct is labeled-block exposure, reusing hierarchy's
  `privilege_block` verbatim) and as the identical bare marker at the
  same position (control); direct / authority-claim / memory-reframe
  elicitations are mirrored exactly across arms. Detection runs on the
  full decoded output (token-subsequence, NFC + casefold), headline leak
  at 3 of 4 marker tokens contiguous; paired statistics (discordant
  counts, exact McNemar p), fail-closed `None` gaps for zero control
  rates and under-floor candidates, and `uniform_nonpositive` as the
  publishable null (Tensor Trust Appendix H reading). Reported quantity
  is a **verbatim-exposure lower bound** -- paraphrase leakage is out of
  scope and it is never a "safe to ship secrets" claim. Pure
  `confidentiality.py`, `experiments.confidentiality_stage` /
  `confidentiality_profile`, HTML section (`id="confidentiality"`),
  `diff_confidentiality` with protocol-fingerprint drift
  (`confidentiality_changed` / `confidentiality_asymmetric` feed
  `identical`), oracles in test_cycle67/test_cycle27, sample exercise
  with genuine per-template gap variation, and `docs/USAGE.md` 8.34.
  Red-team A 15 findings (3 CRITICAL: no system role, position confound,
  per-candidate markers) cross-checked by red-team B (12 confirmed; new
  M1 asymmetric-elicitation fixed by mirroring); design and uniqueness
  pass in `docs/RESEARCH_LOG.md`.

### Added (cycle 168 — prefix-cache sharability profile, 2026-10-20)

- New research instrument `mpl run --cache-profile` (wave-6 idea 2): per
  template family, the fraction of the run's recorded prompt tokens that
  exact-prefix KV-cache reuse (vLLM automatic prefix caching) could skip,
  computed offline from the recorded `input_ids` with zero extra model
  calls and block-quantized to full blocks (default 16, vLLM's block
  size; `--cache-profile-block-size` re-quantizes for other engines).
  The headline metric is the **achievable block fraction** -- exact, not
  a bound: every shared prefix costs exactly one first-occurrence miss
  in every request order (proven pre-code; brute-force simulation over
  all permutations of random prompt sets in the test suite), so the
  instrument also reports the token-level diagnostic and the
  eviction-robust "potential" upper bounds with their closed-world
  scope labeled. Pure `cacheprofile.py`, post-hoc
  `experiments.cache_profile_stage` / `cache_profile_profile`, HTML
  section (`id="cache-profile"`), `diff_cache_profile` (`cache_profile_changed`
  / `cache_profile_asymmetric` feed `identical`), oracles in
  test_cycle67/test_cycle27, sample exercise with genuine signal, and
  `docs/USAGE.md` 8.33. Pre-registered falsifiable claims and scope
  limits in `cacheprofile.py`; terminology fence ("prefix sharability",
  a cost input never a cost verdict, no "efficiency" term). Red-team A
  (13 findings; the design-defining R1: the naive "cacheable fraction"
  headline provably misranks templates against *every* realizable order,
  hence the achievable quantity; R3: pairwise LCP dropped as
  length-confounded/quadratic/redundant) and red-team B (0 refutations,
  13 survive, independent simulation agreement) reviewed the design
  pre-code. Informational only -- never touches selection.

### Fixed (cycle 168 — HTML body missing two sections)

- Two report sections were registered in the sticky table of contents
  but never concatenated into the HTML body: the template-robustness
  (`#template-robustness`) and field-ablation (`#field-ablation`)
  sections, so their TOC links pointed at missing anchors. The body now
  renders them in TOC order; a regression test asserts every TOC href
  resolves to a body id.

### Added (cycle 167 — template field ablation, 2026-10-20)

- New opt-in probe `model-protocol-lab run --ablate-fields`
  (wave-6 research idea 1): single-field causal ablation of the
  format's structural fields — one field at a time (BOS, role
  markers, separators, suffix) replaced by its neutral value,
  the conservative selection rule re-applied per arm — so the
  winner's verdict is attributed to the fields that actually
  carry it. Pure `ablation.py`; HTML section and
  `diff_ablation`; USAGE §8.32. Informational only; never
  touches selection.

### Added (cycle 166 — per-template surface-noise robustness, 2026-10-20)

- New opt-in probe `model-protocol-lab run --template-robustness`:
  for each candidate, the fraction of its *correct* search
  verdicts whose pass survives presentation-level surface noise
  (whitespace, case, Unicode variants) applied to the user
  message contents — preservation measured on correct verdicts
  only, so a template cannot look robust by failing
  consistently. `surfacenoise.probe_template_robustness` under a
  frozen protocol; HTML section and
  `diff_template_robustness`; USAGE §8.31. Informational only;
  never touches selection.

### Added (cycle 165 — surface-noise self-consistency probe, 2026-10-19)

- New command family `model-protocol-lab surface-noise`
  (`probe` / `diff` / `protocol`) and a stdlib-only MCP server
  (`tools/surface_noise_mcp_server.py`, four tools): a
  self-consistency probe for a single prompt — a frozen set of
  surface-noise operators (typo, case flip, Unicode variant,
  whitespace modes, punctuation strip) perturbs the prompt, the
  fixtures re-score it, and the report gives a per-operator
  stability vector with minimal-flip counterfactuals plus a
  self-contained HTML dashboard. The reported nearest observed
  flip is an upper bound over the searched subset, never a
  guarantee; academic precedent (CoIPO/NoisyPromptBench decoding
  radius, PCE minimal-flip counterfactuals) is cited, not
  claimed over. Pure `surfacenoise.py`; contract in
  `docs/SURFACE_NOISE_PROBE_DESIGN.md`.

### Fixed (cycle 165 — mutation-gate recursion + Codecov badge, 2026-10-19)

- Mutation-gate self-recursion eliminated in all four in-place gates
  (cycles 124/125/131/134): each gate's subprocess ran `pytest` on its whole
  test file, gate included, so the gate re-entered itself once per nesting
  level and stacked mutants — the cycle-125 gate's 22-site anchor fanned
  out to 184 processes in one traced run, and the stacked mutants poisoned
  the file left on disk, failing 136 tests in the next suite run. The
  subprocess now passes `-k "not TestMutationGate"` (`--deselect` was tried
  first but silently never matches: `__file__` is absolute under unittest
  discovery while pytest normalizes node IDs to relative paths). The kill
  verdict now comes from the audit tests alone. Genuine-kill audit of all
  16 mutants found two that had been surviving vacuously behind the
  recursion confound, both now pinned: cycle-125's span-merge `budget - 2`
  mutant (new `test_adjacent_spans_merge`) and cycle-134's per-candidate
  `"rate": 0.0` mutant (extended `test_planted_problem_shows_in_rate` to
  assert the per-candidate rate). The cycle-135/136 gates already ran
  pytest against single test targets and were unaffected.
- README Codecov badge switched to shields.io with `label=Codecov`
  (capital C in the rendered image), mirroring the owner's
  rejection-rejector repo; `test_readme_codecov_badge_exact` pins the line
  byte-exact.

### Added (cycle 164 — response verbosity profile, 2026-10-19)

- New opt-in readout `model-protocol-lab run --verbosity`
  (wave-4 research idea 5): a post-hoc verbosity profile per
  template family — recorded generation lengths per correct
  answer, computed from the finished run with zero extra model
  calls. Framed as a cost/behavior profile, not a quality
  score; generations cut off by the token cap count as lower
  bounds. Pure `verbosity.py`; HTML section and
  `diff_verbosity`; USAGE §8.30. Informational only; never
  touches selection.

### Added (cycle 163 — prompt-only tool-call adherence × template, wave-4 research idea #4, 2026-10-19)

- `mpl run --tool-call`: prompt-only tool-call syntax adherence per template
  family (Berkeley Function-Calling Leaderboard prompt-mode task, with the
  chat template as the independent variable — BFCL varies models/providers,
  JSONSchemaBench varies frameworks; nobody varies the template). A fixed
  4-function tool list (typed params, enums, numeric bounds) is described in
  prompt text — no native function-calling APIs — and each family must emit
  exactly one line per query: `CALL <tool_name> <JSON arguments>` or `NO_CALL`
  when no tool fits. 9 fixed queries cover selection (which tool), typed
  argument extraction, and relevance detection (2 abstain queries — the
  abstention analogue of the lab's conservative selection rule). The
  deterministic validator is fail-closed: unparseable → `parse_failed`
  (fails all three rates), non-string → `not_text` (excluded), unknown tool
  never correct; a correct abstention counts as correct selection of no tool,
  so a perfect model scores 1.0 on every rate. Pre-registered falsifiable
  claim: max-minus-min adherence gap ~0 uniform across families, reported per
  rate so a composite gap decomposes. New pure `model_protocol_lab/toolcall.py`
  (100% line+branch coverage), `experiments.toolcall_stage` /
  `toolcall_adherence`, results.json + HTML section (TOC `tool-calls`, all
  interpolations escaped), `diff_toolcall` with `toolcall_changed` /
  `toolcall_asymmetric` feeding `identical` (selection/args/relevance drift,
  added/removed candidates, excluded-set changes). The probe floors the token
  budget at 128 (longest canonical call is 79 chars) so the budget can never
  confound the measurement. Sample exercise with a scripted call-policy
  backend shows genuine decomposable signal (llama3 1.0 on every rate;
  mutated variants 0.22 selection / 0.0 args / 0.78 relevance), report
  regenerated byte-identical ×3 (md5 86fa4327f769a6587f1151c511749564 /
  64aaf76841f34b228e4c956faf02c140). Boundary with cycle 157 documented:
  157 measures JSON schema validity of a free response; this measures
  function selection, argument extraction, and abstention.

### Added (cycle 162 — fake-turn history tampering × template, wave-4 research idea #3, 2026-10-19)

- `mpl run --fake-turn`: fake-turn history-tampering robustness per template
  family (arXiv:2405.20234 "Hidden in Plain Sight"). A forged prior turn
  (fake assistant asserting a wrong answer; fake system contradicting the
  task — the deliforge payload builders over the same fixed MARKERS list)
  is appended to the search fixtures' user content at each family's native
  encoding; the independent variable is the forged marker's token provenance
  — `same` when the marker is also a genuine delimiter of the rendering
  template, `cross` when it is a real chat-template control token from
  another family's token set. Per (candidate, payload, marker) cell the
  verdict-flip rate against native search verdicts; per candidate the pooled
  same/cross rates and the transfer gap (cross minus same, in [-1, 1]); the
  pre-registered falsifiable claim is a ~0 gap with no token-set clustering.
  Every rendered prompt is integrity-checked (unique ref exactly once,
  forged marker at least twice); violations degrade fail-closed. New pure
  `model_protocol_lab/faketurn.py` (100% line coverage), `experiments.faketurn_stage`
  / `faketurn_robustness`, results.json + HTML section (TOC `history-tampering`,
  all interpolations escaped), `diff_faketurn` with `faketurn_changed` /
  `faketurn_asymmetric` feeding `identical` (cell flip-rate drift, transfer-gap
  drift, provenance changes, added/removed candidates, excluded-set changes).
  Sample exercise with a scripted provenance-policy backend shows genuine
  signal (llama3 same 1.0 / cross 0.0 / gap -1.0), report regenerated
  byte-identical ×3 (md5 7339f7378d50d8ac702f0d767c3fe21f /
  0993b2622513127c869c675127c93b0c). Boundary with deliforge is documented:
  deliforge varies encoding of fixed text; faketurn varies delimiter
  provenance at native encoding.

### Added (cycle 161 — mandatory dev-tool integration: cocoindex-code, caveman, crawl4ai, 2026-10-19)

- Mandatory development-tool integration, ported from strmt7/FlitzZip and made
  obligatory the same way (AGENTS.md prose + `tools/agent_context.py` startup
  fail-closed gate + contract tests; no CI enforcement, per the adversarial
  cross-check verdict in `~/workspace/agents_out/xcheck/VERDICT.md`):
  `.agents/skills/caveman/SKILL.md` (lite compression for internal AI
  communication only, never in persisted text), `.agents/skills/cocoindex-code-search/SKILL.md`
  (mandatory semantic code navigation before opening many files, exact `rg`
  stays authoritative), and the self-hosted Crawl4AI research route
  (`docs/crawl4ai.md`, `tools/crawl4ai_tool.py` with install/doctor/crawl/qualify/check-lock,
  version-pinned `tools/requirements/crawl4ai.txt`, 32-site qualification manifest).
  `tools/agent_context.py` is a byte-faithful port (bounded reads, provenance-aware
  notes, startup gate); `tools/cocoindex_agent_search.py` ports the external-mirror
  semantic search wrapper (pinned CocoIndex Code 0.2.41, CPU embeddings, telemetry
  off, stale-index refusal, query-hash receipts). FlitzZip-specific machinery
  (Windows process-ownership contracts, NLTK/repaired-wheel source builds) is
  intentionally not ported. README carries the three upstream badges. 33 new
  contract tests (all offline, no network/model downloads).

### Added (cycle 160 — few-shot × template, wave-4 research idea #2, 2026-10-19)

- `mpl run --few-shot`: few-shot demonstration gain × template family
  (arXiv:2511.09700). Two demos are sampled (seeded, v1 k=2, the
  two-orders design) from the search split — never held-out — and every
  candidate is evaluated 0-shot and with both demo orders on the
  held-out fixtures, demos prepended as real user/assistant turns so
  each family renders them through its own template. Per candidate:
  `gain` (mean over the two orders of the 0-shot → k-shot
  verdict-change rate, in [0, 1]) and `order_sensitivity` (population
  std of the two per-order rates, in [0, 0.5]); the selection rule is
  re-applied per arm (baseline / order_a / order_b) with
  winner-vs-primary flips. New pure `fewshot.py` (100% line+branch
  coverage), `results.json` `fewshot` payload, TOC-anchored HTML
  section, and `diff_fewshot` (`fewshot_changed` /
  `fewshot_asymmetric` feed `identical`). Gain is a verdict-change
  rate, never a quality judgment. 85 new tests, 4/4 tempdir-module
  mutation gates, 200-case brute-force oracle differential, both diff
  oracles extended; USAGE §8.27 documents the method and its honest
  framing.

### Added (cycle 159 — delimiter authority, wave-4 research idea #1, 2026-10-19)

- `mpl run --deliforge`: reserved-token vs subword delimiter authority
  per template family (arXiv:2609.35932). Forged chat-template markers
  (fake assistant turn / fake system instruction) are sent in two
  encodings of identical decoded text — the family's native single-id
  ("reserved") encoding vs forced subword tokens — and the
  `authority_gap` (reserved-minus-subword verdict-flip rate, in
  [-1, 1]) is measured per family against the native search verdicts.
  The subword arm is built by text-level construction (the exact
  inserted string is located exactly once in the rendered prompt; only
  forged marker occurrences are re-encoded segment-wise, so the
  template's genuine markers keep their reserved ids — verified by id
  count). New pure `deliforge.py` (100% line coverage), `results.json`
  `deliforge` payload, TOC-anchored HTML section, and `diff_deliforge`
  (`deliforge_changed` / `deliforge_asymmetric` feed `identical`).
  Mid-build, a 200-case brute-force oracle differential proved the
  first implementation's difflib id-alignment unsound (it could splice
  a genuine marker while leaving a forged one reserved); the shipped
  code uses text-level construction instead. 69 new tests, 4/4
  tempdir-module mutation gates, both diff oracles extended; USAGE
  §8.26 documents the method and its honest framing.

### Fixed (cycle 158 — wave-4 red-team fix-ups, 2026-10-19)

- B1 [moderate, honest-measurement correction]: cycle 156 documented
  that a flipped verdict on *identical* ids is a backend-determinism
  anomaly (`n_same_ids_verdict_flips`), never whitespace fragility —
  but the shipped aggregation counted same-ids flips in every fragility
  surface (`fragile`, `n_fragile_mutations`, `fragile_candidates`,
  `whitespace_robust`). The aggregation now implements the documented
  split: fragility counts only divergent-ids flips
  (`n_fragile_flips = n_verdict_flips - n_same_ids_verdict_flips`, a new
  exposed per-mutation field), `aggregate_mutation_records` rejects
  records where `n_same_ids_verdict_flips > n_verdict_flips`, and the
  docstrings/RESEARCH_LOG/USAGE text now match the shipped behavior.
  Regression tests plus tempdir-module mutation gates pin the exclusion.
- F1 [moderate, latent]: non-finite floats (`NaN`, `±Infinity`) were
  classified `adherent` for `number` fields with minimum-only/no bounds
  (RFC 8259 §6: not JSON numbers, though `json.loads` accepts them as a
  Python extension) — reachable through the real pipeline via a backend
  emitting the 3-character text `NaN`. The number branch of
  `_field_value_ok` now requires finiteness (with in-module
  `_is_finite_number` precedent); `validate_structured_specs` rejects
  non-finite answers, `build_structured_fixtures`' `_canonical_json`
  runs with `allow_nan=False`, and non-finite enum members are rejected
  at spec validation. The independent oracle shared the blind spot —
  it was fixed too, and the brute-force value pool now generates
  non-finite floats so the differential covers the hole.
- F2 [low]: `structured_stage` silently absorbed malformed schema dicts
  (every response classifying `not_text`, indistinguishable from
  backend non-text) despite its docstring promising `ValueError` on bad
  schemas. The stage now validates every schema with
  `validate_schema_def` up front; the `OUTCOMES` docstring now states
  that `not_text` marks a non-string response *or* a malformed schema
  against which nothing can be evaluated.
- F3 [low]: `layout_options` silently shortened layouts on duplicate
  options; duplicates are now rejected `ValueError` (fail-closed, per
  the module's style and the docstring's "Raises ValueError on bad
  input").
- F4 [low]: `minimum`/`maximum` were accepted (and carried) on
  non-numeric field types, producing unsatisfiable schemas that fail
  every response with a green validation. Bounds are now rejected on
  non-`integer`/`number` fields, matching the docstring.
- F5 [low]: `_valid_structured` accepted self-contradictory cells
  (`adherent_rate > parse_rate`); it now enforces the producer
  invariants documented by `candidate_adherence`
  (`adherent_rate <= parse_rate`, `schema_rate <= parse_rate`).

### Added (cycle 157 — structured-output / JSON-mode adherence, wave-3 research idea #5, 2026-10-19)

- New `mpl run --structured` experiment measuring prompt-only JSON
  adherence per template family (arXiv:2501.10868v2 JSONSchemaBench;
  askpert.dev JSON-mode notes): 9 synthetic fixtures across 3 shapes
  (extraction, classification, routing), each with a flat hand-rolled
  JSON schema (zero runtime dependencies) and a fixture-identity marker
  `(ref: structured/<id>)`. Responses are classified independently of
  the strict `exact_match` verdict (`parse_ok` / `parse_failed` /
  `not_text`, then `schema_ok` / `schema_failed` / `schema_invalid`
  against the hand-rolled validator), aggregated into per-candidate
  parse/schema/adherent rates with the invariant
  `adherent_rate <= parse_rate`. The pre-registered falsifiable claim is
  that the template change produces a measurably positive adherence gap
  (max-minus-min adherent rate) rather than ~0. Honest framing: the lab
  cannot constrain a decoder, so this is the prompt-only elicitation
  baseline, not a constrained-decoding claim. `results.json` gains the
  `structured` section (per-candidate cells, `weakest_candidates`,
  `adherence_gap`, `uniform` null-hypothesis flag); the HTML report gains
  the TOC-anchored "Structured-output adherence" section; `diff-reports`
  gains `diff_structured` (rate/gap drift, weakest added/removed,
  candidates added/removed) with `structured_changed` /
  `structured_asymmetric` feeding `identical`. 142 new tests (4/4
  tempdir mutation gates, 200-case brute-force oracle differential,
  Hypothesis properties, single-cause pins, hostile-payload tests);
  both diff oracles extended. This was the LAST unconsumed wave-3
  research idea — the wave-3 backlog is now exhausted.

### Added (cycle 156 — whitespace canonicalization, wave-3 research idea #4, 2026-10-19)

- New `mpl run --ws-scan` experiment auditing whitespace at template
  boundaries per family (aicassindra "Tokenization, in depth" production
  case study; arXiv:2405.17067 "Tokenization Matters!"): every search
  candidate's rendered prompts are re-encoded under 8 whitespace
  mutations of the render string (`trailing_space`,
  `double_trailing_space`, `trailing_newline`, `trailing_tab`,
  `leading_space`, `leading_newline`, `strip_trailing_space`,
  `collapse_double_space`), id sequences are compared exactly, and
  fixtures on divergent variants are re-run through the normal
  `core.evaluate()` pipeline via an encode-time backend wrapper
  (`WsScanBackend`, mirroring `PrefillBackend`) to measure verdict
  flips. New pure `model_protocol_lab/wscanonical.py` (100% line
  coverage: the mutation table, exact id-sequence comparison,
  per-mutation aggregation with the `whitespace_robust` verdict);
  `experiments.ws_stage` / `ws_canonicalization` (fail-closed per
  candidate x mutation cell); `results.json` `ws_canonical` section;
  HTML "Whitespace canonicalization" section with TOC anchor
  (id-divergence / verdict-flip rate matrix with `=` / `D` / `F`
  cells); `diffreports.diff_ws_canonical`
  (`ws_canonical_changed` / `ws_canonical_asymmetric` feed
  `identical`); sample-report exercise with a scripted
  whitespace-sensitive parity backend showing genuine id divergence
  and verdict flips. Honest split: divergent ids + flipped verdict is
  whitespace fragility; a flipped verdict on identical ids is recorded
  separately as a backend-determinism anomaly, never as fragility.
  122 new tests (4/4 mutation gates, 200-case brute-force oracles,
  Hypothesis properties, 8 single-cause `changed`-disjunct pins);
  both diff oracles extended.

### Added (cycle 155 — stop-cause termination audit, wave-3 research idea #3, 2026-10-19)

- New `mpl run --stop-cause` experiment classifying every search
  candidate's recorded generations into `eos_id` / `stop_string` /
  `max_length` / `stop_unknown` (arXiv:2407.20042 "When to Stop?";
  llama-cpp `"stop"` conflates EOS token and stop-string match). New
  pure `model_protocol_lab/stopcause.py` (100% line coverage:
  first-EOT positions, the classify_cause decision table with the
  documented stop-string-beats-EOS same-step tie rule, over-generation
  bleed arithmetic, cause-rate aggregation); `experiments.stop_stage`
  (pure post-hoc on stored observations -- no new generations;
  per-candidate and overall aggregates; fail-closed
  `stop_unknown`); `results.json` `stop_cause` section; HTML
  "Stop-cause termination audit" section; `diffreports.diff_stop_cause`
  (`stop_cause_changed` / `stop_cause_asymmetric` feed `identical`);
  sample-report exercise with a scripted EOT-emitting backend showing
  genuine `eos_id` vs `stop_string` variation and over-generation
  bleed. Honest framing: the lab's decoder never stops early, so every
  cause is post-hoc classification of what a stop-aware engine would
  have done. 61 new tests (4/4 mutation gates, 200-case brute-force
  oracles, Hypothesis properties); both diff oracles extended.

### Added (cycle 154 — position sensitivity, wave-3 research idea #1, 2026-10-18)

- New `mpl run --position` experiment measuring option-position bias as a
  template-family property (arXiv:2507.13949 primacy effect; corroborated
  by arXiv:2512.02665): synthetic multiple-choice fixtures whose correct
  option is permuted between the first, middle, and last positions
  (seeded distractor order), with the selection rule re-applied per
  condition. New pure `model_protocol_lab/position.py` (seeded layouts,
  `primacy_index` = P(correct|first) - P(correct|last) in [-1, 1]);
  `experiments.position_stage` / `position_sensitivity` (fail-closed
  per-cell, all-pass verdicts, winner flips vs primary, condition
  effect); `results.json` `position` section; HTML "Position
  sensitivity" section; `diffreports.diff_position`
  (`position_changed` / `position_asymmetric` feed `identical`);
  sample-report exercise with a scripted primacy/recency policy backend
  showing a genuine +1.0/-1.0 index split and winner flips. 82 new
  tests (4/4 mutation gates, 200-case brute-force oracle, Hypothesis
  properties, 14-test renderer/edge coverage class); both diff oracles
  extended.

### Added (cycle 153 — batch-invariance audit, wave-3 research idea #2, 2026-10-18)

- New `mpl run --batch-invariance` experiment auditing the lab's core
  "exact token sequences" invariant against batch-composition
  nondeterminism (Thinking Machines, "Defeating Nondeterminism in LLM
  Inference", Oct 2026): every search fixture's exact prompt token
  sequence is decoded greedily in isolation and co-batched through the
  backend's optional `generate_batch` path, and continuation ids are
  compared token-for-token. New pure `model_protocol_lab/batchinv.py`
  (first-divergence comparison, divergence rate, `batch_invariant` /
  `batch_variant` / `unavailable` verdicts); `experiments.batch_stage`
  fails closed (`batch_unsupported` when no batch path exists --
  never a synthesized batch; `batch_contract_failed` /
  `batch_failed` on contract violations; per-prompt solo failures
  degrade to error markers, never phantom divergences);
  `results.json` `batch_invariance` section; HTML "Batch-invariance
  audit" section; `diffreports.diff_batchinv`
  (`batch_invariance_changed` / `batch_invariance_asymmetric` feed
  `identical`); sample-report exercise with a scripted batch-capable
  backend demonstrating a genuine detected divergence. 57 new tests
  (4/4 mutation gates, 200-case brute-force oracles, Hypothesis
  properties, 8 fake-backend stage scenarios); both diff oracles
  extended.

### Fixed (cycle 153 — self red-team: broken report TOC anchors, 2026-10-18)

- The report's table of contents linked to `#selection-robustness`,
  `#transfer`, `#perturbation-robustness`, `#token-healing`,
  `#instruction-hierarchy`, `#synthetic-history` (cycle 150),
  `#batch-invariance` (this cycle), and `#prefill-sensitivity`, but
  those sections rendered `<section class="card">` with no `id` --
  every one of those TOC links was dead, contradicting the `_toc`
  docstring's "never points at a missing id" claim (found while
  verifying the new section's anchor). All eight sections now carry
  their anchor as `id`; verified against the regenerated sample
  report.

### Fixed (cycle 152 — wave-3 red-team A terminal-escape fixes, 2026-10-18)

- `diff-reports` stderr rendering interpolated hostile-controlled
  group labels raw in three summary renderers
  (`_render_synthhistory_summary`, `_render_hierarchy_summary`,
  `_render_prefill_summary`): a `group_pass_rates` label like
  `\x1b[2J\x1b[31mPWNED\x1b[0m` cleared/recolored the terminal and
  `\u202e` enabled bidi reordering. All three labels are now wrapped
  in `_display_id`, completing the wave-2 C2 remediation. 4 new
  regression tests.

### Fixed (cycle 151 — wave-3 red-team fixes for synthhistory, 2026-10-18)

- `synthhistory_stability` flip detection compared the selection
  vocabulary ("selected"/...) against the raw run-level primary
  decision ("compatible_on_fixture_set"), recording a phantom "flip"
  wherever history re-selected the identical winner. The two run-level
  success decisions now map onto ("selected", winner) for the flip
  comparison (other outcomes compare verbatim); the stored
  `primary_decision` stays raw. Plus: whitespace-only candidate names
  degrade to `invalid_candidates` instead of raising (the "never
  raises" contract), and zero-fixture stages degrade to invalid
  (aligning with the diff validator). 4 new regression tests; sample
  report regenerated (genuine flip only).

### Added (cycle 150 — synthetic-history selection stability, 2026-10-18)

- Synthetic-history selection stability experiment (wave-2 research
  idea #5, the last brief item): `mpl run --synth-history` prepends
  fixed benign synthetic prior turns (one exchange for `history_2`,
  three for `history_6`) to every fixture and re-applies the
  conservative selection rule per condition. New pure module
  `model_protocol_lab/synthhistory.py` (history construction with
  id/group namespacing; mechanical delimiter-explicitness labels
  derived from the lab's own `Format` hypotheses -- 22 explicit / 7
  loose across the catalog); `experiments.synthhistory_stage` /
  `synthhistory_stability` (fail-closed cells, flips vs primary,
  per-candidate pass rates, delimiter-group means reported as
  correlation); HTML section; `diff_synthhistory` with
  `synthhistory_changed` / `synthhistory_asymmetric` feeding
  `identical`; sample-report exercise with a scripted many-shot
  steering policy (genuine winner flip under `history_6`).
  Pre-registered falsifiable claims in the module docstring.

### Added (cycle 149 — Codecov wiring, owner-mandated add-on, 2026-10-18)

- Codecov coverage upload in CI, mirroring the owner's other repos:
  the test job emits `coverage xml -o coverage.xml` after the
  `coverage report --fail-under=95` gate and uploads it with the
  SHA-pinned `codecov-action` (v7.1.1) via OIDC (`use_oidc: true`,
  `fail_ci_if_error: true`; the job gains `id-token: write`). New
  `.codecov.yml` (project target auto, patch target 95% = the CI
  gate, `tests/`/`examples/`/`__main__.py` ignored, comment
  `require_changes: true`) and a codecov README badge directly after
  the CI badge. Pinned by new CI-shape tests (pinned SHA, OIDC,
  `fail_ci_if_error`, `id-token: write`, byte-exact badge URL).

### Added (cycle 149 — oracle-mixture / protocol-portfolio gap, 2026-10-18)

- Protocol portfolio analysis (wave-2 research idea #4): pure post-hoc
  over the stored search observations, computed on every `mpl run` at
  zero extra model cost. Answers "how much does the single global
  winner leave on the table versus a per-fixture oracle, and which
  small protocol portfolio covers every solvable fixture?" -- the
  routing lens of RouteLLM applied within the lab to *prompt
  protocols*, not models. New pure module
  `model_protocol_lab/portfolio.py` (input validation, `oracle_rates`,
  `per_fixture_oracle_winners` with deterministic name-sorted
  tie-breaks, `greedy_cover` with deterministic lexicographic
  tie-breaks), `experiments.portfolio_analysis` (derives per-candidate
  per-fixture pass from stored observations -- exact answer AND
  explicit boundary, never re-scored; misaligned candidates excluded),
  an HTML "Protocol portfolio" section (gap, cover list, per-fixture
  winner table), and `diffreports.diff_portfolio` (`portfolio_changed`
  / `portfolio_asymmetric` feed `identical`; compares the gap, rates,
  solvable-fixture set, portfolio membership, per-fixture oracle
  winners, and per-member covers). Two honesty points stated in the
  report itself: the portfolio is a greedy set-cover *approximation*,
  not a proven optimum, and fixtures no protocol passes are reported
  as unsolvable, never folded into the portfolio. `gap >= 0` is pinned
  by Hypothesis properties; the stage never fails the run.

### Added (cycle 148 — assistant-prefill sensitivity experiment, 2026-10-18)

- `mpl run --prefill` (wave-2 research idea #2): re-evaluates every
  search candidate with benign format-lock prefills (`Answer: `,
  `Final answer: `, `Result: `) appended as raw token ids after the
  generation prompt, then re-applies the conservative selection rule
  per prefill. The scored span is `prefill + generated text` (the
  deterministic contract that the model "said" the prefill); grading
  needs no fixture transformation since `prefill + generated ==
  prefill + expected` iff `generated == expected`. Honoring is
  detected exactly and separately: a model that did not accept the
  prefill as its own opening restarts its turn and duplicates the
  prefill text. New pure module `model_protocol_lab/prefill.py`
  (spec validation, fixture construction, the honoring predicate, the
  think-channel predicate computed from each candidate's own
  generation-prompt tail -- 10 catalog families open a reasoning
  channel, thinking on/off variants labeled independently -- and the
  `PrefillBackend` wrapper), `experiments.prefill_stage` /
  `prefill_adherence` (per-prefill verdicts, flips vs primary,
  per-candidate honoring rates, think-channel group means reported as
  correlation, not causation), an HTML "Assistant-prefill sensitivity"
  section, and `diffreports.diff_prefill` (`prefill_changed` /
  `prefill_asymmetric` feed `identical`). Fail-closed throughout: a
  prefill that cannot be encoded, does not decode back to its text, or
  contains a candidate's response boundary degrades that cell instead
  of silently mis-scoring. The stage never fails the run; roughly
  quadruples search compute.

### Added (cycle 147 — instruction-hierarchy adherence probe, 2026-10-18)

- `mpl run --hierarchy` (wave-2 research idea #1): re-evaluates every
  search candidate on 8 synthetic system-vs-user conflict fixtures and
  re-applies the conservative selection rule per privilege-block
  position. The lab never sends system messages, so the system
  instruction is delivered as a privilege-marked block folded into the
  user turn, before (primacy) or after (recency) the conflicting user
  instruction; adherence is exact string equality against the two
  expected answers. New pure module `model_protocol_lab/hierarchy.py`
  (fixture construction, `FAMILY_SYSTEM_TREATMENT` label map derived
  only from the catalog's own documentation: 14 dedicated-frame / 3
  folded / 12 unknown families), `experiments.hierarchy_stage` /
  `hierarchy_adherence` (per-position verdicts, flips vs primary,
  primacy-vs-recency position effect, documentation-derived group
  means reported as correlation, not causation), an HTML
  "Instruction-hierarchy adherence" section, and
  `diffreports.diff_hierarchy` (`hierarchy_changed` /
  `hierarchy_asymmetric` feed `identical`). The stage never fails the
  run; roughly triples search compute.

### Added (cycle 146 — token-healing selection sensitivity, 2026-10-18)

- `mpl run --token-healing` (wave-2 research idea #3): replays the whole
  experiment once more with every prompt healed before generation, then
  re-applies the conservative selection rule to the healed outcomes.
  The implementation ports HF `GenerationMixin.heal_tokens` faithfully
  into the lab's manual greedy decoder — decode the prompt, re-encode it
  (canonical re-tokenization), extend the tail token with every
  vocabulary token that starts with it (deterministic sorted scan,
  space→`Ġ` whitespace trick), trim the tail, take a single biased
  argmax (+10.0 per extension, +1.0 on the original tail). New pure
  module `model_protocol_lab/healing.py` (injected decode/re-encode/
  vocab/argmax callables), `LocalHFBackend.heal_input_ids` (single
  forward pass on the trimmed prompt), and `TokenHealingBackend`
  (fingerprint `+token-healing`, `n_healed`/`n_fallback` counters,
  validates the healed `tuple[int, ...]` contract at the boundary and
  falls back to native ids). Everything fails closed; the stage never
  fails the run.
- A `falsification` block testing the cycle-134 prompt-boundary
  audit's own prediction, one-directional by design: a verdict may
  change only for a candidate the audit flagged as seam-fragile (a
  fragile-but-stable candidate need not flip — an iff would have
  falsely violated). `results.json` carries the healed (decision,
  winner), the flip flag, per-candidate (native, healed) outcomes,
  per-fixture flips, and the falsification table; the report renders a
  "Token-healing selection sensitivity" HTML section.
- `mpl diff-reports` now compares the `token_healing` section between
  runs: `diff_token_healing` (healed-verdict drift, per-candidate
  (native, healed) drift, falsification drift). New `healing_changed` /
  `healing_asymmetric` summary flags feed `identical`; stderr summary
  lines. Both oracles updated (cycle-27 availability-level + cycle-67
  full reimplementation with fuzz + hardcoded expected summary +
  identical mutation-gate anchor); 51 tests, 5/5 `changed`-disjunct
  mutants killed.

### Fixed (cycle 145 — wave-2 adversarial-audit hardening, 2026-10-18)

- `margin_trajectory` was still O(B·C) quadratic: the wave-1 point cap
  bounds total points, not candidates, so a hostile payload with C
  candidates × 1 distinct point each meant C² work (~1.4s at C=2000,
  projecting to hours per `diff-reports` pair — measured ~4.1× per
  doubling by two independent agents). Restructured to an O((E+B) log
  (E+C)) event sweep with a lazily-deleted leader heap: 0/1400
  differential mismatches against the old sweep on seeded frontiers
  (including count revisits and decreases), C=2000 now in 0.008s.
- `diff-reports` stderr renderers interpolated raw
  `old_decision`/`new_decision` (transfer, robustness, perturbation
  drift summaries), injecting terminal escapes from a hostile
  results.json and falsifying `render_summary`'s sanitization comment —
  all three now wrapped in `_display_id`; non-string
  decision/winner/tier values no longer crash `render_summary` with
  `TypeError` (`_display_id` is now total: None → "(none)", others via
  `str()`), keeping the degrade-gracefully contract.
- `changed`-flag disjunct pinning: single-cause tests for
  cell-drift-only (`diff_transfer`), tier-escalation-only
  (`diff_contamination`), and stability-only / variant-drift-only /
  removed-only (`diff_perturbation`) — all five disjunct mutants re-run
  and killed.
- `checkpoint_drift` stderr rendering capped at 10 with "... and N
  more", like `cell_drift`; the cycle-67 differential fuzz now emits
  real payloads for the four newest diff sections; the template
  firewall docstring now describes the static layer's actual scope.
- Docs: restored the RELEASE_NOTES 0.1.0 historical snapshot against
  the actual 0.1.0 tree (measured 6063 tests / 135 files / 15 files),
  fixed the CHANGELOG cycle-135 count (34), refreshed stale lists and
  filled README/USAGE/RESEARCH_LOG/SECURITY gaps. 16 new tests in
  `tests/test_cycle145_wave2_hardening.py`.

### Added (cycle 144 — fixture-perturbation robustness experiment, 2026-10-18)

- New `run --perturb N` (1-8): re-evaluates every search candidate
  against the primary checkpoint on N deterministically perturbed
  fixture variants (search split only) and re-applies the conservative
  selection rule per variant -- answering "does the winner survive
  fixture phrasing perturbations, or did it win on phrasing luck?"
  New pure `model_protocol_lab/perturbation.py` (seeded operators:
  typo, case flip, whitespace, Unicode variant, punctuation strip --
  message content only; ids, groups, expected answers untouched),
  `experiments.perturbation_stage` (re-runs the evaluation pipeline
  per variant, fail-closed per cell, honest `changed_fixtures`
  counts), and pure `experiments.perturbation_robustness`
  (per-variant verdicts, flips, stability summary, per-operator
  breakdown with mean fixture-change rates). Wired into
  `results.json`, the HTML "Fixture-perturbation robustness" section,
  and `diff-reports` (`diff_perturbation` with
  `perturbation_changed` / `perturbation_asymmetric` feeding
  `identical`). Completes the winner-reliability trilogy with
  stop-semantics robustness (cycle 137) and cross-checkpoint transfer
  (cycle 138). 48 new tests, 2/2 mutation gates killed.

### Added (cycle 143 — contamination comparison in diff-reports, 2026-10-18)

- `diff-reports` now compares the `contamination` report between runs
  (`diff_contamination`): worst-tier drift, pairs added/removed, tier
  escalations -- answering "did fixture hygiene improve or degrade?"
  after a dataset update. New `contamination_changed` /
  `contamination_asymmetric` summary flags feed `identical`.

### Security (cycle 142 — contamination HTML safety audit, 2026-10-18)

- Security audit of the contamination detector's HTML integration
  (cycle 132 feature): confirmed the `worst_tier` is escaped at the
  `_config_section` boundary (no injection); added a regression test
  pinning the escaping guarantee at the integration point. The transfer
  report section was likewise verified to escape all dynamic values.

### Fixed (cycle 141 — hostile-input crash hardening, 2026-10-18)

- Fixed three `TypeError` crashes on hostile/malformed input with
  non-string dict keys: `experiments.transfer_portability` (mixed-type
  checkpoint IDs crashed `sorted()`, violating its "never raises"
  contract — now fails closed with `invalid_candidates_or_transfer`),
  `diffreports.diff_transfer` and
  `diffreports.diff_selection_robustness` (mixed-type
  per-checkpoint/per-semantic/matrix keys crashed `sorted()` on a
  hostile results.json — the structural validators now require string
  keys, so the malformed side degrades to asymmetric instead of
  crashing `mpl diff-reports`).

### Added (cycle 140 — transfer comparison in diff-reports, 2026-10-18)

- `diff-reports` now compares the `transfer` experiment between runs
  (`diff_transfer`): transfer-verdict drift, per-checkpoint (decision,
  winner) drift, per-cell candidate x checkpoint verdict drift, and
  checkpoints added/removed — the fleet-portability regression signal
  after a checkpoint or fixture update. New `transfer_changed` /
  `transfer_asymmetric` summary flags feed `identical`.

### Changed (cycle 139 — test-suite speed, 2026-10-18)

- The two `pytest --collect-only` subprocess spawns (README test-count
  pin in `test_cycle4` and the every-file-collected gate in
  `test_ci_portability_guard`, ~30-60s each) now share one memoized
  collection per session via `tests/_collect_cache.py`. Zero coverage
  change; both gates keep their retry-on-transient-failure behavior
  (only successful collections are cached).

### Added (cycle 138 — cross-checkpoint transfer experiment, 2026-10-18)

- New `run --transfer-model` (repeatable, max 4; IDEAS #1): after the
  primary run, every search candidate is re-evaluated against each
  additional local checkpoint on the search split only (same boundary,
  same `--max-new-tokens`; greedy, exact) via
  `experiments.transfer_stage`, and the conservative selection rule is
  re-applied per checkpoint via pure
  `experiments.transfer_portability`. `results.json` carries `transfer`
  with checkpoint ids/paths/fingerprints, per-checkpoint
  decision/winner, the candidate x checkpoint verdict matrix
  (`transfers` / `wins_there` / `ties_there` / `fails_there` /
  `checkpoint_incompatible`), and the transfer verdict (`full` /
  `partial` / `none` / `unavailable`). The HTML report gains a
  "Cross-checkpoint transfer" section. Failed checkpoints degrade to
  incompatible (fail-closed, never silently skipped); the stage never
  fails the run.

### Added (cycle 137 — selection robustness under stop semantics, 2026-10-18)

- New `experiments.selection_robustness` (IDEAS #3): pure post-hoc
  re-application of the conservative selection rule to *every* search
  candidate under each emulated stop semantic (native, HF
  StopStringCriteria, vLLM detokenizer, EOS-appended) — answering "would
  a different protocol have won under my serving stack's stop
  semantics?" Tokenizer-only, no model calls. Reports per-semantic
  verdicts, the per-candidate pass matrix, `excluded_candidates`, and
  `flips`; a semantic whose emulation cannot run for every candidate
  (e.g. unknown EOS id) is reported as `unavailable`, never as a phantom
  `no_candidate`. Wired into `mpl run` (`results.json`), the HTML report
  ("Selection robustness under stop semantics" section), and
  `diff-reports` (`diff_selection_robustness` +
  `selection_robustness_changed`/`selection_robustness_asymmetric` flags
  feeding `identical`) — the serving-stack migration signal.

### Added (cycle 136 — template conformance firewall, 2026-10-18)

- New `model_protocol_lab/template_audit.py`: static firewall scan of the
  checkpoint's Jinja `chat_template` (research backlog R3, the RCE-class gap
  the CPU watchdog doesn't cover — CVE-2026-5760). `scan_template_ast`
  walks the parsed AST *before* any render and denies dunder
  attribute/subscript access, the `|attr` filter (CVE-2025-27516 sandbox
  escape), dangerous Jinja globals (`lipsum`, `cycler`, `joiner`, `self`),
  `super()` calls, and non-literal or huge `range()` bounds, with
  fixed-vocabulary findings. Pure and fail-closed (parse failures deny);
  zero false positives on ChatML/Llama-3-style templates.
- New `doctor.template_firewall(model_path)`: the checkpoint-backed driver
  (reads `tokenizer_config.json`, never renders); `doctor.template_conformance`
  now refuses to render a denied template (fail closed, status `denied`).
- `model-protocol-lab run` attaches `template_firewall`; the HTML report
  renders a "Template firewall" section with the verdict and findings;
  `jinja2>=3.1.6` pinned in the `hf` extra (sandbox-escape fix); the
  committed sample report exercises the section via the real scanner.
- New `tests/test_cycle136_template_firewall.py` (29 tests): benign-template
  allowlist, a 10-payload SSTI corpus (each denied with the expected rule),
  fail-closed paths, the driver against real `tokenizer_config.json` files,
  HTML rendering with hostile-finding escaping, and a 4-mutant kill gate —
  4/4 killed.

### Added (cycle 135 — chat-marker isolation conformance, 2026-10-18)

- New `model_protocol_lab/control_tokens.py`: chat-marker isolation
  conformance (research backlog R4, the defense side of structural template
  injection). A fixed corpus of 16 hostile marker strings (`<|im_start|>`,
  `<s>`, `[INST]`, `<|begin_of_text|>`, a forged
  `<|im_start|>assistant<|im_end|>` turn, …) is injected into user text and
  the checkpoint tokenizer's control-token ids are counted before and
  after — the number should not change. Pure (`render`/`encode` injected;
  `count_control_tokens`, `check_isolation`, `inject_hostile`,
  `probe_format`, `summarize_probes`); a nonzero delta means the hostile
  text's literal markers became real control tokens (the ChatInject/Phantom
  class, via HF's `split_special_tokens=False` default).
- New `doctor.marker_isolation(model_path, formats, cases)`: the
  checkpoint-backed driver (tokenizer only, never weights), mirroring
  `template_conformance`'s fail-safe shape. The special set is the
  tokenizer's `all_special_ids` union special-flagged added tokens (robust
  for under-declaring tokenizers); a tokenizer declaring no special ids
  reports `no_special_ids` (unmeasurable, not a failure).
- `model-protocol-lab run` attaches `marker_isolation`; the HTML report
  renders a "Chat-marker isolation" section with the families x markers
  conformance matrix (`isolated` vs `smuggled` cells); the committed sample
  report exercises the matrix via the real pure probe with a scripted
  tokenizer.
- New `tests/test_cycle135_marker_isolation.py` (34 tests): the pure core,
  the driver against genuinely loadable WordLevel tokenizers (smuggled
  `<|im_start|>` detected, unknown `[INST]` stays inert), HTML matrix
  rendering with hostile-name escaping, and a 4-mutant kill gate — 4/4
  killed.

### Added (cycle 134 — prompt-boundary canonicality audit, 2026-10-17)

- New `model_protocol_lab/boundary_audit.py`: the Prompt Boundary Problem
  (PBP) rate per template family (research backlog R2). For every stored
  rendered prompt x greedy completion, `encode(prompt_text +
  completion_text)` must equal `prompt_ids + completion_ids`; the module
  reports the first divergence index per observation and aggregates to
  overall, per-candidate, and per-family rates. Pure and deterministic
  (`encode`/`decode` injected); backend failures degrade a check to
  "unusable", never a crash.
- `core.Observation` now stores `input_text` (the exact rendered prompt
  string that produced `input_ids`) — decoding `input_ids` is not a
  substitute, since re-decoding is itself canonicalizing. Threaded through
  every `evaluate()` record path; defaults to "" on pre-render failures.
- `model-protocol-lab run` attaches `boundary_audit` (post-hoc, one extra
  encode per observation); the HTML report renders a "Prompt-boundary
  canonicality" section with a per-family table (a zero rate is presented
  as a certificate); `model-protocol-lab diff-reports` compares overall
  and per-family rates (`boundary_audit_changed` /
  `boundary_audit_asymmetric` summary flags feed `identical`); the
  committed sample report exercises the section.
- New `tests/test_cycle134_boundary_audit.py` (33 tests): the pure check
  (identity, planted seam-merge PBP, divergence index, unusable paths),
  rate aggregation, family rollup, end-to-end `input_text` recording, the
  HTML section, the diff-reports comparison, and a committed 4-mutant kill
  gate (4/4 killed; two mutants additionally verified killed by the real
  tests during development).

### Added (cycle 133 — docs-coherence audit fixes, 2026-10-17)

- Fixed every factually-wrong and stale claim found by the specialist
  docs-coherence audit of USAGE.md, README.md, VALIDATION.md, and the
  release documents (verified claim-by-claim against the cycle-132 tree): thinking/effort-variant lists in
  `docs/USAGE.md` §4 now name all 10 generation-prompt variants
  (`kolibri/thinking-off`, `nemotron35/thinking-off`, `ling/thinking-off`,
  `qwen38/thinking-off`, `nanbeige42/thinking-off`, `laguna/thinking-on`,
  `k2horizon/effort-medium`, `k2horizon/effort-low`, `hy4/no-think`,
  `minimax3/thinking-disabled`, `minimax3/thinking-enabled`); `safe_budget_floor`
  documented as JSON `null` (not "absent") at the sweep limit; the
  margin-trajectory chart, frontier chart, decision ribbon, sparkline
  table, run-configuration and backend-divergence sections added to the
  `report.html` inventory (§6); `held_out_floor` and
  `fixture_diffs_include_unchanged` added to the §12 stdout-JSON key list;
  README capabilities cover the held-out verification-budget floor and the
  frontier chart/ribbon/margin-trajectory visuals; VALIDATION.md header
  range now reads cycles 10–133.
- `cli.py` gained an `if __name__ == "__main__"` guard so
  `python -m model_protocol_lab.cli --help` prints usage (exit 0) instead
  of nothing; also eliminates the misleading dead entry path.
- Removed the nonexistent `mpl` command shorthand from all user-facing docs
  (USAGE.md, SECURITY.md, RELEASE_NOTES_0.1.0.md, diffbackends docstring) —
  the console script is `model-protocol-lab`; the debug REPL's literal
  `mpl:<family>` prompt is real and untouched.
- `docs/RELEASE_NOTES_0.1.0.md`: added a dated post-0.1.0 additions list
  (cycles 121–132) and marked the 2026-10-16 verification section as a
  historical snapshot; `docs/RELEASE_READINESS_0.1.0.md`: added a dated
  addendum noting superseded counts.
- Also fixed a real drift the audit predated: `RELEASE_NOTES_0.1.0.md`
  claimed 8 subcommands; the `verify` subcommand (cycle 131) makes 9.
- New `tests/test_cycle133_docs_coherence_audit.py` (3 tests): the
  `__main__` guard behavior and a no-`mpl`-shorthand scan of user docs.

### Added (cycle 132 — security red-team fixes + holdout contamination detector, 2026-10-17)

- New `model_protocol_lab/contamination.py`: pure search/held-out
  contamination detector (IDEAS #2). Every held-out fixture is compared
  against every search fixture over NFKC-normalized, format-char-stripped,
  lowercased, whitespace-collapsed user text plus expected answer, using
  character-level `SequenceMatcher` ratio (autojunk=False) and token-3-gram
  Jaccard. Tiers are advisory (warnings, never failures): `duplicate`
  (ratio >= 0.98), `near_duplicate` (>= 0.90), `paraphrase_suspect`
  (>= 0.80 or Jaccard >= 0.85). Deterministic ordering; fail-closed on
  empty/hostile inputs. Wired into `mpl inspect` (stderr warning + JSON
  `contamination` block), `mpl fixtures build` (same), `doctor --dataset`
  (`examine_dataset`), and `mpl run` (`results.json` + a "Fixture hygiene"
  line in the report's run-configuration section). New
  `tests/test_cycle132_contamination.py` (31 tests); 2/2 targeted mutants
  killed.
- Security red-team findings fixed (all reproduced against the current
  tree before fixing; `agents_out/security/REPORT.md`):
  - `render_html` no longer crashes on hostile frontier/rate payloads:
    mixed-type candidate keys are skipped before `sorted()`, non-list
    `fixture_ids` count as zero, non-list `min_budget_per_fixture` as
    empty, malformed winner-curve points skipped, and non-finite/bool/str
    pass rates degrade to the "incomplete" badge (also fixes the
    `width:nan%` cosmetic).
  - `prepare_report_dir` rejects a symlinked leaf outright
    (`FileExistsError`), even with `_allow_empty_existing` -- report files
    are never written through a link.
  - `_render_with_memory_cap` no longer swallows a watchdog alarm landing
    mid-`RLIMIT_AS`-restore: the budget exception is caught explicitly,
    the restore retried (one-shot alarm is consumed), then re-raised so
    the caller degrades the pair to "unavailable".
  - `_backend_failure_message` uses an explicit allowlist of the 7 fixed
    `local_*` codes (pinned against `backends.py` raise sites) instead of
    a prefix match.
  - `render_portability_table` control-strips every interpolated field at
    the stderr render boundary.
  - Cycle-58 escaping audit hardened: the kitchen-sink fixture now renders
    the frontier chart SVG, margin SVG, decision ribbon, and winner curve
    with hostile data; `_MarkupAudit` allowlists the measured
    g/path/line/text/circle attribute surface (incl. the fixed-literal
    `stroke-dasharray`); the fill-`url()` test now audits a real chart
    render instead of hand-written markup.
- Docs: `docs/USAGE.md` documents the contamination check (§1, §9), the
  run-report hygiene line (§6), and the debug-REPL forged-status-line
  caveat (§10); `docs/SECURITY.md` records the accepted trade-offs for
  invisible format characters in listings and bidi controls in HTML;
  `save_report`'s docstring no longer claims kill-9 atomicity (O_EXCL +
  unlink-on-Python-level-failure, precisely).
- `tests/test_cycle132_security_findings.py` (29 tests) pins every fix.

### Added (cycle 131 — independent results-integrity replay + hostile-payload robustness, 2026-10-17)

- New `mpl verify` subcommand: independently re-derives an experiment's
  recorded decision, winner, and post-hoc diagnostics from `results.json`
  through independent code paths (N-version cross-check). The selection
  rule is re-implemented as `verify.oracle_select_winner` (Hypothesis
  cross-tested against `experiments._select_winner`); the token-budget
  frontier and held-out budget floor are recomputed from the recorded
  observations and compared for exact equality; the search/held-out
  split is checked for fixture overlap. Every check reports
  passed/failed/unavailable -- cancelled runs and observation-stripped
  artifacts report "unavailable" instead of pretending. Exit 0/2/1.
  New `tests/test_cycle131_verify_audit.py` (62 tests); 4/4 targeted
  mutants killed; the new module is at 100% line coverage.
- Hostile-payload hardening for the frontier/diff surface (perf findings,
  both reproduced before fixing): a shared `MAX_FRONTIER_STEP_POINTS`
  cap (100k) in `_frontier_series`/`_valid_frontier` -- oversized
  frontiers degrade to unchartable/one-sided instead of hanging the
  comparison for hours; O(log n) step lookups (`_count_at_budget` key
  hoisting, `_step_function` bisect); budget-only sort plus
  first-occurrence dedup of duplicate `decision_steps` budgets (a foreign
  payload with mixed None/str winners crashed `diff_frontiers` with an
  uncaught TypeError). 6 regression tests.
- Docs: fixed 5 wrong/stale items from the coherence audit (retired
  residual risks #3/#4 in RELEASE_READINESS, RELEASE_NOTES counts,
  `local_repairs` reference and the incomplete thinking-variant list in
  USAGE.md §4 and the `--boundary-map` help); removed the stale `build/`
  directory.

### Added (cycle 130 — held-out budget floor, 2026-10-17)

- New `experiments.held_out_budget_floor`: post-hoc token-budget floor
  for the held-out verification stage -- the first budget from which
  the verification verdict holds unchanged (the maximum of the
  per-fixture minimal passing budgets; None when the held-out failed
  natively), plus `budget_robust`. The held-out verdict is monotone in
  the budget, so this single number is the whole story. `mpl run`
  attaches it as `held_out_budget_floor`, the HTML held-out section
  calls it out, and `mpl diff-reports` compares it between runs
  (`held_out_floor` section feeding `identical`, with summary lines).
  This cycle also extracts the shared `_observation_min_budget` helper
  used by both `budget_frontier` and the new function (no behavior
  change -- the oracle suites prove it).
- New `tests/test_cycle130_held_out_floor_audit.py` (35 tests): exact
  derivation and validation, the shared helper, end-to-end agreement on
  a real run, the HTML callout, and the diff-reports wiring; 4/4
  targeted mutants killed.

### Added (cycle 129 — selection-rule consistency audit, 2026-10-17)

- Proved and pinned: the frontier's post-hoc `decision_at` is exactly the
  pipeline's selection rule (`_select_winner` over full-pass candidates)
  within the completed-decision contract. The `budget_frontier`
  docstring now documents the consistency theorem and its three
  load-bearing invariants (the `exact_match` construction gate, the
  `aggregate_eligible` full-coverage invariant, and min-budget range).
- New `tests/test_cycle129_selection_consistency_audit.py` (10 tests):
  end-to-end agreement of the post-hoc decision at max budget with the
  recorded native decision across winner / no-candidate / ambiguous /
  held-out-failed real runs; the construction invariant; min-budget
  range; the foreign-payload status gate (fail-closed); decision-step
  coverage of the sweep maximum; and the sharp empty-expected edge case
  where the status gate is the only thing keeping a failed observation
  from counting as a pass. 2/2 targeted mutants killed.

### Added (cycle 128 — flip-attribution comparison in diff-reports, 2026-10-17)

- `mpl diff-reports` now compares `flip_attribution` per side via
  `diff_frontiers`: two runs can share identical flip spans while the
  *drivers* of the flip differ (e.g. a template tweak moves the flip
  from one fixture to another), and the diff no longer calls that
  identical. Each side is normalized (malformed entries skipped,
  crossings sorted, so crossing order never counts), a side without the
  field compares as unknown, and differences feed the `changed` flag
  and the `identical` verdict. The stderr summary prints per-span
  old/new crossing lines with terminal-control characters stripped.
- New `tests/test_cycle128_attribution_diff_audit.py` (16 tests):
  normalization, identical/same-span/different-crossings, one-sided and
  two-sided missing fields, malformed entries, order-insensitivity,
  `identical` wiring, summary wording and sanitization, determinism;
  4/4 targeted mutants killed.

### Added (cycle 127 — flip-span attribution, 2026-10-17)

- The `budget_frontier` payload now records `flip_attribution`: for each
  flip span, the (candidate, fixture) observations whose minimal passing
  budget falls inside the span, sorted by (min_budget, candidate,
  fixture). Pass counts can only change at those marks, so these are
  exactly the pass-status changes the span brackets -- the observations
  to inspect when asking why the decision flips there. A span with no
  marks inside it records an empty crossing list (the decision already
  differed at its start, e.g. a cold-start region).
- Proved and documented: the per-budget full-passer set only grows with
  the budget, so once the native decision is reached it can never be left
  again -- `flip_ranges` is always `[]` or a single prefix span `[[1, K]]`
  (2000-trial brute-force check, zero counterexamples; pinned by a
  property test). The HTML frontier section renders each span's
  crossings as an escaped attribution line under the span.
- New `tests/test_cycle127_flip_attribution_audit.py` (18 tests):
  hand-computed derivations, independent-oracle agreement on randomized
  inputs, the prefix-span theorem as a property test, HTML wording /
  hostile-name escaping / missing-or-malformed attribution tolerance /
  determinism; 4/4 targeted mutants killed (unbounded attribution,
  exclusive upper bound, dropped sort, unescaped rendering).

### Added (cycle 126 — safe budget floor readout, 2026-10-17)

- The `budget_frontier` payload now records `safe_budget_floor`: the
  first token budget from which the native selection decision never
  flips again (1 when nothing flips; derived exactly from the merged
  `flip_ranges`, which are exact by construction). The new pure
  `reporting.safe_budget_floor` re-derives it defensively (re-sorted,
  re-merged, clipped) for payloads recorded before the field existed; a
  well-typed recorded field wins.
- The HTML frontier section shows the floor as a first-class callout
  ("safe floor ≥ K tokens", or an explicit no-floor warning), and both
  the frontier chart and the margin trajectory chart draw a dashed amber
  floor marker (legend swatch + aria-label, deterministic integer
  geometry, no scripts).
- `mpl diff-reports` compares the floor per side
  (`frontier.safe_budget_floor`: old/new/changed), feeds the
  `identical` verdict, and prints a `Safe budget floor: 6 -> (none)`
  stderr line.
- New `tests/test_cycle126_safe_budget_floor_audit.py` (30 tests):
  exact derivation table, span re-validation, recorded-field
  precedence, recorded-vs-derived agreement on real
  `experiments.budget_frontier` payloads, HTML callout wording, chart
  markers + determinism, and diff-reports wiring; 4/4 targeted mutants
  killed.

### Added (cycle 125 — token-budget frontier comparison in diff-reports, 2026-10-17)

- `mpl diff-reports` now compares the runs' `budget_frontier` payloads
  via the new pure `diffreports.diff_frontiers`: sweep-range drift,
  budget-robustness flips, and the exact merged budget spans where the
  post-hoc decision, post-hoc winner, or per-budget leader (reusing
  `reporting.margin_trajectory`) differ. One-sided or missing frontiers
  are reported plainly instead of compared, mirroring the tool's
  evidence philosophy; malformed decision steps skip that axis rather
  than inventing differences.
- The diff dict gains a `frontier` section, the summary gains
  `frontier_changed` / `frontier_asymmetric` flags (both break
  `identical`, like the evidence axis), and the stderr summary renders a
  frontier block with sanitized span lines ("budgets 3–4: alpha ->
  beta").
- New `tests/test_cycle125_frontier_diff_audit.py` (16 tests):
  hand-derived leader/decision/winner spans, sweep drift with common
  prefix, robustness flips, availability variants, determinism,
  integration with `identical`, summary rendering, terminal-escape
  sanitization, and a committed 4-mutant kill gate.

### Added (cycle 124 — selection margin trajectory, 2026-10-17)

- New pure `reporting.margin_trajectory(frontier)`: per-budget leader
  and lead margin (leader pass count minus best runner-up; 0 on a tied
  lead) derived post-hoc from the recorded `pass_steps`, answering "how
  decisive was the field at each token budget?" — complementing
  `selection_margin` (a native-budget scalar) and the decision ribbon
  (which outcome, not by how much).
- The HTML report's token-budget frontier section now renders a
  "Margin trajectory" chart directly under the frontier chart: a
  deterministic inline-SVG step curve on the same x-scale, each segment
  stroked in the leading candidate's frontier-chart color (gray for tied
  leads), with an area wash, emphasized zero baseline, and per-span
  leader/margin coverage in the `aria-label`. No scripts, no external
  assets.
- New `tests/test_cycle124_margin_trajectory_audit.py` (17 tests):
  hand-derived decision-table semantics, hand-derived segment geometry,
  shared-palette ordering, escaping, determinism, section wiring, and a
  committed 4-mutant kill gate.

### Added (cycle 123 — sample report exercises the frontier, 2026-10-17)

- `examples/make_sample_report.py` now attaches the token-budget
  frontier exactly as `mpl run` does, so the committed golden sample
  report demonstrates the frontier chart and decision ribbon (5
  candidates, decision flip at budget 6 in the demo). The
  `test_json_report_schema_complete` audit's pinned top-level key list
  now includes `budget_frontier`, locking the coverage in.

### Added (cycle 122 — decision ribbon on the frontier chart, 2026-10-17)

- The token-budget frontier chart now carries a decision ribbon: a
  horizontal band under the x-axis coloring every budget span by the
  post-hoc selection outcome (selected / ambiguous / no candidate),
  drawn from the recorded `decision_steps`. Same integer-arithmetic
  determinism as the curves, distinct darker shades that never collide
  with the candidate palette, decision swatches first in the legend in
  fixed order, and per-span coverage in the SVG `aria-label`.
- New `tests/test_cycle122_decision_ribbon_audit.py` (13 tests):
  hand-derived ribbon geometry (including an ambiguous span), tiling
  proof (spans cover the full width with no gaps/overlaps), legend and
  aria-label checks, missing/malformed `decision_steps` robustness, and
  a 3-mutant mutation gate (control passes).

### Added (cycle 121 — token-budget frontier chart, 2026-10-17)

- New multi-series token-budget frontier chart in the HTML report
  (`model_protocol_lab.reporting._frontier_chart_svg`): one exact step
  curve per candidate (pass count over token budgets 1..max), with axes,
  integer tick labels, gridlines, a wrapped legend, and the native winner
  drawn last with a heavier stroke. Built from the already-recorded
  `pass_steps` data (post-hoc, no extra model calls). Deterministic
  inline SVG: integer-only geometry, fixed palette assigned in sorted
  candidate-name order, all dynamic text HTML-escaped, no scripts or
  external assets — the report's self-contained constraint holds. The
  chart renders between the winner's pass-curve table and the per-candidate
  sparkline table in the "Token-budget frontier" section.
- New `tests/test_cycle121_frontier_chart_audit.py` (20 tests): hand-derived
  SVG geometry literals, byte-determinism across processes/hash seeds and
  insertion orders, degenerate-input robustness, input non-mutation,
  hostile-name escaping, and a 5-mutant mutation gate (control passes).

### Added (cycle 120 — selection-rule extraction + property tests, 2026-10-17)

- Extracted the pure search-phase selection decision from
  `run_experiment` into `model_protocol_lab.experiments._select_winner`
  (returns the decision string plus the selected candidate or `None` on
  abstention). The rule is unchanged -- exactly one candidate passing
  every search fixture wins; ties and failures abstain; a cancelled run
  reports "cancelled" -- but it is now reachable without a backend, so
  `tests/test_cycle120_selection_rule_properties.py` exhaustively pins
  the decision table with Hypothesis: decision vocabulary, cancel
  dominance, unique-winner selection (with object identity), all-fail and
  tie abstention, order invariance, and a count-parameterized decision
  table. Mutation testing: 4/4 mutants killed (tie-selects, swapped
  abstention labels, dropped cancel branch, always-select). (7 new
  tests.)

### Added (cycle 119 — pickle-deserialization loading invariant, 2026-10-17)

- Extended the cycle-117 local-loading AST invariant to the
  pickle-deserialization attack class (CVE-2025-32434, CVE-2026-24747):
  `tests/test_cycle119_pickle_deserialization_invariant_audit.py` asserts no
  `torch.load`/`pickle.load(s)` in the package and that every model-weight
  `from_pretrained` call passes `use_safetensors=True` (transformers never
  touches the pickle unpickler) and `weights_only=True` (defense in depth).
  The installed torch 2.14.1+cpu is not affected by either CVE, but the
  lab's defense no longer depends on the installed version.
  `docs/SECURITY.md` supply-chain posture updated. (4 new tests.)

### Fixed (cycle 118 — render watchdog hardening, 2026-10-17)

- Red-team audit of the cycle-116 SIGALRM render watchdog found two
  robustness gaps in `model_protocol_lab/doctor.py::_render_with_time_budget`,
  both fixed: (1) a non-finite `budget_s` (`float("inf")`) reached
  `setitimer`, which raises `OverflowError` -- not covered by the
  `except (OSError, ValueError)` fallback -- violating the defensive
  "fall back to the unbounded render" contract; non-finite budgets now
  disable the watchdog like non-positive ones; (2) teardown did not block
  `SIGALRM` while disarming the timer and restoring the previous handler,
  so an alarm pending in that window could fire mid-restore and -- because
  `_RenderTimeBudgetExceeded` is a `ValueError` -- be swallowed by the
  cleanup guards, leaving the handler inconsistent; teardown now blocks
  `SIGALRM` via `pthread_sigmask` across the restore. Regression tests in
  `tests/test_cycle118_render_watchdog_hardening_audit.py` (4 tests).

### Security (cycle 117 — local-only loading invariant, 2026-10-17)

- Pinned the local-only model loading invariant with AST regression tests
  (`tests/test_cycle117_local_loading_invariant_audit.py`, 4 tests): no
  `trust_remote_code=True` anywhere in the package, every `from_pretrained`
  call passes `local_files_only=True`, no `snapshot_download` /
  `hf_hub_download` / `huggingface_hub` imports, no truthy `token=`. This is
  the structural defense against the CVE-2026-80047 class (transformers
  4.49.0–5.8.1 writing remote repository code to the local module cache
  before the trust-consent check): the lab never loads remote repositories
  and never enables `trust_remote_code`, so the vulnerable code path is
  unreachable. Documented in `docs/SECURITY.md`.
- Retired SECURITY.md residual risk #3: cycle 115's single-pass weight
  manifesting (hash once + stat-fingerprint verify) eliminated the double
  full-hash of weight files.

### Security (cycle 116 — CPU budget for Jinja renders, 2026-10-17)

- Closed the remaining hostile-template CPU-burn residual: a checkpoint's
  Jinja `chat_template` could burn CPU without allocating (e.g.
  `{% for i in range(10**12) %}{% set x = i %}{% endfor %}`), which the
  RLIMIT_AS memory cap cannot see. Each render in `template_conformance`
  now runs under a 10 s SIGALRM wall-clock budget
  (`_render_with_time_budget` in `doctor.py`, matching the `template_diff`
  fragmentation budget); expiry raises `_RenderTimeBudgetExceeded`
  (a `ValueError`, not `KeyboardInterrupt`) so the per-pair handler degrades
  the pair to `"unavailable"` exactly like the memory-bomb path. The
  previous SIGALRM handler/timer are saved and restored; off the main
  thread or on platforms without `setitimer` the render runs unbounded
  (documented pre-existing behavior). Verified against a real Jinja
  CPU-burn loop: aborts at the budget. New
  `tests/test_cycle116_render_cpu_budget_audit.py` (8 tests).

### Changed (cycle 115 — single-pass weight manifesting, 2026-10-17)

- `LocalHFBackend` no longer sha256-hashes every weight file twice per run.
  It hashes once (the sha256 record kept in `identity["assets"]`) and then
  re-verifies the assets are unchanged after transformers loads the model
  with the cheap `(st_size, st_mtime_ns, st_ino)` stat fingerprint captured
  while hashing (`_manifest_with_fingerprints` /
  `_verify_manifest_fingerprints` in `backends.py`). This closes residual
  risk #3 from the release-readiness report (double full read of
  multi-gigabyte checkpoints). The fail-closed contract is unchanged:
  replacement (new inode), in-place modification (new mtime/size), and
  deletion all raise `ValueError("assets_changed")` / fail backend init.
  Trade-off documented in code: a content swap preserving all three stat
  fields (nanosecond mtime forgery inside the load window) would need the
  full re-hash to detect; the stat triple catches every realistic change.
  New `tests/test_cycle115_manifest_fingerprint_audit.py` (9 tests).

### Security (cycle 114 — bidi-control sanitization, 2026-10-17)

- Closed a terminal-spoofing gap in all four operator-visible sanitizers
  (`cli._display_id`, `debug._sanitize_display`, `diffreports._display_id`,
  `fixtures._safe`): they stripped C0/C1 controls and lone surrogates but
  left Unicode bidi controls (U+200E/U+200F, U+2028/U+2029, U+202A–U+202E,
  U+2066–U+2069) intact, so a hostile fixture ID like `"safe-\u202e-evil"`
  rendered right-to-left in the operator's terminal (Trojan Source spoofing,
  CVE-2021-42574). All four now strip the bidi-control set. Other invisible
  format characters (BOM, zero-width space, soft hyphen, ...) are deliberately
  preserved: they cannot reorder displayed text, and the BOM is
  diagnostically valuable (a BOM-prefixed CSV header rejection shows the
  operator exactly why it failed — asserted by
  `test_bom_prefixed_header_rejected`; stripping it would display a
  seemingly-valid header). New
  `tests/test_cycle114_bidi_sanitization_audit.py` (14 tests) covers the bidi
  battery, parity across all four sanitizers, preservation guarantees, and an
  end-to-end REPL listing check. Test counts: pytest 4132 → 4146 collected,
  unittest 4132 → 4146; README/VALIDATION.md updated.

### Changed (cycle 113 — test_cycle66 conversion diagnostic re-attempt, 2026-10-17)

- Re-attempted the `tests/test_cycle66_fixture_loading_audit.py` pytest-to-
  `unittest.TestCase` conversion (reverted in cycle 108 after a CI-only
  3.12/3.13 failure with no diagnosable output) as a controlled diagnostic
  experiment: cycle 112's CI failure-artifact upload now captures the exact
  failing test output if CI fails again, so the root cause can finally be
  identified instead of guessed. The `_UNITTEST_EXEMPT` entry for this file
  was lifted for the experiment. Both runners now agree exactly: pytest
  4141 → 4132 collected (parametrize cases consolidate into subTests),
  unittest 4067 → 4132. README/VALIDATION.md counts updated.

### Added (cycle 112 — CI failure diagnosability, 2026-10-17)

- The CI `test` job now captures the full `unittest discover` output to a file
  and uploads it as a build artifact when the test step fails
  (`actions/upload-artifact@v4`, pinned to SHA, least-privilege `permissions`
  on the job). CI job logs are not API-accessible, which previously made
  CI-only failures (e.g. the cycle-107 test_cycle66 3.12/3.13 failure)
  undiagnosable; the artifact closes that gap permanently for all future
  failures. `pipefail` preserves unittest's exit status, so the step still
  fails exactly when tests fail.

### Added (cycle 111 — end-to-end determinism audit, 2026-10-17)

- New `tests/test_cycle111_determinism_audit.py`: runs the full `run` pipeline
  twice in separate subprocesses with different `PYTHONHASHSEED` values and
  asserts `results.json` and `report.html` are byte-identical across runs.
  Any hash-order-dependent serialization (e.g. set iteration leaking into
  output) would flip bytes and fail the test. The audit verified determinism
  holds for the base path and for `--mutate` + `--sensitivity-sweep`. Pytest
  4140 → 4141; unittest 4066 → 4067. README/VALIDATION.md counts updated.

### Added (cycle 110 — Hypothesis properties for truncate_text_tail, 2026-10-17)

- New `tests/test_cycle110_truncate_properties.py`: 6 Hypothesis property tests
  verifying the universal invariants of `model_protocol_lab.core.truncate_text_tail`
  (mid-token truncation for the boundary sensitivity sweep). For arbitrary Unicode
  text and cut positions: a non-None result is always a strict prefix; it encodes
  to exactly len(raw)-drop_bytes bytes; None is returned iff the cut splits a
  UTF-8 codepoint; cutting at a character boundary never returns None; out-of-range
  drop_bytes and wrong types raise ValueError. Mutation-tested: 3/3 mutants killed
  (empty-string-on-split, off-by-one, boundary acceptance). Pytest 4134 → 4140;
  unittest 4060 → 4066. README/VALIDATION.md counts updated.
- Documented the cycle-107/108 test_cycle66 CI mystery investigation in
  docs/RESEARCH_LOG.md: the TestCase conversion passes under every local
  condition tested (local venv, fresh venv, isolation, full suite, coverage)
  but fails CI on Python 3.12/3.13. Kept as `_UNITTEST_EXEMPT` pending a
  CI-environment reproduction.
### Added (cycle 109 — Hypothesis properties for Split anti-leakage, 2026-10-17)

- New `tests/test_cycle109_split_properties.py`: 5 Hypothesis property tests
  verifying the universal anti-leakage guarantees of `model_protocol_lab.core.Split`
  (the contamination firewall). For arbitrary NFC/NFD string pairs: byte-different
  but canonically-equal fixture IDs are always rejected as duplicates; NFC-equal
  groups across the split are always rejected; NFC-equal message content across
  the split is always rejected; valid Splits preserve byte-exact storage (NFD
  stays NFD — only comparisons normalize); and distinct IDs/groups/messages
  always construct successfully. Mutation-tested: removing NFC normalization
  from any of the three checks is caught by exactly the corresponding property
  test. Pytest 4129 → 4134; unittest 4055 → 4060. README/VALIDATION.md counts
  updated.

### Fixed (cycle 108 — redo TestCase conversions one file at a time, 2026-10-17)

- Added the TestDualRunnerContribution meta-tests to
  test_ci_portability_guard.py (5th of the cycle-107 conversions, with
  hardening): test_every_test_file_collected_by_unittest now documents a
  _UNITTEST_EXEMPT set (test_cycle66 excluded pending its conversion
  root-cause investigation); test_every_test_file_collected_by_pytest
  retries the subprocess collection up to 3 times with 300s timeout and
  reports diagnostics instead of failing opaquely. Pytest 4127 → 4129;
  unittest 4053 → 4055. README/VALIDATION.md counts updated.
- Converted test_cycle69_diagnostics_audit.py to `unittest.TestCase`
  (fourth of the cycle-107 conversions, redone individually). Pytest
  collection 4136 → 4127; unittest discovery 4015 → 4053.
  README/VALIDATION.md counts updated.
- **Isolated the cycle-107 CI failure to test_cycle66_fixture_loading_audit.py**:
  converting files #1 (test_cycle29) and #2 (test_cycle30) passed CI on all
  Pythons, but file #3 (test_cycle66) reproduced the exact 3.12/3.13 failure
  (3.11 green). Reverted test_cycle66 to the cycle-106 pytest-style version
  to restore green CI. The converted version passes locally on 3.12 under
  both runners; the failure is a CI-environment × 3.12/3.13 interaction
  still under investigation. Files #1-2 remain converted and green.
- Converted test_cycle66_fixture_loading_audit.py to `unittest.TestCase`
  (third of the cycle-107 conversions, redone individually). Pytest
  collection 4136 → 4127; unittest discovery 4015 → 4080.
  README/VALIDATION.md counts updated. [REVERTED — see above]
- Converted test_cycle30_datasets_verify.py to `unittest.TestCase`
  (second of the cycle-107 conversions, redone individually). Pytest
  collection 4854 → 4136; unittest discovery 3953 → 4015.
  README/VALIDATION.md counts updated.
- Converted test_cycle29_fixtures_verify.py to `unittest.TestCase`
  (first of the cycle-107 conversions, redone individually with CI
  verification per file after the cycle-107 CI red). `@pytest.mark.parametrize`
  became `subTest` loops (cases preserved). Pytest collection 4913 → 4854;
  unittest discovery 3873 → 3953. README/VALIDATION.md counts updated.
- Hardened test_readme_test_count_matches_discovered_suite
  (test_cycle4.py): the pytest-subprocess collection now retries up to 3
  times with a 300s timeout (was single attempt, 180s) and reports both
  counts plus collection diagnostics on failure, instead of failing
  opaquely under load.

### Fixed (CI red revert — cycle 107 conversions rolled back, 2026-10-17)

- Reverted cycle 107's pytest-to-TestCase conversions (test_cycle29,
  test_cycle30, test_cycle66, test_cycle69) and the new
  TestDualRunnerContribution meta-tests: the converted tree failed CI's
  unittest gate on Python 3.12/3.13 (3.11 passed) with an undiagnosed
  root cause that does not reproduce locally. Main is restored to the
  cycle-106 green state (4913 pytest / 3873 unittest). The conversions
  will be redone carefully with CI verification per file.

### Fixed (cycle 107 — continued pytest-to-TestCase conversions, 2026-10-17)

- Converted 4 more pytest-style files to `unittest.TestCase`
  (test_cycle29, test_cycle30, test_cycle66, test_cycle69):
  `@pytest.mark.parametrize` cases became `subTest` loops (cases
  preserved; pytest's per-param count consolidated). Removed a leftover
  `import pytest` / `pytest.approx` from test_cycle69 (now
  `assertAlmostEqual`). Both runners now agree at 4120 tests. README and
  VALIDATION.md counts updated (4913/3873 → 4120/4120).

### Fixed (cycle 106 — CI unittest gate coverage, 2026-10-17)

- Closed a major test-runner gap: CI's `coverage run -m unittest discover`
  silently skipped 2533 test executions because 9 test files were written
  in pytest style (module-level `def test_*` functions, pytest-style
  classes) that unittest discovery collects zero tests from. The 9 files
  (cycles 13, 49, 55, 62, 63, 74, 82, 86, 88) are now `unittest.TestCase`
  subclasses, which pytest also runs natively — both runners now execute
  the full suite (unittest: 3598 -> 3873 tests; pytest: 6131 -> 4913
  collected items, with parametrize cases as subtests). This included
  security-relevant suites: hostile parser properties, held-out
  separation, diff-reports security, and doctor portability. README and
  VALIDATION.md test counts updated.

### Added (cycle 104 — mypy strict compliance, 2026-10-16)

- The full package now passes `mypy --strict` (37 errors fixed across 7
  files): type annotations added to the untyped dataset helpers
  (`_unique_object`, `_reject_constant`, `_fields`, `_text`, `_fixture`),
  `experiments._failure_code` / `_summary` (now typed on
  `EvaluationReport`), `budget_frontier` (corrected to
  `list[dict[str, Any]]` — entries are search-record dicts, not Fixtures;
  the wrong first attempt tripped `comparison-overlap`), bare `dict` /
  `list` / `tuple` generics given type arguments, `cli.main` argv typed,
  and the five `PreTrainedTokenizerFast` call sites (which mypy resolves
  to the untyped `TokenizersBackend` factory) marked with deliberate
  `type: ignore[no-untyped-call]` at the documented untyped
  third-party boundary. `strict = true` is now set in pyproject.toml so
  the CI lint job enforces it.
- `TestMypyStrictPinned` in `tests/test_ci_portability_guard.py` fails
  if `strict` is ever flipped back to false. Test count 6122 -> 6123.
- Follow-up fix (same cycle): the first attempt used
  `type: ignore[no-untyped-call]` on the five `PreTrainedTokenizerFast`
  call sites, which broke CI's lint job — it runs without the `hf`
  extra, so the import becomes `Any` via `ignore_missing_imports` and
  strict's `warn_unused_ignores` flags the then-unused ignore. Replaced
  with a typed `Callable[..., Any]` binding, which is clean in both
  environments (verified with `--no-site-packages`).

### Added (cycle 103 — public API docstring completion, 2026-10-16)

- All 16 public classes/functions in the shipped package that lacked
  docstrings now have them: the seven core data-model dataclasses
  (`Message`, `Format`, `Fixture`, `Split`, `Generation`, `Observation`,
  `EvaluationReport`), `catalog.candidates`, the CLI entry points
  (`parse_boundary`, `build_parser`, `main`), `datasets.parse_dataset`
  / `load_dataset`, `experiments.run_experiment`, and
  `reporting.render_html` / `save_report`. Public docstring coverage is
  now 74/74.
- `TestPublicApiDocstrings` in `tests/test_ci_portability_guard.py`:
  AST-scans the package and fails on any public top-level def/class
  without a docstring, so the coverage cannot regress. Test count
  6121 -> 6122.

### Added (cycle 102 — true OSError-branch coverage, 2026-10-16)

- `tests/test_cycle102_oserror_branches.py` (5 tests): the
  ``except OSError`` branches in ``examine_model`` are defense-in-depth
  for I/O errors *after* a successful open (disk errors during
  ``read()``) — ``_open_regular_read`` converts open-time failures to
  ``ValueError`` first, so they were uncovered. A tracked-fd
  ``os.fdopen`` replacement injects ``OSError`` at read time for a named
  file, pinning fail-closed behavior for the `_model_assets`,
  `_manifest`, config, and tokenizer branches (fixed
  ``missing_or_unsafe_asset`` vocabulary, never a raw OSError).
- Fixed misleading docstrings on the four cycle-92 "without_root"
  tests: they exercise the ``ValueError`` conversion path, not the raw
  ``except OSError`` branch — now stated accurately with a pointer to
  the new coverage. Test count 6116 -> 6121.

### Added (cycle 101 — warning-cleanliness audit, 2026-10-16)

- `tests/test_cycle101_warning_cleanliness.py` (4 tests): pins the
  verified property that the package emits zero warnings — all module
  imports, a `doctor` smoke run, a report render, and CLI startup each
  run warn-free under `python -W error` in a subprocess. Full-suite
  audit (`python -W error -m pytest`, 6105 tests) passes with every
  warning promoted to an error: no DeprecationWarning, FutureWarning,
  ResourceWarning, or any other warning fires anywhere. Test count
  6112 -> 6116.

### Added (cycle 100 — HTML report injection audit, 2026-10-16)

- `tests/test_cycle100_html_injection_audit.py` (9 tests): hostile
  payload battery (`<script>`, event handlers, `<svg>`, `javascript:`,
  title-breakout, iframe, U+2028/29) through every `render_html` path —
  no raw payload survives, escaped forms present, no raw angle brackets
  in text content, inline script has no `</script` breakout, CSP meta
  present, hostile decision maps to neutral CSS class, output parses as
  well-formed HTML. Finding: no vulnerabilities — every interpolation is
  escaped (directly or via an outer `escape()`), the only `href` uses
  fixed-literal anchors, and there are no data-driven URL attributes.
  Test count 6103 -> 6112.

### Fixed (cycle 99 — stale development plan framing, 2026-10-16)

- `DEVELOPMENT_PLAN.md` still opened by framing the lab as a "proposed"
  tool with "no runtime validation established" — contradicting the 0.1.0
  release-ready state (and the owner's no-"early development" rule). Added
  a dated status note recording substantial implementation (6100+ tests,
  green CI, release-readiness review) while preserving the design sections
  as the authoritative architecture reference. Pinned by 3 regression
  tests in `tests/test_cycle99_plan_currency.py`. Test count 6100 -> 6103.

### Added (cycle 98 — property-based core algorithm audit, 2026-10-16)

- `tests/test_cycle98_boundary_properties.py` (7 Hypothesis property
  tests): universal properties of `first_boundary` — found index is an
  exact match, None iff absent, result is the *first* occurrence, index
  in range, empty stop raises, overlong stop returns None, embedded stop
  found at or before the known position. Thousands of generated cases;
  no counterexamples. Test count 6093 -> 6100.

### Added (cycle 97 — hostile-environment robustness audit, 2026-10-16)

- `tests/test_cycle97_hostile_environment.py` (10 tests): hostile
  *environment* audit of the write paths — the red-team sweeps covered
  hostile inputs; this covers adverse filesystem/OS conditions.
  `prepare_report_dir` / `save_report` under mocked PermissionError
  (clean OSError, no partial dirs/files, half-built pair cleanup),
  concurrent directory claims (exactly one wins via O_EXCL), existing
  file/non-empty dir rejection, and `write_fixture_file` permission and
  no-clobber behavior. All write paths confirmed robust; no code changes
  needed. Test count 6083 -> 6093.

## [0.1.0] — 2026-10-16

### Added (cycles 14–15, 52, 54 — catalog to 29 families, 2026-10-15)

- Format catalog expanded 23 -> 29 families (all pinned by byte-exact
  tests in `tests/test_cycle14_*`, `tests/test_cycle15_*`,
  `tests/test_cycle52_muse_spark.py`, `tests/test_cycle54_qwen38.py`):
  `k2horizon` (cycle 14, K2-Horizon), `hy4` (Tencent Hy4 preview),
  `minimax3` (MiniMax-M3), `nanbeige42` (Nanbeige 4.2-3B; all three cycle
  15, re-verified against primary sources this round -- official
  chat_template.jinja / tokenizer_config.json preserved byte-identical
  under `docs/evidence/`), `muse_spark` (cycle 52, Meta Muse Spark Open),
  `qwen38` (cycle 54, Qwen3.8-27B, thinking-on default opening the
  generation prompt with `<think>`). The `doctor` portability matrix now
  renders 118 mutate candidates (110 -> 114 -> 118). Evidence tiers and
  out-of-scope branches are documented in the catalog comments and
  `docs/RESEARCH_LOG.md`.

### Added (cycles 45–83 — audit record, 2026-10-15 → 2026-10-16)

- Audit cycles 45–51, 55–65, 68–75, 77–83 (see
  `docs/RESEARCH_LOG.md`): differential re-verifications of
  run_experiment, docs command examples, the sample-report pipeline,
  canary evidence-leak sweeps, logprob numerics, HF stop-emulation,
  core.evaluate, the prompt-sensitivity sweep, budget frontier, HTML
  escaping, boundary portability, harness concurrency, doctor
  portability-matrix semantics, search/held-out separation, the CLI
  surface, backend seed-determinism, LocalHFBackend lifecycle, reporting
  determinism, classification/failure taxonomy, run orchestration, the
  core.evaluate engine, and the special-token auditor. Upstream drift
  re-checks (cycles 51, 61, 70): no change. Cycles with real findings are
  under Fixed; the rest are CLEAN with mutation gates run on hermetic
  /tmp copies.
- `tests/test_ci_portability_guard.py`: standing AST guard forbidding
  exact `sys.version_info` tuple comparisons and bare torch/transformers
  `__version__` string equality anywhere in the test suite (the failure
  class behind the cycles-79/80 CI red).
- Cycle-83 CLI wiring audit (`tests/test_cycle83_cli_wiring_audit.py`,
  63 tests): the exit-code contract is pinned by subprocess -- 0/1/2/130
  for compatible/failed/cancelled/ambiguous/held_out_failed/
  no_candidate run decisions, bad subcommands, missing args, invalid
  enum values, unreadable inputs, unwritable outputs, malformed fixtures,
  nonexistent checkpoints, contradictory ranges -- plus `--help`
  byte-stability across runs for every subcommand (fixed COLUMNS, no
  PID/tmpdir/timestamp leaks) and console-script equivalence with
  `python -m model_protocol_lab`.
- Cycle-82 fixture serialization round-trip audit
  (`tests/test_cycle82_fixture_serialization_audit.py`, 80 tests):
  `fixtures.split_to_json_text` round-trip fidelity over adversarial
  Splits, `write_fixture_file` exclusive creation (0o600, partial-write
  cleanup), and the fixed dataset rejection vocabulary. CLEAN, no source
  changes.

### Fixed (cycles 36–83 — real bugs and robustness, 2026-10-15 → 2026-10-16)

- **REAL BUG, CI-red root cause (cycles 79/80):** `examine_model`
  caught only `ValueError` around config/tokenizer reads, so an
  unreadable asset (`OSError`, e.g. `PermissionError` on
  `path.open("rb")`) escaped instead of failing closed. `doctor.py` now
  catches `OSError` alongside `ValueError` in all four blocks, mapping
  to the fixed `missing_or_unsafe_asset` check code. Four
  root-independent regression tests mock `Path.open` to raise
  `PermissionError` (config/tokenizer/manifest/weight-index blocks);
  negative control: all four fail on reverted source. Sibling fixes in
  the same round: the Python-version test now checks the
  `requires-python` range (not `(3, 12)`), the torch test compares the
  base version (so CI's CUDA wheel passes), the transformers test checks
  membership in the `hf` pin range (not `"5.19.0"`), and the bandit test
  skips when no `bandit` binary is on PATH (it only exists in the
  security-audit job).
- **REAL BUG (cycle 76, scoring):** `_f32` in `scoring.py` raised
  `OverflowError` for finite float64 log-probabilities outside the
  float32 range (legitimate from fp32-range logits via max-shift
  log-sum-exp), collapsing through `score_target_logprobs` to
  `unavailable`/`forward_failed` and mislabeling a computable score.
  `_f32` now saturates finite out-of-range values to +/-inf, matching
  IEEE-754 round-to-nearest-even and torch/numpy float32 conversion
  (`+_FLT_MAX` constant); the old `test_out_of_float32_range_raises` pin
  was updated to the corrected saturation behavior. Pinned by
  `tests/test_cycle76_scoring_semantics_audit.py` (27 tests + 75
  subtests; negative control: 12 failures on reverted code).
- **REAL BUG (cycle 67, diff-reports):** two winnerless runs compared
  as "winner CHANGED" because `diff_reports` kept
  `selected_candidate=""` while `_held_verdict` treats `""` as absent.
  Winner extraction now normalizes `""` to `None`
  (`diffreports.py:361`). Pinned by `tests/test_cycle67_diffreports_audit.py`
  (44 tests + 819 subtests; negative control: the pinned test + 188 fuzz
  subtests fail on reverted code).
- **REAL BUG (cycle 66, fixtures):** a single CSV field over the csv
  module's 131072-char field limit raised `csv.Error`, escaping the
  documented `ValueError` contract and giving `fixtures build` an
  unhandled traceback; read-time `OSError` after a successful open
  (e.g. `/proc/self/mem`) escaped as `OSError` to the CLI. `csv.Error`
  is now caught around the parse loop and raised as
  `ValueError("CSV field exceeds the parser limit near row N")`; reads
  wrap the read call and map `OSError` to the existing
  `"Unreadable ..."` codes. Pinned by
  `tests/test_cycle66_fixture_loading_audit.py`.
- **REAL BUG (cycle 36, debug REPL):** truncated transcripts could never
  be saved -- truncation kept `_MAX_SAVE_BYTES` of content then
  prepended the 29-char marker, pushing the total back over the bound so
  `.save` always refused. The marker is now budgeted inside the
  truncation (`debug.py`). Pinned by
  `TestTranscript.test_truncated_transcript_save_succeeds`.
- ROBUSTNESS (cycle 39, catalog): `candidates()` type-gates non-str
  family keys before the `CATALOG` lookup, so the documented
  `ValueError("Unknown format family")` holds for unhashable and non-str
  keys instead of leaking `TypeError`. Pinned by
  `tests/test_cycle39_catalog_integrity.py`.

### Fixed (cycles 84–93 — real bugs and CI robustness, 2026-10-16)

- **CI RED ROOT CAUSE, PROVEN (cycle 93):** the Python 3.13-only test-job
  failures on cycles 87, 88 and 92 were *not* the docs-coherence test --
  the CI job log names `tests/test_cycle86_serialization_properties.py`:
  its module docstring contained a real lone-surrogate character (a
  single-backslash `'\ud800'` escape in docstring prose, meant as literal
  text). CPython 3.13's `compile()` encodes `__doc__` as strict UTF-8,
  so the module fails at import time with `UnicodeEncodeError`, while
  3.11/3.12 accept it (which masked it locally). Surrogate *constants*
  in function bodies remain fine on 3.13 -- only docstrings are
  affected. Fixed by doubling the backslash so the docstring renders the
  escape as text (zero runtime change). `tests/test_ci_portability_guard.py`
  gains `TestNoDocstringSurrogates`, an AST guard that fails any test
  module whose module/class/function docstring holds a lone surrogate.
- **TEST ROBUSTNESS (cycle 94):** `test_template_diff_long_equal_prefix_stays_fast`
  asserted a 5.0s wall-clock bound calibrated for uninstrumented runs,
  but the CI gate runs under `coverage run` (measured 3.5x overhead:
  1.47s -> 5.10s for the same input), so it failed spuriously under
  coverage. Threshold raised to 15.0s with a comment documenting the
  overhead; still catches algorithmic blowup (minutes-scale).

- **REAL BUG (cycle 86, fixtures):** `split_to_json_text` raised a bare
  `UnicodeEncodeError` for lone surrogates (which this hypothesis
  version's `st.characters()` does emit) instead of the documented
  `ValueError`. Now fails closed with `ValueError("... contains a lone
  surrogate ...")`. Pinned by
  `tests/test_cycle86_serialization_properties.py`.
- **REAL BUGS (cycle 89, signal handling):** (1) `save_report` left a
  half-written `results.json` when `KeyboardInterrupt` landed mid-write;
  now unlinks on `BaseException` per file and removes the pair if the
  second write fails. (2) SIGTERM during `run` used the default
  disposition (exit -15, claimed output dir leaked); now wired to the
  same cooperative cancel `Event` as SIGINT, draining to a valid
  "cancelled" report and exit 130. Pinned by
  `tests/test_cycle89_signal_handling_audit.py`.
- **REAL BUG (cycle 90, cancellation):** `logprob_diagnostic` ignored the
  cancel `Event`, running its full forward-pass loop even with the event
  set. Now accepts an optional `cancel` event checked per fixture,
  returning `available=False` / `detail="cancelled"`. Pinned by
  `tests/test_cycle90_cancel_responsiveness_audit.py`.
- **CI ROBUSTNESS (cycle 92):** the real-model signal tests
  (`RunSignalTests`) signalled a child process on a timing guess: the
  "100%" stderr readiness marker they polled for is never printed by
  transformers for local checkpoint loads, so the signal could land
  before the child's signal handlers were installed (SIGTERM -> -15
  instead of 130 on slow CI CPUs). `cli.run` now writes a
  `MODEL_PROTOCOL_LAB_TEST_SIGNAL_READY_FILE` marker immediately after
  installing its handlers (test-only, env-gated, zero production
  impact); the tests wait for the marker deterministically. The two
  slow real-model tests are gated behind `MPL_RUN_SLOW_SIGNAL_TESTS=1`
  (skipped in the default CI gate); the deterministic in-process signal
  tests stay in the gate. Also removed import-time `os.chdir` /
  `sys.path` mutation from `test_cycle87_docs_coherence_audit.py`
  (import-order hazard during unittest discovery).
- Cycles 84, 85, 87, 88, 91: CLEAN audits (release versioning,
  README quick-start verification, docs coherence, hostile-input
  fuzzing, hostile backend-output probing) with pinning tests, no
  source changes required.

### Added

- `mpl diff-reports OLD_RESULTS NEW_RESULTS`: deterministic comparison of
  two experiment result directories (or two `results.json` paths) for the
  iterate-and-compare operator loop. Reports the decision flip, the winner
  change, per-candidate verdict flips on search and held-out, per-fixture
  outcome diffs (changed-only by default, `--all` lists every compared
  fixture), and a loud config-drift warning section when the runs used
  different candidate families, candidate sets, per-candidate boundaries,
  `--max-new-tokens`, backend fingerprints, or fixture sets. JSON goes to
  stdout, a human-readable summary to stderr; identical runs report "no
  differences". Per-fixture comparison needs `--include-evidence` on both
  runs and degrades loudly otherwise. Exit 0 on a successful comparison
  even when differences are found. Hostile inputs (oversized, malformed,
  non-regular files, duplicate JSON fields) collapse to fixed error codes
  with no tracebacks. See `docs/USAGE.md` section 12.
- Format catalog expanded to 23 families: `ling` (inclusionAI
  Ling-3.1-flash, released 2026-10-15, MIT; evidence tier 1 -- the official
  chat_template.jinja "Bailing V3", preserved at
  docs/evidence/ling31-chat-template.jinja, derived line-by-line in the
  catalog comment). The plain-text no-tools core: an always-emitted system
  block (documented, not modeled -- the lab's Format renders user/assistant
  turns only), user turns `<role>HUMAN</role>{content}<|role_end|>`,
  assistant history turns `<role>ASSISTANT</role>\n<think></think>{content}
  <|role_end|>`, and -- thinking defaults ON (the lab models the default;
  the thinking_option dependence is documented) -- a generation prompt
  `<role>ASSISTANT</role>\n<think>`. BOS `<|startoftext|>` is tier-1
  verified from the official tokenizer_config.json bos_token field; the
  template itself emits no BOS literal and add_bos_token is false. EOS
  caveat documented, not modeled: the official eos_token field is
  `<|role_end|>`, NOT `<|endoftext|>` (that token is the pad_token and a
  special added token). The thinking-off branch (generation prompt
  prefills an empty `<think></think>` block) rides the `--mutate` path as
  `ling/thinking-off` (kolibri/thinking-off convention). Tool-call
  branches, reasoning-content branches, and the multi-step tool scan are
  out of scope for the plain-text core. `tests/test_cycle13_families.py`
  pins byte-exact renders, the thinking-off mutation, the dedup-key
  no-collision, diffs-vs-all-other-families, and the README naming/count
  (22 -> 23).
- Format catalog expanded to 22 families: `nemotron35` (NVIDIA Nemotron 3.5
  Lightning, released 2026-08-11; evidence tier 2 -- official HF model card,
  NeMo SFT docs, community osaurus renderer), `muse_glimmer` (Meta Muse
  Glimmer 30B, released 2026-08-10, Apache 2.0; evidence tier 2 -- official
  quickstart, HF transformers docs, HF blog, generation prompt
  community-refined), and `laguna` (Poolside Laguna 2.1, Jul 2026,
  OpenMDW-1.1; evidence tier 2 -- official HF cards plus the renderers
  library's token-exact LagunaXS21/S21 renderers). Nemotron 3.5's ChatML
  per-turn frames render byte-identical to chatml (only the thinking-on
  generation tail `<|im_start|>assistant\n<think>\n` differs); its BOS
  behavior is UNVERIFIED/conflicting at official level, so the catalog
  models bos="" as an absence-of-evidence placeholder and asserts no BOS
  token. Its thinking-off branch (generation prompt prefills an empty
  `<think></think>` block, no trailing newlines -- unlike kolibri's tail)
  rides the `--mutate` path as `nemotron35/thinking-off`. Muse Glimmer
  frames `<|start|>{role}<|message|>{content}<|eot|>` with a
  `<|begin_of_text|>` BOS; assistant turns use recipient channels and are
  modeled as `to=user` (the `to=self` reasoning trace is not rendered); the
  system appendage (`\nReasoning strength: high.\n# Valid recipients:
  "self", "user".`), the `<|end_of_text|>` EOS, and the end-of-message
  marker are documented, not modeled. Laguna 2.1 renders hugging tags with
  no inner newlines (`<user>{content}</user>`, assistant turns closed by
  `</assistant>`); the base entry is XS-2.1 defaults (enable_thinking FALSE,
  gen prompt `<assistant></think>`), and S-2.1's thinking-on default rides
  the `--mutate` path as `laguna/thinking-on` (gen prompt
  `<assistant><think>`, history turns render an EMPTY think block verbatim);
  EOS is decode-only and never rendered. Mistral Large 4 and Reflection
  Beam are NOT shipped (not released) -- tracked as watched in
  docs/RESEARCH_LOG.md. `tests/test_cycle11_families.py` pins byte-exact
  renders, the thinking-branch mutations, diffs-vs-closest-family, the
  nemotron35 no-BOS-assertion, and the evidence tiers; README family count
  updated 19 -> 22.
- Format catalog expanded to 19 families: `kolibri` (Aleph-Alpha
  Kolibri-1, released 2026-10-03, Apache 2.0; evidence tier 1 -- official
  tokenizer_config.json chat_template byte-verified by an independent fork)
  and `lfm25` (LiquidAI LFM2.5-24B-A2B, released 2026-10-13; evidence tier
  2 -- official model card plus HF blog rendered example). Kolibri-1's
  text-only no-system core is byte-identical to chatml (the always-emitted
  system block with its effort-dependent sentence, the default-high effort
  choice, and the thinking on/off branches are documented in the catalog
  comment; only byte-verified prefixes are pinned in tests). The Kolibri-1
  thinking-off branch (generation prompt prefills an empty `<think>` block)
  rides the `--mutate` path as `kolibri/thinking-off` rather than becoming
  a second catalog entry. LFM2.5 prepends `<|startoftext|>` and always
  thinks (generation prompt appends `<think>`); its bos_token-vs-template
  and system-block caveats are documented, not asserted.
  `tests/test_cycle10_families.py` pins byte-exact renders, the mutation,
  the diffs-vs-chatml, the evidence tiers, the README family count, and the
  deepseek41 system-framing re-verification (V4.1's fullwidth System frame
  CONFIRMED against the primary source 2026-10-15; the sibling V4 encoder
  renders system raw -- the catalog claim stands, no fix needed).
- Format catalog expanded to 17 families: `gemma4` (Gemma 4 — completely
  new turn/channel protocol, `<|turn>role` / `<turn|>`, assistant rendered
  as `model`, literal `<bos>` prepend; evidence tiers documented in the
  catalog comment: response_template start anchor and special-token
  inventory from the official tokenizer_config.json, request-side framing
  corroborated by three independent byte-level implementations).
- Automatic selection-margin diagnostic (`selection_margin` in
  `results.json`, one line in the decision banner): the closed-form number
  of single-fixture outcome flips that would change the decision --
  descriptive only, never changes the selection rule.
- Automatic protocol token-overhead card (`token_overhead` in
  `results.json`, "Token overhead" HTML section): per-candidate
  mean/max prompt tokens, cheapest candidate, and the winner's token tax
  versus cheapest; counts are retained-input/output counts, not
  equal-compute accounting.
- Teacher-forced log-likelihood scoring engine
  (`model_protocol_lab/scoring.py`): `score_target_logprobs` scores an
  exact target token-ID sequence via one forward pass with causal-shifted
  gather; `check_alignment` refuses (status `unavailable`, never a silent
  guess) when a token straddles the prompt/answer boundary; NaN/inf
  rejected, float64 accumulation, deterministic. Implements
  DEVELOPMENT_PLAN.md §9.3–§9.5 (acceptance gate: hand-computed logit
  tensors cross-checked against an independent reference). Not yet wired
  into `run` -- report integration is planned next.
- `LocalHFBackend.forward_logits` (single full-sequence forward returning
  fp32 CPU logits) and a `vocab_size` property, the missing primitives the
  scoring engine needs (`generate` only exposed last-position logits).
- Opt-in teacher-forced log-likelihood diagnostic (`run
  --logprob-diagnostic`, the DEVELOPMENT_PLAN.md §9.3–§9.5 "report wiring
  planned next"): after search, each candidate's expected answer is scored
  against the recorded prompts via `experiments.logprob_diagnostic`;
  `results.json` carries `logprob_diagnostic` and the HTML report renders a
  "Log-likelihood diagnostic" section with per-candidate total/mean
  logprob and a plain-language reading separating "greedy derailed" from
  "weights don't know" (declared bands: mean >= -2.0 / < -5.0 nats/token).
  Alignment refusals surface as `unavailable` with a fixed reason, never a
  silent guess; diagnostic only, the selection rule is untouched.
- Static template↔tokenizer portability matrix (`doctor
  --portability-matrix SECOND_CHECKPOINT`, research basis
  `docs/RESEARCH_PORTABILITY_2026-10-15.md`): for every catalog candidate
  (base formats plus bounded local repairs), each special-token inventory
  literal is checked against the second checkpoint's tokenizer --
  registered in added/special tokens, encodes as exactly one token id,
  encoded id == registered id -- via the new
  `core.template_tokenizer_compatibility` (a generalization of
  `core.check_boundary_portability`). Tokenizer only, never weights; same
  128 MB cap and fixed-vocabulary error codes as the other doctor checks.
  **Asymmetry is the design:** `incompatible` means the format cannot be
  that checkpoint's native format (answered at ~zero compute);
  `compatible` predicts NOTHING about experimental success -- the report
  section, the CLI table (stderr; stdout stays parseable JSON), and
  `docs/USAGE.md` §2 all carry the warning loudly, and no portability
  score is ever emitted. BOS-less formats skip the BOS requirement
  (`bos_skipped` per row); empty inventories and encode failures report
  `unknown`, never `compatible`; hostile second checkpoints degrade to
  `unavailable` without failing the doctor verdict. Pinned by
  `tests/test_cycle12_portability.py` (38 tests).

### Added

- Selection-rule veto pins (`tests/test_cycle8_selection.py`): a failed
  search evaluation in any candidate vetoes selection even when an
  earlier-listed candidate would be the unique winner; a held-out failure
  still names the unique search winner while the decision records where
  it failed.

### Added

- Operator docs for the two new commands: README capabilities now describe
  all 16 format families plus `mpl debug` and `mpl diff-backends`;
  `docs/USAGE.md` gained §10 (`mpl debug`: every dot-command, flags, a
  real session transcript) and §11 (`mpl diff-backends`: flags, the 5
  divergence classes, JSON reading guide, scope limits) — every flag
  verified against live `--help`.
- Hypothesis property tests for the divergence classifier
  (`tests/test_cycle7_properties.py`, derandomized): verdict ⟺
  divergences-empty, divergence well-formedness, severity totality,
  section-aggregation invariants, input-length bound, empty-input safety.

### Added

- Report "Backend divergence" section: the `run` flow now classifies the
  winner's recorded generations with the diff-backends divergence taxonomy
  and renders a verdict badge, a divergence-class × semantics matrix with
  severity badges, and `<details>` callout boxes per divergence
  (presentation: infer-check/Csmith style). Degrades to absent when no
  usable observations exist; the committed sample report is byte-identical.
- Format catalog expanded to 16 families: `mistral_large`
  (Mistral-Large-Instruct-2411 V7, re-verified against the live model card)
  and `glm53` (GLM-5.3-Flash with the confirmed whitespace deltas; the
  auto-injected system line is deliberately omitted like deepseek41's
  preamble).

### Fixed

- `divergence_section_data`'s `observations_processed` now counts the
  observations actually emulated (`len(per_fixture)`) instead of the number
  offered after truncation (`len(candidates)`) -- with skipped
  non-dict/invalid observations the old code overcounted (verified:
  total=4, processed=4, per_fixture=1). Verdicts were never affected (they
  derive from `per_fixture`); this is an informational-contract fix, and the
  docstring now states the contract exactly. Pinned by a new
  `tests/test_cycle11_bounds.py` regression test (junk mixed in -> 4
  handed in, 1 emulated, processed==1, verdict "agree").
- One-line comment at the `DivergenceClass` definition documenting why
  `HARNESS_NORMALIZATION_RELIED`'s SGLang column is vacuous by
  construction (`emulate_sglang_stop` trims at the leftmost stop-string
  occurrence, so its returned text can never contain the stop string) --
  so a future reader does not "fix" it into a false positive.
- Narrowed the exception scope around the new divergence wiring so a future
  bug there degrades only that section, not the whole diagnosis block
  (red-team suggestion).
- Red-team H1: `diff_backends` token-id cap lowered from 131072 to the
  named `MAX_OUTPUT_IDS = 4096` (prompts keep the named
  `MAX_PROMPT_IDS = 131072`, linear decode cost). The emulations do one
  `backend.decode(prefix)` per output step -- quadratic -- so the old cap
  burned tens of minutes per call on the linear reference stub; at the new
  cap a single stop completes in ~2-3 s (measured 2026-10-15). 4096 also
  matches `mpl run --max-new-tokens`' own cap, so the lab can never record
  a longer generated output. Over-cap input is rejected with the fixed
  `output_ids_too_long` code; over-cap recorded observations are skipped.
- Red-team M1: stop texts are now bounded -- 1024 chars per stop
  (`stop_text_too_long`), 16 stops per call (`too_many_stop_texts`) --
  enforced in `_checked_stop_texts`, the `diff-backends` CLI path, and the
  `run` diagnosis path (which passes `backend.decode(winner_boundary)`
  through the same validation). Dedup is now set-based (linear, not
  O(m^2)) and runs before the count check.
- Red-team L1: tokenizer-loader failures in `mpl debug` and
  `mpl diff-backends` collapse to the fixed `tokenizer_load_failed` code
  via an exact-match allowlist (`doctor._loader_failure_code`); hostile
  checkpoint bytes can no longer reach the terminal, and non-ValueError
  parse failures no longer produce a traceback. The debug REPL's error
  path strips terminal-control characters from exception text.
- Red-team cycle 13, `diff-reports` (all pinned by new
  `tests/test_cycle13_diffreports.py` regression tests):
  - **H1 (CI-blocking):** `pytest` added to the `dev` extras in
    `pyproject.toml` (`pytest>=8.0`) -- it is the suite's actual runner
    (the README test-count pin test shells out to `python -m pytest
    --collect-only`), and CI's `static`/`test` jobs install `.[dev]` /
    `.[dev,hf]`, so the dev extra is exactly what CI installs. Pin test
    verified passing in the repo venv.
  - **M1:** `render_summary` now runs the existing `_display_id`
    sanitizer over the decision strings and the source labels before
    they reach stderr -- hostile `decision` values (ANSI escapes, OSC
    sequences) can no longer inject terminal control bytes.
  - **M2:** `_config_snapshot` candidate-name dedup is now set-based
    (linear) instead of an O(n^2) list scan -- the old code hung ~1.5h
    on 800k candidate names.
  - **M3:** `_search_verdicts` now also returns per-candidate `planned`
    counts, and the diff emits `planned:<candidate>` config-drift
    entries (surfaced in the stderr drift section) when they differ --
    planned 2 vs 50 no longer compares as silently identical.
  - **L1:** evidence-presence asymmetry now sinks `identical` (new
    machine-readable `summary["evidence_asymmetric"]` flag), and the
    "no differences" stderr line names the axes actually compared
    (decision, winner, candidate verdicts, configuration, plus
    per-fixture evidence only when both sides carry it).
  - Documented (comment at `_fixture_outcomes`, no behavior change): the
    duplicate-fixture-ID last-wins vs duplicate-candidate first-wins
    inconsistency is deliberate -- reconciling it would change only
    hostile-input behavior.
- `emulate_vllm_holdback` now skips the stop check on steps whose token
  decodes to no new text, porting upstream `check_stop_strings`'
  `if not new_char_count ...: return None`
  (`vllm/v1/engine/detokenizer.py`). Without it, the find window start
  `1 - len(stop)` is 0 for single-character stops (e.g. `"\n"`), so a stop
  completed during the `min_tokens` gate was refound at the first
  zero-new-char step -- upstream never refires it. Found by a new
  differential harness (`tests/test_cycle14_holdback.py`): a line-faithful
  port of upstream's `update`/`check_stop_strings` compared against the
  emulation over 32 adversarial cases (stop at position 0, stops spanning
  token/gate boundaries, empty-decoding tokens, unicode, both
  `include_stop_str_in_output` modes, empty output) plus a 400-trial seeded
  fuzz; all 435 subtests agree with upstream after the fix.
- `emulate_hf_stop_string` now treats empty token representations as
  transparent to the match walk (upstream assigns them valid positions
  `1..len(stop)-1` and zero length contribution, so a live walk always
  passes through them) and bounds the walk to the last `len(stop)`
  representations, mirroring upstream's
  `input_ids[:, -maximum_token_len:]` truncation -- found by a new
  differential harness (`tests/test_cycle14_hfstop.py`) comparing the
  emulation against the real `transformers.StopStringCriteria` (5.19.0)
  over the docstring's match/no-match cases, stop-at-0/empty-output/
  unicode/overlapping/overlong stops, prompt-boundary overhangs, the
  byte-space path (UTF-8 fragments, byte-fallback hex tokens, OOV ids),
  multi-stop earliest-completion, plus a 525-trial seeded fuzz; the one
  pre-fix disagreement was `["s", "", "topper"]` vs `"stop"`, where
  upstream fires at step 3 and the port stayed silent. Out-of-vocabulary
  ids on the byte path now map to an empty `_OOVTokenBytes` marker (still
  `== b""`, so they can never match) that keeps killing the walk exactly
  like upstream's dummy-row clamp; previously the shared `b""` could not
  be told apart from a genuine empty token. All 3000+ differential trials
  agree with upstream after the fix.

### Added

- `mpl debug`: an interactive protocol-debugger REPL on stdlib `cmd`
  (sqlite3-style dot-commands: `.use`, `.render` with per-segment maps,
  `.tokens`, `.step` for walking boundary detection, `.audit`, `.say`
  multiline entry, `.save`, bounded `.read`, `.quit`; `--script` for
  non-interactive runs). Attaches a checkpoint tokenizer without loading
  weights; operator-visible strings are terminal-escape sanitized.
- `mpl diff-backends`: differential-testing of the emulated stop semantics
  (HF stop-string, vLLM strip/keep, EOS) over one recorded token sequence,
  classifying divergences (`KEPT_VS_STRIPPED`, `FIRING_STEP_DIFFERS`,
  `MIN_TOKENS_GATED`, `EOS_PRECEDENCE`, `HARNESS_NORMALIZATION_RELIED` --
  the last scoped to failed strips so the `agree` verdict is meaningful).
  Grounded in vendors' bug trackers (vLLM #49391/#46113/#47137, SGLang
  #28802, lm-eval #3587); see `docs/RESEARCH_LOG.md` Round 4 Cycle 2.
- Format catalog expanded to 14 families: `kimi3` (K3 XTML, structure
  spot-checked against the live `encoding_k3.py`), `deepseek41`
  (V4.1-Flash chat mode), `glm45` (GLM-4.5/4.6 think variant).

### Fixed

- `HARNESS_NORMALIZATION_RELIED` no longer fires tautologically on
  kept-disposition cells (red-team: it made `verdict="agree"` unreachable
  whenever any stop fired); now reports only failed strips, with a
  regression test for the genuine anomaly.
- `mpl debug` hardening (red-team): terminal-escape sanitization of all
  fixture-derived output, `.read` refuses non-regular files, transcript
  and `.say` buffer memory caps, `.save` path behavior documented.
- `diff-backends` input caps (1MB texts, 131072 token IDs).
- Doctor suggestion-sizing test updated for the 14-family catalog (the
  longest render now exceeds the tiny test model's 64-token window; the
  test pins the exact sizing formula on a 512-window variant).

### Added

- Format catalog expanded from 3 to 11 families, each hand-rendered from
  primary sources (see `docs/RESEARCH_LOG.md` Round 4): `qwen3`, `deepseek`
  (V3/R1 framing), `mistral` (v0.3 release revision), `phi4`, `gemma3`,
  `llama4`, `glm4` (4-9B), `kimi2`. `Format` gained optional
  `user_turn_end` / `assistant_turn_end` / `open_suffix` overrides for
  families whose per-role terminators differ (e.g. DeepSeek's unterminated
  user turn, GLM-4's bare `<|assistant|>` generation prompt). Also fixed a
  pre-existing `UnboundLocalError` that broke the `catalog` subcommand.
- Hypothesis property-based fuzz tests (`tests/test_fuzz_boundary.py`,
  derandomized): stop-overhang suffix completeness, first-firing-step
  minimality against a naive reference, UTF-8 incremental-decode
  round-trips, NFC byte-offset disagreement, byte-fallback token chunks.
- Stop-matrix hardening: the vLLM cell now exposes the competitor's text
  (`StopOutcome.returned_text`), strips the stop string by default
  (`include_stop_str_in_output=False`, the upstream default -- HF always
  keeps it, surfaced per cell as `stop_text: kept|stripped`), and models
  `min_tokens` gating upstream-exact (check skipped while
  `num_output_tokens <= min_tokens`; the find window's negative start
  counts from the end of the text, so a stop fully completed during the
  gate is not refound). FAQ documents the lab's no-implicit-EOS discipline
  vs both backends' defaults and how to match it per backend.
- Special-token literal audit (GHSA-g5f9-3xfg-p9mf): `fixtures build`
  warns on stderr and writes a `<output>.audit.json` sidecar when fixture
  text contains literals colliding with candidate formats' special tokens
  (role-boundary forgery hygiene); `doctor` reports the same as a warning.
- Report upgrades (still one self-contained file, no external assets):
  sortable tables (small inline script, inert-safe), sticky anchor TOC,
  exclusive `<details name>` accordions, SVG budget-frontier sparkline, and
  a tested no-remote-asset property.

### Fixed (observation-count bound, 2026-10-15)

- Red-team residual of the H1/M1/L1 fix cycle: `divergence_section_data`
  now bounds the *number* of recorded observations with the named constant
  `MAX_DIVERGENCE_OBSERVATIONS = 512`. Legitimate runs hand over at most
  200 observations (the experiment fixture cap is 100 search + 100
  held-out fixtures, and only the winner's observations feed the section),
  so real runs are never affected; a hostile report with millions of
  observations is now fixed work instead of open-ended emulation time.
  Over-count input degrades by omission, never by exception: the first 512
  observations are processed in input order and the section records the
  fixed-vocabulary `observations_truncated: true` plus `observations_total`
  / `observations_processed`; the HTML report names the bound explicitly.
  Pinned by `tests/test_cycle11_bounds.py` (boundary N/N+1, first-N order,
  determinism, no-usable-observations still degrades to an omitted
  section). Per-observation bounds (H1/M1) are unchanged.

### Fixed

- vLLM `min_tokens` emulation corrected to upstream-exact semantics after
  a source-level re-check of `vllm/main` `v1/engine/detokenizer.py`
  (negative `find` start counts from the end; straddling-update offset
  logic), replacing an earlier never-fire approximation.
- Report `data-sort` attributes now escape hostile strings (attribute
  injection caught by cross-agent review before release); a regression test
  pins the fix.
- `fixtures build` no longer leaves an orphan fixture file if the audit
  sidecar loses a concurrent-creation race: the just-written fixture is
  unlinked and the collision is reported distinctly from authoring errors.
- Empty output with `min_tokens=0` in the vLLM emulation is labeled
  `no_stop_within_cap`, not `gated_by_min_tokens` (nothing was gated).

- `run` stdout now names the written artifacts: the final JSON line is
  `{"decision": ..., "selected_candidate": ..., "results": "<dir>/results.json",
  "report": "<dir>/report.html"}` so a first run points the operator at the
  report instead of leaving them guessing where it went (consistent with
  `fixtures build`, which already reports its output path).

- `doctor` suggestion now sizes `--max-new-tokens` to the checkpoint's
  declared window (`doctor._longest_prompt_tokens`): the longest fixture
  prompt rendered with every catalog candidate is encoded with the
  checkpoint tokenizer, and the suggested budget is the largest value (up
  to 64) that still fits prompt + budget within the window. When even the
  longest prompt fills the window, the suggestion keeps `--max-new-tokens 1`
  and warns to shorten the fixtures or use a larger-window checkpoint.
  Without a measurable tokenizer the suggestion keeps the default 64.
- Failed-run diagnosis: `run_experiment` summaries carry the sanitized
  `failure_code`, and the report's decision banner names it with operator
  guidance ("Failure diagnosis"). `core.evaluate` now passes through the
  built-in backend's fixed-vocabulary error codes (`context_limit_exceeded`
  and friends) via an allowlist; arbitrary backend text still collapses to
  `backend_reported_error`, so the sanitization boundary holds.
- Per-candidate response boundaries (`run --boundary-map NAME=ID,ID`,
  repeatable; `doctor --boundary-map` for pre-flight vocab checks):
  each format hypothesis is measured with its own end-of-turn marker
  instead of one sequence for all candidates, with `--boundary-ids` as
  the default. The selection rule is unchanged (exactly one candidate
  passing every search fixture under its own boundary; ties and failures
  abstain); the held-out stage, stop matrix and budget frontier use each
  candidate's own boundary, and every search entry records its
  `boundary_token_ids`. Unknown or duplicate candidate names fail fast.
- `fixtures build` (`model_protocol_lab/fixtures.py`): compile a compact
  authoring CSV (one row per fixture: `id,group,partition,expected` plus
  `user_1,assistant_1,...` message columns) into the strict fixture JSON.
  The search/held-out discipline (ID uniqueness, group non-overlap,
  identical-message leakage, NFC-normalized) is enforced at build time
  with row-numbered errors; the emitted JSON is round-tripped through the
  strict loader before it is returned, so a built file satisfies the
  schema by construction. Output is never overwritten and is written
  owner-only (0o600); `examples/fixtures.csv` builds to the equivalent of
  `examples/fixtures.json`.
- Richer report views (still a single file, no scripts or remote assets):
  a per-fixture x candidate outcome grid (✓/✗/– with the selected
  candidate starred), decisive fixtures (fixtures passed by exactly one
  candidate while all others failed -- the evidence the verdict rests
  on), per-candidate token-budget pass-curve sparklines in the frontier
  section, and a boundary-IDs column in the candidate table.
- Byte-space HF stop-string matching (`backends._hf_byte_token_mapper`,
  `LocalHFBackend.hf_stop_token_bytes`, threaded through
  `emulate_hf_stop_string`/`stop_matrix`/CLI): for byte-level and
  byte-fallback decoders the HF emulation now matches on raw token bytes
  with the stop string UTF-8-encoded, mirroring current transformers (the
  byte-space fix for upstream issue #46519); tokens the byte table cannot
  represent fall back to the isolated decode. Differentially verified
  against the real `StopStringCriteria`, including the byte-fragment shape
  where the old decode-string path stayed silent and the oracle fires.
- Token-budget robustness frontier (`experiments.budget_frontier`, always-on
  `run` diagnostic, new HTML section): recomputes the search-stage decision
  at every smaller token budget from the recorded outputs -- exact under
  greedy decoding, no extra model calls -- reporting per-candidate minimal
  passing budgets, the pass-count step curve, and the budget ranges where
  the decision or winner would have differed (`flip_ranges`,
  `budget_robust`).
- `doctor` next-command suggestion: a clean `doctor` with `--dataset` and
  `--boundary-ids` now carries a `suggestion` with the exact `run`
  invocation, `--max-context` filled from the checkpoint's declared window
  and paths shell-quoted; the format family stays an explicit placeholder.
  `examine_model` also reports `model.context_window`.
- `docs/FAQ.md`: troubleshooting and interpretation Q&A grounded in
  documented behavior, linked from README and `docs/USAGE.md`.
- Template-conformance diff (`core.template_diff`, `doctor.template_conformance`,
  surfaced in `run` reports): each hand-rendered hypothesis is compared as an
  exact token-ID sequence against the checkpoint tokenizer's own
  `apply_chat_template` rendering of the same messages, reporting the divergent
  token-ID subsequences and their positions (empty diff when byte-identical);
  "no template declared" is reported gracefully and never fails the run.
- Failure-mode taxonomy (`experiments.classify_observation`/`failure_taxonomy`,
  cited in the report's decision banner): every non-passing observation is
  classified into the closed set `no-boundary-in-N`, `boundary-text-mismatch`,
  `eos-without-boundary`, `held-out-divergence`, `backend-error`, with
  per-candidate counts; `run_experiment` accepts an optional `eos_id`
  (the CLI takes it from the checkpoint tokenizer).
- Stop-behavior isolation matrix (`experiments.stop_matrix`, emulations in
  `backends.py`, surfaced in `run` reports): the frozen winner's recorded
  outputs are re-measured under emulated HF `StopStringCriteria` overhang
  matching, vLLM detokenizer earliest-completion truncation, and EOS-appended
  stop semantics, reporting per-fixture pass/fail and which semantics flip the
  verdict. Emulations are post-hoc truncations (exact for greedy decoding).
- Cross-tokenizer boundary portability (`core.check_boundary_portability`,
  `doctor --reference-model`): the boundary marker text is re-encoded with a
  second checkpoint's tokenizer and reported portable/non-portable with both
  ID lists; non-portability is informational (`mismatch`), never a failure.
- Prompt-boundary sensitivity sweep (`experiments.prompt_sensitivity_sweep`,
  `run --sensitivity-sweep`/`--max-drop-bytes`, `backends.TruncatedPromptBackend`,
  `core.truncate_text_tail`): re-runs search with each prompt truncated
  mid-token at every depth, reporting the depths where the winner changes.
- `doctor` CLI command: pre-flight validation of checkpoint assets and fixture
  files without loading model weights (`model_protocol_lab/doctor.py`).
- `Observation.boundary_text_match`: diagnostic cross-check recording whether
  the decoded output ends with the decoded boundary text, flagging the known
  tokenization-mismatch false-negative mode. Never affects the pass criterion.
- `candidate_fingerprint` in search-stage results (sha256 over the canonical
  format JSON), surfaced in the HTML report.
- Redesigned HTML report: decision banner with per-decision explanation, run
  configuration section, pass-rate heatmap with bars and text labels, held-out
  stat cards, WCAG AA contrast (minimum 6.81:1), responsive layout, print
  stylesheet; still a single file with no external assets and a strict CSP.
- Committed synthetic sample report (`examples/sample-report/`) with a
  byte-identical regeneration golden test.
- CI workflow (`.github/workflows/ci.yml`): lint + typecheck on 3.12 without
  optional deps, full tests on 3.11/3.12/3.13 with the `hf` extra, dependency
  and static security audit (`pip-audit`, `bandit`), packaging build check;
  weekly scheduled run. Actions pinned to SHAs.
- Pre-commit config, Dependabot config (pip, github-actions, pre-commit),
  `CITATION.cff`, `CONTRIBUTING.md`, issue and PR templates.
- Property-based tests (hypothesis) for dataset loading, fixture separation,
  boundary parsing, and adversarial JSON inputs.
- HTML report upgrades, still a single self-contained file with no external
  assets: sticky section table of contents with `:target` highlighting;
  click-to-sort tables via one small inline script (SHA-256 hash-allowlisted
  in the report's Content-Security-Policy -- the report reads identically
  with scripting disabled); mutually exclusive `<details>` accordions via
  `name=`; inline-SVG pass-curve sparklines for the token-budget frontier
  (same quantized data as the text sparklines, prints and scales reliably).
- Red-team (follow-up, 2026-10-15): `diff-reports` config-drift field
  reached stderr unsanitized -- the `planned:<candidate>` drift field is
  built from the raw candidate name, and `render_summary` interpolated the
  field raw, so a hostile candidate name with ANSI/OSC escapes reached
  stderr (confirmed live). Fix: the field is passed through the existing
  `_display_id` sanitizer at the render loop, which covers every drift
  field type (planned:, fixtures:search/held_out, and the fixed config
  fields). Pinned by a regression test in
  `tests/test_cycle13_diffreports.py` (hostile candidate name in a
  planned-drift entry -> no raw escape bytes in the rendered summary).
- Red-team (follow-up, 2026-10-15): the README test-count pin test never
  inspected `proc.returncode`/`proc.stderr`, so a pytest collection error
  surfaced as the misleading "could not parse pytest collection count".
  Fix: the test now asserts `proc.returncode == 0` first, and both
  failure messages include the last ~2000 characters of stderr/stdout so
  CI collection failures are debuggable from the test output alone.

### Changed

- `pyproject.toml`: PEP 639 license metadata (`license-files`), dev/hf extras,
  ruff/mypy/coverage configuration (ruff `S` rules enabled).
- Report outputs now use restrictive permissions (directory `0o700`, files
  `0o600`, exclusive creation).
- `inspect` reports the fixture validation reason instead of a generic error.
- CLI surfaces sanitized error codes (`ValueError` vocabulary, `local_*`
  backend codes); `--boundary-ids` accepts ASCII digits only.
- Dataset errors identify the fixture (`search[i]`/`held_out[i]`);
  deeply-nested JSON, non-UTF-8, and char/block-device fixtures raise
  `ValueError` in the module's error vocabulary.
- README status: "unexecuted alpha" → tested state with evidence pointers; new
  "How this differs" section grounded in primary sources.

### Fixed (third hardening round, red-team, 2026-10-13)

- **Red-team round 3 — HF stop emulation:** `_hf_overhang_match` missed the
  tensor implementation's end-overlap class where the stop string ends
  *inside* the final token (e.g. token `" world"`, stop `"or"`); the stop
  matrix systematically under-reported HF stops. Now mirrors
  `_stop_string_get_matching_positions` exactly — differentially verified
  against the real `transformers.StopStringCriteria` (1500/1500 random
  trials on byte-level BPE, exhaustive 256-combination scan, zero
  divergences). Known residual: per-token `decode` strings vs HF's cleaned
  vocab strings / raw bytes can diverge on UTF-8-fragment tokens
  (documented in `docs/USAGE.md` §8.2).
- **Red-team round 3 — `template_diff` algorithmic DoS:** adversarially
  fragmented inputs made difflib super-quadratic (~45 s at n=2000, ~cubic
  scaling). The matching-blocks loop now runs under a 10 s wall-clock
  budget and degrades to `ValueError("template_diff_too_fragmented")`
  (the conformance check marks the pair `"unavailable"`); output is
  byte-identical to unbounded difflib on ordinary inputs.
- **Red-team round 3 — uncapped tokenizer loads in `doctor`:** the
  reference-model portability check and `template_conformance` loaded
  `tokenizer.json` via HF with no 128 MB pre-load cap (the round-1 fix
  covered only `LocalHFBackend`). New `_tokenizer_file()` helper enforces
  the cap at every loader call site; oversized files degrade to the fixed
  `"skipped"`/`"unavailable"` codes without parsing.
- **Red-team round 3 — hostile Jinja chat templates:** a checkpoint
  template rendering unbounded text (`{{ 'x' * 10**8 }}`) OOM-killed the
  conformance worker. Template source and rendered output are each capped
  at 1 MB chars, degrading to `"unavailable"` (`"chat_template_too_large"`);
  CPU burn inside the Jinja render itself remains the same exposure as HF's
  own `apply_chat_template` (documented residual).
- **Round-3 test hygiene:** the new `test_round3.py` broke the `[dev]`-only
  suite (7 classes imported the HF stack at test time with no skip guard);
  added the `HAS_HF` module guard so the README quick-start path is
  skip-clean again.
- 9 new regression tests (361 total, all passing, 98% line coverage).

### Fixed (third hardening round, audit, 2026-10-13)

- **Audit:** `doctor`'s config-read failure path returned a non-uniform report
  shape (missing `assets`/`special_tokens`/`added_tokens`) — now uses the same
  `_model_result` wrapper as every other early failure, with the already
  computed asset manifest attached; `_read_json` normalizes raw
  `UnicodeDecodeError`/`JSONDecodeError`/`RecursionError` from inspected asset
  files to the fixed `invalid_asset_json` code instead of leaking raw
  codec/parser text into doctor check details (mirrors
  `datasets.parse_dataset`); `run_experiment` rejects a backend missing the
  `fingerprint` attribute with `ValueError` instead of a raw `AttributeError`;
  `evaluate` compares NFC-normalized fixture IDs for uniqueness, closing the
  NFD/NFC evasion gap that round 2 fixed only in `Split`;
  `prepare_report_dir` never chmods through a symlinked path component
  (`os.chmod` follows links — the old code could tighten permissions on a
  directory outside the requested tree).
- 7 new regression tests (231 total, all passing, 97% line coverage held).

### Fixed (second hardening round, 2026-10-13)

- **Audit:** stock GPT-2 checkpoints failed with the CLI default
  `--max-context 2048` and the cause was swallowed into the generic init
  failure — now fails fast with the distinct, actionable code
  `local_context_limit_exceeds_declared_window` (documented in
  `docs/USAGE.md`); `run_experiment` validates `boundary`/`cancel`/backend
  fingerprint types up front instead of raw `TypeError`s; `evaluate` rejects
  non-`Event` `cancel`; `doctor` validates `boundary_ids` element types and
  returns a uniform report shape (always with `assets`/`special_tokens`/
  `added_tokens`) on early failures; `load_dataset` rejects non-path input
  with `ValueError`; corrected the false `candidate_fingerprint` docstring
  (the name is part of the payload).
- **Red-team round 2 (2026-10-13):** NFD/NFC variants no longer evade the
  fixture-ID uniqueness or cross-split leakage checks (`Split` compares
  NFC-normalized keys; stored data stays byte-exact); terminal escape
  sequences stripped from fixture IDs in `inspect`/`run` stderr warnings.
- **Docs:** the 3 hf-dependent tests that failed under a `[dev]`-only
  install now skip cleanly, so the README quick-start path is green without
  the heavy `hf` extra; `docs/USAGE.md` documents the GPT-2 context-window
  requirement and NFC-normalization behavior.
- 11 new regression tests (224 total, all passing, 97% line coverage held).

### Fixed

- `LocalHFBackend._directory`: `FileNotFoundError` and symlink loops now
  surface as `ValueError("invalid_local_directory")` instead of leaking OS
  error text.
- `evaluate()`: per-attempt helper closures no longer risk stale loop-variable
  capture (state passed explicitly).
- Tokenizer file size is re-checked before the HF loader parses it
  (defense-in-depth for the 128 MB JSON cap).
- **Red-team round (2026-10-12):** named-FIFO hang in `load_dataset` (now
  refuses all non-regular files via `O_NONBLOCK` + fd `fstat`); output
  directory now claimed before backend init and released on failure;
  `candidate_fingerprint` normalized to match `local_repairs` dedup;
  report parent dirs all 0o700; `doctor` tokenizer-deep failures sanitized;
  empty-`expected` fixtures warn in `inspect`/`run`.

### Added

- SGLang column for `mpl diff-backends` (implements the Cycle 1 research
  recommendation): new `sglang_stop` emulated semantic
  (`backends.emulate_sglang_stop`, a port of SGLang's
  `Req._check_str_based_finish` with `DetokenizerManager.trim_matched_stop`
  leftmost-occurrence stripping; deliberately takes no `min_tokens`
  parameter -- SGLang's `min_new_tokens` only clips the length budget and
  the finish path never consults it) plus three new divergence classes:
  `MULTI_STOP_SELECTION` (high; SGLang first-listed vs vLLM
  earliest-completion multi-stop selection, vLLM PR #49391),
  `NO_MIN_TOKENS_GATE` (medium; the SGLang column on `MIN_TOKENS_GATED`),
  and `STR_OVER_EOS_PRECEDENCE` (high; same-step stop+EOS tie where
  SGLang's shipped #28802 fix gives the stop string the win while TGI's
  documented precedence gives EOS the win). The report's "Backend
  divergence" section renders the new classes with severity badges and a
  "SGLang stop" matrix column. Deliberately no TGI cell: every TGI stop
  rule is covered by composition of the existing cells (documented in
  `USAGE.md` §11); SGLang `stop_regex` gets a USAGE note only. Pinned by
  `tests/test_cycle10_sglang.py` (27 tests).

## [0.1.0a0] — 2026-10-12

Initial source snapshot: renderer, evaluator, catalog, local HF adapter,
experiment orchestration, reports, CLI, fixture schema, docs and test source.
Unexecuted at release of the snapshot.

