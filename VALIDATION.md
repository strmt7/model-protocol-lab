# Validation status

The [status and implementation plan](docs/STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)
links the newest verified commits, hosted jobs, local artifact rehearsals,
and remaining release gates. The dated entries below retain their original
source and test scope.

The DeepSource GitHub-only diagnostic observed the public repository's
exact `9913ec7` suite 128641894948 and run 145845792563 without
`GITHUB_TOKEN` or `GH_TOKEN`. The provider's completed skipped
analysis explicitly reported exhausted quota. The focused offline
controls distinguish that observation from missing or pending suites,
GitHub HTTP access/rate limits, inconsistent pagination, app/source
mismatch and ordinary completed checks. The full gate retains unknown
findings on quota skips; a failed analysis with an empty inventory
cannot pass. The existing CodeQL receipt schema remains unchanged.

The hosted native precision verifier authenticates the original
Actions ZIP against exact candidate, attempt, job and upload metadata.
It validates the four expected bounded members, their digests and
the separate native and base-layer observations without extracting files.
The same bounded archive primitives retain the CodeQL verifier's
existing contract. Actual original Windows and CodeQL archives from
two preceding exact commits verified, and negative controls preserve
verified failure, missing evidence and incomplete base execution.

The independent full allocation trace identified the implicit cleanup
observation at the manually acquired serving fixture in
`tests/test_w2_wave10.py`. Exact direct-call review found a second
manual caller in the asset-size test. Both now unwind the registered
cleanup stacks on ordinary completion and setup failure; all four
baseline/revised controls agree on the expected fixture error and
verify directory release in the revised test.

The remaining fixture-ownership pass checks all direct
`TemporaryDirectory` acquisition sites in the test modules. Twelve
ordinary setup-failure controls on the baseline retain their directories;
the revised fixtures remove them before implicit cleanup. Two controls
also expose retained process-wide output redirects and fake-module state
on the baseline and verify exact restoration on the revised fixture.
The scratch-construction helpers register cleanup before writing files
or starting Git. Four added tests exercise failure paths; all 371
existing test definitions in the eight changed modules retain their
original AST. These observations do not attribute any unrelated
resource warning to a particular fixture.

The Windows native precision check isolates the two existing ordinary
FP32 and BF16 controls and the capability probe in distinct processes.
A zero exit is insufficient without the expected executed test result.
Native or ordinary exits, timeouts and invalid evidence retain the
combined log digest, byte count and exact process return code where
available. The full base-layer collection and execution remain
mandatory after either terminal native verdict. The new check
adds evidence, not a capability claim or a release-policy exception.

The test-quality checkpoint registers directory cleanup at acquisition
for 30 fixture classes across 11 modules. Actual instance and class
setup failures leave the original directories present and remove them
on the revised fixture, with the same exception and test counts. The
new regression checks explicit removal before garbage collection. The
localized 5,000-token comparison uses a one-second logical budget of
10,000 clock reads, preserving exact alignment and both existing real
timeout controls. It consumes 8,011 clock reads on each supported
Python series. Independent real-time measurements preserve the exact
production deadline and result; they are measured host observations,
not universal timing guarantees.

The optional native CPU dependency qualification is now a separate
release-policy observation. Exact candidate metadata identifies the
known blocked pin, an unknown or dynamic scope, an unavailable project,
or an explicitly excluded native package dependency. The policy accepts
no unreviewed native dependency as qualified. The seven added regression
cases verify the refusal and local readback independently of successful
product workflows. The exact machine policy does not change the serving
runtime's admission or the historical CPU inference observations.

The isolated development-tool update retains the exact scientific
runtime and protocol sources. The corrected locks and actual
installation receipts cover the audited tool environments,
the 95-package browser closure (Chromium revision 1255), and the
124-package code-search closure. The latter's installation and
index state are scoped to the complete lock and native interpreter
identity; successful search receipts require bounded valid results
from the indexed source set. The actual scoped fixture replay
verified installation reuse and three indexed files. The updated
documentation toolchain preserves all 70 rendered article signatures,
including 86 literal code blocks. These are development-tool
qualification results, not model or GPU support claims.
Two simulated Crawl4AI lock-runner tests now stub virtual-environment
creation as well as the package runner, asserting the exact interpreter
path and subprocess arguments. Their measured combined runtime fell
from 3.881 seconds to 0.006 seconds on the qualification host. Actual
installation and browser qualification remain separate executed checks.

The documentation and CLI declaration refactor clarifies 230 callable
contracts across 56 modules without changing their executable syntax
trees. The parser-only layer preserves all 66 original definitions
across its two modules, with 21 parser nodes, 177 argument records and
63 help/default/error cases exact on Python 3.11, 3.12 and 3.13.
The 97-module inventory at that checkpoint retains 1,040 public docstrings,
899 explicit parameter sections with zero declaration issues, and
41 remaining stylistic result-review targets. The 1,024 evaluator
cases, 2,124 tokenized rows and generated sample-report bytes match.

The model-forward cache interface is selected from the explicitly
declared signature, without a retry or a version guess. Actual
CPU checkpoints on Transformers 5.22.1 and 5.24.0 preserve all 178
precision and 96 choice forwards per runtime and exact report,
journal and operation bytes. The latter uses the new `cache`
spelling without the deprecation warning. The minimum 4.57.1
replay preserves the 96-forward choice report and six
template-conformance pairs. Both direct generation policies,
batch/solo IDs and cancellation remain exact. Two new-runtime
first-scoring-forward interruptions preserve the cancelled
reports and start no later backend callback. The serving-budget
controls separately verify an executed cold arm and an unavailable
reset, with one sink refusal and a valid report mirror in each case.
[Cache interface research](docs/RESEARCH_LOG.md#2026-12-05-follow-the-declared-transformers-cache-interface)

The dependency contract checks the matching Ruff version and selected
wheel hash across the contributor and CI locks, hook and development
extra. The complete PEP 751 license roster matches its package names
and versions. Dependabot posture checks protect the ordered dependency
families and unchanged cooldown. The return-contract pass covers 57
callables in six modules. Their syntax trees match after removing
docstrings, and the inventory records 271 remaining result-review
targets. All 1,040 public-named callables retain docstrings. The
explicit-section audit checks 729 Parameters sections against signature
order; none requires declaration review.

The choice alignment control compares 64 model inputs across two
candidates and eight fixtures, retaining every choice score and verdict
while removing 64 repeated prompt encodes and 64 repeated prompt decodes.
The readiness diagnostics control keeps bounded private failure logs and
preserves its public failure receipt.

Causal scoring matches exact result bits and refusals in 35 paired CPU
controls. On float32 logits with 512 prompt positions, eight target
positions, and a 49,152-entry vocabulary, the profiled float64 conversion
decreased by 201,326,592 bytes. The scorer still checks the full logits
tensor for non-finite values.
[Scoring memory research](docs/RESEARCH_LOG.md#2026-12-05-score-only-the-causal-target-rows-in-float64)

Finite extreme logits saturated eight precision likelihoods and eight
expected-answer likelihoods in paired controls. The precision comparison
retains eight generation pairs and omits the saturated arm scores.
Expected-answer rows record `non_finite_score` and abstain from aggregation.
Both panels serialize as strict JSON. Stops during alignment and the final
forward leave the interrupted candidate out of the diagnostic summary.

Eleven paired controls interrupted the shared scorer, choice audit,
or precision comparison at tokenization, alignment, generation,
and scoring boundaries. Each stopped path reports `cancelled` and
starts zero backend callbacks after the event. All three ordinary
controls preserve full results and request traces.

The assistant-prefill controls stopped the direct stage and CLI probe
at entry, prefix encoding, prefix decoding, and generation. No
backend call started after the event. An interrupted panel retains
completed candidate cells and reports `cancelled`. The ordinary
direct and CLI traces match the preceding checkpoint.
[Assistant-prefill diagnostic](docs/USAGE.md#818-assistant-prefill-sensitivity-prefill)

Two stop controls interrupted the advisory boundary comparison at its
first and second decodes. Both retained the completed answer and exact
token boundary. The first stop also skipped the remaining decode.
Seven concurrent backend-error controls kept their failure details.
[Boundary diagnostic](docs/USAGE.md#4-establish-the-response-boundary)

Two batch-invariance regression cases exercise nine stop positions and
outcomes, including tokenization, capability lookup, a final failed solo
request, and successful or failed batch calls. All nine paired stop
controls record `cancelled` and skip later work. The nine ordinary
controls preserve the results and call traces from `c4db250`.
[Batch audit contract](docs/USAGE.md#821-batch-invariance-audit-batch_invariance)

`python -m pytest --collect-only -q -p no:cacheprovider` collected
**11,399 tests** with the hashed `dev-hf` lock (re-measured
2026-12-25 after cycle 292 added the wave-19 diff-gate
denominator-integrity plants).

A controlled December 3 probe reproduced false search flips when only the
primary run's held-out label changed, including all three option-position
conditions. The corrected analysis keeps the original run label and
compares search verdicts. On the pinned
SmolLM-360M-Instruct CPU replay, all seven genuine flips persisted across
perturbation, healing, hierarchy, and prefill. Search, held-out results,
portfolio, and forward-work accounting matched. A position-only replay
preserved three more measured changes. The four sealed report pairs
passed all 14 checks each. [Model and fixture settings](docs/REAL_CHECKPOINT_VALIDATION.md#native-chatml-on-cpu-2026-11-30)

## Evidence — December movement and wave-17 repairs, cycles 247–253 (executed 2026-12-17 → 2026-12-19, Python 3.12.3, Linux x86-64)

Cycle 250 repaired the wave-17 frontier surface
(BH17-1..12): the safe budget floor, budget robustness,
the boundary-audit rates, and the held-out floor are
recomputed from the recorded spans, counts, and minima
instead of trusting stored derivations (absent spans
previously earned floor 1; a stored floor of 10^9 rendered
a pass outside the sweep; a forged zero boundary rate
diffed `both/unchanged`). One point rule bounds counts by
the distinct-fixture total across the series, margin,
chart, and winner-table paths; duplicate point and
decision budgets are rejected. Rendering is shape-gated
(no raw `TypeError` from truthy non-list payload fields),
flip-span attribution resolves by bisection, oversized
integers degrade to placeholders, bidi controls are
stripped by the reporting definition as by every sibling,
and chart text names the first step's own budget. Both
diff oracles mirror the strengthened validators; the
committed sample report regenerates byte-identically.

Cycle 252 repaired the wave-17 lock hash-truth surface
(BH17-33..39): the manifest-vs-PyPI check runs in CI's
networked security job and the local-CI security lane, so a
consistent lock+manifest forgery fails on every push instead
of satisfying every offline guard. The manifest schema is
`lock-hash-truth-2` with per-file digests (wheel identity
binds filename-to-digest, yanked files recorded, fetched
payload identity verified), its reader refuses duplicate
keys, inexact shapes, and empty release sets, the lock
roster is pinned exactly, zero-pin locks refuse, all three
lock parsers share one fullmatch hash grammar (the smuggled
`--extra-index-url` shape refuses everywhere), and the
split-branch sweep samples patch points derived from the
markers under sweep.

Cycle 253 repaired the wave-17 report-robustness surface
(BH17-17..20): report nesting is budgeted at
`MAX_REPORT_DEPTH` for its recursive consumers (the loader
and admission refuse over-deep payloads with fixed codes;
the recompute comparison is iterative and total over
depth). `save_report` admission mirrors the reader's
core-shape contract and refuses nested non-string keys, so
written pairs round-trip by construction. The diff and
exec dispatchers map every wrong-typed argument to their
documented exit codes, a junit path can no longer overwrite
a compared input, the exec `--results` loader shares the
results reader's duplicate-key/nonfinite/depth discipline,
token ids are bounded to 2**31, and the cycle-195 mutation
gates fail loudly on anchor drift.

Cycle 251 repaired the wave-17 specials surface
(BH17-21/25..32): declared specials resolve from
`tokenizer_config.json` and `special_tokens_map.json` (map
wins conflicts, execute-verified against the serving load),
all seven roles plus `extra_special_tokens` are registered
in serving order with the post-condition verified, and
present-but-invalid declarations fail closed instead of
rendering unplumbed. A standalone `chat_template.jinja`
wins over the config string and is scanned, rendered, and
fingerprinted. EOS resolution unions the tokenizer role,
config and generation-config id declarations, and the
declared eos string; reports record `eos_token_ids`, the
configuration digest binds the set, and `verify` rejects a
stored set that disagrees with the primary. The sample
report's delta is exactly the new `eos_token_ids` field and
the digest that binds it.

Cycle 249 repaired the wave-17 evidence-integrity core
(BH17-13/14/15/16/22/23/24): the diff gate and the
`identical` verdict recompute the stored decision from the
recorded evidence (a forged `compatible_on_fixture_set` over
failing candidates previously gated as `improvement`, exit 0,
while `verify` rejected it), zero-evaluable and
dropped-entry comparisons cannot read identical, candidate
verdicts bind to their observations, duplicated candidate
names degrade to `unknown` with no evidence, marker
isolation reports `unavailable` on zero measured probes, the
template probe's inconclusive aggregation covers the
role-arm denominator (protocol version 2, TinyLlama evidence
re-banked clean 8/8), and template conformance applies the
majority rule. Both diff oracles (cycle 67, cycle 27) mirror
the new semantics and agree on 840 + 800 replicated fuzz
pairs; seven named mutants are killed by the new regression
tests; the committed sample report was regenerated, its only
delta being the new marker-isolation `detail`/`n_unavailable`
fields (the HTML rendering is byte-identical).

Cycle 248 retired the facades' incidental monolith-parity names:
an AST census over package, tests, tools, and examples (every
alias binding, attribute access, patch-string, and dynamic
channel) found 37 names — stdlib/typing parity imports, the two
walrus leaks `diff_key`/`reason`, and the parity-only
`diffreports.INSTRUMENTS` — with exactly one importer site in
the tree, repointed to `bisect` directly. The registry-table
comprehensions in `diffreports_core` became explicit-loop
helpers with value-identical output, and three new pins in
`tests/test_w7_facade_surface.py` hold each facade's `__all__`
to its deliberate re-export set (1115 / 134 / 315), each proven
against a named mutant. The cycle67/cycle27 diff oracles pass
unedited and the sample report regenerates byte-identically.

Cycle 247 broke the package import graph's 17-module strongly
connected component (and the pack↔verify 2-cycle) that lazy
call-time imports had been holding together: the frontier
mathematics moved to a `frontiermath` leaf, the confidentiality
and answer-collision cell validators moved to their instrument
modules, the cache-profile payload validator gained a producer
copy in `cacheprofile`, the serving fidelity section and analysis
moved to `servingbackends`, the surface-noise diff and the bundle
verification dispatch moved to the CLI layer, and the two family
dispatchers (`diff_reports`/`render_summary`/`run_diff_reports`,
`render_html`/`save_report`) moved to `diffreports_dispatch` and
`reporting_dispatch`. Tarjan over the all-import graph now reports
no SCC in either graph, pinned by `tests/test_cycle247_scc_pin.py`
(including first-import subprocess checks for every formerly
cyclic module and a synthetic back-edge sensitivity control; a
reintroduced lazy back-edge was executed against a disposable copy
and the pin failed as designed). The sample report regenerates
byte-identically (verified twice with `__pycache__` cleared
between runs), facade `__all__` counts are unchanged (diffreports
1130), and the cycle also repaired two vacuous mutation gates in
`tests/test_cycle195_choiceaudit.py` whose anchors lived in a
family module the old harness never mutated — the repaired gates
run a passing control and a caught mutant. One scanner exclusion
was removed with the deleted lazy import (marker census noqa
252 → 251).

## Evidence — continuous development, cycles 10–246 (executed 2026-10-14 → 2026-11-11, with dated updates through 2026-12-20; Python 3.12.3, Linux x86-64)

Consolidated record for the continuous autonomous development period
(2026-10-14 → 2026-10-25). All commands run from the repository root in
the project's `.venv` (torch 2.15.0+cpu, transformers 5.22.1, hypothesis
installed; the `[dev]` extra now includes `pytest>=8.0`).

Platform: CI tests Linux x86-64 for the full suite; a cross-OS smoke
workflow (cycle 210) additionally verifies install plus the offline
CLI on macOS and Windows; a Windows portable workflow (W3-6)
additionally installs the hashed dev-hf lock on Windows and collects
and runs the base test layer there (the manifest-defined base layer
under pytest — not the full suite, and not its coverage gate) —
the MCP server's SIGALRM budget and doctor's resource fallbacks
degrade there (checkpoint-template rendering does not: since
W4/RR-10 it runs in an owned worker process whose deadline the
parent enforces on every platform).

- `python -m unittest discover -s tests -t .` — **8281 tests (cycle 207,
  2026-10-25; both runners agree exactly). Cycle 106 closed the pytest-only gap: 9 test files that
  unittest silently skipped (2533 pytest-style test executions) were
  converted to `unittest.TestCase`, which pytest also runs. Both runners
  now execute the full suite. Includes 29 format families (chatml, llama3, llama4, gemma, gemma3,
  gemma4, qwen3, qwen38, deepseek, deepseek41, mistral, mistral_large,
  phi4, glm4, glm45, glm53, kimi2, kimi3, kolibri, lfm25, nemotron35,
  muse_glimmer, muse_spark, laguna, ling, k2horizon, hy4, minimax3,
  nanbeige42), the `debug` REPL, `diff-backends` (HF/vLLM/SGLang),
  `exec-backends` (llama.cpp serving-stack measurement, cycle 243),
  `diff-reports`, `doctor --portability-matrix`, the teacher-forced
  log-likelihood diagnostic, the fixture-loader contract fuzzer
  (`fixtures fuzz`), the scorer-lens regrade (`run --scorer-lens`),
  the candidate aliasing audit (`run --aliasing`),
  the behavioural template probe (`doctor --template-probe`),
  the prompt-repetition probe (`run --repeat`),
  the distractor-dilution probe (`run --distract`),
  the leading-claim caving probe (`run --leading`),
  the numeric surface-form probe (`run --numform`),
  the date-line sensitivity probe (`run --dateline`),
  the multi-turn drift probe (`run --multiturn`),
  the question/payload placement probe (`run --placement`),
  the choice-scoring audit (`run --choice-audit`),
  the load-precision probe (`run --precision`),
  the verbalized-confidence probe (`run --confidence`),
  the context rotation probe (`run --rotate`),
  the instruction-density ladder (`run --density`),
  the schema field-order probe (`run --field-order`),
  the token-depth sensitivity sweep (`run --token-depth-sweep`),
  the canonical-form sensitivity probe (`run --canonical-form`),
  the antonym-negated definite-description probe (`run --negation`),
  the instruction-distance probe (`run --instruction-distance`),
  the history-frame probe (`run --history-frame`),
  the interior word-loss prune-sweep probe (`run --prune-sweep`),
  the record-notation probe (`run --record-notation`),
  the confusable-skeleton substitution probe (`run --confusable-skeleton`),
  the compatibility-form substitution probe (`run --compatibility-form`),
  the typographic-emphasis probe (`run --typographic-emphasis`),
  the real batched generation path behind the batch-invariance
  audit (`LocalHFBackend.generate_batch`, cycle 192),
  and differential-verification suites with
  mutation gates for every module.
- `coverage run -m unittest discover -s tests -t .` +
  `coverage report --fail-under=95` — **passes; precise coverage
  95.2412% (cycle 242, 2026-11-09)**. The gate compares the
  rounded display percentage against 95; the precise figure is
  recorded here so the margin above the 94.5 rounding edge
  (+0.701) is auditable rather than inferred from the display.
  Cycle 243 moves both figures: the R3 build's first cycle —
  the serving-stack protocol spine and llama.cpp backend
  (`servingbackends.py`, the 75th source file; `exec-backends`;
  the opt-in `serving_backends` section with its fresh
  diff-reports mirror) — added 1,580 statements
  (42,652 → 44,232) and 1,552 covered statements
  (41,116 → 42,668), for a precise figure of
  95.30249218346842%, with the suite count at 9,602. The new
  module measures 99.36% — no missing lines; nine branch arcs
  unexercised, enumerated from the coverage JSON rather than
  rounded away. The 86 new
  spec-cited tests in `tests/test_cycle243_serving_backends.py`
  run against a hostile fake of the documented b12182 surface;
  the probe and cache claims themselves were executed against
  the real b12182 binary at build start (C-1: unauthenticated
  /props, /slots and slot erase all 401; arms cold 0 / warm 14 /
  post-erase 0 / re-warm 14 under the ratified launch line).
  Cycle 244 moves both figures again: the wave-8 fix cycle —
  the stored-value magnitude-validation fixes (entry-value
  gates in the `boundary_audit`, `selection_robustness` and
  `transfer` mirrors; shape gates in the frontier validator;
  float-convertibility admission for every stored count or
  measured value a consumer converts, composed products
  included; the renderers' safe-conversion convention
  completed uniformly; the MCP hardening-notes invalid-input
  class restored) — added 229 statements (44,232 → 44,461)
  and 236 covered statements (42,668 → 42,904), for a
  precise figure of 95.35207221373815%, with the suite
  count at 9,676. One guard fallback remains unexercised,
  enumerated rather than rounded away: the
  template_robustness section helper's OverflowError arm,
  whose genuine payload requires a full stage run. The 74
  new spec-cited tests in
  `tests/test_cycle244_fixwave8.py` fail on the pre-fix tree
  (149 failing items) and pass on this one; the overflow
  class is closed by execution on three sweep arms (897
  int-leaf patterns, the float-leaf widening patterns, and
  bulk widening — zero raises after the fix).
  Cycle 234 moves neither figure: a test-infrastructure and
  dependency-hygiene cycle changed no package code, and its
  gate reproduced the precise figure exactly —
  95.08321460950654% (39,946 of 41,490 statements), with the
  suite count unchanged at 9,378. The cycle-231 census test
  now derives from the vendored, SHA-256-pinned
  UnicodeData.txt (15.0.0) in `tests/data/` and fails closed
  without it; it previously read a workspace-local copy when
  present and silently fell back to the host `unicodedata`,
  so its hardcoded counts failed deterministically on CI's
  3.11 (UCD 14) and 3.13 (UCD 15.1) legs — the defect behind
  the red 3.11/3.13 closing legs of cycles 231–233, verified
  fixed by execution under real 3.11.18 (UCD 14.0.0) and
  3.13.18 (UCD 15.1.0) interpreters (101/101 on both). The
  cycle-89 debug-script signal tests were hardened on a
  diagnosed mechanism, not the presumed one: their long-leg
  failures (rc 0) reproduce in seconds under a
  SIGINT-ignoring parent — a detached gate launcher's
  `trap "" INT` hands the child an inherited SIG_IGN across
  exec, so the signal never lands and the child simply
  finishes — and the spawn helper now resets the child's
  signal dispositions to default (the SIGTERM case never
  failed in those legs: launchers trap INT, not TERM). The
  tests also prove the interruptible window with a
  marker-file handshake (the script's own `.save` after
  1,000 commands, ~50,000 further commands behind it)
  instead of first-output-byte timing — the original
  9,000-command script executes in ~0.30s end to end, so
  the window the timing version relied on was sub-second —
  and send the double-SIGINT case's signals back-to-back
  so the second cannot land in the interpreter-shutdown
  window. The hardened tests pass 10/10 isolated, 10/10
  under full CPU saturation, and under a SIGINT-ignoring
  parent. On the dependency side,
  Dependabot PR #8 (filelock 4.2.1 in the cocoindex lock)
  was closed as genuinely blocked — pip's resolver refuses
  the combination because litellm 1.106.6 (and the latest
  litellm, 1.108.0) requires `filelock<4.0` — and PR #7
  (dev-hf minor-patch group) was left open with the same
  class of evidence recorded on it: torch 2.15.0, the
  latest release, exact-pins `cuda-toolkit==13.2.2`, and
  sympy 1.14.0 caps `mpmath<1.4`, so its bumps wait on a
  future torch-lock regeneration cycle.
  Cycle 235 moves neither figure either: it changed no
  package code and no tests — it is the real-checkpoint
  validation cycle, whose evidence lives in
  `docs/REAL_CHECKPOINT_VALIDATION.md`. Four real checkpoints
  were acquired with revision pins and SHA-256 digests and
  passed `doctor`; the GPT-2 (124M) checkpoint completed the
  full core battery (chatml + llama3, 96 generations, both
  `no_candidate` with the boundary failure mode recorded in
  every generation), and TinyLlama-1.1B-Chat passed the
  doctor suite including the behavioural template probe on
  its own template (8 word-swap pairs; the cycle-235 run was
  vacuous — a lab render-worker defect left `eos_token`
  unplumbed — and the 2026-12-16 re-run with the fixed
  instrument is clean 8/8 over 40 renders, evidence in
  `docs/evidence/2026-12-16-template-probe/`) plus a
  load-and-generate smoke run. The remaining battery rows
  (TinyLlama generation rows, gpt2-medium, gpt2-large) were
  blocked by three host reboots that killed the long CPU
  runs mid-flight and are recorded as not established in
  that page's remainder section, not silently dropped.
  Cycle 240 moves neither figure either: it changed no
  package code and no test count — two docs-currency pins
  moved with the claims they guard (the header range in
  test_cycle178 and the scoped replacement string in
  test_cycle44) — and its gate reproduced the precise
  figure exactly, 95.20118473705769%. The cycle is the
  real-checkpoint battery remainder: five of the six rows
  cycle 235 left open are now executed and recorded in
  `docs/REAL_CHECKPOINT_VALIDATION.md` (gpt2-medium and
  gpt2-large full batteries, 192 generations; the
  TinyLlama chatml row, 36 generations — every candidate
  in every row at 0/12 exact-and-boundary passes, every
  decision `no_candidate`, with no held-out generation).
  The sixth row, TinyLlama llama3, was attempted six times
  and killed six times by host reboots short of the
  roughly four hours it needs; it is recorded as not
  established in that page's remainder section with the
  kill evidence, not silently dropped.
  Cycle 236 moves neither figure either: it changed no
  package code — its gate reproduced the precise figure
  exactly, 95.08321460950654% (39,946 of 41,490
  statements), with the suite count unchanged at 9,378.
  The cycle is the one-branch publishing migration: the
  docs workflow publishes through the GitHub Actions
  Pages pipeline again (`actions/upload-pages-artifact`
  + `actions/deploy-pages`, Pages `build_type=workflow`,
  restoring the cycle-214 mechanism), the `gh-pages`
  branch is deleted, and the repository keeps exactly
  one branch, `main`. The two docs-mechanism test pins
  (cycles 214 and 215) were rewritten to the restored
  contract — Pages grants at job level on the build and
  deploy jobs, no branch-push publish step. Each
  workflow publish mints one Deployment record in the
  `github-pages` environment; this cycle's records were
  deleted immediately after the publishes verified, and
  the deployments list reads empty. Closing CI for the
  workflow change was 6/6 green, and the site verified
  live from the workflow publish (HTTP 200, cycle-235
  page present) before the branch was deleted.
  Cycle 233 moves both figures: the enumeration-convention
  feature added 1,182 statements (40,308 → 41,490) and 1,177
  covered statements (38,769 → 39,946), for a precise
  95.08321460950654%. The new module measures 99.06% — its
  only missing lines are two guards unreachable by
  construction, left in place as defence in depth (the
  standing class documented in cycle 224's entry): the
  validate_question re-screen inside _validate_case (any case
  reaching it carries a frozen topic and an expected value
  that already passed the grammar screen) and the per-arm
  content-distinctness screen (the six marker systems differ
  on every list line, so the rendered contents cannot
  collide). The diffreports mirror carries two more of the
  same class: its duplicated arm-token type check, subsumed
  by the before-arithmetic validation loop above it, and its
  ground-record total cap, which the candidate-count and
  record-count checks above it bound to equality. Two host
  notes, recorded rather than hidden: this machine restarted
  twice during the cycle's gate runs, voiding two coverage
  attempts mid-run (each followed by the interrupted-run blob
  and mutant audit — the tree differed from the last green
  head in exactly the cycle's own files both times), and one
  voided attempt's completion notice reported a verdict its
  log did not contain, caught by re-reading the log before
  anything was pushed or reported on it; and the two
  pre-existing cycle-89 SIGINT subprocess tests failed in
  the long legs on this host (the signal-delivery race
  against a ~9000-command script in a long-lived runner
  process) — the pair passes isolated under unittest, pytest
  and coverage, and the pytest leg's only other failure was
  a README count pin the cycle's own gap pass had moved,
  fixed and re-verified before the final leg.
  Cycle 237 moves both figures: the typographic-emphasis
  feature added 1,146 statements (41,490 → 42,636) and 1,142
  covered statements (39,946 → 41,088), for a precise
  95.20118473705769%. The new module measures 100% — every
  line and branch exercised, including the validator's
  content-invariant battery (each invariant fired by a
  builder patched to break exactly it) and both redraw
  give-up paths. The diffreports mirror carries three
  missing lines of the standing unreachable-by-construction
  class (the same class cycle 233's entry documents for the
  enumeration mirror): its headline loop's cell-None
  continue, subsumed by the paired pre-filter above it; its
  duplicated arm-token type check, subsumed by the
  before-arithmetic validation loop above it; and its
  ground-record total cap, which the candidate-count cap
  bounds to equality. The probe's certification licence,
  printed beside every label: over the heterogeneous class
  (per-pair joint laws arbitrary, the null a pooled
  marginal drop of at least delta 0.34), the completed
  extremal bound is 0.013826 per comparison at alpha 0.02;
  family-wise over the 96 labelled comparisons the
  expectation is 1.3273 false certificates, probability
  0.7373 of at least one (independence convention). Two
  host notes, recorded rather than hidden: this machine
  restarted twice during the cycle's gate runs, voiding a
  pytest leg at 85% and a scoped coverage run (each
  followed by the interrupted-run mutant-absence audit —
  22 gate (original, mutant) pairs swept, 0 orphaned); and
  the cycle's first coverage leg measured 94.7868% before
  the coverage-recovery battery above, a dip enumerated
  from the coverage JSON rather than rounded away.
  Cycle 238 moves neither figure: a one-defect fix in the
  typographic-emphasis decomposer changed two lines of
  already-covered code and added no statements, and its
  gate reproduced the precise figure exactly —
  95.20118473705769% (41,088 of 42,636 statements), with
  the suite count at 9,460. The defect (bug-hunt 3,
  finding F1, from the parallel bug-hunt lane that ran
  alongside cycle 237): decompose_cell read the cell
  verdict by truthiness and the boundary flag by
  negation, where its diff-reports mirror, the sibling
  decomposers and the module's own _cell_verdict read
  `is True` — on non-bool JSON scalars the paths
  returned different classes (880 divergent instances
  over the campaign's 2,640-cell grid, none on
  bool-shaped cells; unreachable through the shipped
  CLI, whose staging builds genuine bools, and the
  mirror rejects non-bool cells before decomposing).
  Both reads are now `is True` reads; the regression
  test names both shapes, fails on the pre-fix code
  (proven against a reverted copy, the four non-bool
  subtests failing and the bool twins passing), and a
  post-fix sweep of 10,240 scalar/text/digest/arm
  combinations shows zero producer/mirror divergences.
  The same sweep adjudicated the pair partition's
  boundary read as the family's uniform idiom —
  byte-identical in all seven producers, every mirror
  section and the audit oracles — and left it: changing
  this probe's pair alone would have manufactured the
  sibling asymmetry the fix removes.
  Cycle 239 moves neither figure: a documentation-truth
  cycle for `docs/SECURITY.md` changed no package code
  and no test logic — its gate reproduced the precise
  figure exactly — 95.20118473705769% (41,088 of 42,636
  statements), with the suite count unchanged at 9,460.
  The cycle appends two dated records to the security
  policy's Dependabot section. First, the 2026-11-06
  deep re-verification of the 13 open filelock alerts
  (all against `tools/requirements/cocoindex.txt`): a
  dedicated remediation lane re-ran pip-audit over all
  eleven repository manifests (nothing else found),
  re-measured the upstream state (litellm's latest
  stable, 1.108.1, still caps `filelock<4.0`; litellm
  1.109.0rc1 already declares `filelock<5`), and proved
  the two-pin remedy (filelock 4.2.9, litellm 1.109.x)
  end to end against the release candidate — one-step
  hash-locked install, clean `pip check`, passing tool
  smoke — so the fix lands the day the first stable
  1.109.0 publishes, with a watch armed on that trigger;
  forcing the pin over the cap was execution-proven to
  run but rejected, because no single lock file can
  express it without weakening the install-integrity
  design. The alerts stand open and undismissed.
  Second, the closure record for Dependabot PR #7: left
  open by cycle 234 with both of its resolver verdicts
  recorded on it (sympy 1.14.0's `mpmath<1.4` cap;
  torch 2.15.0's exact `cuda-toolkit==13.2.2` pin), it
  was closed on 2026-11-05 after the owner's one-branch
  restatement, its evidence pointer recorded on the PR
  and its branch deleted; its bumps wait on the queued
  torch-lock regeneration cycle.
  Cycle 241 moves both figures: the combined bug-hunt
  waves 4+5+6 fix cycle — one stored-payload
  trust-boundary family across the diff/report mirrors
  (diffreports, reporting, pack, distraction), where
  stored values were consumed before type-checking —
  added sixteen statements (42,636 → 42,652) and
  twenty-eight covered statements (41,088 → 41,116),
  for a precise figure of 95.24124464600655%, with the
  suite count at 9,516. Every changed line is covered;
  pack and distraction measure 100%. The 56 new
  spec-cited tests were proven against a pre-fix
  snapshot first: 32 fail there under per-testcase
  accounting and the 24 that pass are honest-behaviour
  controls (genuine payloads, clean shapes, trailing-
  space grammar cases). One host note, recorded rather
  than hidden: this machine restarted mid-gate, killing
  the first coverage leg thirteen minutes in; the
  interrupted-run audit found the tree differing from
  the pre-fix snapshot in exactly this cycle's eleven
  files with no orphaned mutant, and the relaunched leg
  ran the full suite green (9,516 tests, OK).
  changed documentation, doc pins, and one test heuristic (the
  cycle-87 coherence audit's URL exemption, made token-based)
  only, and its gate reproduced the precise figure exactly —
  94.97817321470225% (38,769 of 40,308 statements), with the
  suite count unchanged at 9,303.
  Cycle 231 moves both figures: the compatibility-form feature
  added 1,132 statements (39,176 → 40,308) and 1,084 covered
  statements (37,685 → 38,769). The new module measures
  95.98% — its only missing lines are eleven guards
  unreachable by construction, left in place as defence in
  depth (the standing class documented in cycle 224's entry):
  the validate_case screens over regenerated content
  (fact/question ASCII, kana confinement, the newline and
  arithmetic screens, the Roman first-token and regnal-prefix
  screens, and the two dose returns — all subsumed by the
  table and membership checks above them); the two
  `_member_satisfies` returns for NFC/NFD-unstable and
  NFKC-fixed compatibility-tagged characters, which an
  exhaustive scan over all 0x110000 code points shows no real
  character can reach; and the aggregate's paired-cell
  continue over a list pre-filtered to records whose headline
  cells are present. Two host notes, recorded rather than
  hidden: this machine restarted three times during the
  cycle's evening gate runs, killing three coverage attempts
  mid-run (each followed by the interrupted-run blob audit —
  the tree differed from the last green head in exactly the
  cycle's own files every time); and the two pre-existing
  cycle-89 SIGINT subprocess tests failed in the long
  unittest legs on this host (a signal-delivery race against
  a ~9000-command script in a long-lived runner process) —
  the pair passes isolated under unittest, pytest and
  coverage, passed the cycle's first full coverage leg, and
  the full pytest leg is green (9,296 passed, 7 skipped);
  the coverage measurement reported here completed in full.
  Cycle 230 moves both figures slightly: the DeepSource wave-2
  fix-down added three statements net (39,173 → 39,176) and one
  covered statement (37,684 → 37,685) — one covered statement
  deleted with `run_fixtures_fuzz`'s `del` line, and the
  diffreports aliasing mirror's two cohort-invariant guards
  added in the wave's final fix push, whose raise lines are
  unreachable by construction (the recompute groups its cohort
  by the evaluable-fixture set the lookups range over) and
  stand uncovered as defence in depth, the standing class
  documented in cycle 224's entry; no feature surface was
  added.
  Cycle 228's release-machinery and tooling-lock pushes leave both
  totals unchanged (39,260 statements, 37,755 covered): those
  changes live in tools/, the workflows and tests, not in the
  measured package; its package fixes (the contamination-sweep
  deadline budget and the CLI signal-hook hardening) added 44
  statements (39,260 → 39,304) and 48 covered statements
  (37,755 → 37,803), carried by
  `tests/test_cycle228_package_fixes.py`; the rewritten
  `contamination.py` is at full line coverage.
  Cycle 227 moves both figures slightly: the deferred-findings
  fixes added 161 statements net (39,099 → 39,260) and 160
  covered statements (37,595 → 37,755) — the wave-2 correctness
  fixes carry their tests in `tests/test_cycle227_findings.py`;
  no feature surface was added. Cycle 226 moves both figures slightly: the readiness fixes
  added 88 statements net (39,011 → 39,099) and 94 covered
  statements (37,501 → 37,595) — the strict loader discipline in
  surfacenoise, recordnotation and its diffreports mirror
  carries its own tests in
  `tests/test_cycle226_json_discipline.py`, and the operability
  batch carries its own in `tests/test_cycle226_operability.py`;
  no feature surface was added. Cycle 225 moves both figures slightly: the findings-integrity
  work added 22 statements net (38,989 → 39,011) and 26 covered
  statements (37,475 → 37,501) — the diff-reports restructure
  and the diff-backends loader split carry their own tests in
  `tests/test_cycle225_findings_integrity.py`; no feature
  surface was added. Cycle 224 moves both figures: the confusable-skeleton
  feature added 1,102 statements (37,887 → 38,989) and 1,063
  covered statements (36,412 → 37,475); its first full run
  measured 94.7005% before the gap battery, and the new
  module itself measures 98.68% after it — its only missing
  lines are three guards unreachable by construction (the
  two validate_case skeleton returns subsumed by the
  table-and-dose checks above them, and the aggregate's
  paired-cell continue over a list pre-filtered to records
  whose headline cells are present), left in place as defence
  in depth and documented here, and a residual set of deep
  reject branches in the diffreports mirror's recompute,
  the standing class left uncovered since cycle 218.
  Cycle 223 moves both figures: the invisible-characters
  feature added 939 statements (36,948 → 37,887) and 854
  covered statements (35,558 → 36,412); its first full run
  measured 94.8227% before the gap battery, and the new
  module itself measures 100% after it. Cycle 222 moves both
  figures slightly: the DeepSource
  remediation added no feature surface; it changed 5 statements
  net (36,943 → 36,948) and 7 covered statements
  (35,551 → 35,558), and its suite grew by one test when a
  previously uncollected nested test method was dedented to
  class level and began executing. Cycle 221 moves both
  figures: the record-notation feature
  added 939 statements (36,004 → 36,943) and 898 covered
  statements (34,653 → 35,551); its first full run measured
  94.8876% before the gap battery, and the new module itself
  measures 98.16% after it — its only missing lines are three
  guards unreachable by construction (a key-uniqueness return
  in validate_case subsumed by the value-distinctness check
  above it, and two None-cell continues in the discordance
  and regrade loops over pair lists pre-filtered to records
  whose headline cells are present), left in place as defence
  against generator edits; the diff-reports mirror carries
  one more (a total-records cap subsumed by its candidate
  cap). The same run's sole failure before the gap battery
  was test_cycle89's double-SIGINT timing test under a load
  average of 7.69 from sibling compute jobs — green in
  isolation and green in the final uncontended run.
  Cycle 220 moves both figures: the prune-sweep feature
  added 1,014 statements (34,990 → 36,004) and 1,006 covered
  statements (33,647 → 34,653); its first full run measured
  94.9243% before the gap battery, and the new module itself
  measures 98.99% after it — its only missing lines are two
  validate_case guards that are unreachable by construction
  (a word-total check subsumed by the per-sentence checks,
  and a nesting check over one permutation's prefix sets),
  left in place as defence against generator edits.
  Cycle 219's move had the same shape: the history-frame
  feature added 1,092 statements (33,898 → 34,990) and 1,025
  covered statements (32,622 → 33,647), dipping from cycle
  218's 95.2578%; its first full run measured 94.8451%
  before its gap battery, and the module measured 99.59%
  after it, with zero missing lines.
  Cycle 218's move had the same shape: the instruction-distance
  feature added 850 statements (33,048 → 33,898) and 802
  covered statements (31,820 → 32,622), dipping from cycle
  213–217's 95.3455%; its first full run measured 95.0024%
  before its gap battery, and the module measured 98.3%.
  (Cycle 212's dip from 209's 95.4018% was the same shape: the
  negation feature added 393 statements, 32,655 → 33,048.)
  W2 push 1 (2026-11-11, input-boundary totality: audit rows
  RR-02, SA-01, SA-03, RTI-03, RTI-04, RTI-06 and the six
  wave-9 servingbackends rows) holds the floor: the exact CI
  command ran 9,753 tests, OK (8 skipped), and `coverage json`
  on that run measures 95.36108930620132% — above cycle 246's
  95.35298563869992%. The full pytest leg agrees: 9,746
  passed, 13 skipped, 73,077 subtests. The regression file
  `tests/test_w2_input_boundary.py` (50 tests) fails on every
  defect case and passes on every control against the pre-fix
  tree. One sibling battery needed its scripted backends
  aligned to the core generation contract the SA-01 fix now
  enforces in both evaluators (cycle 166: short `limit`
  generations padded to the requested cap after the boundary
  token, which is never scored; assertions unchanged).
  W2 push 2 (2026-11-11, exact-type admission: audit rows
  RR-04, SA-04, SA-05) holds the floor: the exact CI command
  ran 9,774 tests, OK (8 skipped), and `coverage json` on
  that run measures 95.36971379430003% — above push 1's
  95.36108930620132%. The full pytest leg agrees: 9,767
  passed, 13 skipped, 73,077 subtests. The regression file
  `tests/test_w2_exact_type.py` (21 tests) fails on every
  defect case and passes on every control against the pre-fix
  tree. One adjudication was reversed by execution mid-push:
  number unification across the int/float spelling was first
  applied to `_recomputed_equal` and then withdrawn — cycle
  227's pin (a stored `0.0` against a recomputed int `0` is a
  rejection) fixes the recompute validators' contract as
  type-strict exactness; unification survives only in JSON
  Schema enum membership (SA-05), where §4.2.2 governs.
  W2 push 3 (2026-11-12, negation coverage: audit row RR-03)
  holds the floor: the exact CI command ran 9,809 tests, OK
  (8 skipped), and `coverage json` on that run measures
  95.38299631662031% — above push 2's 95.36971379430003%.
  The full pytest leg agrees: 9,802 passed, 13 skipped,
  73,077 subtests. The regression file
  `tests/test_w2_negation.py` (35 tests) shows the audit
  reproducer's collapse pair (16/16 joint passes to 0/16)
  returning `identical: true` on the pre-fix tree (17 of its
  18 dispatch/admission tests failed there; the one pass is
  the producer precondition) and the full drift surface —
  protocol, status, headline, per-arm and discordance drift,
  roster changes — on the fixed tree; 17 further tests cover
  the validator's shape gates and the summary renderer's
  lines. The push also makes the diff instrument census
  mechanical (56 dispatched sections in the
  `SECTION_DIFF_KEYS` registry; the 8 intentionally
  undispatched sections named with reasons in
  `UNDISPATCHED_SECTIONS`, pinned by a census test against
  the actual diff surface), and its docs record the
  owner-authorized git history rewrite that closed RR-01
  (both fixture strings replaced in all historical blobs;
  post-rewrite full-history scan reports zero findings).
  W2 push 4 (2026-11-12, comparison evidence states: audit
  rows RR-09, ORCH-04) holds the floor: the exact CI command
  ran 9,824 tests, OK (8 skipped), and `coverage json` on
  that run measures 95.39119987986184% — above push 3's
  95.38299631662031%. The full pytest leg agrees: 9,817
  passed, 13 skipped, 73,077 subtests. The regression file
  `tests/test_w2_section_states.py` (16 tests) fails on
  every defect case against the pre-fix tree: both-invalid
  sections whose payloads differ (the audit's RR-09
  reproductions) read `identical: true` there, the held-out
  1/1 vs 50/50 pair produced no drift signal, and a
  capability-absent stop-matrix cell recorded
  `fired: false` and rendered as a measured "no fire". On
  the fixed tree the diff publishes per-section comparison
  states for all 56 dispatched sections, the held-out
  counts drift by name, and the absent cell records
  `fired: null` and renders "unobservable" while a measured
  no-fire keeps its wording. The cycle-67 and cycle-27
  oracles carry independent mirrors of all three fixes.
  W2 push 5 (2026-11-12, public-view projections: audit
  rows ORCH-01, ORCH-D01) holds the floor: the exact CI
  command ran 9,848 tests, 8 skipped, with one
  environment-class failure — a CLI subprocess test whose
  local backend failed to initialize under full-suite load;
  the test and its whole file (56 tests) pass in isolation
  on the same tree, and the full pytest leg is green:
  9,841 passed, 13 skipped, 73,077 subtests. `coverage
  json` on that run measures 95.39440203562341% — above
  push 4's 95.39119987986184%. The regression file
  `tests/test_w2_projection.py` (24 tests) fails on the
  defect cases against the pre-fix tree: the default
  (evidence-excluded) export carried the projection
  census's leak set (transfer checkpoint paths, the
  serving records' prompt/returned token-ID streams, raw
  `answer_text` in eight instrument sections, and the
  serving identity `config` verbatim) and `save_report`
  accepted a `schema_version` of 999. On the fixed tree
  the default view strips exactly that set and reduces
  `config` to an allowlist (the evidence view is
  unchanged), the seven sections whose validators
  recompute from `answer_text` degrade to a documented
  unavailable state (`evidence_excluded`) when diffed
  from default exports — never a silent "invalid" — and
  the admission gate refuses non-envelope payloads before
  any write. The committed sample report was regenerated
  under the new projection; its only delta is the removal
  of the checkpoint `path` the fix strips.
  W2 push 6 (2026-11-12, wave-10 repairs: the bug-hunt
  wave that attacked pushes 1–5's own surfaces) holds the
  floor: the exact CI command ran 9,875 tests, OK
  (8 skipped), and `coverage json` on that run measures
  95.3968016738903% — above push 5's 95.39440203562341%.
  The full pytest leg agrees: 9,868 passed, 13 skipped,
  73,088 subtests. The regression file
  `tests/test_w2_wave10.py` (27 tests) fails on every
  defect case against the pre-fix tree: drift in a stored
  field or a removed record on a both-sides
  evidence-excluded pair still read `identical: true`;
  seven protocol-field tampers and four record/case
  mismatches validated as genuine negation payloads;
  non-string top-level keys crashed the admission refusal
  with a raw `TypeError`; malformed `search`/`held_out`
  shapes crashed the projection; and a genuine
  serving_backends pair diffed from default exports read
  `unvalidated`. On the fixed tree the evidence-excluded
  path compares the stored payloads, the negation
  validator recomputes the full protocol object and binds
  the records to the generated case set, the refusal and
  the projection are total over admitted envelopes, and
  serving_backends degrades to `evidence_excluded` like
  the other seven evidence-bound sections. Two existing
  tests were repaired to the new contracts (a genuine
  second instrument for the protocol-drift scenario; the
  documented `ValueError` for a serialization failure).
  The W2 closing push (2026-11-12, documentation) holds
  the floor: the exact CI command ran 9,876 tests, OK
  (8 skipped), and `coverage json` on that run measures
  95.3968016738903% — the push-6 figure, as expected for a
  documentation-only delta. The full pytest leg agrees:
  9,869 passed, 13 skipped, 73,088 subtests. The push
  lands the R4 exit-code documentation corrections
  (USAGE §6 rows for doctor, diff-backends, verify and
  the surface-noise probe; the missing `exec-backends`
  row; §15 restructured to state the code meanings and
  point at §6, naming `diff-reports` as the documented
  exception), the post-rewrite `.gitleaks.toml` comment
  record, and the ledger's W2 closure (wave-10
  amendments, all six push SHAs, final tallies). The
  cycle-208 pin that encoded the stale "2 cancelled"
  text is corrected with the reason recorded, and a new
  cross-pin test guards the §6/§15 split.
- `ruff check model_protocol_lab tests examples tools` — clean;
  `ruff format --check model_protocol_lab tests examples tools` — clean
  (444 files in that CI scope; the repo-root scope counts more.
  A pin test in `tests/test_cycle178_docs_currency.py` compares
  this count against a live CI-scope run).
- `mypy model_protocol_lab` — clean (101 source files, measured 2026-12-20).
- `mypy -p tools` — clean (31 source files, measured 2026-12-24;
  cycle 289 wired the tools tree into the strict gate).
- `bandit -r model_protocol_lab` — **no issues identified** at any
  severity/confidence (the targeted `# nosec B105` suppressions on
  report-schema fields carry justifications).
- `bandit -r tools` — **no issues identified** at any
  severity/confidence (measured 2026-12-24; cycle 290 wired the
  tools tree into the scan, per-site reason-carrying `# nosec`
  comments, no skips config or severity filter).
- `pip-audit` — no known vulnerabilities in auditable dependencies;
  at that audit `torch 2.15.0+cpu` kept its local version tag (invisible
  to the OSV DB — the accepted residual). The lock has since moved to
  `torch==2.16.0` (2026-12-17).
- Red-team: 3 findings fixed with regression tests (quadratic hang in
  vLLM holdback emulation → split input caps; unbounded stop texts →
  length/count bounds; hostile terminal text → fixed vocabulary), plus
  8 follow-up findings across two more passes (7 fixed with regression
  tests; 1 documented in a code comment with no behavior change). No
  genuine finding left open.
- GitHub Actions CI on `main` — green on the pushed tree (tests on
  3.11/3.12/3.13, lint+typecheck, security audit, build check), plus
  separate CodeQL, Scorecard, secret-scan and cross-OS smoke
  workflows (cycle 210) whose first runs are reported in the cycle
  closure, not asserted by the suite.

## Evidence — third hardening round, red-team (executed 2026-10-13, Python 3.12.3, Linux x86-64)

Adversarial round 3 against the five new capabilities, with fixes and
re-verification. All commands run from the repository root.

- Fresh installs: `python -m venv` + `pip install -U pip setuptools`, then
  `pip install -e .` (base: package imports, `catalog` smoke OK) and
  `pip install -e ".[dev]"` (ruff, mypy, coverage, hypothesis present).
- `python -m unittest discover -s tests -t .` — **361 tests, all passing**
  (352 carried over + 9 new regression tests), across **3 consecutive green
  executions** (9.79 s / 9.50 s / 9.87 s — no variance, no flakiness).
  The `[dev]`-only suite (fresh venv, no `hf` extra) is green again:
  **OK (skipped=73)** — the round-3 test file had broken this path with
  unguarded HF imports (fixed with the `HAS_HF` skip guard).
- `ruff check` and `ruff format --check` — clean on
  `model_protocol_lab tests examples` (21 files).
- `mypy model_protocol_lab` — clean (10 source files).
- `coverage run -m unittest discover -s tests -t .` — **98% total line
  coverage** (1493 statements), above the 97% bar; new code is covered by
  the new regression tests (the two misses are the provably-dead difflib
  block-merge branch and pre-existing defensive branches).
- `bandit -r model_protocol_lab` — **0 issues** at any severity/confidence.
- `pip-audit` (2026-10-13) — **no known vulnerabilities** in the installed
  set; `torch 2.14.1+cpu` keeps its local version tag (invisible to the
  OSV DB — the accepted residual; CVE posture re-verified manually per
  `docs/SECURITY.md` F2).
- `python -m build` + `twine check` — re-verified clean in round 1;
  packaging metadata unchanged since.
- Differential verification of the fixed HF stop emulation against the
  real `transformers.StopStringCriteria` (locally trained byte-level BPE
  tokenizers, no downloads): **1500/1500 random trials agree**, plus an
  exhaustive 256-combination scan with zero divergences. The pre-fix port
  diverged on 18/300 trials (all lab-miss-real-fire).
- `template_diff` equivalence: 400 randomized inputs produce byte-identical
  output to unbounded difflib; the adversarial alternating pattern (45 s at
  n=2000 pre-fix) now degrades in ~2 s with a 2 s budget.
- CLI smoke (tiny locally-generated GPT-2 checkpoint, no downloads):
  `catalog`, `inspect`, `doctor` (plain, `--boundary-ids`,
  `--reference-model`, invalid-IDs exit 1), `run` (plain,
  `--mutate --sensitivity-sweep --max-drop-bytes 2 --include-evidence`;
  all diagnostics sections present; `--max-drop-bytes 9` rejected by
  argparse). Sample-report golden test regenerates byte-identically.
- Config files validated: CI YAML (4 jobs, actions pinned to SHAs),
  pre-commit YAML (ruff-pre-commit v0.17.0), Dependabot YAML (pip,
  github-actions, pre-commit), `CITATION.cff` (title/authors present).
- Red-team round 3 findings fixed: H3-1 (HF emulation missed mid-token
  end-overlaps — stop matrix under-reported stops), H3-2 (`template_diff`
  super-quadratic blowup — 10 s degradation budget), H3-3 (uncapped
  `tokenizer.json` loads in `doctor`'s reference/conformance paths),
  H3-4 (hostile Jinja template OOM — 1 MB source/render caps), H3-5
  (`[dev]`-only suite broken by unguarded HF imports). Each with a
  regression test; full triage in `docs/SECURITY.md`. Probed and defended
  without changes: report XSS via hostile candidate names (all four new
  sections), `--reference-model` traversal/symlink attacks, UTF-8-tail
  truncation (no lone surrogates), sweep compute bounds and cancellation,
  taxonomy classification (17 adversarial shapes), vLLM emulation vs the
  upstream detokenizer source.

## Evidence — development cycles 1–4 (executed 2026-10-13, Python 3.12.3, Linux x86-64)

Four research → plan → develop cycles followed the red-team round, each
logged with sources in `docs/RESEARCH_LOG.md` (prior competitive research:
lm-eval harness, vLLM, llama.cpp, HF transformers, lighteval, HELM, Unitxt —
10 ideas killed as already covered). Cycles stop only after consecutive
insignificant rounds; Cycles 3 and 4 were both quiet, winding the process
down.

- Cycle 1: byte-space HF stop matching (ports upstream's decoder-mode
  detection; differentially proven against real `StopStringCriteria`),
  token-budget robustness frontier, `doctor` next-command suggestion,
  `docs/FAQ.md` (12 Q&As).
- Cycle 2: per-candidate response boundaries (`run --boundary-map`),
  `fixtures build` CSV authoring with leakage-unbuildable discipline,
  report views (per-fixture outcome grid, decisive fixtures, budget
  sparklines). The llama.cpp stop cell was verified against primary
  sources and killed as duplicative (documented in `docs/USAGE.md` §8.2).
- Cycle 3 (quiet): `doctor` suggestion window-fitting, failed-run
  diagnosis with sanitized failure codes, 3 mutation-found boundary
  tests; cosmic-ray feasibility trial on `fixtures.py` (87% interim kill
  rate; full-codebase run judged impractical per-commit).
- Cycle 4 (quiet): scoped cosmic-ray trial on `core.py` (56 mutants: 42
  killed, 12 equivalent, 2 real gaps fixed with kill-verified tests);
  first-run UX fixes. No upstream drift found in any cycle.

Final verification (independent runs for this section):
- `python -m unittest discover -s tests -t .` — **708 tests, all passing**,
  consecutive green executions.
- `coverage` — **95% total line coverage** (2322 statements).
- `ruff check` and `ruff format --check` — clean (25 files);
  `mypy model_protocol_lab` — clean (11 files).
- CLI smoke: `catalog`, `inspect examples/fixtures.json`,
  `fixtures build examples/fixtures.csv --output` (output byte-equivalent
  to `examples/fixtures.json`).

## Evidence — second hardening round (executed 2026-10-13, Python 3.12.3, Linux x86-64)

A fresh-eyes second pass (independent audit of all 10 modules, a new
adversarial red-team round with novel vectors, re-verification of every
workflow and documented command). All commands run from the repository root.

- `python -m unittest discover -s tests -t .` — **224 tests, all passing**
  (213 carried over + 11 new regression tests), across **4 consecutive green
  executions** (no variance — no flakiness). Suite now also passes with only
  the `[dev]` extra installed: `OK (skipped=40)` — the 3 hf-dependent tests
  that previously *failed* without torch now skip cleanly like the other 37,
  so the README quick-start `[dev]`-only path is green.
- `ruff check` and `ruff format --check` — clean on
  `model_protocol_lab tests examples` (20 files).
- `mypy model_protocol_lab` — clean (10 source files).
- `coverage run -m unittest discover -s tests -t .` — **97% total line
  coverage** (961 statements), holding the bar; new code is covered by the
  new regression tests.
- `bandit -r model_protocol_lab` — **0 issues** at any severity/confidence.
- `pip-audit` (fresh venv, 2026-10-13) — 12 known vulnerabilities, all in the
  venv's bundled `pip 24.0` itself; **zero in any project dependency**
  (torch, transformers, safetensors, tokenizers audited clean).
- `python -m build` + `twine check` — re-verified clean in round 1; packaging
  metadata unchanged since.
- Fresh-eyes audit findings fixed: 1 medium (stock GPT-2 unusable with the
  CLI default `--max-context 2048` — now fails fast with the distinct,
  actionable code `local_context_limit_exceeds_declared_window`, documented
  in `docs/USAGE.md`) and 6 lows (false `candidate_fingerprint` docstring
  corrected; `run_experiment` now validates `boundary`/`cancel`/fingerprint
  types up front instead of raw `TypeError`s; `evaluate` rejects non-`Event`
  `cancel`; `doctor` validates `boundary_ids` element types and returns a
  uniform report shape on early failures). Each with a regression test.
- Red-team round 2 findings fixed: U1 (NFD/NFC evasion of ID-uniqueness and
  cross-split leakage checks — `Split` now compares NFC-normalized keys,
  stored data stays byte-exact) and T1 (terminal escape injection via raw
  fixture IDs in `inspect`/`run` stderr warnings — control characters
  stripped). 9 of 10 probed vectors verified defended with PoCs. Full
  triage in `docs/SECURITY.md`.
- Docs: `docs/USAGE.md` documents the GPT-2 context-window requirement and
  the NFC-normalization behavior; round-1 "not established" items below are
  unchanged.

## Evidence (executed 2026-10-12, Python 3.12.3, Linux x86-64)

The following were actually run against this working tree; commands are
reproducible from the repository root in a fresh virtual environment.

- `python -m pip install -e .` and `python -m pip install -e ".[dev,hf]"`
  (torch 2.14.1+cpu, transformers 5.19.0, safetensors 0.8.0, tokenizers —
  CPU-only wheels; no model weights downloaded at any point).
- `python -m unittest discover -s tests -t .` — **213 tests, all passing**
  across repeated runs (8+ consecutive green executions after a transient
  tmpfs-space flake in an oversized-file test was fixed with a sparse file).
  Suite composition: core invariants, dataset validation, workflows/selection,
  CLI end-to-end (subprocess), adapter integration against a locally generated
  tiny GPT-2 safetensors checkpoint (config validation, strict
  loading-info checks, greedy determinism, cancellation, failure records),
  `doctor` checks, sample-report golden test, hypothesis property tests
  (dataset loading, fixture separation, boundary parsing), and regression
  tests for every security/red-team finding.
- `ruff check` and `ruff format --check` — clean on
  `model_protocol_lab tests examples` (includes flake8-bandit `S` rules).
- `mypy model_protocol_lab` — clean, both with the `hf` extra installed and
  in a venv without it (optional imports silenced via per-module override).
- `coverage run -m unittest discover -s tests -t .` — **97% total line
  coverage**; `datasets.py`, `cli.py` (99%), `experiments.py`, `catalog.py` at
  100%/near-100%, `core.py` at 98%, `reporting.py` at 98%, `backends.py` at
  93%, `doctor.py` at 95%. Remaining misses are defensive/racy branches:
  mid-manifest file substitution, lock-race cancellation windows, non-finite
  logits guards, undecodable boundary diagnostics, the non-`local_` backend
  error branch, and the `__main__` SystemExit path — deliberately not chased
  with flaky tests.
- `python -m build` + `twine check` — sdist and wheel build; metadata valid
  (`License-Expression: MIT`, `License-File: LICENSE`).
- `python tools/sdist_scope.py --sdist dist/*.tar.gz` — the sdist's
  shipped test suite runs in its declared scope: the modules that
  audit the checkout itself are named with reasons in
  `tests/CHECKOUT_ONLY` (shipped in the tarball), and the runner
  executes the remaining base + posix layers from the sdist alone
  (RR-12). The tarball's suite is therefore not self-contained by
  accident but by declaration, and the declaration is executed.
- `python tools/artifact_census.py --source . --wheel dist/*.whl --sdist dist/*.tar.gz` — the archive-member census is a build-time gate,
  enforced by `tools/release_build.py` on every build: the wheel
  carries exactly the package `.py` files + `py.typed` + the six
  dist-info files; the sdist carries exactly the package files, the
  `test_*.py` modules, the four named non-module test files (the
  mutation-gate helper the shipped gates import, the vendored
  census data, and the two scope contracts), the six regenerated
  egg-info files, and the nine named root files. A stray
  file in the package tree, or any unexpected archive member, fails
  the build with the member named; entries and members are judged
  by type as well as name, so a symlink, hardlink, FIFO or device —
  in the package tree or in either archive — is named and refused
  rather than invisible. The surface census is pinned from
  the source registries by the same gate: 12 CLI commands, 4 MCP
  tools, 29 catalog families, 65 report sections (57 dispatched + 8
  undispatched-with-reasons; the W0 audit's "62" was the count at
  that head).
- `python tools/artifact_manifest.py verify --dist dist --source .`
  checks the manifest of the built distributions. The build job emits
  `dist/artifact-manifest.json` and `dist/sbom.cdx.json` and the publish
  job attests them with the distributions. The manifest binds the
  double-build record, the census result and the origin-smoke and
  sdist-scope results — each bound to the artifact hash it ran
  against — to the artifacts' SHA-256 digests, with per-member
  digests for both archives. The sdist evidence must record executed tests.
  The verifier checks the build epoch and, for new manifests, the source
  fingerprint recorded by the double build. Generated Hypothesis and
  Coverage.py data do not change the fingerprint. Earlier manifests keep
  their recorded digest and can still be checked.
  The SBOM's license inventory is
  enumerated from PyPI JSON at generation time (dev closure exactly
  `pylock.toml`; hf closure walked from `requires_dist`); a license
  the primary source does not state unambiguously is `NOASSERTION`
  in the SBOM and named in the manifest. The verifier checks the saved
  bindings and source digest. The test tools and GitHub attestations
  provide execution evidence and provenance.
- `python tools/artifact_manifest.py rebuild-check --dist dist --epoch <SOURCE_DATE_EPOCH>` — the
  from-sdist rebuild, run in the release workflow: the sdist is
  extracted with tarfile's `data` filter, the extracted tree's
  mtimes are normalized to the epoch, and the wheel is rebuilt with
  the epoch set; the result must be byte-identical to the manifest's
  wheel. A delta confined to zip entry timestamps is reported as
  metadata-only from the manifest's per-member digests, naming the
  restamped members, and a content difference names the differing
  members — the naive-rebuild mismatch is explained, not opaque.
- CLI smoke: `catalog`, `inspect examples/fixtures.json`, and `doctor` against
  synthetic and real (locally generated) checkpoint directories.
- HTML report validated programmatically: required structure, zero external
  assets (no http/https/script/link/img/iframe, strict CSP), all text pairs at
  WCAG AA contrast (minimum measured 6.81:1), hostile-input escaping, byte-identical
  re-rendering, all six decision values rendering safely.
- Config files validated: CI YAML, Dependabot YAML, pre-commit YAML and
  `CITATION.cff` parse and match their schemas; GitHub Action versions
  (`checkout@v7.0.1`, `setup-python@v7.0.0`) and pre-commit hook IDs/tag
  (`ruff-check`, `ruff-format`, `v0.17.0`) verified against the official
  release/tag APIs and the hook manifest. (`pre-commit run` itself could not
  execute in this sandbox — outbound git to github.com times out — but runs
  exactly the `ruff check`/`ruff format` commands verified clean here.)
- Adversarial red-team round: 1 high (FIFO hang), 1 medium (output-dir
  ordering), 4 low findings — all fixed with regression tests; 10 attack
  vectors verified as defended (selection-rule gaming, boundary bypasses,
  locale-independent byte-identical reports, symlink escapes, XSS, supply
  chain, ReDoS, algorithmic DoS, generation-config influence, docs
  spot-checks). Full report in `docs/SECURITY.md`.
- `bandit` — 0 issues on `model_protocol_lab/`; `pip-audit` — clean on the
  installed set (after upgrading install-time `pip`/`setuptools`).

## Design notes with primary-source grounding

- Raw token evaluation (`add_special_tokens=False`) follows the workflow the
  Hugging Face chat-templating docs prescribe for avoiding duplicated special
  tokens; the BOS-duplication pitfall it avoids is documented by both HF and
  lm-evaluation-harness.
- The token-ID boundary match is exact by design; the known false-negative
  mode (same boundary text, different tokenization — cf. HF transformers'
  `StopStringCriteria`) is surfaced per observation as `boundary_text_match`
  and documented in `docs/USAGE.md` §4. It never changes the pass criterion.
- Decode order of operations: the lab cuts in token-ID space, then decodes
  (`decode(output_ids[:cut])`, `skip_special_tokens=False`,
  `clean_up_tokenization_spaces=False`); lm-eval decodes first and truncates
  at the string level. These can differ at the cut edge for subword
  tokenizers; boundary IDs should be verified in context (`doctor
  --boundary-ids`).
- The conservative selection rule (exactly one all-pass candidate; ties and
  failures abstain; winner frozen before held-out) has no counterpart in the
  surveyed harnesses; it is this lab's own discipline, not an industry
  standard.

## Prefix-cache validation checks (2026-12-04)

- Stage and stored-report validators agreed with their prior results
  on 11,990 control pairs over generated profiles and altered fields.
- The stage rejects counts and block sizes outside the float range used
  to recompute candidate fractions. The report reader already rejected
  these values.

## Prefix-cache profile checks (2026-12-04)

- The paired control matched 4,340 profile cells, including varied block
  sizes, duplicate prompts, and nonevaluable inputs.
- Across 25 alternating CPU measurements, the shared-prefix workload
  of 262,400 prompt tokens took a median of 25.1 ms, down from 38.2 ms.
  The disjoint-prefix workload of 65,536 tokens took 57.3 ms, compared
  with 57.2 ms previously. These measurements cover local aggregation.
- Inconsistent stage totals return `stage_invalid`. Valid projections
  retain the full stage total, including observations for candidates
  outside the requested comparison.

## Structured stage grading checks (2026-12-04)

- The nine-fixture, two-candidate control admits nine schemas and reuses
  them for all 18 response classifications. Its candidate counts and
  rates matched the previous implementation, which repeated validation
  for those responses.
- The direct classifier agreed on 14 control inputs, including invalid
  definitions, duplicate keys, and non-finite numeric values. The
  invalid-stage mutation test still requires refusal before model calls.

## Structured fixture and tool-definition checks (2026-12-04)

- Fixture admission and prompt assembly each validate nine schemas,
  down from 18 per operation. The paired control matched all structured
  schemas, expected-answer verdicts, and both sets of nine fixture objects.
- Required tool parameters with an undeclared name or a non-string value
  raise `ValueError`. The latter previously raised `TypeError` for an
  unhashable value. Existing supported definitions and calls retain
  their serialized forms.

## Serving journal checks (2026-12-04)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,716 tests** with the hashed `dev-hf` lock.
- A stop after the synced header leaves the plan readable. The reader
  reports each planned fixture as `cell_not_executed` with an empty
  record list and an incomplete journal.
- Footer metadata cannot displace the completion flag. The existing
  finalized-document and incremental-record controls exercise both
  representations.

## Tokenizer and callable reference checks (2026-12-04)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,715 tests** with the hashed `dev-hf` lock.
- Template alignment matched 18,629 reference comparisons and 16
  conformance rows on the pinned tokenizer. A separate control matched
  256 marker-isolation probe rows and checked mid-sweep cancellation.
- Re-rendering a recorded likelihood report changed three reading cells
  and the paired HTML digest. The JSON observations and interpretation
  codes matched the original.
- The input and result inventories resolve callable names from Python
  source. Their fixtures cover argument order, string annotations, unions,
  and both result section styles without importing the audited package.

## Measurement and reference checks (2026-12-04)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,713 tests** with the hashed `dev-hf` lock. Focused controls cover
  matched comparison populations, incomplete selection, and exact stop
  replay. The synthetic sample retains its recorded result and HTML bytes.

## MCP transport checks (2026-12-04)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,708 tests** with the hashed `dev-hf` lock. The stdio controls cover
  legacy and request-scoped framing, output order, and cancellation while
  output is blocked or before a worker enters a tool.

The EOF control retires the registration of a tool that outlives the
shared drain. A separately registered call remains active.

The archive-scope test now compares directories by filesystem identity.
On Windows, the prior assertion saw a short temporary path and the
same directory's expanded path as different strings. A local alias
reproduced the failing assertion and passed with the corrected check.
[Windows failure receipt](https://github.com/strmt7/model-protocol-lab/actions/runs/47243486369) (run 47243486369; the original artifact link has expired)

## Matrix accounting reconciliation (2026-12-12)

The real-checkpoint matrix accounting in
`docs/REAL_CHECKPOINT_VALIDATION.md` is rolled to include the
2026-12-01 TinyLlama Llama 3 completion recorded above: the
TinyLlama table now carries the llama3 row (5 candidates, 60
search generations, 0/12 exact-and-boundary passes per candidate,
`no_candidate`, 4,871 s on the shared Xeon host), the matrix
reading totals eight rows and 384 generations with all eight
decisions `no_candidate`, and the cycle-240 remainder bullet is
superseded by a dated completion note (the six killed November
attempts stand as that cycle's record). Every figure was
re-verified against
`docs/evidence/2026-12-01-tinyllama/measurement.json` before
publication: failure-mode sums 41 `eos-without-boundary` and 19
`no-boundary-in-N`, stop causes 41/8/11, boundary audit 41/60,
replay matched on both recorded cells. No measurement was
re-run; the Dec 1 execution is the evidence. The release notes
state the same rolled total. The gated Llama-3.2 rows remain
the only unrun R2 items.

## Cloud checks (2026-12-04)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,703 tests** with the hashed `dev-hf` lock. The new controls
  exercise repair of an incomplete browser cache, callable inventory, and
  bounded local archive-test diagnostics.

The offline pre-flight reproduced 118 tokenizer matrix rows and the
complete template probe on pinned SmolLM-360M-Instruct. Nine rows passed
and 109 failed their declared tokenizer checks. The report now states the
scope of those checks and points to the separate inference run for
behavioral evidence.

## Cloud checks (2026-12-03)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,700 tests** with the hashed `dev-hf` lock after adding the diagnostic
  search decision and portfolio attribution controls.

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,695 tests** after adding the local adapter shutdown and MCP model
  lifetime controls. The focused backend, MCP, and mutation suites
  passed 107 tests. The mutation tests released their scratch copies
  on completion.

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,693 tests** with the hashed `dev-hf` lock after adding the
  request-local cache accounting and determinism replay controls.

The request-local CPU cache control used eager float32 SmolLM-360M-Instruct
on Transformers 4.57.1 and 5.22.1. The cached run reproduced the 24
retained raw output streams and the three unequal padded batch rows on
each version. The normal CLI replay reproduced six recorded search cells.
A matching resume reused those cells with zero submitted search positions.
A different cache policy refused the same journal before generation.
Report diff, exact-position admission, cancellation, and fresh-cache
controls are described in the status plan.
[Cache measurement](docs/STATUS_AND_IMPLEMENTATION_PLAN.md#request-local-cache-feasibility)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,691 tests** with the hashed `dev-hf` lock after adding the
  catalog startup import-boundary control.
- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,690 tests** with the hashed `dev-hf` lock after adding CPU
  forward-position caps and the fully excluded few-shot report control.
- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,688 tests** with the hashed `dev-hf` lock after adding the CPU
  forward-accounting and journal-reuse controls.
- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,686 tests** with the hashed `dev-hf` lock after the few-shot
  confirmation regression and the hierarchy cancellation controls.

## Cloud checks (2026-12-02)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,684 tests** with the hashed `dev-hf` lock after the CLI, MCP, and
  serving lifecycle regressions.

The exact-source verification record for `ce62600` covers the Linux
and Windows tests, local reproducible distributions, and installed
Transformers export. It also links the non-publishing release verdict.
[Verified checkpoint](docs/STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

## Cloud checks (2026-12-01)

- `python -m pytest --collect-only -q -p no:cacheprovider` collected
  **10,675 tests** with the hashed `dev-hf` lock.
- The frozen TinyLlama Llama 3 CPU row completed 60 search cells and
  returned `no_candidate`. The report pair and redacted bundle verified.
  [Checkpoint evidence](docs/REAL_CHECKPOINT_VALIDATION.md#frozen-tinyllama-llama-3-battery-on-cpu-2026-12-01)

## Cloud checks (2026-11-30)

- Both Ruff pre-commit hooks passed on `081814e` in a disposable
  checkout when invoked with `pre-commit run --all-files`.
- Both frozen SmolLM-360M cohorts and the tie control were sealed and
  verified. The multi-turn comparison selected ChatML and confirmed
  both held-out fixtures. The six search continuations replayed
  token for token. [Checkpoint evidence](docs/REAL_CHECKPOINT_VALIDATION.md)
- After the EOS readback fix, a fresh run on the same checkpoint
  recorded EOS ID 2, completed the stop-cause and sensitivity
  sections, and verified. The earlier six search continuations
  still replayed against the updated adapter.
- Desktop Chromium rendered the selected and tie reports. The
  candidate table sorted by pass rate, the held-out link reached
  its 2/2 summary, and the tie report showed that evaluation was
  skipped. The report origin emitted no console errors in these checks.
- The scheduled Linux CI run completed successfully. CI and Windows
  portable failed on all four open Dependabot PRs.
  [Scheduled CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46487645342)

## Not established

- The gated Llama-3.2 rows, CPU/GPU parity and VRAM fit remain
  unmeasured.
- Broader browser and viewport coverage for `report.html`.
- No full-codebase mutation-testing run (scoped cosmic-ray trials on
  `fixtures.py` and `core.py` only; see `docs/RESEARCH_LOG.md` Cycles 3–4).
- The matched CPU comparisons cover specific fixtures and checkpoints.
  The results do not establish comparative performance on broader
  tasks or serving runtimes. [Measured comparisons](docs/STATUS_AND_IMPLEMENTATION_PLAN.md#token-efficiency-measurements)

## Important limitations

1. The automated adapter integration tests build a tiny local GPT-2.
   The CPU case studies cover the exact recorded GPT-2 and Llama
   checkpoints. Other architecture and dependency combinations
   require their own conformance evidence.
2. Exact string fixtures are strict behavioral probes, not general model-quality metrics. Group IDs and exact-duplicate checks do not establish semantic independence.
3. A unique all-pass search candidate can still be a false selection on an insufficient fixture set. There is no statistical confidence estimate.
4. The supplied example is only a schema demonstration. Build separate representative search and held-out families before drawing conclusions.
5. Full-prefix greedy decoding is slow and float32 weights can consume substantial memory. No general laptop-size or GPU-fit guarantee exists.
6. Cancellation is cooperative. A running kernel, model load, tokenizer operation or filesystem operation may not stop immediately.
7. Asset hashes provide identity checks, not a sandbox or a guarantee against concurrent file substitution. Use immutable trusted model assets.
8. Default JSON omits observations but still contains metadata and format strings. Opt-in evidence can reveal text through token IDs. There is no guaranteed secure erasure.
9. Report creation is not a multi-file atomic transaction. A write failure may leave a partial output directory; retry with a new directory after inspection.
10. The run token cap covers recorded prompt and output IDs. Estimates of
    repeated forward positions and measured elapsed time have separate
    meanings and cannot establish equal compute across runtimes.
11. Transformers template export covers alternating user and assistant
    text with a single configured EOS. Its template and tokenizer checks
    establish prompt parity. Generation parity needs a matched trace for
    the checkpoint and runtime. [Export scope](docs/USAGE.md#16-export-and-verify-a-transformers-template)
12. There is no live training instrumentation, arbitrary template inference,
    model-weight reverse engineering, distributed execution or production web service.

## Release gate

Do not tag this source as a validated release until the execution, dependency, integration, privacy, scientific-evaluation and reproducibility gates in DEVELOPMENT_PLAN.md are satisfied with retained evidence. Record failures as well as passing results. Do not weaken assertions merely to obtain a green suite.

## Fresh-install and CLI smoke test (cycle 94, 2026-10-16)

- Fresh venv (`python3 -m venv`, no extras): `pip install .` exits 0;
  `model_protocol_lab.__version__` reports `0.1.0`.
- All 8 CLI subcommands (`catalog`, `inspect`, `doctor`, `run`,
  `fixtures`, `diff-reports`, `diff-backends`, `debug`) print `--help`
  cleanly from the installed entry point.
- Functional smoke (installed package, no dev checkout):
  `catalog` lists families; `inspect examples/fixtures.json` ->
  `{"search_cases": 2, "held_out_cases": 2, "valid": true}`;
  `doctor --model` on a weights-less stub fails closed with a
  structured `failed` verdict (`require_one_standard_safetensors_layout`);
  `fixtures build examples/fixtures.csv --output` ->
  `inspect` round-trip valid; `diff-reports` on the sample report
  against itself reports "No differences".
- `run` / `debug` / `diff-backends` were not exercised here: they need
  a real tokenizer/checkpoint (`hf` extra), covered by the
  integration tests instead.
