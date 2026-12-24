# Release notes — model-protocol-lab 0.2.0

These notes describe version 0.2.0. The stable-release ledger
records the checks, evidence and remaining limits for each
candidate commit.
[Stable-release ledger](https://github.com/strmt7/model-protocol-lab/blob/main/docs/STABLE_RELEASE_LEDGER.md)

## What this is

Model Protocol Lab compares how a local language model answers
the same fixtures under different conversation formats. It records
exact token IDs and response boundaries, tests a sole search winner
on held-out fixtures, and abstains when the evidence cannot support
a choice. Its catalog covers 29 text-only format families and
bounded variations in BOS tokens, prefixes and thinking markers.

## What's new in 0.2.0

Everything since the 0.1.0 notes (2026-10-16), which described a
tree that was never tagged. These notes currently run through
cycle 241; later cycles are recorded in `CHANGELOG.md` under
`[Unreleased]` and fold into these notes when the owner makes the
version decision. The headline additions:

- **Verified Transformers template export** produces a versioned local
  artifact for alternating user and assistant text and one declared EOS.
  Reload checks exact prompt bytes and input token IDs.
- **Report-pair bundles** seal the selected JSON and HTML directly with
  `pack --report-pair-only`.
- **Lower-cost prompt sweeps** reuse the completed run and skip
  inapplicable token depths. The matched SmolLM CPU test used 20
  generation calls after earlier code used 28. [Measurement and reproduction](STATUS_AND_IMPLEMENTATION_PLAN.md#token-efficiency-measurements)
- **Keyboard report navigation** uses native buttons for sortable
  headings and keeps section destinations visible.
- **Probe instruments beyond the format catalog**, each with a
  frozen protocol and a diff surface: surface-noise,
  template-robustness, record-notation, canonical-form,
  invisible-chars and confusable-skeleton probes, plus experiment
  bundle packing and verification (`pack` / `verify --bundle`).
- **An MCP server** (`model-protocol-lab-mcp`) exposing the probe
  and control tools to MCP clients, with JSON-RPC error mapping
  that separates client input errors from server failures.
- **A findings-integrity pass** (cycle 225): code-scanning alerts
  fixed in code rather than dismissed, and every suppression
  annotation withdrawn so the remaining analyzer findings stand
  open and enumerated.
- **Production-readiness corrections** (cycle 226): two research
  citations that did not survive primary-source verification were
  removed from the research log with their downstream inferences;
  the remaining lagging JSON parsers were brought under the same
  strict discipline (depth cap, no NaN/Infinity, no duplicate
  keys, no lone surrogates) as their hardened siblings; and the
  CLI surface gained one documented exit-code table.
- **The deferred correctness findings closed** (cycle 227): every
  correctness finding deferred from the readiness pass was fixed
  in the producer and its test oracle together, each with a
  reproducer that failed before the fix and passes after —
  manifest validation of non-finite values, MCP error-code
  discipline for malformed versus unprocessable input, digest
  verification failing closed at five sites, and the diff
  reports' remaining partial-equality seams.
- **Release machinery and tooling integrity** (cycle 228): the
  PEP 517 build backend is pinned (`setuptools==84.2.1`) and the
  canonical sdist normalizes tar member modes, so identical
  content builds byte-identically under any umask; the crawl4ai
  and CocoIndex tool lockfiles are now complete hash-pinned
  closures like the docs and CI locks, each proven by executed
  `--require-hashes` installs; the contamination sweep
  runs under a 10-second deadline budget and reports a partial
  prefix instead of consuming unbounded time on large corpora;
  and the CLI's test signal hook can no longer truncate an
  existing file (exclusive-create open).
- **DeepSource fix-down waves** (cycles 229–230): 559 analyzer
  occurrences fixed in code across two waves, verified by local
  proxy analyzers and whole-tree rescans (DeepSource itself
  produced no analysis run for these heads). The derived
  standing-open remainder (352) is enumerated per code in
  `docs/SECURITY.md`; nothing was dismissed, ignored, or
  suppressed.
- **Three more frozen probes** (cycles 231, 233, 237):
  compatibility-form substitution (`--compatibility-form`),
  enumeration convention (`--enumeration-convention`), and
  typographic emphasis (`--typographic-emphasis`) — the last is
  the lab's first equivalence-certifying instrument: when its
  certificate event holds, an arm is labelled
  `equivalence_certified` at δ = 0.34, with the completed bound
  and the family-wise price printed beside every label. A
  producer/mirror truthiness asymmetry the bug hunt found in
  the emphasis decomposer was fixed in cycle 238.
- **Docs truth-repair** (cycle 232): the README's comparative
  claims were re-verified against primary sources (26 tools)
  and narrowed to what the sources carry, and "pre-registered"
  was replaced by "frozen in advance" across the living
  documents — the rules are fixed in code before a run, but no
  independent registry is claimed.
- **Test-infrastructure hygiene** (cycle 234): the Unicode
  census reads only the vendored, digest-pinned
  `tests/data/UnicodeData.txt` (the workspace-local fallback
  behind the red foreign-interpreter CI legs of cycles 231–233
  is gone), and the debug signal tests pin the child's signal
  dispositions instead of relying on a timing window. The
  cycle's closing CI was the first fully green one since
  cycle 230.
- **Real-checkpoint evidence** (cycles 235 and 240): the lab's
  first measurements on real checkpoints. Four checkpoints
  were acquired with revision pins and SHA-256 digests (GPT-2
  124M/355M/774M and TinyLlama-1.1B-Chat) and run through a
  frozen battery: seven rows, 324 generations, every decision
  `no_candidate` (0/12 exact-and-boundary passes per candidate;
  no held-out generation ran), with the per-row failure
  taxonomy recorded in `docs/REAL_CHECKPOINT_VALIDATION.md` —
  including the GPT-2 core battery's taxonomy record (the
  `no-boundary-in-N` label on all 96 generations — a label
  that does not separate a missing boundary sequence from
  a wrong answer — while a string-level stop would have
  fired in 95). A later CPU run on a different host (Intel
  Xeon Platinum 8573C, 2 threads; disclosed in
  `docs/REAL_CHECKPOINT_VALIDATION.md`) completed all 60
  search cells for TinyLlama's Llama 3 row. Each candidate scored 0/12 and the
  decision was `no_candidate`. With that row, the frozen battery
  totals eight rows, 384 generations, every decision
  `no_candidate`. A separate pinned SmolLM CPU run
  selected ChatML and passed both held-out fixtures. Gated Llama-3.2,
  the 3B row that exceeded available RAM, and Gemma remain outside
  these measurements.
  [Checkpoint evidence](https://github.com/strmt7/model-protocol-lab/blob/main/docs/REAL_CHECKPOINT_VALIDATION.md)
- **One-branch docs publishing** (cycle 236): the docs site
  publishes by GitHub Actions workflow and the `gh-pages`
  branch is deleted — the repository keeps exactly one branch,
  `main`. Deployment records minted by each publish are
  deleted immediately after verification under the standing
  duty.
- **Dependency fixes.** At the time of that fix the CocoIndex lock
  pinned filelock 4.2.9 and litellm 1.108.4 (historical figures: the
  lock has since moved to filelock 4.3.2 and litellm 1.113.4; see
  `CHANGELOG.md`). The verified lock cleared the 13 previously
  recorded filelock Dependabot alerts. The separate dev-hf dependency
  update and its resolver limits remain documented in the security
  policy.
  [Security record](https://github.com/strmt7/model-protocol-lab/blob/main/docs/SECURITY.md)
- **Stored-payload robustness** (cycle 241): the findings of
  bug-hunt waves 4–6, one family, fixed together. The diff
  and report mirrors and the HTML renderer now type-check
  stored payload values before consuming them, so a damaged
  or crafted results file degrades to the frozen
  `available: "neither"` vocabulary instead of crashing
  `diff-reports` or the renderer with a raw traceback; two
  stored-field grammars (the confidence mirror's final-line
  grammar and the bundle manifest's SHA-256 screen) now apply
  fullmatch semantics, and the distraction plant grammar was
  converted to fullmatch after a census proved no shipped
  fixture carries a newline-terminated expected value. Every
  fix is pinned by a regression test proven to fail on the
  pre-fix code.

## Verifying a release artifact

Releases are built reproducibly and published with PEP 740
attestations (see `.github/workflows/release.yml`). To verify an
artifact you downloaded:

```sh
gh attestation verify <artifact> --repo strmt7/model-protocol-lab
```

To reproduce the artifacts yourself, build twice from the tagged
tree with the tagged commit's timestamp as the epoch and compare
SHA-256 hashes with the published assets.
