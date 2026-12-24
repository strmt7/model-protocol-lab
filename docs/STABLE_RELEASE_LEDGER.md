# Stable-release ledger: baseline record, finding status, readiness design

**Verdict at this baseline: NOT RELEASE-READY.** This ledger is the
running evidence record of the stable-release program that implements
the [2026-11-10 audit plan](audit/2026-11-10/PLAN.md) (work packages
W0–W8). It records the frozen baseline, the status of every audit and
wave-9 finding with its evidence, and the design of the readiness
entry point that W1/W8 built. Later work packages update the
finding rows **only** with fresh evidence bound to a newer source;
a checklist entry is never itself proof.

**Current-state addendum (2026-12-24, cycle 287):** W0-W8 are complete
and the 52-row ledger extraction is 51 fixed / 0 open / 1 blocked
(RR-05, the parked DeepSource quota). The historical sections below run
through the 2026-12-05 checkpoints; current gate and workflow state
lives in [STATUS_AND_IMPLEMENTATION_PLAN.md](STATUS_AND_IMPLEMENTATION_PLAN.md).

Companion document: the [stability contract](STABILITY_CONTRACT.md)
(capability inventory, per-section contract table, boundary invariants).

## 1. Baseline record (W0)

| Item | Value |
| --- | --- |
| Baseline head | `1ffdb64005f87d7b95a9ff98d462241c9054b52f` (`main`, 2026-11-10) |
| Audit baseline | `d8a1346343e1b50b28bf567ab6b193b38fc79608` |
| Tracked files at baseline head | **587** (blob entries in the recursive git tree, counted from the GitHub API tree, not truncated) |
| Tracked files at audit baseline | **579** (same method; matches the audit's own inventory count) |
| Delta | +8 files, 0 removed, 2 changed — all documentation: added `docs/HANDOVER.md` and the 7 files of `docs/audit/2026-11-10/`; changed `AGENTS.md` (audit pointer) and `CHANGELOG.md` (audit entry) |
| Package identity check | Every blob under `model_protocol_lab/` (76 files), `tests/` (256), `tools/` (20), `examples/` (5), `fuzz/` (1) and `.github/` (17) is **byte-identical** between the audit baseline and this baseline (API tree comparison). The audit's "documentation-only delta" claim is verified, and every audit finding stated against `d8a1346` is stated against the code this ledger covers. |
| Suite at audit baseline | 9,676 tests, CI run 42835070179 green on the audited head (audit evidence) |
| Coverage floor at baseline | 95.35207221373815% (precise, from `coverage json`; set by cycle 244) |
| CI at this baseline (read 2026-11-10 ~20:30 CET) | Workflows completed green: Docs, CodeQL, Secret scan, Scorecard, Cross-OS smoke. Main CI run 42880807349: lint/typecheck, build/twine and dependency/security jobs green; the three test legs still in progress at read time — recorded as **not yet passing**, per the rule that missing evidence is non-passing. Findings guard failed on its DeepSource leg only (blocked-external, RR-05). |
| Deployments at baseline | 0 (the two records minted by the audit commits' Docs publishes were retired by the standing deactivate-then-delete duty) |
| Already fixed before the audit baseline | The 13 filelock Dependabot alerts (cycle 245, commit `d8a1346` itself): 0 open Dependabot alerts at baseline. Not an audit finding; recorded so the fix is not re-litigated. |

Top-level manifest shape at the baseline head (blob counts):
`tests/` 256, `site/` 101 (tracked generated site output — RR-16),
`docs/` 76, `model_protocol_lab/` 76, `tools/` 20, `.github/` 17,
`model_protocol_lab.egg-info/` 6, `examples/` 5, `.agents/` 3,
`.clusterfuzzlite/` 3, and 21 single files at the root (including
`pylock.toml`, `pyproject.toml`, `mkdocs.yml`). Total 587.

## 2. Finding-status ledger

Status vocabulary: **open** (defect/gap present at baseline),
**fixed-with-evidence** (a named commit + the execution that proves
it), **blocked-external** (cannot be advanced from this host; the
blocker is named), **design-debt-accepted-for-W<n>** (the audit itself
classifies the item as design debt with an owning package),
**pending-verification** (a lane's execution is still running; no
status is guessed). "Verification" cites the strongest evidence behind
the status: the audit's own execution at `d8a1346` (tree-identical to
this baseline, §1), the semantic-keys lane, the projection-census
lane, the bug-hunt wave-9 report, or the audit-verify lane's execution
ledger (`~/workspace/agents_out/audit_verify/ledger.md`, outside the
repo). Priorities and owning packages are the audit's.

### 2.1 Audit findings RR-01 – RR-18

| ID | Pri | Finding (short) | Status | Owning WP | Verification |
| --- | --- | --- | --- | --- | --- |
| RR-01 | P1 | `.gitleaks.toml` defines no rules; the configured secret scan is vacuous | **fixed-with-evidence** | W1 | audit-executed; **fixed in W1**: the config now extends the default rule set (`[extend] useDefault = true`). The miss was reproduced pre-fix with the checksum-verified pinned 8.30.1 (private-key/JWT/Slack canaries missed under the old config in both dir and history modes; fabricated `ghp_`/OpenAI shapes are not caught even by default rules and were excluded as canaries). The permanent proof is `tests/test_gitleaks_sensitivity.py`: exactly its two repo-config canary tests fail on the pre-fix config, all six pass after, and the Secret scan workflow runs the module with the pinned binary before scanning. Both flagged fixture strings were replaced at source with invariant-preserving equivalents; the working tree scans clean under default rules with NO allowlist, and the full history (read-only public clone at the pre-W1 head) scans clean under the repaired config and shows exactly the 2 adjudicated fixture findings without it. The two cycle-210 exact-regex entries were REMOVED on the owner's 2026-11-11 no-exceptions order ("solve the findings or leave them be"), executed at 3efc51db: `.gitleaks.toml` now carries no [allowlist] at all, and the cycle-210 pin asserts zero allowlist regexes. The Secret scan history job therefore reported exactly the 2 known verified-synthetic fixture findings (test_cycle79/test_cycle55 strings in pre-W1 commits) until the owner closed the question by authorizing a full git history rewrite on 2026-11-12: both fixture strings were replaced in all historical blobs with the same replacement strings used at source in W1 (`ARBITRARY-TEXT-leak-1`, `probe-value-hunter2-leakprobe`), the config's own enumeration comments were updated to match, and a post-rewrite full-history scan with the pinned gitleaks 8.30.1 reports zero findings (the Secret scan history job is green at the rewritten head). Nothing stands open on this row. All commit SHAs from the earliest affected commit onward changed as a consequence of the rewrite — SHAs cited in records written before 2026-11-12 (including the removal commit cited above) are pre-rewrite and historical. **Third finding, closed by removal the same way (W3, 2026-11-13)**: the W3-3 push's test-layer manifest (`tests/test_layers.json` in commit ace1c84f) tripped the same `generic-api-key` rule at line 137 — the scanner read the substring "token" inside a test filename (`test_cycle206_tokendepth.py`) and treated the next sorted manifest entry as that key's value. No credential exists; the project owner reproduced exactly one finding with the pinned gitleaks 8.30.1 on a fresh clone and adjudicated it a pure false positive. Under the standing no-exceptions order the fix was again removal, never an allowlist: the test file was renamed to `tests/test_cycle206_depth.py` (byte-identical content; the gated rename push is fa1688af pre-rewrite, 5f7a86dd post-rewrite), which made the directory scan clean, and the owner then authorized a second, surgical history rewrite (2026-11-13): only ace1c84f's manifest blob was replaced (a2d28dc4 → cddda5b8) via commit-tree with authorship and messages preserved, the rename commit replayed on top with a byte-identical tree (head tree 8b2577af unchanged; 375 commits preserved; ace1c84f's post-rewrite twin is 347a5f5a). A fresh public clone at the rewritten head 5f7a86dd scans zero findings in both history and directory modes, and the Secret scan workflow is SUCCESS there. Pre-rewrite SHAs after c1857937 are historical; c1857937 and older are unchanged. The literal old filename survives only in `docs/RESEARCH_LOG.md` prose — a deliberate honest-history exception that never triggered the rule. **Current-state correction (2026-12-24):** the original RR-01 defect remains fixed, but the Secret scan history job is red again at `7b84f82a`: gitleaks reports five `generic-api-key` false positives in historical blob `90e78a40` from the 2026-12-19 hash-truth manifest serialization at `7c844ca5`. Follow-up `292ee247` removed that shape at source with no allowlist, so the current tree is clean; the history scan stays red until the owner decides on a surgical rewrite of that one historical blob. No allowlist or suppression is in place |
| RR-02 | P2 | Malformed stored reports crash consumers (frontier `decision_steps` scalar; floor `budget_robust: []`; precision mixed-type sort) | **fixed-with-evidence** | W2 | audit-executed through the public CLI; **lane-confirmed verbatim** (both CLI cases incl. the valid-JSON-before-failure floor shape, and the precision sort in both input orders) **Fixed in W2 push 1 (2026-11-11)**: consumers gate container/element shapes before iteration, sorting and lookup across diffreports and reporting (frontier decision_steps/flip_ranges/pass_steps/budget_robust, held-out floor budget_robust, precision unavailable_candidates), and diff-reports builds both outputs fully before emitting either — no partial-success artifact. Regression: tests/test_w2_input_boundary.py (every defect case fails on the pre-fix tree, every control passes) |
| RR-03 | P2 | Negation section is produced but never diffed; a 16/16 → 0/16 change reads `identical: true` | **fixed-with-evidence** | W2 | audit-executed with producer pair; independently confirmed structurally at baseline (no `_valid_negation`, no dispatch — stability contract §2.2) **Fixed in W2 push 3 (2026-11-12)**: `diff_negation` dispatches the section under the recompute standard (`_valid_negation` gates exact key sets, the int protocol seed, and candidate/case counts against the frozen case generator, and compares every stored aggregate against `negation.aggregate_candidate` recomputed from the stored records; malformed records fail closed), the differ reports protocol/candidate/headline/arm/discordance drift, the summary gains negation_changed/negation_asymmetric, and render_summary names the drift. The instrument census is now a mechanical registry in diffreports (SECTION_DIFF_KEYS: 56 dispatched results sections; UNDISPATCHED_SECTIONS: 8 named opt-outs with reasons — the four cli.py fail-softened diagnostics and the four doctor/diff-backends surfaces), pinned against the bare-pair diff dict and the cycle-67 oracle by tests/test_w2_negation.py, which also drives the genuine producer pair (16/16 → 0/16 no longer compares identical). The cycle-67 and cycle-27 oracles gained independent negation mirrors. Measured reconciliation: the shipped diff surface carries 55 section keys at baseline (W0 counted 53 dispatched; the two renamed sections, budget_frontier→frontier and held_out_budget_floor→held_out_floor, account for the difference in counting basis). **Amended in W2 push 6 (2026-11-12) on bug-hunt wave 10's finding F4**: the validator originally type-checked the protocol seed/fingerprint without recomputing them, so protocol-field tampering (floors, budgets, arm keys, the ground digest, the backend fingerprint) validated; `_valid_negation` now recomputes the full protocol object — exact key set, every field equal to `negation.protocol_object(seed, backend_fingerprint)`, and `fingerprint == negation.protocol_fingerprint(seed, backend_fingerprint)` — and binds the records to the generated case set (one record per case; skeleton and content/expected digests recomputed per record, wave-10 L4). Regression: `tests/test_w2_wave10.py` (seven protocol tampers and four record/case mismatches fail on the pre-amendment tree); the push-3 protocol-drift test now builds its second run genuinely (a different backend fingerprint through the real stage), since a merely overwritten fingerprint field is a forgery under the recompute |
| RR-04 | P2 | `_recomputed_equal` conflates JSON bool with number (`False` validates as `0.0`, incl. nested); precision type gates inconsistent | **fixed-with-evidence** | W2 | audit-executed (primitive + admitted artifact) **Fixed in W2 push 2 (2026-11-11)**: `_recomputed_equal` is now type-strict for every scalar on both sides (the pre-fix fallthrough admitted a stored bool against an expected float, and a stored int against an expected float; cycle 227's pin — a stored 0.0 against a recomputed int 0 is a rejection — fixes the contract as exactness against this package's own producers), the cycle-67 oracle mirrors it from the same spec, the six remaining `not in (True, False, None)` equality admissions (distraction ×2, leading-cell, numform boundary_text_match; precision fp32/bf16_passed; confidence native_verdict) are exact-type `_bool_or_none` gates, and the precision record loop gates `diverged` as bool-or-None before its identity probes. Regression: tests/test_w2_exact_type.py (every defect case fails on the pre-fix tree, every control passes) |
| RR-05 | P1 | DeepSource unavailable as a signal | **blocked-external** | W1 | Owner statement 2026-11-10: the DeepSource **quota is exhausted**; parked by owner order. On 2026-12-06 the exact `9913ec7` GitHub App suite and run independently confirmed a provider quota skip without any token. `tools/deepsource_github.py` distinguishes quota, GitHub access, pending checks and unobserved suites. Findings guard and local readiness retain the block and do not request an inventory for a proven quota skip. After refill, obtain a successful, complete exact-commit inventory before advancing; app check success alone is not acceptance. |
| RR-06 | P1 | Publication path does not enforce the quality gates (no exact-SHA readiness receipt consumed by `release.yml`) | **fixed-with-evidence** | W1/W8 | audit inspection of the workflow graph; publication itself remains owner-gated and prohibited under the plan. **W1 fence landed (2026-11-11)**: `tools/release_policy.py` — a release-policy verifier that, given an exact commit SHA and the version a release would claim, reads the GitHub API and accepts only when the CI run, the Secret scan run and the CodeQL run for THAT SHA all completed successfully, the `dependency and static security audit` job inside the CI run succeeded, and the tree at that SHA carries the claimed version; every gap rejects with a named reason (absent / incomplete / failed / cancelled / skipped / wrong-sha / job-not-success / wrong-version). The evaluation core is pure and covered by recorded-fixture tests (`tests/test_release_policy.py`: acceptance + every rejection mode + CLI recorded-evidence runs, no network). A non-publishing `.github/workflows/release-readiness.yml` (workflow_dispatch only, no tag triggers, no publish steps, no PyPI environment, read-only token) re-runs the full gate at the supplied SHA and then runs the verifier. `release.yml` was untouched by W1. **Closed in the W8 follow-up wiring cycle (2026-11-23)**: the W8 rehearsal (at 85549a7d) execution-proved the machinery and recorded the missing wiring as its blocker B2. `release.yml` now opens with a `readiness` job that runs the verifier live against the GitHub API for the tagged commit (`--sha "$GITHUB_SHA" --version "${GITHUB_REF_NAME#v}"` — the channel release-readiness.yml already established; the verifier has no receipt-file mode, its `--evidence-json` bundle mode being rehearsal-only), writes the receipt with `--out release-receipt.json` and uploads it as the `release-receipt` artifact. The build job `needs: readiness` and the publish job still needs the build, so a rejection (exit 1, named reason) or unobtainable evidence (exit 2, fail-closed) stops the run before anything is built or published. The job's grants are exactly the verifier's two reads (`contents: read`, `actions: read`), held at job level; the OIDC publish path, the tag trigger and the top-level permissions are unchanged. Regression: `tests/test_w8_release_wiring.py` (five wiring pins, all failing on the pre-fix workflow), plus the step's own command executed locally — accept at the then-current head ff9d9e3e with v0.2.0 (exit 0), wrong version v9.9.9 (exit 1, wrong-version), failed-evidence commit 57a4c217 (exit 1, "failed: ci run 44037185564 concluded failure"). The publication decision itself remains the owner's |
| RR-07 | P1 | Windows install from the checked-in locks fails (unmarked Linux-only `nvidia-cufile` in the cocoindex and dev-hf closures) | **fixed-with-evidence** | W3 | audit-executed on Windows (resolver); **lane premise executed from this host**: PyPI serves only manylinux wheels for `nvidia-cufile` 1.17.1.22, a Windows-platform download fails twice, and the census finds **38 unmarked platform-specific pins** across the two locks. The full Windows install itself is not executable from this host and stays an open W3 evidence cell. **Fixed in W3**: W3-1 (e86cc48d) platform-marked the platform-specific pins in the dev-hf, cocoindex and fuzz locks (37 marker sites; no version or hash changed — a wrong-OS closure member is now excluded by its marker instead of breaking the solve), proven at resolution level by an 8/8 uv `--python-platform` dry-run matrix (dev-hf windows/darwin × 3.11/3.12/3.13, cocoindex windows × 3.12) against a 4-cell failing pre-fix control. W3-6 (489ababa) then executed the install itself on a real windows-latest runner (`.github/workflows/windows.yml`, `windows-base` job: hashed pip.txt + dev-hf installs, editable install, `pip check`) — green at the closing head 8260cb51 (run 43568208870). The cell's first two runs found and fixed two genuine portability defects on the way (see RR-08); the install steps were green in all three runs |
| RR-08 | P2 | Dev setup and typing fail at the advertised boundary (Windows mypy: 34 errors in 3 files; dev-only collection errors) | **fixed-with-evidence** | W3 | audit-executed on Windows. **Fixed in W3, in four parts**: W3-2 (c1857937) folded the three POSIX-capability seams into one typed `platform_caps` module (`alarm_deadline`, `address_space_cap`, `make_fifo`), taking `mypy --platform win32` from 34 errors to 0 with POSIX runtime behaviour differentially proven unchanged (1,537-case matrix). W3-3 (347a5f5a, post-rewrite twin of the original W3-3 push) split the suite into a pinned test-layer manifest (base / hf / posix): the base layer collects with the heavy imports verifiably blocked (simulated absence), the POSIX-only classes and methods carry platform guards with reasons, and the two agent-tool test modules left the default run for a dedicated CI job. W3-4 (e47219c1) reconciled the setup documentation with the hashed locks the gate enforces (CONTRIBUTING canonical route, repo AGENTS.md pointer, USAGE §7 scoping, README route labelling, CI test-job display name). W3-6 (489ababa + repairs 6c9ac023, 8260cb51) executed the boundary natively: on a real windows-latest runner, native mypy is clean and the base layer collects 9,296 tests with 0 errors. The runs earned the claim by first failing on two real defects the Linux proxies could not see — `tools/layer_paths.py` printed through a text-mode stdout, so Windows glued a carriage return onto every path it handed to pytest (now byte-exact output, regression-pinned), and two audit test modules evaluated the POSIX-only `os.geteuid` in class-level skip decorators (now `hasattr`-guarded, AST-pinned). **Wave-11 amendment (2026-11-14)**: bug-hunt wave 11 then executed six low-severity defects in this row's new machinery — the layer classifier's class-body and dynamic-import blind spots and its missing relative-import edge (BH11-1/BH11-2), layer_paths' raw broken-pipe death (BH11-6), and the absence blocker's plain-ImportError infidelity — all repaired regression-first in the wave-11 push; the manifest is unchanged, no current module using the newly classified shapes (re-derived and diffed) |
| RR-09 | P2 | `identical` is narrower than artifact equivalence: two invalid sections compare identical with no diagnostic; held-out planned-count drift (1/1 → 50/50) is invisible | **fixed-with-evidence** | W2 | audit-executed; **lane-refined**: the collapse reproduces on `structured.adherence_gap`, `cache_profile.sharability_gap`, `confidentiality.gap` and `answer_collision.max_collision_rate`, but **not** on `boundary_audit.overall_rate` — the blast radius is section-dependent. The held-out count half reproduces exactly; **fixed in W2 push 4**: every diff now publishes `section_states` for all 56 dispatched sections (compared / one_sided / absent / unvalidated, from the Push-3 registry post-pass in `diffreports._section_states`); a section unvalidated on both sides whose payloads are present and not recomputed-equal is named in `summary.unvalidated_drift_sections`, rendered in the text summary, and breaks `identical` — identical garbage on both sides is unvalidated but not drift. The held-out stage's evidence counts are compared under the search stage's planned-count rule (`_held_counts`): differing planned/attempted for the common selected candidate produce `held_out_planned:{name}` / `held_out_attempted:{name}` config-drift entries (malformed counts compare as None, the search convention). Regression tests: `tests/test_w2_section_states.py` (the audit reproducer's 1/1 vs 50/50 pair and both-invalid differing pairs fail on the pre-fix tree); the cycle-67 and cycle-27 oracles carry independent mirrors, and cycle-13's planned-drift pin now also asserts the two held-out entries its fixture implies. **Reopened and re-fixed in W2 push 6 (2026-11-12) on bug-hunt wave 10's finding F2**: the push-5 evidence_excluded degradation (ORCH-01) compared nothing on the both-sides-excluded path, so stored-payload drift on default exports (an `expected_answer` change, an `answer_value` change, a removed record) read `identical: true` for the seven evidence-bound sections. That path now compares the stored payloads with `_recomputed_equal`: observable drift sets the section changed and publishes `unvalidated_drift`, breaking `identical`, while equal payloads stay `evidence_excluded` with no drift. The `raw_evidence_included` stamp is forgeable in principle; it only ever selects the weaker validation path, and both paths now detect observable drift by the same comparison, so forging it gains nothing toward a false identical. Regression: `tests/test_w2_wave10.py` |
| RR-10 | P1 | Hostile template rendering has only platform-dependent fallbacks (no portable containment/deadline) | **fixed-with-evidence** | W4 | known limitation, documented in code; audit-verified. **Pre-W4 hardening (wave 11, 2026-11-14)**: BH11-3/BH11-4 repaired two totality escapes in `address_space_cap` — the platform_caps fallback seam this row's containment story rides on: an unvalidated `headroom_bytes` escaped as a raw OverflowError or installed an undefined wrapped limit, and a malformed /proc VmSize line escaped as IndexError/ValueError; both are now on the documented yield-False path, boundary-pinned. **Fixed in W4 push 1 (2026-11-15)**: rendering moved out of the host process entirely — new `model_protocol_lab/render_worker.py` serves one worker per doctor-section invocation on the parent's own interpreter (versions cross-checked at the init handshake), over a length-prefixed JSON frame protocol with a hard ceiling in both directions. The parent enforces the 10 s per-render deadline on every platform and from every thread (the pre-fix off-main-thread burn ran unbounded — regression-proven: still burning at a 45 s join; post-fix it dies at ~11 s); the address-space cap now constrains the worker, so a memory bomb kills at most the worker; the rendered cap is enforced in the worker before the text crosses the wire. Worker-or-refuse (parent adjudication D-1): no in-process fallback; a worker that cannot start, or three consecutive deaths, fails the section closed with the one new detail `render_worker_failed`. Regression-first evidence in `tests/test_w4_render_worker.py` (golden renders byte-identical to the in-process reference across restarts; hostile battery; scripted fake workers for death/respawn/breaker/oversize/truncated/garbage frames; detail vocabulary gains exactly one code); the retired watchdog pins in test_cycle116/118 were rewritten against the worker contract, cycle-96's cap pins re-pointed at the worker's render helper, and cycle-132's restore-race pin at `platform_caps` (its W3 home). The session boundary also refuses non-positive/non-finite budgets — the old watchdog's disable escape hatch is gone by design. **Gate-found defect, fixed in the same push**: the first full-suite gate run died with SIGPIPE (exit 141) at 99% — `cli.main()` resets SIGPIPE to SIG_DFL in-process (cycle-226 pipeline convention), and under that disposition a request written into a worker that had died between requests killed the whole process instead of raising BrokenPipeError; in the shipped CLI the same shape would have aborted a run mid-section. `_request` now detects a dead worker before writing (liveness poll + a non-blocking drain of the reader channel, which single-flight guarantees is empty at request start) and degrades the pair; regression-pinned under an explicitly SIG_DFL disposition in the same test file |
| RR-11 | P2 | Release smoke can import the checkout instead of the installed wheel | **fixed-with-evidence** | W5 | audit inspection + isolated re-run. **Fixed in W5 push 1 (2026-11-17)**: the release.yml smoke step is now `tools/artifact_smoke.py` — it creates its own venv, installs the wheel with `--no-index`, runs every subprocess from an empty external directory under an allowlist-scrubbed environment (no PYTHONPATH/PYTHONHOME, user site disabled), and asserts import origin (package, cli and mcp_server resolve under that venv's site-packages) plus version equality with the wheel's own METADATA before trusting any output; it then exercises help for all 12 subcommands, catalog byte-compared against the source tree, a fixtures build + inspect round-trip, a sample-report diff, a pack + verify --bundle round-trip, and the MCP self-test. Regression: `tests/test_w5_artifact_smoke.py` reproduces the readiness sabotage arms against the probe (nothing-installed and wheel-installed, both with the checkout on PYTHONPATH — the origin assertion rejects both), proves the PYTHONPATH sabotage cannot reach the full smoke, and fails gutted and version-mismatched wheels. Executed against the real artifact on the build host: pinned-backend release build reproducible (wheel sha256 38434401bff9…), the new smoke passes all eight checks, catalog 9,275 bytes byte-identical to the source tree. **Receipt completed in W5 push 5 (2026-11-17)**: `tools/artifact_manifest.py` emits `dist/artifact-manifest.json` + `dist/sbom.cdx.json` from the build job — the manifest binds the double-build record (release_build `--build-record`), the archive census, and the smoke/scope results (each tool now writes a `--result-json` bound to the artifact hash it ran against; emit refuses any result bound to a different artifact) to the artifacts' SHA-256 digests, and the SBOM's license inventory is enumerated from PyPI JSON at generation time (dev closure exactly `pylock.toml`; hf closure walked from `requires_dist`; a license the primary source does not state unambiguously is NOASSERTION in the SBOM and named in the manifest — jinja2 is the standing case, its PyPI metadata carrying only the ambiguous "BSD License" classifier). `verify` re-checks every claim from the artifacts alone; wrong-version, altered-artifact, swapped-manifest, SBOM-tamper and member-tamper controls are rejected by named claims in `tests/test_w5_artifact_manifest.py`. **Reproducibility discipline completed in W5 push 6 (2026-11-17)**: `artifact_manifest.py rebuild-check` runs in the release workflow — the wheel is rebuilt from the published sdist under the declared conditions (tarfile data-filter extraction, epoch-normalized mtimes, epoch-stamped build) and must be byte-identical to the manifest's wheel; a delta confined to zip entry timestamps is reported as metadata-only from the manifest's per-member digests, naming the restamped members, and a content difference names the differing members (`tests/test_w5_rebuild_check.py`). Executed against the real push-5 artifacts: the declared rebuild is byte-identical, and the naive no-epoch rebuild is diagnosed metadata-only on exactly the six dist-info members the readiness lane measured independently |
| RR-12 | P2 | Sdist-shipped tests lack their dependencies; the sdist test scope is not self-contained | **fixed-with-evidence** | W5 | audit inspection of `MANIFEST.in` and test imports. **Fixed in W5 push 3 (2026-11-17)** by declaring the scope instead of growing the tarball: `tests/CHECKOUT_ONLY` (shipped in the sdist via MANIFEST.in, together with `tests/test_layers.json`) names every shipped test module that requires checkout content, with the reason per module — 68 modules, derived by execution, not inspection: an sdist-only collection (14 checkout-caused errors: 12 importing the checkout's `tools/` package, one reading `docs/USAGE.md` at import, one reading `.github/workflows/release.yml` at import) plus two full sdist-only runs in the project's own test environment (dev-hf lock + the sdist installed non-editable) whose 424 failures were adjudicated module by module (dominant cause: `examples/sample-report/results.json`, 209 failures; the rest read `examples/`, `docs/`, `.github/`, root files, or assume the development install's layout). `tools/sdist_scope.py` executes the declared scope — base + posix layers minus CHECKOUT_ONLY — from the sdist alone (pinned extraction, hashed locks, scrubbed environment, package-origin assertion) and is wired into the release workflow; `tests/test_w5_sdist_scope.py` pins the manifest's shape, completeness for the import-time class, and per-entry source evidence. MANIFEST.in's wording no longer implies a self-contained suite. One further checkout-bound module (test_cycle244_fixwave8) sits in the hf layer and is listed in both declarations. **Count corrected 65 → 66 in W5 push 4 (2026-11-17)**: that push's own new module, test_w5_census_gate.py, imports the checkout's tools/ package at module level and was initially omitted from the manifest (and appended out of sort order in tests/test_layers.json); Gate 4's contract tests — the test_w3_test_layers AST rescan and the test_w5_sdist_scope completeness pin — caught both omissions before the push landed, and the declarations were corrected in the same push. **66 → 67 in W5 push 5 (2026-11-17)**: test_w5_artifact_manifest.py, added by that push, likewise imports the checkout's tools/ package at module level and is listed from the start. **67 → 68 in W5 push 6 (2026-11-17)**: test_w5_rebuild_check.py, likewise listed from the start |
| RR-13 | P2 | No real positive-path evidence for selection and held-out confirmation | **fixed-with-evidence** | W6 | **2026-11-30:** public SmolLM-360M-Instruct on CPU at `eb673e4f` matched its native ChatML prompt IDs. The frozen multi-turn comparison selected ChatML at 2/2 search, with both prefix variants at 1/2, then confirmed it on independently authored held-out fixtures at 2/2. Six bundles verified, the comparison replay reproduced all six search continuations, and the same checkpoint exercised a real tie and no-candidate arms. A separate budget refusal wrote no complete report. The earlier seven abstaining rows, 2026-11-20 vLLM conformance, and limits for the gated and accelerator cells remain in their respective evidence records. [CPU validation](REAL_CHECKPOINT_VALIDATION.md) |
| RR-14 | P2 | Run-level budget/recovery incomplete (per-stage caps only; no durable partial-run resume) | fixed-with-evidence | W4 | audit inspection; consistent with the R2 remainder history. **W4 push 2 (2026-11-15)**: the budget half landed — `run_experiment` gained the run-level ledger (`budget` block on every return path: cap, preflight estimate, actuals, planned vs executed cells) and the optional `--max-total-tokens` cap enforced at one preflight refusal point (D-2: preflight-only, no wall-clock), with the `diff-reports` budget mirror validating each side by recomputation from its stored observations. **W4 push 3 (2026-11-15)**: the resume half landed and the row closes — every run journals completed cells to `progress.jsonl` (hash-chained, fsync per cell, identity = configuration digest + journal schema + package version per D-3, cap excluded), and `run --resume` verifies the journal before any generation and re-executes only the missing cells, refusing by fixed code (`resume_configuration_mismatch` / `resume_progress_corrupt` / `resume_stage_order_violation` / `resume_already_complete`); a torn final line re-executes exactly one cell. Acceptance: subprocess kill -9 mid-run, resume completes, and the resumed `results.json` equals the uninterrupted control's except the `resumed` accounting block |
| RR-15 | P2 | Duplicated contracts/gates; the cycle-124 mutation gate counts any non-zero child exit (incl. collection failure) as a kill | **fixed-with-evidence** | W7 | audit-executed; **lane-confirmed deterministically** (shadow child exit 2, zero semantic tests executed, gate returns OK in ~0.5 s). New datum from the lane: the gate's *unmutated control* passed only 2 of 3 runs on the verification copy (tree byte-identical after every run, no cause asserted) — the baseline itself is not deterministic there; W7 owns both | **W7-4 fix**: all six in-place gates (cycles 124/125/131/134/135/136) rewired onto one shared verdict implementation (tests/_mutation_gate.py): baseline-first (a failed baseline voids the gate), per-mutant registered audit sets derived by execution for all 24 mutants, KILLED only on a clean failure run whose parsed JUnit failures intersect the mutant's audit set with no errors; timeout/usage-error/disjoint/ missing-audit outcomes are inconclusive and fail closed; hash-verified restores; the verdict is pinned by a fake-runner test incl. the audit's exit-2 negative control. The control-flakiness datum was adjudicated by execution: 14 derivation baselines plus every rewired gate's scoped baseline passed with zero failures, and the baseline-first design makes any future control failure fail the gate visibly rather than silently.
| RR-16 | P2 | Docs/generated metadata drift: `site/` (101 files) and `model_protocol_lab.egg-info/` tracked (107 generated files total, lane-confirmed exact); egg-info says 0.1.0 vs package 0.2.0; living SECURITY.md claims contradicted by the serving implementation (its "no HTTP clients anywhere" claim vs `servingbackends.py`'s `urllib.request`); USAGE §6 table stale in three places (R4 adjudication record) | **fixed-with-evidence** | W7 | audit census + tree counts in §1; lane census | Removal executed in W7-3: the 107 tracked generated files (101 `site/`, 6 `model_protocol_lab.egg-info/`) deleted in a single API tree commit; fresh-clone recount 0; `.gitignore` already covered both paths, unchanged. **Closed in W7-7 (2026-11-22)**: the remaining components were documentation claims, all corrected in the W7-7 truth pass — SECURITY.md's living supply-chain text now scopes the no-network claim to the checkpoint-loading path and names the serving loopback client, the in-process vLLM arm and the `tools/` HTTPS clients (the deserialization bullet likewise names the owned render worker as the package's one subprocess use), and the stale USAGE §6 items from the R4 adjudication were corrected with the W7-6 documentation (the `exec-backends` row added; the gate/JUnit contract recorded in §12/§13/§15). The push's docs-coherence gate passes with the corrected text, which is the execution that proves the claims now match the implementation.
| RR-17 | P2 | Scanner-exclusion policy not mechanically enforced | **fixed-with-evidence** | W1/W7 | audit lexical census (706 marker *lines*); **lane occurrence census**: 1,050 marker occurrences total, **310 in package source** (noqa 231, nosec 74, `type: ignore` 5), and **`skipcq` occurrences are 0 everywhere** — the cycle-225 withdrawal is complete on this head. Same conclusion, sharper arithmetic; the residual surface is noqa/nosec/type-ignore only. **W1 wave 1 (2026-11-11)**: the mechanical inventory is now a durable artifact (occurrence census over every `.py` in the package/tests/examples/tools/fuzz trees; repo total 1,089 = noqa 656, nosec 80, `type: ignore` 335, `pragma: no cover` 18, skipcq 0; package 314 = noqa 231, nosec 74, `type: ignore` 5, pragma 4 — method and per-file rows in the W1 work area, `marker_inventory.csv`). One bounded class removed by genuine typing fixes: **all 5 package `type: ignore` markers** (deliforge.py ×2 [arg-type], experiments.py [index], mcp_server.py [attr-defined] + [arg-type]). Regression-first: stripping the markers alone produced exactly 5 mypy errors with the same codes; the fixes (a `TypeGuard` on deliforge's `_valid_ids` + `Iterable` narrowing at its fail-closed boundary, walrus narrowing in the experiments selection comprehension, and `_build_backend` declaring its real `Backend` return type) leave `mypy` and `mypy --strict` clean with the markers gone, and a 1,176-combination differential run shows zero behaviour change in the restructured deliforge validator. The row stays **open**: the remaining classes (package noqa 231 — BLE001 ×223 deliberate fail-closed sites, nosec 74, tests-tree markers) are future waves, and mechanical enforcement (a census gate) is W7 scope | **W7-4 fix**: tests/test_w7_marker_census.py recounts every exclusion marker (noqa/nosec/type: ignore/pragma: no cover) per tree with the W1 method and pins the census in tests/marker_census.json (per-tree totals: package 247/77/1/4, tests 401/5/346/14, examples 27/0/0/0, tools 5/5/1/0, fuzz 2/0/0/0; repo 682/87/348/18) plus a per-file map for the package; any drift fails the suite until the census is regenerated in the same commit; the withdrawn DeepSource marker class is separately pinned at zero in every tree.
| RR-18 | P2 | Support-matrix evidence thin (Linux CI + 3-OS smoke do not prove the advertised surface) | **fixed-with-evidence** | W3/W8 | W0's stability contract is the first deliverable against this item; evidence completion belongs to W3/W8, so the finding stays open. **W3 record (2026-11-14)**: the per-layer evidence matrix is published as §1.5.1 of the stability contract, with every cell carrying one of four evidence classes (`CI-executed`, `executed-on-this-host`, `proxy-proven`, `documented-unverifiable`) and the two honesty rules printed (resolution is not installation; the full gate is a Linux-only claim). W3 execution upgraded the Windows 3.12 cells for dev-hf installation, native mypy and base-layer collection to `CI-executed`; the Windows base-layer *run*, the 3.11/3.13 Windows cells and the macOS non-base cells remain `documented-unverifiable` or `proxy-proven` as printed in the matrix. The row stays **open**: evidence completion (the Phase 2 Windows base run and the remaining cells) moves to W8's rehearsal. **Wave-11 amendment (2026-11-14)**: the windows.yml evidence is now pinned semantically, not just textually (BH11-5): the collect step's bash shell, the install → pip check → mypy → collect step order, and the failure-gated collect-log upload step each carry a named assertion verified to kill its wave-11 mutant, so the CI-executed cells' evidence cannot silently degrade to a vacuous run. The workflow file itself is unchanged. **Phase-2 record (2026-11-23, RR-18 cycle)**: the promotion the §1.5.1 matrix prescribed is executed — the Phase 1 cell's green run across every main head since 2026-11-14 satisfies the ≥3-consecutive-pushes precondition, and the timed local Linux reference run measures the base layer at 1,850 s (9,883 passed, 14 skipped — the layer's recorded platform guards — exit 0, on the project's throttled 1.5-CPU host). windows.yml now runs the base layer under pytest after the collect step (same layer_paths.py discovery, same bash shell, run output tee'd to its own log and added to the failure-gated upload), and the job timeout rises 60 → 120 minutes on that measurement. The pinning tests were extended regression-first (the four Phase-2 assertions fail on the Phase-1 workflow): a run step that kept --collect-only, a run step under the wrong shell, a missing run log in the upload, and the old timeout each fail a named assertion. The run executes in the dev-hf environment the cell installs — the layer's simulated-absence device remains a collection proof on Linux, exactly as the W3-3 contract scopes it (its docstring names this cell as the execution check); a local blocked-*execution* experiment run for this cycle's adjudication is red on Linux itself (153 failed + 45 errors, absence-caused, concentrated in the render/doctor/template surfaces), which is a separate unclaimed surface no document asserts, not a Windows property. The §1.5.1 base/core-run cell for Windows 3.12 is now `CI-executed`; the 3.11/3.13 Windows cells and the macOS non-base cells remain as printed (documented-unverifiable / proxy-proven) — they were never part of this finding's closing item, which was the base-layer run. **Follow-up record (2026-11-23, RR-18 follow-up cycle)**: the status flip in the Phase-2 record above was written before the first run's verdict and is **not earned** — the row returns to **open** with this record. The first Phase-2 Windows run (Windows portable run 45241552634 at 8be0d91c) FAILED: install, `pip check`, native mypy and collection (9,898 tests) succeeded, but the run step executed 25m53s and exited 2. The uploaded run log was retrieved and read; aligning its dot stream against the collect log's test IDs (the same layer_paths discovery drives both steps, so the stream maps 1:1 onto executed tests) names **226 failures/errors in the executed 88%** and the exact interruption point. The interruption is proven, not inferred: the stream stops immediately before `test_cycle89_signal_handling_audit.py::RunMainSignalTests::test_sigint_during_generate_yields_cancelled_report_and_130`, which runs `cli.main()` in-process with a backend whose `generate()` calls `os.kill(os.getpid(), SIGINT)` — on Windows that call is a console control event addressed to a process group, so it broadcasts to the harness's own console group and the KeyboardInterrupt lands in the test runner outside `cli.main`'s handler scope (pytest's interrupted exit 2, no summary). Both real-signal methods of that class now carry the file's own `skipUnless(_POSIX, "sends POSIX signals")` guard — the SIGTERM variant could never pass on Windows at all, since `os.kill(pid, SIGTERM)` there is TerminateProcess, which no handler intercepts — and the class's KeyboardInterrupt-injection test stays unguarded, so the handler path remains covered on Windows. The 226 failures cluster by mechanism (the shared mutation-gate child process, the pack machinery, the cycle62 doctor-portability class entire, setup-level encoding errors, FIFO/permission semantics, signal/MCP semantics, CLI end-to-end shells, and scattered singles); the run step is now chunked with per-chunk logs and JUnit XML so the artifact itself names every failure with its traceback, and the clusters are diagnosed and repaired regression-first in this follow-up. The remaining 12% of the layer (modules sorting after test_cycle89) was never executed and is uncensored until a run completes. Closure requires a green Windows base-layer run at the final head; until then the §1.5.1 base/core-run cell's `CI-executed` class means only that the named job executes the cell on every push — it is not a pass claim. **Push-2 record (2026-11-24)**: the chunked step's first diagnostic run (45285454480) executed the full base layer in 8 chunks — 264 failed + 4 errors, 9,586 passed, 57 skipped — and every failure is clustered by root cause in the follow-up work log. The production clusters are repaired in this push, each with a regression test proven to fail without the fix (by single-hunk revert for the representatives): CRLF-converted byte-pinned checkout fixtures (`.gitattributes` now marks `examples/sample-report/*` and `tests/data/*` binary — the UnicodeData digest mismatch is proven by digest arithmetic: CRLF-substituting the LF bytes reproduces the exact digest the Windows runner reported); newline-translating byte-verified writers (progress journal, staged report writes, fixture writes, serving-backend artifacts now open with `newline=""`); non-regular paths misclassified as unreadable where the open itself refuses (stat classification in datasets, fixtures, pack, diffreports readers); the pack symlink refusal resting on `O_NOFOLLOW` alone (an lstat refusal now precedes the open in both pack readers); `run_pack` unlinking a partial bundle before closing its descriptor; the MCP server dying with exit 120 on a Windows broken pipe (winerror 109/232 and EINVAL are now the client-gone classification POSIX gets from BrokenPipeError; `tools/layer_paths.py` likewise); a zero contamination budget decided by clock race (a non-positive budget is exhausted by definition); the findings guard crashing on an undeterminable home (now not-configured, fail-closed). The test-side clusters (hardcoded `dir="/tmp"` in 27 mutation-gate files, the cycle62 doctor fake's path canonicalization, POSIX-only API/mode/path-string assertions, default-encoding reads) are repaired in the follow-up's next push; the row stays **open** until the Windows run at the final head is green. **Push-3 record (2026-11-24)**: the Windows run at the Push-2 head (45315904711) executed the full base layer in 8 chunks — 190 failed, 0 errors, 9,667 passed, 56 skipped of 9,913 collected — and every remaining failure is in test code or test fixtures (the production clusters B/C/D/H/L/M/N/O/P of the diagnostic census are absent). The test-side repairs land here: the `dir="/tmp"` drops across 27 files; the cycle62 fake's `resolve()` canonicalization; POSIX-only mechanisms (mkfifo, SIGALRM, SIGKILL-by-name, `st_blocks`, POSIX mode bits, a literal `/dev/null`, backslash/control-character filenames) guarded or branched with reasons recorded in the tests, the guarded methods registered in `tests/test_layers.json` where the layer mechanism requires it; byte-exact test writes given `newline=""` (the resume test's journal rewrite — the Push-2 journal fix had left the test's own rewrite translating, so the hash chain refused the resume — and the two authoring-file roundtrips); path-string assertions made platform-spelled (`str(Path(...))`, `Path` comparisons, `as_posix()` in the marker census); default-encoding reads pinned to UTF-8; the serving-backends fake server threaded (two consecutive Windows runs failed two different single calls of the single-threaded fixture — the reset seam's erase in 45285454480, the mirror test's cache sequence in 45315904711 — while the direct-erase and full-sequence tests passed in both; the product classifies a transport failure as capability data by design, so the fixture's serialization was the defect). One production fix completes Push 2's cluster G: `write_fixture_file`'s failure path in `model_protocol_lab/fixtures.py` closes its descriptor before unlinking the partial file (the `run_pack` shape), pinned by `test_cycle2.WriteFixtureFileTests::test_fdopen_failure_closes_the_open_fd` and its companion `test_cleanup_interrupt_still_closes_via_finally` (an interrupt inside the cleanup branch's own close still leaves the descriptor closed via the finally belt), both of which fail on the pre-fix code. The row stays **open**: closure is the green Windows base-layer run at the final head, recorded here when it lands. **Closing record (2026-11-24)**: the Windows portable run at the Push-3 head b4b09cbb2955459b6bcf41ea1744a8efb36d9f19 (run 45358577264) completed **success** — the `windows-base` job's chunked run step is green, so the full base layer executed across all chunks with zero failures, the closure condition this row has carried since the Phase-2 record. RR-18 is **fixed-with-evidence**: Phase 1 (collection, W3-6), Phase 2 (the run step, Push 1), the production repairs (Push 2) and the test-design repairs (Push 3) are all on main, each regression-first, and the §1.5.1 base/core-run cell now carries its pass claim. The remaining matrix cells (Windows 3.11/3.13, macOS non-base) stay documented-unverifiable / proxy-proven as printed — they were never part of this finding's closing item. |

### 2.2 Subsystem findings SA / SCI-B / RTI / ORCH

| ID | Pri | Finding (short) | Status | Owning WP | Verification |
| --- | --- | --- | --- | --- | --- |
| SA-01 | P2 | Template evaluator bypasses core generation validation (`_evaluate_template_case` vs `_evaluate_one`) | **fixed-with-evidence** | W2 | audit-executed (synthetic adapter violations) **Fixed in W2 push 1 (2026-11-11)**: _evaluate_template_case applies core._valid_generation at the same position as _evaluate_one; a None generation and a short limit generation now abstain instead of crashing / scoring as a pass |
| SA-02 | P2 | Boundary-audit exclusion counts do not conserve (observations ≠ usable + unusable on decode failure) | **fixed-with-evidence** | W6 | audit-executed. **Fixed in W6 push 10 (2026-11-20, dfb9028c6e07)**: `n_unusable = n_observations - n_usable`; the pre-fix formula subtracted all appended checks, so checks degraded to unusable by a tokenizer failure vanished from the accounting (reproduced pre-fix with the audit's case: 1 observation, 0 usable, 0 unusable). The usable-only rate filtering is untouched and zero-usable output stays unavailable. Acceptance: `tests/test_cycle134_boundary_audit.py` `Sa02ConservationTests` (single decode failure, encode failure, a two-candidate mixture, zero-usable unavailable) |
| SA-03 | P2 | Duplicate JSON tool arguments collapse before grading; a conflicting duplicate still grades adherent | **fixed-with-evidence** | W2/W6 | audit-executed on a shipped query **Fixed in W2 push 1 (2026-11-11)**: toolcall arguments are parsed with a duplicate-rejecting object hook; a duplicated member grades parse_failed (bad_json) in both member orders and at any nesting depth |
| SA-04 | P2 | Custom structured `number` schema overflows on a 401-digit integer (float conversion of arbitrary-precision ints) | **fixed-with-evidence** | W2 | audit-executed **Fixed in W2 push 2 (2026-11-11)**: `structured._is_finite_number` returns True for ints without conversion (an int is finite by construction) and uses `math.isfinite` for floats; the cycle-157 differential oracle carries the same fix from the same reasoning. Regression: tests/test_w2_exact_type.py |
| SA-05 | P2 | Custom schema enums conflate bool and number via Python equality (int field accepts `true` enum match and vice versa); the test oracle repeats the defect | **fixed-with-evidence** | W2 | audit-executed; JSON Schema §4.2.2 is the reference **Fixed in W2 push 2 (2026-11-11)**: enum membership in `structured._field_value_ok` goes through `_enum_member` (bool only matches bool; numbers match mathematically across int/float — an int field with enum [1] still accepts 1.0; other values match by exact type and value), and the cycle-157 oracle's `_oracle_enum_member` implements the same §4.2.2 rule independently. Regression: tests/test_w2_exact_type.py (incl. the preserved-equivalence controls) |
| SCI-B-01 | P1 | Position `capital` key is ambiguous: Lisbon and Oslo are both European capitals; only Oslo is accepted | fixed-with-evidence | W6 (fix scheduled right after W0, alongside W2) | **execution-verified by the semantic-keys lane**: a Lisbon answer scores `exact_match = False` in the default fixture set. Repair specified (distractor Lisbon → Cairo) and applied 2026-11-11 by the semantic-key repair cycle; the pins in `tests/test_semantic_key_repairs.py` failed on the pre-fix tree and pass after it. See §2.3 |
| SCI-B-02 | P2 | Cache profile calls prefix sharing exact duplication (distinct prompts sharing a prefix count as duplicates) | **fixed-with-evidence** | W6 | audit-executed against an independent oracle (the hit formula itself verified correct). **Fixed in W6 push 8 (2026-11-20, 9ff7afe78069)**: duplication is a separate exact-prompt multiplicity count; a prompt that is merely a proper prefix of a longer one no longer counts (the audit case `(1,)` vs `(1,2)`: 1 → 0, reproduced pre-fix). The W4 trie oracle's duplicate rule and its golden were corrected to the audited semantics in the same push (golden 3 → 2, the deviation documented in the test file); the hit formula is untouched, per the audit, and SCI-B-04's storage half was already closed in W4. Acceptance: `tests/test_cycle168_cacheprofile.py` `SciB02ExactDuplicateTests` (audit case, multiplicity controls, linear-storage pin: exactly 1,024 trie nodes for one unique length-1,024 prompt) |
| SCI-B-03 | P2 | Few-shot comparisons mix fixture cohorts (order rates computed on different populations than the headline) | **fixed-with-evidence** | W6 | audit-executed (two-fixture stage). **Fixed in W6 push 9 (2026-11-20, 81fcf8c8fd6e)**: `fewshot_gain`'s comparative headlines (gain, order sensitivity) are computed on the frozen common three-arm population — the population `n_evaluable` counts — while the per-order rates stay pairwise with their own denominators. The audit's stage reproduced pre-fix (gain 0.25 / sensitivity 0.25 at `n_evaluable` 1; post-fix 0.0 / 0.0). Two fault-enforcing pins were corrected in the same push (a malformed-stage expectation and the differential oracle's headline math). Acceptance: `tests/test_cycle160_fewshot.py` `SciB03CommonPopulationTests` (audit example, missing-arm permutation, outside-cell drop invariance, genuine complete-case differences still detectable) |
| SCI-B-04 | P2 | Cache prefix storage is quadratic in prompt length | fixed-with-evidence | W4/W6 | Closed by W4 push 9 (storage only; the SCI-B-02 counting question stays with W6): `_prefix_counts`' dict-of-prefix-tuples is replaced by a token trie — one node per distinct prefix, O(1) tokens per node — with all four consumers re-expressed (per-prompt walk, shared-prefix count, block aggregates by depth, terminal-count duplicates incl. the proper-prefix semantics). Outputs are byte-identical: the readiness lane's golden example is pinned as a regression test and a differential battery runs against a reference copy of the old algorithm. Acceptance: `tests/test_w4_cache_trie.py` (golden, differential battery, witness node count == 200 vs 20,100 stored key tokens before); the cycle-168 partial-block mutation gate was re-anchored to the trie traversal. |
| RTI-02 | P2 | Pack producer can emit bundles its own verifier rejects (> 1,024 entries incl. manifest; no producer-side aggregate ceilings) | **fixed-with-evidence** | W5 | audit-executed (1,025-entry bundle packed, then rejected). **Fixed in W5 push 2 (2026-11-17)**: `pack_bundle` now refuses, before any bundle bytes are built, a file set whose count plus the manifest exceeds `MAX_BUNDLE_ENTRIES` (raising `bundle_too_many_entries`, the verifier's own code), whose summed uncompressed bytes including the manifest exceed `MAX_BUNDLE_TOTAL_BYTES` (`pack_total_too_large`), or whose stored archive size — computed exactly by `_stored_bundle_size` for the STORED layout and pinned byte-for-byte against `build_bundle_bytes` — exceeds `MAX_BUNDLE_ZIP_BYTES` (`pack_zip_too_large`); the verifier's limits are unchanged. Regression: `tests/test_w5_pack_limits.py` — the readiness reproducer at the real constants (2 report files + 1,021 includes = 1,024 entries packs and verifies; +1 include = 1,025 refuses at pack, and the CLI refusal creates no output file), a reduced-budget pair pinning the +1 manifest reservation exactly (the off-by-one mutant fails), reduced-budget refusal/admission pairs for both byte ceilings, and the stored-size arithmetic pinned across entry shapes including a non-ASCII name. The design contract is updated in `docs/SEALED_BUNDLE_DESIGN.md` (Limits) |
| RTI-03 | P2 | Cheap invalid input causes expensive work before rejection (MCP probe constructs a backend before cap/seed validation; exec-backends loads/probes before validating settings) | **fixed-with-evidence** | W2/W4 | audit-executed with recording constructors (no real model/server) **Fixed in W2 push 1 (2026-11-11)**: MCP tool_probe validates max_new_tokens/seed before _build_backend runs; exec-backends validates stop texts, id lists, the request's scalar fields, the --results file and the cache ids before the tokenizer load, backend construction and probe — each failure keeps its established exit code |
| RTI-04 | P2 | Serving artifact ingestion bypasses the strict bounded readers (unbounded read, permissive parse, unvalidated hash keys) | **fixed-with-evidence** | W2/W4 | audit-executed; overlaps wave-9 A8-1/A8-2 (§2.4) — one fix surface **Fixed in W2 push 1 (2026-11-11)**: load_records_artifact reads at most the sink budget plus a fixed envelope allowance, decodes UTF-8 and parses with non-finite-constant rejection under the one fixed code, and builds dedup/matching keys only from validated string fields; the exec-backends --results ingestion is bounded by the results-size budget |
| RTI-05 | P2 | Aborted cache sequences skip end teardown (erase/identity recheck only on normal completion) | fixed-with-evidence | W4 | Closed by W4 push 7: the arm loop in `run_cache_sequence` is wrapped so the end teardown (final `erase_slot()` + `verify_identity()`) runs on every exit — normal completion, a raised arm, cancellation, or a failing `on_record` callback — with the aborting exception still propagating (both teardown calls are total). Acceptance: `tests/test_w4_serving_teardown.py` (teardown counts on all four exit paths). |
| RTI-06 | P2 | Invalid MCP envelopes and argument shapes execute (`jsonrpc: "1.0"` ping and `arguments: []` accepted) | **fixed-with-evidence** | W2 | audit-executed against the real stdio subprocess **Fixed in W2 push 1 (2026-11-11)**: handle_request validates the envelope before dispatch (JSON-RPC 2.0 section 5.1: -32600 with a null id when the id itself is invalid) and tools/call arguments are no longer falsey-coerced — absent/null means no arguments, any other non-object is -32602 and never executes |
| RTI-07 | P3 | Debug save exceeds its final byte cap (components checked, encoded total is not; 4,999,999 → 5,000,764 bytes observed) | fixed-with-evidence | W4 | Closed by W4 push 8: the debug save cap is byte-denominated end to end — the transcript's running counter and truncation budget count UTF-8 bytes (a straddling chunk keeps its trailing bytes), `_cmd_save` checks the transcript's encoded size and refuses when existing bytes + transcript bytes would exceed `_MAX_SAVE_BYTES`. Acceptance: `tests/test_w4_debug_save_cap.py` (append-total refusal, multi-byte denomination, exact-boundary saves, byte-denominated truncation); cycle96's counter-invariant pins updated to the byte accounting. |
| RTI-08 | P3 | HTTP error-body read faults escape transport classification in the llama.cpp backend | fixed-with-evidence | W4 | Closed by W4 push 7: `_call` now classifies body-read transport faults as `_StackUnreachable` on both the success path and the HTTPError path — `http.client.HTTPException` (incl. `IncompleteRead`, which is not an `OSError`) joins the classification tuple, and the error-body read is wrapped identically. Acceptance: `tests/test_w4_serving_teardown.py` (fake streams raising IncompleteRead on both paths, plus parse controls). |
| ORCH-01 | P1 | Default export retains private evidence fields (see below) | **fixed-with-evidence** | W2 | **execution-verified by the projection-census lane** (sentinel values, twice, on the baseline tree): `transfer.checkpoints[].path`, serving `records[].prompt_ids`/`returned_ids`, and `answer_text` in 8 sections reach default JSON; only 4 of 62 sections have a projection rule; HTML/summary clean by renderer discipline only. Full census: stability contract §3.2. **Fixed in W2 push 5 (2026-11-12)**: the default (evidence-excluded) projection now strips exactly the census leak set — checkpoint paths, the serving prompt/returned token-ID streams, and `answer_text` in all 8 sections — and reduces the latent `serving_backends.identity.config` pass-through to an 11-key allowlist (the evidence view keeps the block verbatim: the diff validators recompute `config_fingerprint` from it, and evidence exports are the documented diff inputs). Adjudication W2-D1: `answer_text` is evidence-only for all 8 sections; the seven sections whose diff validators recompute from the text (all but prune_sweep) degrade to a documented unavailable state when diffed from default exports (`detail: evidence_excluded`, a published `section_states` provenance state) — never a silent "invalid". Regression evidence: `tests/test_w2_projection.py` sentinel battery plus genuine numform/record_notation producer pairs diffed from both export views. **Extended in W2 push 6 (2026-11-12) on bug-hunt wave 10's adjudication F3**: `serving_backends` is evidence-bound by the same mechanism (its record validator pins the `prompt_ids`/`returned_ids` keys and recomputes both digests from them), so the degradation now covers it too — a genuine default-export pair publishes `evidence_excluded`, not `unvalidated`. Documenting the asymmetry as deliberate was rejected: it would have left first-party default exports reading as failed validation for a comparison never attempted. Regression: `tests/test_w2_wave10.py` |
| ORCH-02 | P1 | Optional stages disconnect cancellation (owner event restored before optional compute; batch stage mints private events) | **fixed-with-evidence** | W4 | audit-executed with a synthetic backend (event disconnection proven; real-signal integration not claimed) **Fixed in W4 push 5 (2026-11-16)**: one cancellation lifetime for the whole `run` command — the SIGINT/SIGTERM handlers stay installed until after `save_report` (the restore moved from immediately after `run_experiment` into the handler's outer finally); the first signal sets the shared event, a second restores the default disposition and re-raises (hard exit, pinned by unit + subprocess tests). The diagnosis sections (`template_conformance`, `template_firewall`, `marker_isolation`, and the doctor probe section) take the event and record their cancelled shapes with zero secondary loads, conformance also checking per pair with partial diffs discarded; `transfer_stage` takes the event (checked before each backend construction and each evaluation, threaded into `core.evaluate`) and the CLI pre-checks it so a pre-cancelled transfer constructs no backends and persists every cell as unattempted; `batch_stage` threads the owner event into `generate`/`generate_batch` (the two private `Event()`s are gone) and records `{"available": False, "detail": "cancelled"}`. The MCP server honours `notifications/cancelled` via a per-request registry: tool calls dispatch on worker threads, responses stay in frame order, the surface-noise tool merges the registered event with its SIGALRM budget, and stdin EOF grants a bounded completion grace before cancelling what is still running. Acceptance: `tests/test_w4_cancellation.py` (19 tests incl. the brief §4.3 real-signal arms: mid-run SIGTERM drains to a complete cancelled pair in <30s, pre-generation SIGTERM completes zero cells, second SIGTERM kills by the signal) plus the re-pinned cycle-89 contract (its in-process double-SIGINT grace pin superseded by the hard-exit pin in its subprocess layer; its diagnostics-window "not verified" note resolved). One reality-wins refinement of the brief: EOF cancellation fires only after the grace, since a client that half-closes after queueing requests (the cycle-165 session shape) expects its in-flight responses |
| ORCH-03 | P2 | Transfer evaluation retains multiple loaded backends simultaneously | fixed-with-evidence | W4 | Closed by W4 push 6: transfer backends are constructed lazily through the stage's factory (one checkpoint at a time), each backend offering `close()` is closed before the next is constructed (`LocalHFBackend.close()` releases the model/tokenizer and the CUDA cache), a failing close never fails the stage, and a cancelled run constructs none; the CLI's eager construct-all-retain-all block and its retained dict are gone, with fingerprints recorded at construction. Acceptance: `tests/test_w4_lazy_transfer.py` (stage lifecycle event order, close-failure and no-close backends, CLI dispatch order + cancelled-run zero-construction). |
| ORCH-04 | P2 | Unavailable serving cells render as measured negatives (`fired=false` for capability-absent cells reads as "no fire") | **fixed-with-evidence** | W2 | audit inspection of producer + renderer; **fixed in W2 push 4**: the producer (`experiments.serving_backends_analysis`) now records `fired: None` (unobservable) for capability-absent cells — a measured no-fire keeps `fired: false` — the diff mirror (`diffreports._serving_recompute_rows`) and the cycle-67 oracle recompute the same shape, and the HTML renderer (`reporting._serving_backends_section`) prints "unobservable" for unavailable cells while measured cells keep "fired"/"no fire". Regression tests: `tests/test_w2_section_states.py` (producer shape, renderer wording for both cell classes, and a genuine capability-absent section validating both-sides through the differ on cycle-243's fake-server machinery) |
| ORCH-D01 | P2 | Export lacks version/schema admission (`save_report` accepts `schema_version=999`) | **fixed-with-evidence** | W2 | audit inspection; classified design debt in the audit itself; the lane reproduced the acceptance of `schema_version: 999` on this baseline. **Fixed in W2 push 5 (2026-11-12)**, implementing the row in W2 as the audit plan assigns (not left as accepted debt): `save_report` now runs an admission gate before enrichment or any write — a non-dict payload, a present `schema_version` that is not the integer 1, or any top-level key outside the core set plus the registered section set is refused with `ValueError` and nothing is written. The section set is a deliberate literal in reporting (the module must stay copy-isolatable from the package, per the cycle-75 determinism gate), pinned equal to the diff registry by `tests/test_w2_projection.py` so the two cannot drift. **Amended in W2 push 6 (2026-11-12) on bug-hunt wave 10's findings F1/L1**: the refusal path itself crashed with a raw `TypeError` on non-string top-level keys, and malformed core values (hostile `search`/`held_out` shapes, a non-serializable value) crashed the projection after passing the gate. The refusal message is now total over key types, the projection's observation strips are shape-guarded, and a non-serializable payload is refused with `ValueError` before any write — adjudication: enrichment/projection totality over admitted envelopes, not gate-side duplication of the core shape contracts. Regression: `tests/test_w2_wave10.py`; the cycle-era serialization test now expects the documented `ValueError` |
| ORCH-D02 | P2 | Report pairs lack a crash completion boundary (JSON visible before HTML exists) | fixed-with-evidence (W4 push 4, 2026-11-16) | W4/W5 | **closed by the D-4 pair boundary**: staged `.part` writes + fsync + rename publication (HTML first, stamped JSON last as commit point, `report_pair.html_sha256` through the ORCH-D01 admission gate); the shared loader and `pack` refuse a stamped-but-incomplete pair with `report_pair_incomplete`; legacy unstamped pairs verify as before. Acceptance: `tests/test_w4_report_pair.py` (stamp/digest, fsync count, failed-second-rename leaves no pair, tampered/missing/malformed sibling refusals, orphan shapes, seal + bundle-verify checks). The lane's defect-half note stands as history: the Python-exception cleanup always worked; the crash half is now closed by construction |

### 2.3 Semantic-key siblings of SCI-B-01 (semantic-keys lane)

The lane re-derived **every** frozen semantic answer key by execution
or primary source. The large tables are clean (all 117
compatibility-form Unicode members under UCD 15.0.0; dateline's 8
dates; numform's 48 arithmetic entries; the enumeration, confusable-
skeleton, invisible-chars and canonical-form tables). Seven root keys
are defective (11 module occurrences — four keys are duplicated in
`structured.py` and `fieldorder.py` and both copies are graded).
SCI-B-01 is D-1; the six siblings:

| Key | Defect | Status | Repair specified by the lane |
| --- | --- | --- | --- |
| `extract-person` (structured + fieldorder) | **Wrong fact**: context asserts Ada Lovelace "was 36 when she wrote the first algorithm" — she was 27 when the Notes were published in Sept 1843; 36 was her age at death | fixed-with-evidence | 36 → 27 in context and answer, both modules, plus doc/test mirrors (applied 2026-11-11) |
| `route-ticket` (structured + fieldorder) | Ambiguous: `priority=3` pinned by nothing in the context (schema allows 1–5, no urgency cue) | fixed-with-evidence | context carries the priority ("Ticket (priority 3 of 5): …") (applied 2026-11-11) |
| `route-alert` (structured + fieldorder) | Ambiguous: `channel=pager` not entailed (email/sms equally defensible); the module itself records `paired=False` yet still scores it | fixed-with-evidence | context cues the channel ("Page the on-call engineer") (applied 2026-11-11) |
| `route-order` (structured + fieldorder) | Ambiguous, arguably wrong: `warehouse=south` for Porto (northern Portugal); `express` unpinned by "by Friday" | fixed-with-evidence | answer → `north`; context pins express ("express delivery was requested") (applied 2026-11-11) |
| `route-complaint` (fieldorder only) | Ambiguous: `team=technical` with `paired=True`, but `support` is defensible (support received and confirmed the complaint) | fixed-with-evidence | context pins the escalation to the technical team (preferred option taken 2026-11-11; `paired` unchanged) |
| `docs-healing` (toolcall) | Ambiguous: expected call pins `top_k=3`, an unstated default for an optional argument; any value 1–5 (or omission) is equally defensible | fixed-with-evidence | query mirrors the sibling's phrasing ("show the top 3 results") (applied 2026-11-11) |

All seven repairs are one-line context/distractor changes preserving
each fixture's shape and difficulty. **Repaired 2026-11-11** (the
semantic-key fix cycle, the first post-baseline fix recorded in this
ledger): the repairs landed in `position.py`, `structured.py`,
`fieldorder.py` (including its checking-rule worked example) and
`toolcall.py`, in the diff validator's mirrors in `diffreports.py`,
in the reporting prose and the field-order design doc, and in the
test mirrors, with regression pins in
`tests/test_semantic_key_repairs.py` — every pin failed on the
pre-fix tree for its named defect and passes after it, under a full
green verification gate on the repair head. The `paired` flags were
not changed: the paired population is frozen with fieldorder's
pre-registered claim.

### 2.4 Wave-9 findings (bug-hunt wave 9, 2026-11-10)

Execution-verified by the wave-9 lane on `3e0b1f99` (reproducers run
at least twice; two findings spot-verified independently by the
parent), and **independently re-verified on this baseline by the
audit-verify lane (all six OPEN)**. The target file
`servingbackends.py` is byte-identical between `3e0b1f99` and this
baseline (§1 method), so the findings stand on current code. They
ride inside W2/W4 scope; S3-1/S3-2 were not covered by the external
audit. A8-1/A8-2 are the two halves of RTI-04.

| ID | Finding (short) | Status | Owning WP |
| --- | --- | --- | --- |
| W9-A8-1 | `load_records_artifact` raises raw `TypeError` on unhashable record/plan key values (list/dict candidate/fixture/cache_position) | **fixed-with-evidence** | W2/W4 (with RTI-04) **Fixed in W2 push 1 (2026-11-11)**: with RTI-04: dedup/matching keys in load_records_artifact are built only from validated string fields; an unhashable key value is accounted (record kept, cell missing), never raised |
| W9-A8-2 | Non-UTF-8 artifact bytes leak a raw `UnicodeDecodeError` instead of the frozen `serving_backends_artifact_invalid` code (258/263 corpus raises) | **fixed-with-evidence** | W2/W4 (with RTI-04) **Fixed in W2 push 1 (2026-11-11)**: with RTI-04: non-UTF-8 artifact bytes fail with the frozen serving_backends_artifact_invalid code |
| W9-S3-1 | A hostile/broken server's oversized float-typed sampler-echo values raise `OverflowError` out of `_echo_matches` and crash the whole `exec-backends` run (the stage wrapper catches only cancellation/`ValueError`) | **fixed-with-evidence** | W2/W4 **Fixed in W2 push 1 (2026-11-11)**: _echo_matches compares float-typed fields exactly (no float() conversion); an oversized echoed integer is a config_echo_mismatch, proven end to end through the fake server |
| W9-S3-2 | An out-of-vocab returned token ID raises a raw `KeyError` in `execute_cell`, same run-crashing blast radius | **fixed-with-evidence** | W2/W4 **Fixed in W2 push 1 (2026-11-11)**: _classify locally decodes the type-gated token ids; ids the tokenizer cannot decode become the stack_response_invalid observation instead of a KeyError out of execute_cell (a non-text decode result still raises token_vocab_mismatch for the probe gates) |
| W9-S4-1 | Exported `aggregate_fidelity` raises raw `TypeError` on an unhashable verdict value (no stored path reaches it today) | **fixed-with-evidence** | W2 **Fixed in W2 push 1 (2026-11-11)**: aggregate_fidelity counts only string verdicts; an unhashable verdict counts as unobservable |
| W9-S4-2 | Exported `predict_stop_outcome` raises raw `TypeError` on non-string stop texts (callers validate upstream today) | **fixed-with-evidence** | W2 **Fixed in W2 push 1 (2026-11-11)**: predict_stop_outcome validates stop texts at entry and raises the module's own invalid_stop_texts code for non-string members |

### 2.5 Status counts from baseline through W4 (historical chronicle)

The ledger carries **52 rows**: 18 RR + 5 SA + 4 SCI-B + 6 semantic
siblings + 7 RTI + 6 ORCH + 6 wave-9. Of these: **49 open**,
**1 blocked-external** (RR-05), **2 design-debt-accepted**
(ORCH-D01, ORCH-D02), **0 fixed** — no finding in this ledger has
been fixed yet; the program starts here. Every open row names its
owning work package in its table. Post-baseline status changes are
recorded in the rows themselves; the first is the semantic-key
repair of 2026-11-11 (SCI-B-01 and its six §2.3 siblings: 7 rows
now fixed-with-evidence, 42 open). The second is W2 push 1
(2026-11-11, input-boundary totality): RR-02, SA-01, SA-03,
RTI-03, RTI-04, RTI-06 and the six wave-9 rows of §2.4 — 12 rows
fixed-with-evidence (19 fixed, 30 open). The third is W2 push 2
(2026-11-11, exact-type admission): RR-04, SA-04, SA-05 —
3 rows fixed-with-evidence (22 fixed, 27 open). The fourth is W2 push 3
(2026-11-12, negation coverage): RR-03 — 1 row fixed-with-evidence
(23 fixed, 26 open). The fifth is W2 push 4 (2026-11-12, comparison
evidence states): RR-09, ORCH-04 — 2 rows fixed-with-evidence
(25 fixed, 24 open). The sixth is W2 push 5 (2026-11-12,
public-view projections): ORCH-01 (from open) and ORCH-D01
(from design-debt-accepted) — 2 rows fixed-with-evidence
(27 fixed, 23 open, 1 design-debt remaining). The seventh is W2 push 6
(2026-11-12, wave-10 repairs): no row changes status — RR-09,
RR-03 and ORCH-D01 are amended in place on bug-hunt wave 10's
execution-proven findings in W2's own surfaces, and the ORCH-01
row records the F3 extension of the evidence-excluded
degradation to `serving_backends` (27 fixed, 23 open,
1 design-debt remaining, 1 blocked-external). **W2 is closed**:
six pushes on the post-rewrite main — e8fe8d88 (push 1),
ef58adf5 (push 2, the rewritten head itself), f6da0145
(push 3), c1c621cc (push 4), 3559a006 (push 5), 3997fcb5
(push 6) — plus this closing docs push, which also lands the
R4 exit-code documentation corrections (USAGE §6/§15) and the
post-rewrite `.gitleaks.toml` comment record. Every push
carries its own full-gate record (the exact CI command green;
precise coverage never below the previous push's floor,
ending at 95.3968016738903% after push 6). The eighth is
W3 push 1 (2026-11-13, lock platform markers): no row changes
status — RR-07's repair lands, but its status waits for executed
Windows evidence (e86cc48d). The ninth is W3 push 2 (2026-11-13,
`platform_caps` typing): no row changes status on the same rule
(c1857937). The tenth is W3 push 3 (2026-11-13, test layers;
post-rewrite twin 347a5f5a): no row changes status
(27 fixed, 23 open). Between
pushes 3 and 4, the gitleaks false positive on the W3-3 manifest
was closed by removal (rename + owner-authorized surgical
history rewrite, recorded on the RR-01 row; head 5f7a86dd), and
a fresh Dependabot alert (soupsieve < 4.0.0, CVE-2026-126190)
was dispositioned as its own gated push (cb8fd477; the alert
auto-closed as fixed on the push). The eleventh is W3 push 4
(2026-11-14, setup documentation): no row changes status
(e47219c1). The twelfth is W3 push 5 (2026-11-14, the Windows
portable cell) with its two repair pushes (6c9ac023, 8260cb51):
RR-07, RR-08 — 2 rows fixed-with-evidence on the executed
Windows evidence (489ababa; repairs 6c9ac023, 8260cb51; green
Windows run 43568208870 at the closing head). **W3 is closed**:
pushes e86cc48d (markers), c1857937 (typing), 347a5f5a
(layers), e47219c1 (setup docs), 489ababa (Windows cell),
6c9ac023 and 8260cb51 (cell repairs), plus this closing docs
push, which also publishes the §1.5.1 support matrix and
records RR-18's W3 evidence in its row (the finding itself
stays open; completion moves to W8). Final tallies:
**29 fixed-with-evidence, 21 open, 1 design-debt-accepted
(ORCH-D02), 1 blocked-external (RR-05)**. Every push carries
its own full-gate record (the exact CI command green; precise
coverage never below the previous push's floor, ending at
95.43478585620173%).

A thirteenth push (the wave-11 repair push, 2026-11-14)
hardened the W3 machinery itself after bug-hunt wave 11
executed six low-severity defects in the derivation and
pinning code around the W3 deliverables — none in a primary
shipped path; the primary paths (alarm_deadline, the marker
sweep, the soupsieve bump) were swept clean in the same hunt.
The repairs, each regression-first from the hunt's
reproducers: the layer classifier no longer treats a class
body as a deferral boundary (class bodies execute at import;
BH11-1), literal importlib.import_module / __import__ calls
classify at the level where they sit, `from . import test_x`
records its transitivity edge (BH11-2), layer_paths dies
quietly on a broken pipe or a closed stdout instead of
printing a traceback (BH11-6), the absence blocker's find_spec
raises ModuleNotFoundError — the subclass a real absence
raises — instead of plain ImportError, address_space_cap
validates headroom_bytes against its documented domain and
its /proc VmSize parse is total over malformed content
(BH11-3/BH11-4, pre-W4 hardening on the RR-10 surface), and
the Windows-workflow shape tests now pin semantics — the
collect step's shell, the install/check/mypy/collect step
order, and the failure-log upload step — each verified to
kill its named wave-11 mutant (BH11-5). The manifest is
unchanged (no current module uses the newly classified
shapes, re-derived and diffed), and the tallies do not move:
these are repairs to already-fixed rows' machinery.

A fourteenth push (W4 push 1, 2026-11-15) opens W4
(containment, budgets, recovery) with RR-10: checkpoint-
template rendering now executes in an owned worker process
(`model_protocol_lab/render_worker.py`) under a parent-
enforced per-render deadline that holds on every platform
and thread, replacing the SIGALRM watchdog + in-process
address-space cap whose silent off-thread/off-Unix
degradation was the finding. Worker-or-refuse per the
parent's D-1 adjudication; the single new detail code is
`render_worker_failed`. Running tallies: **30
fixed-with-evidence, 20 open, 1 design-debt-accepted
(ORCH-D02), 1 blocked-external (RR-05)**; §4 refreshes at
W4 closure.

A fifteenth push (W4 push 2, 2026-11-15) lands RR-14's
budget half: `run_experiment` now keeps a run-level token
ledger and accepts an optional cap (`run --max-total-tokens`),
enforced at a single preflight refusal point whose estimate
is a proven upper bound on spend (per parent adjudication
D-2, preflight-only; no wall-clock anywhere). The ledger
rides every return path, and `diff-reports` gained the
`budget` section, whose differ re-derives each side's
actuals from its own stored observations before comparing —
a hand-edited ledger reads as one-sided, never as a match.
RR-14 itself stays **open**: durable partial-run resume
(progress journal + `--resume`) is W4 push 3. Running
tallies unchanged: **30 fixed-with-evidence, 20 open,
1 design-debt-accepted (ORCH-D02), 1 blocked-external
(RR-05)**; §4 refreshes at W4 closure.

A sixteenth push (W4 push 3, 2026-11-15) lands RR-14's
resume half and closes the row: `run` journals every
completed cell to `progress.jsonl` in its output directory
(hash-chained lines, flush + fsync per cell, a completion
footer after the report pair is saved), and `--resume`
verifies the journal against the resuming invocation's
configuration — digest, journal schema and package version
per adjudication D-3, with the resuming cap governing via
the same preflight bound — before re-executing only the
missing cells. The verification battery refuses tampered,
reordered and configuration-foreign journals by fixed
code, drops a torn final line as exactly one re-executed
cell, and the subprocess kill -9 acceptance shows the
resumed report equal to the uninterrupted control's
modulo the `resumed` block. Running tallies: **31
fixed-with-evidence, 19 open, 1 design-debt-accepted
(ORCH-D02), 1 blocked-external (RR-05)**; §4 refreshes at
W4 closure.

A seventeenth push (W4 push 4, 2026-11-16) discharges the
ORCH-D02 design debt with the pair boundary adjudication
D-4 specified: `save_report` stages both report files as
fsynced `.part` files and publishes them by rename — HTML
first, the stamped `results.json` last as the pair's commit
point — with the stamp (`report_pair.html_sha256` over the
exact HTML bytes, `complete: true`) admitted through the
ORCH-D01 gate as a core key. A hard crash mid-save now
leaves an orphan no consumer can mistake for a complete
pair: the shared loader (`diffreports.load_results`, hence
`verify` and `diff-reports`) refuses a stamped pair whose
sibling is missing or mismatched with
`report_pair_incomplete`; `pack` refuses to seal such a
pair and bundle verification reports it as a `report_pair`
check. Legacy unstamped pairs verify exactly as before —
absence is not incompleteness — pinned alongside the
tamper, orphan, malformed-stamp and failed-rename cases in
`tests/test_w4_report_pair.py`. Running tallies: **32
fixed-with-evidence, 19 open, 0 design-debt-accepted,
1 blocked-external (RR-05)**; §4 refreshes at W4 closure.

An eighteenth push (W4 push 5, 2026-11-16) closes ORCH-02
with a single cancellation lifetime for the `run` command:
the signal handlers now stay installed until after
`save_report` instead of being restored when the experiment
returns, a second signal restores the default disposition
and re-raises as the operator's hard exit, the diagnosis
sections and the doctor probe take the shared event and
record their cancelled shapes with no secondary loads,
`transfer_stage` and `batch_stage` receive the owner event
(the batch stage's private events are gone), a pre-cancelled
transfer constructs no backends and persists its cells as
unattempted, and the MCP server answers
`notifications/cancelled` through a per-request registry
with in-order responses and an EOF grace-then-cancel drain.
The gate for this push ran on the head that also carries the
2026-11-16 Dependabot landings (codeql-action v4.39.3,
ruff-pre-commit v0.17.4, the docs-requirements union, and 59
tools/requirements pins), doubling as their full-suite
verification. Acceptance: `tests/test_w4_cancellation.py`
plus the re-pinned cycle-89 signal contract. Running
tallies: **33 fixed-with-evidence, 18 open,
0 design-debt-accepted, 1 blocked-external (RR-05)**; §4
refreshes at W4 closure.

A nineteenth push (W4 push 6, 2026-11-16) closes ORCH-03:
transfer backends are no longer all constructed eagerly and
retained for the whole stage. The stage's factory is now the
only construction path — a checkpoint's backend loads when
the stage reaches it, is closed before the next checkpoint
is constructed (`LocalHFBackend.close()` releases the
model/tokenizer references and the CUDA allocator cache;
backends without `close()` are left to the collector and a
failing close never fails the stage), and fingerprints are
recorded at construction, so at most one secondary backend
is ever live and a cancelled run constructs none.
Acceptance: `tests/test_w4_lazy_transfer.py`. Running
tallies: **34 fixed-with-evidence, 17 open,
0 design-debt-accepted, 1 blocked-external (RR-05)**; §4
refreshes at W4 closure.

A twentieth push (W4 push 7, 2026-11-16) closes RTI-05 and
RTI-08 in the serving backend. The cache sequence's end
teardown (final slot erase + identity re-read) now runs on
every exit from the arm loop — a raised arm, cancellation,
or a failing persistence callback can no longer leave the
probed slot holding cached prompt state — and HTTP body-read
faults (including `http.client.IncompleteRead`, not an
`OSError`) join the `_StackUnreachable` transport
classification on both the success and error-body paths of
`_call`. Acceptance: `tests/test_w4_serving_teardown.py`.
Running tallies: **36 fixed-with-evidence, 15 open,
0 design-debt-accepted, 1 blocked-external (RR-05)**; §4
refreshes at W4 closure.

A twenty-first push (W4 push 8, 2026-11-16) closes RTI-07:
the debug save cap is byte-denominated end to end. The
transcript's running counter and truncation budget count
UTF-8 bytes instead of characters, and `.save` checks the
transcript's encoded size plus the append total (existing
bytes + transcript bytes) against `_MAX_SAVE_BYTES` — the
audit's 4,999,999 + small-transcript case, which produced a
5,000,764-byte file under the old component-wise char
checks, is now refused. Acceptance:
`tests/test_w4_debug_save_cap.py`. Running tallies: **37
fixed-with-evidence, 14 open, 0 design-debt-accepted,
1 blocked-external (RR-05)**; §4 refreshes at W4 closure.

A twenty-second push (W4 push 9, 2026-11-16) closes
SCI-B-04 and with it the W4 package. The cache profile's
dict-of-prefix-tuples (quadratic stored key material:
20,100 key tokens for the 550-token witness) is replaced
by a token trie holding one node per distinct prefix (200
nodes for the witness), all four consumers re-expressed
with byte-identical outputs — pinned by the readiness
lane's golden example, a differential battery against a
reference copy of the old algorithm, and the re-anchored
cycle-168 mutation gate. W4's nine pushes close RR-10,
RR-14, ORCH-02, ORCH-03, ORCH-D02, RTI-05, RTI-07, RTI-08
and SCI-B-04. Final W4 tallies: **38 fixed-with-evidence,
13 open, 0 design-debt-accepted, 1 blocked-external
(RR-05)**; §4 is refreshed at this closure.

A twenty-third push (W4 repair, 2026-11-16) fixes a
test-design defect the GitHub legs exposed after closure:
two real-signal cancellation arms signalled after a fixed
8-second sleep and raced the run's completion on fast
runners (the CI test legs failed at the W4 push 5, 6 and 8
heads on exactly those two arms; the immediate-signal arm
and every other test passed on every leg, and all local
gates were green). The arms now trigger on the progress
journal's completed-cell count — mid-run on a host of any
speed. No product code changed and no tally moves; the
repair is verified by the CI legs at its own head.

A twenty-fourth push (W4 repair, 2026-11-16) fixes a
second test-design defect the same legs exposed:
`test_fsync_directory_non_posix_noop` (push 4) constructed
`Path(tmp)` while `os.name` was patched to `"nt"`; on
Python 3.11 pathlib dispatches `Path()` on `os.name`, so
construction raised `NotImplementedError` (a `WindowsPath`
cannot instantiate on POSIX), while 3.12+ never consults
the patched string and every local gate passed. The error
is present in the push 5 head's 3.11 job log and is the
only failure on the twenty-third head's 3.11 leg (its
3.12/3.13 legs are fully green, the repaired signal arms
passing on all three); it stayed masked because push 4's
own CI run was superseded before completing and the 3.11
legs afterwards failed louder on the signal arms. The test
now builds the path before patching; `_fsync_directory`
reads `os.name` itself and returns before touching the
path on non-POSIX, so the exercised behaviour is
unchanged. No product code changed and no tally moves;
the repair is verified by the CI legs at its own head.

Final extraction (2026-12-24): the full 52-row ledger stands at
**51 fixed, 0 open, 1 blocked-external (RR-05)**. The tallies above are
the dated chronicle that led there, not the current count.

### 2.6 Independent re-verification (audit-verify lane — landed)

The audit-verify lane re-executed every audit reproduction and every
wave-9 reproducer against this baseline in an isolated copy (each
reproducer at least twice in fresh processes, valid controls
included; its ledger and 20 reproducers are preserved outside the
repo). Result over its 37 rows: **36 OPEN reproduced, 0 FIXED,
1 NOT-REPRODUCED** (ORCH-D02's defect half, §2.2 — the credited
cleanup works). No status in this ledger changed as a result: every
reproduced row confirms the audit, and the lane's refinements are
folded into the rows they sharpen (RR-01 canary class and history
mode; RR-07 premise and pin census; RR-09 section-dependence;
RR-15 control instability; RR-16 exact generated-file count and the
SECURITY.md line; RR-17 occurrence arithmetic and the `skipcq`
zero). One numerical note: the lane's ORCH-02 trace shows 4
generation calls after the owner event was set (3 solo + 1 batched)
where the audit reported 3 — the disconnection claim is unaffected.
The lane did not cover RR-05 (blocked-external), RR-06, RR-08,
RR-10 – RR-14 or RR-18; those rows rest on the audit's evidence and
W0's census, as their verification cells state.

## 3. Local release rehearsal

### Exact fixture-ownership checkpoint (2026-12-05)

The verified `64a9645` checkpoint binds wheel SHA-256
`2c108e6c9e742dfaf97287f6d78b839c643c0f104d2e2161f7e92b4631bce309`
and sdist SHA-256
`9be1833023e21f3bd9a564af16340bd84c821557ad077d8cb04d6b59f10e1137`.
All 207 declared source-distribution modules ran, the wheel rebuilt
exactly, and the manifest, SBOM and three installed-wheel smoke
receipts verified. The ordinary pinned CPU source and wheel replays
matched the preceding report and journal bytes.

The exact unittest gate ran 10,758 cases with five skips and covered
67,274 of 70,571 statements and branches. Independent instrumented
Pytest passed 10,754 cases with 10 skips, 73,674 passing subtests and
one observed implicit cleanup warning. Its allocation trace identified
the direct manual serving fixture caller; a targeted late-suite run
of 564 cases had not reproduced the warning. All ten hosted product
jobs passed, including 10,134 Windows collected cases and eight
passing chunks on attempt 1. The original native archive (15953283931,
SHA-256 `22321cdc920dc6f1eac8dddc92eff350953832bb1b950bf52abdf0a8ffebc17e`)
verified both isolated controls and the exact complete base-layer
observation on AVX2, without AVX512 BF16 or AMX BF16.

The original CodeQL archive recorded zero open alerts. The exact
non-publishing policy still rejected the Findings guard and the
optional native vLLM 0.33.0 CPU dependency.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/64a9645d1b754e9194461c9bbecef5c8a712a483) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47566616137) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47566616278) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact Windows precision-evidence checkpoint (2026-12-05)

The verified `b9001af` checkpoint binds wheel SHA-256
`50eb802119aac0c93101eb52edd4c6dd2393c67210feeecfc3195cd1d36e23d5`
and sdist SHA-256
`c40a582caf6af358b3fe2f1ca4beba01be9e6bb2d7497d3517655d31b1c9a73c`.
All 207 declared source-distribution modules ran, the wheel rebuilt
exactly, and the artifact manifest, SBOM and installed-wheel smoke
on three Python series verified. Ordinary pinned CPU source and
wheel replays reproduced the preceding results JSON, HTML and journal.

The exact unittest gate ran 10,754 tests with five skips and covered
67,274 of 70,571 statements and branches. Pytest independently
passed 10,750 cases with 10 skips and 73,669 passing subtests.
All ten hosted product jobs and the hosted workflow lint passed.
Windows collected 10,130 cases and passed eight chunks on attempt 1.
Its original precision archive (15948987739, SHA-256
`4f50bcc856b7df1aaa21b3a2ea5da49a72348cfc4e934c2d533d80ee29377a90`)
verified against exact GitHub run and job metadata, commit, tree and
each retained log digest. Both isolated controls passed on an
AVX512 BF16 host without AMX BF16. This is not qualification of the
earlier failing combined capability class.

The original CodeQL archive recorded zero open alerts; DeepSource
was unconfigured. The non-publishing release policy rejected the
Findings guard and the optional vLLM 0.33.0 CPU dependency.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/b9001af66c9e3711d9f9cac514ef666946d67683) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47558197581) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47558197582) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact test-lifecycle checkpoint (2026-12-05)

The verified `44693c2` checkpoint binds wheel SHA-256
`f84b1e511093eb2d48f6de7842da54ec75fd47eefbe8babf72a924007340c0fd`
and sdist SHA-256
`b016ae91c07226dd82ab77a98f6884f84a96c800709c40902f5f1d913ccfcde2`.
All 207 declared source-distribution modules ran, the wheel rebuilt
exactly, and its manifest, SBOM and isolated installed-wheel smoke
verified. The ordinary pinned CPU source and wheel replay retained
the result JSON, HTML and journal bytes from the preceding checkpoint.

The exact unittest gate ran 10,747 tests with five skips and covered
67,274 of 70,571 statements and branches. The independent Pytest run
passed 10,743 cases, with 10 skips and 73,651 passing subtests.
All ten hosted product jobs passed; Windows collected 10,123 cases
and passed eight chunks on attempt 1 (AVX2, no AVX512 BF16 or AMX BF16).
The previously failing native dispatch path remains unqualified.
The restored code-search installation verified its exact 124-package
closure, 123 indexed files and three bounded search receipts.

The original CodeQL archive recorded zero open alerts; DeepSource
was unconfigured. The exact release policy rejected the Findings
guard and the known blocked vLLM 0.33.0 CPU dependency.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/44693c2cfcc6a6e7b20c070d027f80aa3d6fd188) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47547706397) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact optional native dependency release-policy checkpoint (2026-12-05)

The verified `5fd9bc7` checkpoint binds wheel SHA-256
`ce1aa97f14891da2e18fb7ed4395d4c13b4563e8efefc24b48ec3683e5a58f7d`
and sdist SHA-256
`459d957288b6783bc732a3f9494b71f21fbe3b0898765606891d754c89e0b351`.
The original isolated artifact rehearsal ran 207 declared modules.
After an unexpected cloud runtime replacement, the restored exact
hash-pinned environment rebuilt both distribution files byte for byte.
Fresh installed-wheel smoke passed on all three supported Python
series. Original external scratch receipts were lost; the restored
build, smoke and current host observations are separate evidence.

The fresh ordinary CPU source and installed-wheel runs on pinned
SmolLM matched the results JSON
(`ce3199fc2c018d43e1cf84f75c37272f3040213386008d2144b98cb22a279302`),
HTML report and progress journal byte for byte, with the same
compatible-on-fixture-set decision.

The exact unittest gate ran 10,746 tests with five skips and covered
67,274 of 70,571 statements and branches. The initial local Pytest
run failed one existing one-second template-diff deadline test.
The fresh independent full Pytest result was: 10742 passed, 10 skipped, 73651 subtests passed in 1117.24s (0:18:37).
All ten hosted product jobs passed after one same-SHA Windows retry:
the first attempt failed one native BF16 test on an AVX512 BF16 and
AMX BF16 host with illegal instruction `0xc000001d`; the retry passed
all eight chunks on AVX2. The affected capability class remains
unqualified. The original failure ZIP was verified prior to the
runtime replacement but is no longer retrievable. Its original job
log and digest are recorded in the detailed status.

The original CodeQL guard archive was independently recovered and
verified with zero open alerts. DeepSource was unconfigured. Exact
candidate metadata and the newly enforced native dependency policy
also identify vLLM 0.33.0's affected setuptools 78.1.1 CPU pin.
The non-publishing policy rehearsal rejected both required gates.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/5fd9bc7f0ca300a097a0c9143613024e6e5682f8) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47537167052) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact development-tool closure and index-identity checkpoint (2026-12-05)

The verified `4ad19c3` checkpoint binds wheel SHA-256
`030e4a20985d463a7376d9cc1a2cb90389fdb3f83b22e9ad0a89a6341d8e7565`
and sdist SHA-256
`3a6ed04785b2e0ae6e177efe7bb577c8a0d2d6eaaa9ad4e9c6d45247c19edbe4`
to its exact commit, manifest and SBOM. All 207 declared source-distribution
modules ran; the wheel rebuilt byte for byte. The first artifact rehearsal stopped at a missing wheel in the external offline cache. All 29 active build-lock wheels were downloaded with required hashes and verified against the local mirror; four new wheel entries completed the cache. The exact unchanged artifact retry passed. Installed CPU normal and
interrupted precision/choice replays and direct generation match previous
evidence. All local and ten hosted product checks passed. Windows collected 10,115 cases and passed eight chunks on attempt 1.
The adopted scoped main code index verified 123 files and
recorded two ordinary searches with the same runtime identity and source
receipt. Scientific package bytes were unchanged.

The original CodeQL archive recorded zero open alerts; DeepSource was
unconfigured, and the exact policy rejected the Findings guard. The
separate native dependency advisory also remains a release blocker.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/4ad19c3a83a2ae6cabacf784f5a04b7c25a1ad2a) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47528856914) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact callable-contract and CLI declaration checkpoint (2026-12-05)

The verified `04d5b2a` checkpoint binds wheel SHA-256
`fbeaf241c1845403a8b6a2315852551ae3aa188dc96cd6f1e1debca924269f14`
and sdist SHA-256
`cd5a662361102e87c3f2ee97f2015ece10c23a057cbbe3658b4383a30f9d37ce`
to its exact commit, manifest and SBOM. All 207 declared source-distribution
modules ran; the wheel rebuilt byte for byte. Exact installed normal and
interrupted CPU precision/choice replays and direct generation matched
previous verified evidence. All local checks and ten hosted product jobs
passed. Windows collected 10,105 cases and passed eight chunks on attempt 1. The original independent Pytest run reported one timeout in an existing one-second 5,000-token template-diff test. Three focused replays and the exact full rerun passed without a source change; the original failure is retained and its cause is not established.

The original CodeQL archive recorded zero open alerts; DeepSource remains
unconfigured and the exact release policy rejected the Findings guard.
The separate native dependency advisory remains unresolved.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/04d5b2a506f9bc0721573302d8b38756e193c82c) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47521189202) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact cache-interface and hash-lock checkpoint (2026-12-05)

The verified `f1d382d` checkpoint binds wheel SHA-256
`de12d13f8e485f00ccbf0bf8bf220879291899bd884982e8669db18ff1cc4b9c`
and sdist SHA-256
`691893616922b34d5ce46c7b83ad20835bcd01314da3216ee759b4ae5147a3ad`
to its exact commit, artifact manifest and SBOM. All 207 declared
source-distribution modules ran; the wheel rebuilt byte for byte.
The exact installed CPU normal and interrupted precision/choice
replays and direct generation receipt match their reviewed
new-runtime source evidence. All local and ten hosted product
checks passed. Windows collected 10,103 cases and passed eight
chunks on attempt 1.

The original CodeQL archive recorded zero open alerts, while
DeepSource was unconfigured. The exact policy on that commit
rejected the Findings guard. The later optional native dependency
qualification must be resolved independently.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/f1d382dcd5a7c7e4a0fee714cbb56b060ea1cac1) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47511460141) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

### Exact dependency and callable-contract checkpoint (2026-12-05)

The verified `ee770de` checkpoint bound the wheel SHA-256
`10455142fbcd03c7c169f5b7cfa14f42c7131e474d4b615f8e764d95dff9c7b5`
and sdist SHA-256
`bf837d58321c88f21dfbc5f97266efc665464e28facd743aac350d7e729c62aa`
to its exact source commit, artifact manifest and SBOM. The isolated
source-distribution scope ran 207 modules and rebuilt the identical
wheel. Local and all ten hosted product jobs passed; Windows passed
the same 10,102-case collection on attempt two after the first
cache-budget test failure. The original first-attempt artifact
15925244567 and its reported SHA-256 were retained and verified.
The release-policy rehearsal rejects only the Findings guard; the
original CodeQL archive recorded zero open alerts and DeepSource
remains unconfigured. No release or tag has been created.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/ee770de100d3382b510d11e05bf099f371ed6d49) ·
[Windows attempts](https://github.com/strmt7/model-protocol-lab/actions/runs/47502910235) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47502910202)

### Exact choice and readiness checkpoint (2026-12-05)

The verified `5c8c910` checkpoint bound the wheel SHA-256
`a956da806a267e57a9fc2b4b00db540b49d32746f297ac2cd045d8e4748a99f3`
and sdist SHA-256
`f4fa738acc319ca56d2c6659443061c20103112f041a00a5f2cba67592fc519a`
to the exact source commit and manifest. The isolated install executed
207 declared modules; the wheel rebuilt byte for byte. Full local and
native hosted product checks passed. The private diagnostic directory
was mode 0700 and empty after the successful rehearsal.

The non-publishing release-policy replay accepted every required
workflow except the Findings guard. The original CodeQL receipt
verified zero open alerts, while DeepSource was not configured.
The release decision remains with the owner.
[Exact checkpoint](https://github.com/strmt7/model-protocol-lab/commit/5c8c91019d8d3241439e860f83d8d6329da7f49c) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47496533827) ·
[Detailed status](STATUS_AND_IMPLEMENTATION_PLAN.md#latest-verified-checkpoint)

Maintainers use `tools/local_ci.py` to see which checks still block one
release candidate. Run it at the root of a clean Linux checkout with
CPython 3.11–3.13 and the hashed `dev-hf.txt` test setup. Install
the checkout's console scripts with `python -m pip install --no-deps -e .`
in the test environment.

```sh
python tools/local_ci.py --sha "$(git rev-parse HEAD)" --json-out /tmp/mpl-readiness.json
```

To retain bounded scope failure logs from the original rehearsal, supply
a fresh diagnostics directory outside the checkout.

```sh
python tools/local_ci.py --sha "$(git rev-parse HEAD)" \
  --json-out /tmp/mpl-readiness.json --diagnostics-dir /tmp/mpl-readiness-private
```

The diagnostics directory is private and may contain fixture or test text.
The readiness receipt retains the fixed failure stage and reason, and the
scratch virtual environment is cleaned up after the scope completes.

The runner uses the invoking interpreter for the suite. Supply these
environment variables when the tooling lives in separate virtual
environments. Install `tools/requirements/pip.txt` in each one, then
install its listed locks with `pip install --require-hashes -r …`.

| Environment variable | Lock files |
| --- | --- |
| `MPL_STATIC_PYTHON` | `tools/requirements/dev.txt` |
| `MPL_AUDIT_PYTHON` | `tools/requirements/audit.txt` |
| `MPL_DOCS_PYTHON` | `requirements-docs.txt` |
| `MPL_BUILD_PYTHON` | `tools/requirements/pip-setuptools.txt` and `tools/requirements/build.txt` |

Each variable names the virtual environment's Python executable.
The receipt checks installed versions against the relevant lock and
records the lock digest. Hash verification happens during installation.
Use the Gitleaks binary from the checksum-verified workflow release
on `PATH` or set `MPL_GITLEAKS_BIN` to its path. GitHub reads use
`GITHUB_TOKEN` or `GH_TOKEN` when available. The open CodeQL alert
inventory requires security-events read access.

For a package-only rehearsal on a machine with intermittent network access,
use a local index containing the wheels for the pinned pip, build, and
dev-hf locks for the test platform. The index uses pip's Simple API layout.
This example points pip at the local directory and clears supplemental
indexes in the rehearsal shell.

```sh
(
  unset PIP_EXTRA_INDEX_URL
  export PIP_INDEX_URL=file:///absolute/path/to/simple-index
  python tools/sdist_scope.py --sdist /absolute/path/to/model_protocol_lab-0.2.0.tar.gz \
    --source-tree . --phase run --work /absolute/path/to/local-workdir \
    --result-json /absolute/path/to/sdist-scope.json
)
```

The runner still checks every dependency against the lock hashes and
executes the declared test scope from an isolated install. The supplied
work directory holds the unpacked dependencies and bounded failure output.
Choose a filesystem with room for the installed test stack. The December 4
cloud rehearsal used about 6 GiB of temporary capacity on Linux.
[pip repository options](https://pip.pypa.io/en/stable/cli/pip_install/#cmdoption-i) ·
[pip hash-checking mode](https://pip.pypa.io/en/stable/topics/secure-installs/#hash-checking-mode)

The runner checks eight lanes in a disposable checkout:

1. `static` runs Ruff lint and format on the CI and full-checkout
   scopes, mypy in both modes, and Bandit.
2. `suite` checks the subprocess import origin and the two installed
   console scripts, then runs full pytest and coverage/unittest in
   sequence. The rehearsal and Linux CI enforce 95% against the combined
   statement and branch counts before rounding.
3. `docs` builds MkDocs in strict mode and runs the docs-coherence
   tests.
4. `security` runs the six Gitleaks controls and scans history through
   the candidate. It audits every distinct declared package version
   across the requirements and development locks, including
   other-platform pins and exact versions in `pyproject.toml`. It reads
   the open CodeQL alert inventory after GitHub has processed the Python
   analysis while main points to the candidate.
5. `analyzers` checks the exact CodeQL workflow job and replays a
   retained DeepSource capture supplied with `--deepsource-inventory`.
   A missing capture produces `blocked`. DeepSource remains parked
   under RR-05. To include a historical CodeQL observation, download
   the original `codeql-receipt-<attempt>` ZIP from the latest eligible
   Findings guard run for the commit and pass its path to `--codeql-archive`.
   A Windows native precision archive can be included with
   `--native-precision-archive` for separately authenticated native
   and complete base-layer outcomes. Neither additional observation
   overrides a failed or missing release gate.
   The workflow keeps the archive for seven days. The local receipt checks
   the exact attempt and the ZIP's GitHub-recorded digest, then records
   the original observation time, open count and advisory threshold result.
   The integrity check works with Actions read access. The `security` lane
   still requires a separate live alert read, and `ci-readback` requires
   the full Findings guard result.
6. `artifacts` builds the wheel and sdist twice at the commit timestamp,
   checks both digests, runs Twine, and smoke-tests the isolated wheel.
   It executes the sdist test scope, emits and verifies the manifest and
   SBOM, and rebuilds the wheel from the sdist. The extracted scope
   environment is discarded before the main suite. The receipt names
   the failed stage if the scope reports one. Set `PIP_CACHE_DIR` to
   reuse downloaded packages across rehearsals. The scope verifies
   package hashes during installation. The release workflow handles
   signed provenance. The copies, build record and manifest use the same
   source fingerprint. Generated test caches are excluded, and the
   workflow writes its build, smoke and scope receipts outside the checkout.
7. `platforms` checks the named Linux full suite jobs, Windows portable
   base layer, three cross-OS smoke jobs, and scheduled or dispatched
   Fuzz job for the exact commit.
8. `ci-readback` applies the release policy to CI, Docs, CodeQL,
   Secret scan, Scorecard, Cross-OS smoke, Windows portable, and
   Findings guard, including the job that verifies CodeQL processing
   before counting alerts.

The JSON receipt includes the commit, tree, tool version, eight lane
statuses, and evidence such as commands, job IDs and attempts, and artifact
hashes. It returns 0 for `ready` when every lane passes. A completed
`not-ready` receipt returns 1. An invalid invocation or source
identity returns 2. A missing, skipped, cancelled, stale or blocked
check keeps its lane from passing. Commands run in scratch space and
the optional JSON file retains the verdict. GitHub operations are
read-only.

## 4. Program state

**Program state (historical section: updated at the RR-18 follow-up
cycle, 2026-11-24, with checkpoints through 2026-12-05; current state
is in the addendum at the top of this ledger).** W0 (census), W1 (security), W2 (report
correctness), W3 (portable setup), W4 (containment,
budgets, recovery), W5 (distribution), W6 (the vLLM
serving adapter, plus its three scientific corrections
SCI-B-02, SCI-B-03 and SA-02) and W7 (architecture and
documentation: the typed instrument registry, the
reporting / experiments / diffreports module splits, the
tracked generated-file removal, the mutation-gate verdict
classifier with its mechanical marker census, the
agent-search first-run bootstrap fix, the R4 diff gate
with JUnit output, and the documentation truth pass) are
complete, as is the wave-15 bug hunt on the W7 surfaces
(five findings, all repaired regression-first). The W8
readiness rehearsal ran at 85549a7d and returned NOT
READY on three blockers: the B1 sdist-scope regression
(repaired in the B1 cycle that followed it), the RR-06
wiring (closed by the RR-06 cycle, 2026-11-23) and
RR-18's Windows base-layer run (the executing cycle landed
the run step, the first run failed — 226 named failures in
the executed 88% and an interruption at a POSIX-signal
test — and the follow-up cycle's three pushes repaired the
production and test-design clusters regression-first; the
Windows portable run at the Push-3 head b4b09cbb2955,
run 45358577264, completed green across the full base
layer, closing the finding — the full record is in its
row).

On 2026-11-30 the CPU campaign closed RR-13 for the scoped real
selection and held-out path. Of the 40 findings in that campaign's
table (a subset of this ledger's 52 rows), 39 had fix evidence at that
date and RR-05 remained blocked by DeepSource quota; the full-ledger
extraction is 51 fixed / 0 open / 1 blocked (see §2.5). The
release policy now requires Findings guard, the portable matrix and
the other required Actions jobs. A live API rehearsal against
`eb673e4f` rejected the candidate while scheduled CI was in progress
and Findings guard was failing. The exact-commit release verdict
remains blocked on the analyzer. The model evidence and its limits
are recorded with the pinned fixtures. [CPU validation](REAL_CHECKPOINT_VALIDATION.md)

On 2026-12-01, the exact `4488b3f` commit passed 10,593 Linux tests
with five skips and 95.63% combined coverage. The three hosted Linux
interpreters passed the exact coverage gate. Cross-OS smoke, Docs,
CodeQL, Secret scan, Scorecard, Fuzz, and Zizmor also passed.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/4488b3f6dba35388f47ba761348e5644204481ee) · [CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46613381679)

The manual rehearsal rejected that commit for two hosted failures.
Windows identified two CRLF cases in readiness receipt writing and
analyzer replay. The follow-up fixes byte-stable writes and accepts
verified legacy CRLF captures. Findings guard also failed. It saw
zero open CodeQL alerts before the new CodeQL job completed, and
DeepSource reported `not-configured` under RR-05.
[Manual receipt](https://github.com/strmt7/model-protocol-lab/actions/runs/46613542972) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/46613381611) · [Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/46613381571)

The exact commit's executed sdist scope passed across 206 included
modules. The wheel rebuilt byte for byte from the sdist, and the
verified artifact manifest bound both distributions and the SBOM to
the source commit. Installed-wheel smoke tests passed on Python 3.11,
3.12, and 3.13.

The local rehearsal completed in 1 hour 14 minutes. Pytest reported
10,595 passed and four skipped. Unittest ran 10,599 with four skips and
95.63% exact combined coverage. The six Gitleaks controls and history
scan passed. The audit found no advisories across 243 distinct pinned
package versions. The local CodeQL alerts request returned HTTP 403.
The receipt recorded `not-ready` and retained the hosted Windows and
Findings guard failures.

Follow-up commit `e0ec1a3` passed its exact pre-push run of 10,597
unittest cases with five skips and 95.55% combined coverage. Windows
collected 9,977 base-layer cases in 278 modules and passed all eight
chunks. Both cases that failed on `4488b3f` were collected and passed
in chunk 7. The exact wheel passed installed smoke on Python 3.11,
3.12 and 3.13. [Commit](https://github.com/strmt7/model-protocol-lab/commit/e0ec1a318f12474b05970cfdfe4ea21afd204c14) · [Windows job](https://github.com/strmt7/model-protocol-lab/actions/runs/46632819045/job/142591510465)

All three hosted Linux legs also passed 10,597 tests with five skips
and cleared the exact coverage floor. The manual receipt rejected while
Linux CI was still running. Once CI finished, a fresh API read rejected
solely on Findings guard. DeepSource remained unavailable under RR-05.
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46632819036) · [Manual receipt](https://github.com/strmt7/model-protocol-lab/actions/runs/46632916024)

The follow-up rehearsal stopped its sdist lane during dependency
setup. The isolated environment had incomplete Torch and Transformers
installations. Retrying the pinned install succeeded, and the same
archive collected all 206 included modules without errors. The next
runner retains a failed stage and the archive digest to diagnose this
class of failure from the receipt.

The rest of the local run completed. Pytest passed 10,598 with five
skips. Unittest ran 10,603 with four skips and 95.55% exact coverage.
Static checks, docs, all platform jobs, Gitleaks and the 243-version
audit passed. The local CodeQL API denied the inventory read with
HTTP 403. The receipt recorded `not-ready` with the sdist step and
Findings guard as failed and DeepSource evidence unavailable.

Commit `97b3c35` passed the pre-push suite of 10,629 tests with five
skips and 95.55% exact combined coverage. The hosted Findings guard
published a ZIP that records zero open alerts after GitHub processed
CodeQL analysis `2290179186` for the same commit. The original ZIP
matched GitHub's Actions digest and attempt metadata, and the verifier
rejected a one-byte alteration. The independent DeepSource leg failed
under RR-05.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/97b3c35af67ef565e9f8fa76b9742c3484898f6d) · [CodeQL observation](https://github.com/strmt7/model-protocol-lab/actions/runs/46715552473) (run 46715552473; artifact expired)

Commit `54f666b` passed 10,639 unittest cases with five skips
and 66,857 of 70,007 combined coverage points in the pre-push run.
All three hosted Linux jobs cleared the exact coverage gate. Native
Windows collected 10,019 cases in 278 modules and passed all eight
execution chunks. The hosted fuzz run completed 20,000 inputs.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/54f666ba8677ee1db3fb347cd7014916a0fb4ffe) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/46730140890) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/46730140946) · [Fuzz](https://github.com/strmt7/model-protocol-lab/actions/runs/46730252447)

The non-publishing readiness job passed the same suite, exact coverage,
dependency audit, and Bandit. Its original receipt matched the GitHub
artifact digest and rejected solely on Findings guard. The guard's
original CodeQL observation matched its digest and run attempt after
analysis 2290846467 reported zero open alerts. DeepSource remained
unavailable under RR-05.
[Readiness](https://github.com/strmt7/model-protocol-lab/actions/runs/46737128217) (run 46737128217; artifact expired) · [CodeQL observation](https://github.com/strmt7/model-protocol-lab/actions/runs/46730141033) (run 46730141033; artifact expired)

The exact wheel and sdist rebuilt reproducibly. The extracted sdist
executed all 206 selected modules. The installed wheel passed smoke
and closed-stdout checks on Python 3.11, 3.12 and 3.13. The wheel's
CPU SmolLM run reproduced all 96 output IDs and all three report and
journal files byte for byte. On the matched four-fixture comparison,
native-only search spent 274 recorded tokens across four cells.
Expanded search spent 542 across eight cells. Both chose ChatML and
passed both held-out fixtures.
[Checkpoint protocol](REAL_CHECKPOINT_VALIDATION.md)

The local rehearsal completed its static, full suite, docs, artifacts,
and platform lanes. Pytest passed 10,640 cases with five skips.
Unittest ran 10,645 with four skips at 95.50% exact coverage. The audit
found zero advisories across 243 distinct pinned package versions. The
local CodeQL analyses API returned HTTP 403, and the verified archive
retained the earlier observation. The local receipt recorded
`not-ready` and the same hosted Findings guard failure.

Commit `3c2bf4e` passed its corrected exact gate with 10,662 tests,
five skips, and 66,937 of 70,091 combined coverage points. The
artifact lane executed all 206 selected sdist modules and reproduced
the wheel byte for byte. The retained wheel passed smoke and closed
stdout on Python 3.11, 3.12 and 3.13. Hosted Fuzz completed 20,000
inputs. The guard archive recorded zero open alerts after CodeQL
analysis 2292240521 and matched GitHub's original artifact digest.
DeepSource remained unavailable under RR-05.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/3c2bf4e6e6339c7ecce0ed4d2f4b1566f3140364) · [Fuzz](https://github.com/strmt7/model-protocol-lab/actions/runs/46761258631) · [CodeQL archive](https://github.com/strmt7/model-protocol-lab/actions/runs/46761142567) (run 46761142567; artifact expired)

The exact native Windows run passed its first seven chunks. Chunk
eight failed one smoke test assertion because Windows resolved its
temporary short path to the long spelling. The same directory was
present at the expected path. The follow-up compares resolved parent
paths and retains both repeated scratch and byte-binding checks.
[Windows job](https://github.com/strmt7/model-protocol-lab/actions/runs/46761142540/job/143049740718) · [Original diagnostic artifact](https://github.com/strmt7/model-protocol-lab/actions/runs/46761142540) (run 46761142540; artifact expired)
