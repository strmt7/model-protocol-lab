# Status and implementation plan

Model Protocol Lab helps a model developer compare conversation formats
on a fixed local checkpoint. The stable workflow starts with a known
template, measures candidate replies and boundaries on frozen search
fixtures, and checks the sole winner on a separate held-out group. The
reports retain the evidence for a compatible, ambiguous, or abstaining
decision. [Product design](explanation/architecture.md) · [Usage](USAGE.md)

## Release decision

The release decision and version identity remain with the repository
owner. An exact candidate needs the complete release-policy result, an
executable artifact rehearsal, and current analyzer evidence. As of
2026-12-24 the known blockers/red legs are the parked DeepSource quota
(RR-05), the optional vLLM serve extra's blocked setuptools pin, the
secret-scan history failure on a historical false-positive blob awaiting
an owner-authorized rewrite decision, the pillow advisory with no patched
release, and the recurring environmental Windows portable failure. No
tag, release, or package publication is authorized by this status record.

Historical checkpoint: the complete 0.2.0 release policy rejected
`9913ec7` for two
separate reasons: the required Findings guard is unsuccessful, and
the exact candidate metadata declares the vLLM CPU integration with
the known blocked setuptools pin. The original CodeQL archive
verified zero open CodeQL alerts against the exact workflow attempt,
enforcement timestamps and artifact digest. A direct, token-free
GitHub Checks observation now independently confirms DeepSource's
provider-reported quota exhaustion for this commit, correcting the
older guard's inventory NOT-CONFIGURED diagnosis. No passing analysis
or complete inventory exists for that commit. Neither the passing
product checks nor the offline policy receipt authorizes a release.
[Current guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47574876633) ·
[Prior guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47566616278) ·
[Dependency contract guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47502910202) ·
[Choice and readiness guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47496533827) ·
[Scoring allocation guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47463944679) ·
[Likelihood-report guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47456596990) ·
[Teacher-forced guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47447547892) ·
[Assistant-prefill guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47436042612) ·
[Advisory boundary guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47423162867) ·
[Batch cancellation guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47409745098) ·
[Cache-validation guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47379566066) ·
[Prefix-cache guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47364547552) ·
[Structured grading guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47350306530) ·
[Fixture guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47337744685) ·
[Serving journal guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47320692793) ·
[Tokenizer guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47300882938) ·
[Measurement guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47293231151) ·
[MCP transport guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47253891880)

On the `763bb96` checkpoint, GitHub's CodeQL job succeeded and the
verified findings-guard archive recorded zero open CodeQL alerts. The
findings guard failed because DeepSource was unconfigured.
[CodeQL workflow](https://github.com/strmt7/model-protocol-lab/actions/runs/47218594507) ·
[Findings guard attempt](https://github.com/strmt7/model-protocol-lab/actions/runs/47218594550/attempts/2)

On `8303cce`, the second guard attempt recorded zero CodeQL alerts in
the original archive. Its checksum and job window matched GitHub. GitHub
omitted the job's step timestamps, so the stricter archived-step check is
unavailable for that attempt. DeepSource remained unconfigured and the
combined guard failed.
[Guard attempt](https://github.com/strmt7/model-protocol-lab/actions/runs/47236350371/attempts/2) ·
[Stable-release ledger](STABLE_RELEASE_LEDGER.md)

Development continues on `main` under the collaborative-swarm model
(AGENTS.md, standing owner requirement 2026-10-19): a single-writer
coordinator makes tracked edits in the active source checkout, while
read-only specialists research, review and verify in parallel and the
coordinator re-verifies their findings before acting. The hosted
matrix supplies platform evidence through the existing workflows.

The optional native vLLM serving route has a separate dependency
qualification blocker. The complete 153-version advisory audit of the
corrected 0.34.0 CPU closure reports two distinct known setuptools
advisories; the official 0.33.0, 0.34.0 and 0.35.0 CPU requirements
pin the affected 78.1.1 version and do not admit the reported fixes
(re-verified December 11). The
successful CPU inference measurements are retained, but the optional
route is not release-qualified. Resolve the compatible upstream
dependency constraints or decide explicitly whether to withhold that
optional integration from a release candidate.
[Native CPU dependency research](RESEARCH_LOG.md#2026-12-05-native-cpu-serving-qualification-and-dependency-constraint)

## Read the evidence

Treat each test count, wheel, and workflow result as evidence for the
commit or artifact named with it. Pytest collection counts collected
cases. A pytest run reports cases passed and skipped. The exact
unittest gate reports run count and its own skips. The coverage gate
uses covered statements plus covered branches divided by their
combined count.

The release manifest binds source digest, commit, build epoch, wheel,
sdist, scope and smoke receipts, and the SBOM. The source digest covers
the selected relative paths and bytes. The Git tree also records file
modes. The artifact hashes bind the physical distributions.
[Artifact rehearsal](STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal)

## Latest verified checkpoint

At `7b84f82a` (2026-12-24), the local gate ran 11,352 pytest cases
(14 skipped) and 11,360 exact-CI unittest cases (9 skipped), with precise
coverage 95.61551666851257%. Hosted CI succeeded, including Python
3.11/3.12/3.13, dependency audit and the diff-coverage step; Zizmor,
CodeQL, Docs, Cross-OS smoke and Scorecard also succeeded. Findings
guard, Secret scan and Windows portable failed for the reasons recorded
above. This checkpoint is development evidence, not release authorization.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/7b84f82ac8a353f3ce59c4180720bc4606a10110) ·
[CI](https://github.com/strmt7/model-protocol-lab/actions/runs/51536339830)

### December 6 hosted-evidence checkpoint (`9913ec7`)

The `9913ec7` hosted-evidence checkpoint ran 10,770 unittest cases
with five skips, covering 67,274 of 70,571 statements and branches
(95.328%). Independent Pytest passed 10,766 cases, 10 skips and
73,685 subtests. An allocation-only trace counted 2,938 temporary
directory acquisitions and no resource warnings. All ten hosted
product jobs passed, including all eight Windows base-layer chunks
(10,146 collected cases, attempt 1). The original Windows native ZIP
15956846168 matched SHA-256
`7d3c408284a0a9101b1eaf950941a3a1078c506f892d15993070a41eaf2e7b0c`;
both precision controls passed with AVX512 BF16 present and AMX BF16
absent. The original CodeQL archive 15956191209 matched SHA-256
`6f3ed1fef55642f8268722a6dd8b69ffe073decfeb89ae28c8568dcb3e1607cc`
and verified zero open alerts.

All 421 Python files (420,947 lines) compiled on Python 3.11, 3.12 and
3.13; strict typing covered 97 product and five evidence-tool modules.
The 70-page strict site resolved 7,635 internal and 650 external
links. All 207 isolated sdist modules and installed wheel smoke on
three Python series passed. Wheel and sdist SHA-256 were
`4e0cfcae0812384fb910029aa920cd1557e06fd2fdc74d8c3dd66c1734ee26a0`
and `eaf5a6d3cf72a3a399d8a2e4e61b6acfe57db3bafd0b097b9040214a13a04f8e`.
The ordinary CPU source/wheel replay retained matching JSON, HTML and
journal bytes. The scientific package was unchanged.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/9913ec75b6d639a3455c8fec42dfbe05d79930ea) ·
[Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47574876655) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47574876674) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47574876633)

### Dependency and analyzer continuation (2026-12-06)

1. Preserve RR-05 as an external quota block, not an app installation
   or GitHub credential failure. The GitHub-only observation directly
   checks the new candidate; a successful check or empty annotation
   set alone never authorizes the findings gate.
2. Monitor the provider. After refill, wait for successful analysis of
   the exact candidate and capture/replay the complete inventory.
   Require zero active findings, the normal CodeQL threshold, and
   all other hosted and local gates. No new login or installation
   is needed merely to diagnose availability.
3. A fresh official PyPI version census examined 217 distinct pinned
   distributions and 231 name/version pairs across the maintained
   lock files; 59 distributions had a newer non-yanked stable
   release. Start with independent test tooling (coverage 7.18.0
   and Hypothesis 6.170.29). Other updates are candidates, not
   qualified versions. Resolve dependency-coupled groups together;
   verify Python 3.11/3.12/3.13 and OS markers, published artifact hashes,
   advisory status, and exact closure before applying. The 290
   version-specific metadata reads and all 99 baseline marker cells
   succeeded. Candidate groups and blockers are recorded in the
   [research log](RESEARCH_LOG.md#2026-12-06-distinguish-deepsource-github-availability-from-inventory-credentials).
4. Qualify the HF stack with an ordinary pinned CPU checkpoint before
   altering its measurement environment. Upgrade documentation and
   audit tools in their separate locks; verify site, security scan and
   resolver. Rebuild and exercise the agent search and crawler runtimes
   before accepting their changed pins. Do not independently replace
   CUDA transitives constrained by Torch or claim execution of absent
   GPU hardware.
5. vLLM 0.35.0 is the newest observed stable release (December 8).
   The official CPU requirements for 0.32.0, 0.33.0, 0.34.0, 0.35.0
   and upstream main still pin setuptools 78.1.1, which has active
   advisories with fixes at 83.0.0 and 84.1.0 (re-verified
   December 11; the 0.34.0 engine re-passed conformance the same
   day, but admission stays at 0.33.0). The older 0.30.0 and 0.31.0 CPU releases pin
   77.0.3, affected additionally by the 2025 advisory. Keep the
   native-runtime gate intact. Await an official compatible fixed
   CPU wheel or a separately qualified upstream-supported resolution;
   do not override the wheel's dependency contract or remove the
   optional serving route merely to satisfy the gate.

### Previous fixture-ownership checkpoint

The `64a9645` fixture-ownership checkpoint ran 10,758 unittest
cases with five skips, covering 67,274 of 70,571 statements and
branches. The independent full Pytest run, with allocation-only
warning tracing and the same test selection, passed 10,754 cases,
10 skips and 73,674 passing subtests. All ten hosted product jobs
passed; Windows collected 10,134 cases and passed eight base-layer
chunks on attempt 1. Its original native precision artifact
(15953283931) matched SHA-256
`22321cdc920dc6f1eac8dddc92eff350953832bb1b950bf52abdf0a8ffebc17e`.
Both precision controls passed on AVX2 without AVX512 BF16 or
AMX BF16. This adds an AVX2 observation, not qualification of
the earlier failing combined capability class.

All 418 Python files (420,082 lines) compiled on three supported
interpreters. The 70-page strict site resolved 7,626 internal
and 640 external links without broken targets. All 207 declared
source-distribution modules ran, with exact wheel rebuild,
manifest, SBOM and fresh installed smoke on three Python series.
The ordinary CPU source/wheel replay preserved the previous
JSON, HTML and journal bytes. The scientific package is unchanged.
The code-only index retained 124 files and 8,046 chunks with the
same source digest, and a bounded archive-tool search verified it.

The earlier implicit cleanup warning remained observable during
the full unittest gate. A bounded 564-case late-suite allocation
trace did not reproduce it. The independent full Pytest trace
recorded 2,927 temporary-directory allocations and one implicit
cleanup observation. Its allocation stack identifies the manual
serving fixture setup in `tests/test_w2_wave10.py`, not a direct
TestCase lifecycle failure. A second direct setup/teardown caller
uses a registered `mkdtemp` cleanup without invoking the cleanup
stack. The two manual fixture callers are now addressed explicitly:
actual baseline and revised controls verify cleanup on ordinary
completion and on setup failure. No scientific test logic changes.

The original CodeQL archive recorded zero open alerts. The exact
release policy rejected the Findings guard and the optional
native dependency pin; both require external resolution.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/64a9645d1b754e9194461c9bbecef5c8a712a483) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47566616260) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47566616137) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47566616278)

### Windows precision-evidence checkpoint

The `b9001af` Windows precision-evidence checkpoint ran 10,754
unittest cases with five skips, covering 67,274 of 70,571 statements
and branches. The independent local Pytest run passed 10,750 cases,
with 10 skips and 73,669 passing subtests. All three Linux versions
passed the exact coverage gate; all ten hosted product jobs and
the hosted Zizmor check passed. Windows collected 10,130 cases
and passed all eight base-layer chunks on attempt 1.

The actual Windows precision artifact (15948987739) matched its
official SHA-256
`4f50bcc856b7df1aaa21b3a2ea5da49a72348cfc4e934c2d533d80ee29377a90`,
exact run, attempt, job, commit and Git tree. Its capability
observation and both independent controls passed with return code
zero and matching retained log hashes. The Windows runner reported
AVX512 dispatch, AVX512 BF16, no AMX BF16, oneDNN, and Torch
2.15.0+cpu. This broadens actual qualification beyond AVX2 but
does not qualify the earlier failing combined AVX512/AMX BF16
capability class. The original negative observations remain recorded.

All 418 Python files (419,967 physical lines) compiled on three
supported interpreters; strict typing covered 97 package modules
and the new diagnostic tool. The 70-page site resolved 7,618
internal and 629 external links with no broken internal target.
All 207 declared source-distribution modules ran; the manifest,
SBOM and exact rebuilt wheel verified. Fresh installed-wheel
smoke passed on Python 3.11.18, 3.12.14 and 3.13.18. The ordinary
CPU replay retained the previous results JSON, HTML and journal
bytes. The scientific package remained unchanged.

The restored Crawl4AI installation verified the exact 95-package
closure and Chromium revision 1255, and read three upstream
references. The code-only index added the new diagnostic tool,
retaining 124 indexed files and 8,046 chunks; two bounded searches
returned one and five hits with the exact same source and runtime
identity. The original CodeQL archive verified zero open alerts;
the release policy still rejected the Findings guard and the known
optional native dependency pin. One implicit directory-cleanup
warning appeared during the local unittest run; its source was
not established. The following test-isolation review independently
reproduced setup-failure resource retention in older fixtures.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/b9001af66c9e3711d9f9cac514ef666946d67683) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47558197548) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47558197581) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47558197582)

### Test-lifecycle checkpoint

The `44693c2` test-lifecycle checkpoint ran 10,747 unittest cases
with five skips and covered 67,274 of 70,571 statements and branches
(95.33%). The independent local Pytest run passed 10,743 cases with
10 skips and 73,651 passing subtests. Linux passed the exact coverage
gate on all three supported Python versions. On Windows, 10,123
cases were collected and all eight chunks passed on attempt 1.
The runner reported AVX2 but no AVX512 BF16 or AMX BF16 capability.
This does not qualify the different native path that failed at the
preceding checkpoint.

The strict documentation site resolved 7,606 internal and 616
external links across 70 pages without a broken internal target.
All 417 Python files (419,505 physical lines) compiled on the
three supported Python series, and strict typing covered 97
package modules. All 207 declared source-distribution modules ran
in isolation, and the built wheel and the wheel rebuilt from that
sdist matched exactly. The artifact manifest and SBOM verified.
Installed-wheel smoke passed on Python 3.11.18, 3.12.14 and 3.13.18.
The ordinary pinned SmolLM CPU source and wheel runs reproduced
the previous JSON, HTML and journal bytes; the package sources
were unchanged.

After cloud recovery, the verified 124-package code-search closure
and its upstream 11-file embedding-model snapshot were restored.
The full 123-file index completed with 8,034 chunks. Three bounded
search observations (5, 5, and 1 hits) shared the exact runtime
identity and source digest. This is development-tool evidence, not
a substitute for source review. The original CodeQL archive
verified zero open alerts. The release policy rejected the required
Findings guard and the optional native dependency pin.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/44693c2cfcc6a6e7b20c070d027f80aa3d6fd188) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47547706400) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47547706429) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47547706397)

### Optional native dependency release-policy checkpoint

The `5fd9bc7` release-policy checkpoint ran 10,746 unittest cases
with five skips, covering 67,274 of 70,571 statements and branches.
All ten hosted product jobs passed after one exact Windows retry.
Linux passed on Python 3.11, 3.12 and 3.13. The Windows first attempt
collected 10,122 cases and failed chunk 4 with native illegal
instruction `0xc000001d` during the existing BF16 fingerprint test.
The host reported AVX512 BF16, AMX BF16 and oneDNN. The other seven
chunks passed. The unchanged second attempt passed all eight chunks
on an AVX2 host without AVX512 BF16 or AMX BF16. This is not
qualification of the dispatch path that failed. The earlier documented
native failure and this failure remain a platform qualification risk; no causal attribution to a particular library
or instruction has been established.

The original failure archive (artifact 15940726513) was verified
before the cloud runtime was replaced, with SHA-256
`9c63fd74c3b459169b90716b1b864e2189828bda25c9b93a4cdbfdbdf43b34b2`.
The raw local archive was lost in that replacement and the GitHub
artifact is no longer retrievable after the retry. The original
job log, metadata and digest are retained in the checkpoint record;
the earlier native stack observation cannot be independently
re-read from the original ZIP today.

The first local Pytest run reported one timeout in the existing
5,000-token, one-second template-diff test (10,741 passed, 10 skips,
73,651 passing subtests). Three focused replays passed. A full retry
was interrupted by the cloud runtime replacement. The exact locked
environment and clean Git tree were restored. The fresh independent
full Pytest result was: 10742 passed, 10 skipped, 73651 subtests passed in 1117.24s (0:18:37). The test-quality follow-up keeps
the production wall-clock deadline and real timeout controls intact,
makes the ordinary alignment test independent of scheduler delays,
and registers 30 directory fixture cleanups at allocation. Actual
controls on all three Python series verify both exact alignment and
immediate cleanup when setup fails. See
[fixture and deadline validation](RESEARCH_LOG.md#2026-12-05-qualify-failure-safe-fixtures-and-the-localized-diff-test).

The strict site originally resolved 7,594 internal and 607 external
links across 70 pages. The 417 Python files (419,536 lines) compiled
on all three supported Python series; strict typing covered 97
package modules. The complete original artifact rehearsal ran all
207 declared source-distribution modules and reproduced the wheel.
After the runtime replacement the exact wheel and sdist were rebuilt
with the same cryptographic digests; fresh installed-wheel smoke
passed on the three supported Python series. The original local raw
test and index caches were not retained. The restored offline mirror
verified 89 active locked version pairs and resolved both the complete
65-package development and 31-package build closures.

A fresh ordinary CPU replay using the verified eight-file SmolLM
revision `f208704b329bb362d3df06b0da251075b17ab7b0` returned the
same compatible-on-fixture-set decision from source and the rebuilt
wheel. The results JSON, HTML report and progress journal matched
byte for byte. The result JSON has SHA-256
`ce3199fc2c018d43e1cf84f75c37272f3040213386008d2144b98cb22a279302`.
This is evidence for that fixed checkpoint, fixture set and native
conversation format, not general model or GPU qualification.

[Commit](https://github.com/strmt7/model-protocol-lab/commit/5fd9bc7f0ca300a097a0c9143613024e6e5682f8) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47537167108) ·
[Windows attempt 1](https://github.com/strmt7/model-protocol-lab/actions/runs/47537167130/attempts/1) ·
[Windows attempt 2](https://github.com/strmt7/model-protocol-lab/actions/runs/47537167130/attempts/2) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47537167052)

### Development-tool closure and index-identity checkpoint

The `4ad19c3` development-tool closure and index-identity checkpoint
ran 10,739 unittest cases with 5 skips, covering
67,274 of 70,571 statements and branches. Pytest passed
10,735 cases with 10 skips and 73,645 passing
subtests. All ten hosted product jobs passed. Windows collected 10,115 cases and passed eight chunks on attempt 1.
The strict documentation site resolved 7,586
internal and 602 external links with
no broken internal target. All 207 declared source-distribution modules
ran and the wheel rebuilt exactly. The first artifact rehearsal stopped at a missing wheel in the external offline cache. All 29 active build-lock wheels were downloaded with required hashes and verified against the local mirror; four new wheel entries completed the cache. The exact unchanged artifact retry passed. The installed normal and interrupted
CPU precision and choice reports, journals and operation traces and
direct generation receipt match previous verified evidence.

The actual adopted code-search environment verified the complete lock,
installation reuse and current scoped main index of 123 files.
Two ordinary source searches recorded bounded results with the same
runtime identity and source digest. An additional search after the
byte-identical native-file deduplication passed with the same source
and runtime identity; both environments retained their exact package
versions. Deduplication preserved every path and byte in 26 frozen
audit snapshots and the generated native environments, recovering
1,086,589,825 logical duplicate bytes without retiring evidence. The
scientific package bytes did not change. The original CodeQL archive has zero open alerts; the
previous release policy rejected the Findings guard because DeepSource
is unconfigured. The native dependency advisory is separate.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/4ad19c3a83a2ae6cabacf784f5a04b7c25a1ad2a) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47528856884) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47528856914)

### Callable-contract and CLI declaration checkpoint

The `04d5b2a` callable-contract and CLI declaration checkpoint ran
10,729 unittest cases with 5 skips, covering
67,274 of 70,571 statements and branches. Pytest passed
10,725 cases with 10 skips and 73,634 passing
subtests. The original independent Pytest run reported one timeout in an existing one-second 5,000-token template-diff test. Three focused replays and the exact full rerun passed without a source change; the original failure is retained and its cause is not established. All ten hosted product jobs passed. Windows collected 10,105 cases and passed eight chunks on attempt 1.
The strict documentation site resolved 7,578
internal and 594 external links with
no broken internal target. All 207 declared source-distribution modules
ran and the wheel rebuilt exactly. The exact installed CPU normal and
interrupted precision/choice reports, journals and operation traces and
direct generation receipt match the previous verified checkpoint.

The original CodeQL archive recorded zero open alerts. The
non-publishing release-policy rehearsal rejected the Findings guard
because DeepSource is unconfigured; the separate native runtime
advisory blocker remains unresolved.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/04d5b2a506f9bc0721573302d8b38756e193c82c) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47521189163) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47521189202)

### Cache-interface and hash-lock checkpoint

The `f1d382d` cache-interface and hash-lock checkpoint ran
10,727 unittest cases with 5 skips and covered
67,266 of 70,563 statements and branches. Pytest passed
10,723 cases with 10 skips and 73,634 passing
subtests. All ten hosted product jobs passed. Windows collected 10,103 cases and passed eight
chunks on attempt 1.
Strict MkDocs resolved 7,567 internal
and 578 external links without a
broken internal target.

The exact installed wheel reproduced the current-runtime precision
and choice reports, journals, model-forward and operation traces
for both normal completion and first-scoring-forward interruption.
The direct generation receipt matches both cache policies and
batch/solo outputs. The source-distribution rehearsal ran all 207
declared modules and rebuilt the wheel exactly. The historical
template export retains its old runtime-bound hash; the new runtime
export changes only the recorded Transformers version.

The original CodeQL archive recorded zero open alerts. The
non-publishing release-policy rehearsal rejected only the Findings
guard under the policy on this commit; DeepSource remains
unconfigured. The separate native vLLM dependency constraint below
also requires owner resolution before a complete release.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/f1d382dcd5a7c7e4a0fee714cbb56b060ea1cac1) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47511459857) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47511459843) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47511460141)

### Dependency and callable-contract checkpoint

The `ee770de` dependency and callable-contract checkpoint ran 10,726
unittest cases with five skips and covered 67,246 of 70,543 statements
and branches. Pytest passed 10,722 cases with ten skips and 73,629
passing subtests. All three hosted Linux interpreters passed the exact
95% gate: Python 3.11 covered 67,247; Python 3.12 and 3.13 covered
67,246 of the same total. Hosted CodeQL, Scorecard, Docs, Zizmor and
secret scanning passed. Strict MkDocs resolved 7,557 internal and
567 external links without a broken internal link.

The first Windows attempt collected 10,102 tests and passed seven of
eight chunks. Its retained archive (artifact 15925244567) verified
SHA-256
`dce396b095367ba5b83e3770baed95f63e7fb2b99993a492d8fe5df88dd79ffb`.
The remaining test conflated cache availability with the sink's
budget refusal; the actual first-attempt cache cell is not in the
archive. The exact second attempt passed all eight chunks on
the same collection; the first artifact remains retained.

The isolated source distribution ran 207 declared modules, rebuilt
the exact wheel, verified its artifact manifest and SBOM, and replayed
the installed report controls on three Python versions. The real CPU
choice replay preserved the preceding optimized operation counts,
scientific report, progress journal and first-forward cancellation.
The dependency and callable-contract pass preserved all 1,040 public
docstrings and 729 explicit parameter sections with zero declaration
issues. The original CodeQL archive verified zero alerts. DeepSource
remained unconfigured.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/ee770de100d3382b510d11e05bf099f371ed6d49) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47502910237) ·
[Windows attempts](https://github.com/strmt7/model-protocol-lab/actions/runs/47502910235) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47502910202)

### Choice and readiness checkpoint

The `5c8c910` choice and readiness checkpoint ran 10,724 unittest cases
with five skips and covered 67,246 of 70,543 statements and branches.
Pytest passed 10,720 cases with ten skips. All ten hosted product jobs
passed, including Linux on three Python versions and Windows with
10,100 collected cases and eight successful chunks. Strict MkDocs
resolved 7,546 internal links. Zizmor's push path filter did not trigger
because the workflow files were unchanged; the pinned local lint,
including an all-severity check without ignore directives, passed.

The isolated source distribution ran all 207 declared modules, rebuilt
the exact wheel, and left the opt-in private failure-log directory empty
with mode 0700. Installed smoke and replay controls passed on Python
3.11.18, 3.12.14, and 3.13.18. The installed CPU choice replay removed
24 prompt encode calls and 24 prompt decode calls (174 total codec
calls became 126). The six generation requests, 24 scoring inputs,
scientific reports and progress journals matched. A first-forward stop
started no later backend callbacks and preserved the same interrupted
report and journal.

Windows reported AVX512 dispatch, AVX512 BF16, AVX2, and an available
oneDNN backend. The preceding exact native test also passed on an AVX2
host without the AVX512 BF16 flag. The complete release-policy rehearsal
failed only on the Findings guard: CodeQL reported zero open alerts,
but DeepSource remained unconfigured.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/5c8c91019d8d3241439e860f83d8d6329da7f49c) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47496533869) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47496533902) ·
[Findings guard](https://github.com/strmt7/model-protocol-lab/actions/runs/47496533827)

### Scoring allocation checkpoint

The `5a1cb28` scoring allocation checkpoint ran 10,722 unittest cases
with five skips and covered 67,217 of 70,514 statements and branches.
Pytest passed 10,718 cases with ten skips. Linux passed all three
versions. Windows collected 10,099 cases and passed all eight chunks.
Strict MkDocs resolved 7,542 internal links. Zizmor passed its workflow
security lint.

The exact installed source distribution executed 207 test modules and
rebuilt its wheel byte for byte. The first two local artifact attempts
failed. The retry identified a disk shortage during the sdist install.
After consolidating byte-identical native libraries in the local tooling
environments, the isolated rehearsal passed. The previous attempts
remain recorded with their failure stages.

The wheel reproduced the 35 exact score controls and the conversion
allocation reduction, while 1,980 strided rounding-boundary controls
matched on the staged source. The installed SmolLM precision and choice
panels retained the same model inputs, likelihoods, reports and journals.
On the Windows test host, PyTorch reported AVX2, no AVX-512 BF16 or AMX
BF16, and an available oneDNN backend. The native bfloat16 generation
test passed on that host.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/5a1cb2875abedbbd01fddc645c6f9da3d64fd23e) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47463944516) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47463944738) ·
[Zizmor](https://github.com/strmt7/model-protocol-lab/actions/runs/47463944560)

### Likelihood-report checkpoint

The `be986e2` likelihood-report checkpoint ran 10,721 unittest cases
with five skips and covered 67,216 of 70,513 statements and branches.
Pytest passed 10,717 cases with ten skips. Strict MkDocs resolved 7,535
internal links. The isolated 207-module source-distribution test rebuilt
the exact wheel byte for byte.

The ordinary installed SmolLM replay matched eight generation requests,
five scoring forwards, both reports and the progress journal. A stop
during alignment prevented the next scoring forward. A stop during the
last forward kept two completed candidate rows and marked the diagnostic
cancelled. With extreme finite logits, the older wheel exited with a JSON
error. The corrected wheel recorded five unavailable likelihoods and
completed both reports and the journal with the same primary result.

Windows attempt 1 collected 10,099 cases and passed seven of eight
chunks. The fourth stopped with `STATUS_ILLEGAL_INSTRUCTION` during
the existing GPT-2 bfloat16 generation test. The same commit's second
Windows attempt passed all eight chunks with 10,099 collected cases.
Its first-attempt archive preserves the fatal trace.
The native job now records PyTorch CPU capabilities before the tests
so a future failure can be compared with its runner's feature flags.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/be986e29765eeb493d79883cfcd2e40f08135367) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47456597144) ·
[Windows attempts](https://github.com/strmt7/model-protocol-lab/actions/runs/47456597062) ·
[Original Windows failure](https://github.com/strmt7/model-protocol-lab/actions/runs/47456597062/attempts/1) ·
[PyTorch CPU capabilities](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.get_capabilities.html)

### Teacher-forced cancellation checkpoint

The `5fb052b` teacher-forced cancellation checkpoint ran 10,718 unittest
cases with five skips and covered 67,201 of 70,492 statements and
branches. Pytest passed 10,714 cases with ten skips. Linux passed the
three-version matrix. Windows completed eight chunks with 10,097 cases
collected. Strict MkDocs resolved 7,528 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The pinned SmolLM precision replay
matched 14 generation requests, ten scoring forwards, reports and journal
bytes. Signals during decode and scoring prevented four and three later
forwards, respectively. The expected diagnostic-work counters matched the
observed calls and the primary evidence remained intact.
The choice replay matched six generation requests, 24 scoring forwards,
both reports and the journal. A stop during scoring prevented three later
forwards and preserved the primary result.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/5fb052be3219839c0a88250c8b7cf3ebecaec3c8) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47447547733) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47447547746)

### Assistant-prefill checkpoint

The `533834a` assistant-prefill checkpoint ran 10,716 unittest cases
with five skips and covered 67,105 of 70,360 statements and branches.
Pytest passed 10,712 cases with 10 skips. The Linux coverage matrix
passed, and Windows completed all eight chunks with 10,096 cases
collected. Strict MkDocs resolved 7,524 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The ordinary SmolLM replay
matched eight primary and 18 prefill requests, reports and journal
bytes. Signal controls during prefix encoding and generation kept
the primary evidence. The encode stop skipped the round-trip decode.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/533834ae31e34615627cffcc41b0ca515a7d9fa7) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47436042607) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47436042520)

### Advisory boundary checkpoint

The `78db39f` advisory boundary checkpoint ran 10,713 unittest cases
with five skips and covered 67,070 of 70,322 statements and branches.
Pytest passed 10,709 cases with 10 skips. The hosted Linux matrix
passed the exact coverage gate. Windows completed all eight chunks
with 10,093 cases collected. Strict MkDocs resolved 7,520 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. All three installed Python versions
matched 1,024 ordinary evaluator cases. The pinned SmolLM replay matched
eight generation requests, 16 advisory decodes, reports and journal
bytes. A real stop during either advisory decode kept the completed
score and exact token boundary. A stop during the first decode skipped
the next one. The interrupted journal chains and report seals verified.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/78db39f6db80077759063566cea67944522dc395) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47423163149) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47423162929)

### Batch cancellation checkpoint

The `a994904` batch cancellation checkpoint ran 10,712 unittest cases
with five skips and covered 67,068 of 70,318 statements and branches.
Pytest passed 10,708 cases with 10 skips. The hosted Linux matrix
passed the exact coverage gate. Windows completed all eight chunks
with 10,092 cases collected. Strict MkDocs resolved 7,522 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The ordinary SmolLM CPU replay
matched 10 solo requests, one batch request, JSON, HTML, and the
progress journal. A real stop during the first optional tokenization
skipped the second. A stop as the batch returned discarded its
verdict. Both signal controls retained the core results and journals.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/a994904a59163c801d1641aee031076e4b94f5b7) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47409745150) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47409745064)

### Cache-validation checkpoint

The `c4db250` cache-validation checkpoint ran 10,710 unittest cases
with five skips and covered 67,036 of 70,279 statements and branches.
Pytest passed 10,706 cases with 10 skips. The hosted Linux matrix
passed the exact coverage gate. Windows completed all eight chunks
with 10,090 cases collected. Strict MkDocs resolved 7,518 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The shared stage and reader
validator preserved 11,990 control pairs. Three out-of-range stage
controls returned `stage_invalid`. The paired SmolLM CPU replay
matched eight requests, results JSON, HTML, and the progress journal.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/c4db250c26cbb229bd3f007fdd8bc7ca660d75af) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47379566324) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47379566261)

### Prefix-cache traversal checkpoint

The `94de611` prefix-cache checkpoint ran 10,710 unittest cases with
five skips and covered 67,191 of 70,440 statements and branches.
Pytest passed 10,706 cases with 10 skips. The hosted Linux matrix
passed the exact coverage gate. Windows completed all eight chunks with
10,090 cases collected. Strict MkDocs resolved 7,514 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The installed wheel matched all
4,340 cache controls across Python 3.11–3.13. The paired SmolLM CPU
replay matched all eight requests, profiles across three formats,
results JSON, HTML, and the progress journal.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/94de611a0b541edc797c61e0ccfa1bb706fe6116) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47364547599) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47364547685)

### Structured grading checkpoint

The `293e0fa` structured grading checkpoint ran 10,710 unittest cases
with five skips and covered 67,197 of 70,446 statements and branches.
Pytest passed 10,706 cases with 10 skips. The hosted Linux matrix
passed the exact coverage gate. Windows completed all eight chunks with
10,090 cases collected. Strict MkDocs resolved 7,510 internal links.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The installed wheel matched the
pinned tokenizer matrix and the 22-request SmolLM CPU replay,
including results JSON, HTML, and the progress journal.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/293e0fab1c103a45008eacd126d8819b0694a9) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47350306467) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47350306536)

### Fixture-contract checkpoint

The `e3f5234` fixture-contract checkpoint ran 10,710 unittest cases
with five skips and covered 67,191 of 70,440 statements and branches.
Pytest passed 10,706 cases with 10 skips. The hosted Linux matrix
matched the exact coverage gate. Windows completed all eight chunks
with 10,090 cases collected. Strict MkDocs resolved 7,506 internal
links across 70 pages.

The source distribution passed its 207-module installed scope and
reproduced the wheel byte for byte. The installed wheel matched all
2,124 fixture and template pairs with the pinned SmolLM tokenizer.
The paired CPU CLI replay matched all 22 requests, 1,308 generated IDs,
results JSON, HTML, and the progress journal.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/e3f523405729495391ff00c7a277c9419b0694a9) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47337744716) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47337744629)

### Serving journal checkpoint

The `1a61e1e` serving journal checkpoint ran 10,710 unittest cases with
five skips on the local candidate and on all three hosted Linux Python
versions. Local coverage reached 67,190 of 70,439 statements and branches,
or 95.39%. Pytest passed 10,706 cases with 10 skips. Windows passed all
eight chunks with 10,090 cases collected. Strict MkDocs resolved 7,502
internal links across 70 pages.

The installed wheel recovered the planned row from a real llama.cpp
CPU command terminated after syncing its header. The previous wheel
rejected that artifact. Normal completion produced identical bytes across
both wheels. The isolated 207-module source distribution scope passed and
the wheel rebuilt byte for byte. The results loader also completed
20,000 bounded fuzz inputs with each of an empty and a tracked sample corpus.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/1a61e1ed4eff890eadcfe380df14008ae4ab880c) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47320692772) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47320692823) ·
[Cross-platform smoke](https://github.com/strmt7/model-protocol-lab/actions/runs/47320692765)

### Tokenizer and callable-reference checkpoint

The `d3f72f5` tokenizer and callable-reference checkpoint ran 10,709
local unittest cases with five skips. It covered 67,190 of 70,440
statements and branches, or 95.39%. All three hosted Linux Python
versions ran 10,709 cases, and Windows passed all eight chunks with
10,089 cases collected. Strict MkDocs resolved 7,498 local links
across 70 pages.

The source distribution ran its 207-module scope from the isolated
installed package and rebuilt the same wheel byte for byte. The
installed wheel reproduced 16 template conformance rows, 256 marker
controls, and 15,264 filler-order comparisons. Six CPU probe replays
reproduced 97 records with matching calls and token traces. The
likelihood report pair passed all 14 bundle checks.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/d3f72f5987ca142e6c74857222555752f61e164c) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47300882808) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47300882790) ·
[Cross-platform smoke](https://github.com/strmt7/model-protocol-lab/actions/runs/47300882719)

### Measurement and reference checkpoint

The `0727774` measurement and reference checkpoint passed 10,707
local unittest executions with five skips and 95.39% coverage.
The strict site resolved 7,490 local links across 70 pages.
The installed wheel reproduced the 5,721-section comparison replay and
the six recorded likelihood observations. Its real report bundle passed
all 14 checks. Chromium opened the identical report at three viewport
widths. Its keyboard navigation and native fixture disclosures also
passed with JavaScript disabled. The source distribution passed its
declared scope.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/0727774b2c8b949af01288fff1beadc4ef34c025)

### MCP transport checkpoint

The `5cd2fc5` MCP transport checkpoint ran 10,702 local unittest
cases with five skips and 95.44% coverage. Its installed
wheel reproduced the legacy and request-scoped wire controls,
queued-cancellation behavior, the abandoned-registration cleanup, and
unread-output shutdown on Python 3.11, 3.12, and 3.13.
All ten hosted product jobs passed. The Windows base layer collected
10,082 cases and completed all eight chunks with the path-alias correction.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/5cd2fc58b1dee7c9d41be172962cfb4ca1b2ce8d) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47253891825) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47253891820) ·
[Cross-platform smoke](https://github.com/strmt7/model-protocol-lab/actions/runs/47253891874)

### Installed package and pre-flight checkpoint

The `fb041ba` installation and pre-flight checkpoint passed 10,697
local unittest executions with five skips and 95.47% coverage. All
416 Python files compiled on Python 3.11, 3.12, and 3.13. The
strict documentation build checked 7,458 local links across 70 pages.

The source distribution ran its 207-module declared scope after an
isolated interpreter confirmed that the import came from the installed
package. The installed wheel reproduced 118 tokenizer matrix rows and
the full template probe. The fixture, template, CPU cache, queued close,
and report-pair controls also passed from the installed package.
The hosted Windows run collected 10,077 tests. Its final chunk exposed
a path-spelling assertion in the archive-scope test. The source runner
used the expanded path for the same temporary directory, and the test
now checks directory identity.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/fb041ba40ff71396178b9da323c3ac84d2341a1e) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47243486358) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47243486369) ·
[Cross-OS smoke](https://github.com/strmt7/model-protocol-lab/actions/runs/47243486376)

### Diagnostic attribution checkpoint

The `8303cce` diagnostic attribution checkpoint passed 10,694 local
unittest executions with five skips and 95.47% combined statement and
branch coverage. Its strict site resolved 7,445 local links across 70
pages. All 415 Python files compiled on the three supported Python
versions, and all 112 public CLI options matched the usage guide and
changelog.

The source distribution passed the 207-module declared scope and rebuilt
the identical wheel. The installed package reproduced both pinned CPU
cache controls, the queued-shutdown control, and the two diagnostic
report pairs with 14 passed bundle checks each. Ubuntu, macOS, and Windows
wheel smoke passed on GitHub.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/8303cceb8b4adaf20b2e6e4b23c99c89199f9506) ·
[Linux CI](https://github.com/strmt7/model-protocol-lab/actions/runs/47236350347) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47236350601) ·
[Cross-OS smoke](https://github.com/strmt7/model-protocol-lab/actions/runs/47236350701)

### Backend lifecycle checkpoint

The `763bb96` backend lifecycle checkpoint passed 10,689 local
unittest executions with 5 skips and 95.47% coverage. The
strict site resolved 7,428 local links across 70 pages. The
isolated source distribution passed 7,599 tests with 9 skips
in its declared scope and rebuilt the same wheel. From the installed wheel,
both supported Transformers
versions reproduced the CPU cache evidence. The installed adapter refused
all six queued operations after shutdown and completed already admitted
work. The MCP self-test passed from the wheel. All ten hosted product jobs
passed. Linux ran 10,689 tests for each Python version and Windows covered
10,069 collected tests across eight chunks.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/763bb9603bc27421cf5275f78a00d7b7c9fb17c6) ·
[Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47218594436) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47218594406) ·
[Docs](https://github.com/strmt7/model-protocol-lab/actions/runs/47218594704)

### CPU request cache checkpoint

The December 3 `0e31210` cache checkpoint passed 10,687 local tests
with five skips and 95.47% coverage. The exact tree passed the four
uncached controls, the two cached Transformers pins, and the cached
report-pair bundle checks. The extracted source distribution passed its
207-module test scope and rebuilt the same wheel. The installed wheel
reproduced the source result bytes on both Transformers pins, with
24 matched raw token streams and all 14 bundle checks per pin. All 112
live long options appear in usage and the changelog. Hosted Linux ran
10,687 tests on each supported Python version. Windows passed eight
chunks covering 10,067 collected tests. Documentation and cross-platform
smoke checks passed.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/0e312100935048d5aab8d6e28675c75268712fe9) ·
[Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47203036577) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47203036545)

### Fixture and template checkpoint

The December 3 `5c5219f` fixture checkpoint passed the exact local
gate with 10,685 tests, five skips, and 95.47% coverage. The common local
reader preserved the example fixture and audit sidecar bytes and the
133 loader outcomes at four seeds. The strict site resolved 7,415
local links across 70 pages. The extracted source distribution ran
its 207-module scope and rebuilt the same wheel. The installed wheel
passed all 133 loader cases and reproduced seven template byte and
token-ID pairs. The Linux, Windows, documentation, and cross-platform
smoke jobs passed.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/5c5219fe46677a13420e5b5800880ee26fbb561e) ·
[Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47188034109) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47188034035)

### CPU phase-cap checkpoint

The December 3 `045e09d` checkpoint completed 10,684 tests with 5 skips
and 95.47% coverage locally and on the Python 3.11–3.13 Linux matrix.
Windows passed all 8 chunks across 279 modules and 10,064 collected tests.
The sdist passed its 207-module selection and rebuilt the same wheel. The
installed wheel reproduced all four SmolLM cap cases and the GPT-2
batch, scoring, and token-healing controls. The real report bundle
passed all 14 verification checks.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/045e09dabf0eefd7a19388b1baf188a4c3f2b649) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47138952400) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47138952153)

### Forward accounting checkpoint

The December 3 `dc91d95` checkpoint passed 10,682 tests with five skips
and 95.49% exact coverage locally and on Python 3.11–3.13 in Linux CI.
Native Windows passed all eight execution chunks across 279 modules
and 10,062 collected tests. The sdist passed its 207-module selection
and rebuilt an identical wheel. The rebuilt wheel reproduced the CPU
forward receipts and passed all 14 bundle checks.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/dc91d95065ed45bcfabb153fc90662e733de6908) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47114431870) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47114431851)

### Callable documentation checkpoint

The December 3 `006bf6a` documentation tree passed the exact local gate
with 10,684 tests, five skips, and 95.47% coverage. Its source distribution
passed the 207-module selection and rebuilt the same wheel. The installed
checks reproduced seven template byte and token-ID pairs. The rendered
documentation resolved all 7,397 local links across 70 pages.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/006bf6a3030ca4fedbe953ceb69a1160556450b5) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47154630296) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47154629960)

### Few-shot and hierarchy checkpoint

The December 3 `bec3b90` checkpoint passed 10,680 tests with five skips
and 95.49% exact coverage locally and on Python 3.11–3.13 in Linux CI.
Native Windows passed all eight execution chunks across 279 modules and
10,060 collected tests. The sdist passed its full 207-module selection
and rebuilt an identical wheel. The rebuilt wheel reproduced the
few-shot and hierarchy CPU controls. Its real few-shot bundle passed
all 14 checks. [Commit](https://github.com/strmt7/model-protocol-lab/commit/bec3b903a103222181eaf52b003290ec73fe94b5) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47092217624) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47092217711)

### Ablation checkpoint

The December 3 `bef5a36` checkpoint passed the local exact gate and all
three Linux CI versions. Each ran 10,679 tests with five skips at
95.49% combined statement and branch coverage. Native Windows passed
all eight chunks after collecting 10,059 tests across 279 modules.
The cross-OS wheel smoke and documentation workflows passed. The
extracted sdist passed 207 selected modules and rebuilt the same wheel
byte for byte. [Commit](https://github.com/strmt7/model-protocol-lab/commit/bef5a36135678c2e522110f01b71ad24b07c0287) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47070343714) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47070343710)

### Cancellation and artifact checkpoint

The December 2 `87e5931` checkpoint passed the local exact gate and all
three Linux CI versions. Each ran 10,678 tests with five skips at
95.49% combined statement and branch coverage. Native Windows passed
all eight chunks after collecting 10,058 tests across 279 modules.
The cross-OS wheel smoke and documentation workflows passed. The
extracted sdist passed 207 selected modules and rebuilt the same wheel
byte for byte. The installed real CPU report passed all 14 bundle
checks. [Commit](https://github.com/strmt7/model-protocol-lab/commit/87e5931309b1248ac5347267e82dbdd10fc1cb55) · [Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/46875948999) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/46875949005)

### Sweep and report checkpoint

The December 2 `9466c8a` checkpoint passed the local exact gate with
10,670 tests and five skips. It covered 67,164 of 70,358 statement and
branch points (95.46%). Ruff, strict mypy and the strict documentation
build passed. The pinned Transformers 4.57.1 and 5.22.1 tokenizers
both reproduced seven prompt byte and token-ID pairs. The new report's
sortable columns and contents navigation were checked in Chromium at
320, 390 and 1,280 pixels. The extracted sdist passed all 207 selected
test modules and rebuilt an identical wheel. Installed smoke passed
on Python 3.11.18, 3.12.14 and 3.13.18. The installed template contract
matched its recorded digest and the report-pair bundle verified. [Commit](https://github.com/strmt7/model-protocol-lab/commit/9466c8adad86fd1deeedc7e9cc90d15b14fde86c)

### Prior verified checkpoint

The December 2 candidate at `ce62600` passed the following checks.

| Check | Result |
| --- | --- |
| Full Linux workflow | Python 3.11, 3.12 and 3.13 each ran 10,669 tests with five skips. Combined statement and branch coverage was 67,142 of 70,337 for 3.11 and 67,141 of 70,337 for 3.12 and 3.13. [CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46824703549) |
| Native Windows 3.12 | The base layer collected 10,049 tests in 279 modules and passed all eight execution chunks. This verifies the temporary path correction. [Windows portable](https://github.com/strmt7/model-protocol-lab/actions/runs/46824703572) |
| Local exact-source rehearsal | Pytest passed 10,670 with five skips. Unittest ran 10,675 with four skips and covered 67,141 of 70,337 points. All 207 selected sdist modules passed. The rebuilt wheel matched byte for byte. |
| Installed wheel | Smoke passed on Python 3.11, 3.12 and 3.13. The Transformers contract reproduced seven prompt byte and token-ID pairs on the pinned SmolLM tokenizer. The report-pair ZIP matched manual staging byte for byte. [CPU template evidence](evidence/2026-12-02-template-export.json) |

The non-publishing release rehearsal passed its tests and coverage gate.
Its receipt rejects the candidate on the Findings guard result.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/ce62600db9f3b0cb8badc9df25345ca16f68518c) · [Readiness receipt](https://github.com/strmt7/model-protocol-lab/actions/runs/46829381736/artifacts/15580839181)

The same wheel matched all seven prompt byte and input-ID pairs with
Transformers 4.57.1, the declared minimum. The Linux Python 3.12.14
check used tokenizers 0.22.1, Jinja2 3.1.6 and huggingface-hub 0.36.0.
It also refused the contract generated under Transformers 5.22.1,
as the artifact requires its recorded runtime versions.
A separate `AutoTokenizer.from_pretrained` readback matched the same
seven cases in both Transformers versions using their respective
contracts and the full pinned SmolLM tokenizer metadata.

## Report navigation checks

The sample report has sortable column buttons. Tab reaches them and
Enter and Space change the sort and update the column's direction.
The contents panel scrolls with the page so keyboard and pointer
navigation leave headings visible. The table remains readable with
scripting disabled. [Report usage](USAGE.md#6-read-the-outputs)

## Completed engineering checkpoints

| Checkpoint | Changes | Exact evidence |
| --- | --- | --- |
| [97b3c35](https://github.com/strmt7/model-protocol-lab/commit/97b3c35af67ef565e9f8fa76b9742c3484898f6d) | Shared source fingerprint, reproducible epoch binding, legacy manifest support, and authenticated CodeQL observations. | Pre-push and hosted Linux ran 10,629 tests with five skips at 95.55% combined coverage. Windows collected 10,009 base cases across all eight chunks. [CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46715552367) · [Readiness receipt](https://github.com/strmt7/model-protocol-lab/actions/runs/46722352640/artifacts/15531572660) |
| [54f666b](https://github.com/strmt7/model-protocol-lab/commit/54f666ba8677ee1db3fb347cd7014916a0fb4ffe) | Render-worker pipe and process ownership, combined send-and-reply deadlines, portable closed stdout, and native stop guidance. | Pre-push and hosted Linux ran 10,639 tests with five skips. Pre-push covered 66,857 of 70,007 points. Windows collected 10,019 cases in 278 modules and passed eight chunks. [CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46730140890) · [Readiness receipt](https://github.com/strmt7/model-protocol-lab/actions/runs/46737128217/artifacts/15537713608) |
| [3c2bf4e](https://github.com/strmt7/model-protocol-lab/commit/3c2bf4e6e6339c7ecce0ed4d2f4b1566f3140364) | Exact job and artifact identity, report admission, retained-ID dispatch budgets, cancellation, ablation reuse, and governance text later adjudicated fabricated and removed (corrected in cycle 287). | The corrected pre-push suite ran 10,662 tests with five skips and covered 66,937 of 70,091 points. Its controls include 420 focused and 36 integration recovery tests. |

The local 54f666b rehearsal passed static, suite, docs, artifacts, and
platforms. Pytest passed 10,640 with five skips. Unittest ran 10,645
with four skips and the same exact coverage. The audit found zero
advisories across 243 distinct pinned package versions. All 206
selected modules executed from the sdist. The same wheel passed
isolated smoke and closed-pipe checks on Python 3.11–3.13.
[Rehearsal record](STABLE_RELEASE_LEDGER.md#4-program-state)

The local artifact lane at 3c2bf4e rebuilt the same wheel and sdist,
passed Twine and installed smoke, executed 206 selected test modules
from the extracted sdist, rebuilt the wheel byte for byte, and verified
the manifest and SBOM. The hosted Fuzz job completed 20,000 inputs.
The original CodeQL observation recorded zero open alerts for processed
analysis 2292240521 and failed validation after a one-byte test change.
[Hosted fuzz](https://github.com/strmt7/model-protocol-lab/actions/runs/46761258631) · [CodeQL observation](https://github.com/strmt7/model-protocol-lab/actions/runs/46761142567/artifacts/15546453353)

The native Windows 3.12 job for 3c2bf4e passed seven execution chunks.
Its eighth chunk failed one test assertion after the smoke tool resolved
a Windows short-name temporary path. The smoke test compared that path
with the original spelling. The correction compares the resolved parent
and keeps the checks for two fresh scratch directories, receipt binding,
and cleanup. The next exact native run verifies the correction.
[Windows job](https://github.com/strmt7/model-protocol-lab/actions/runs/46761142540/job/143049740718) · [Original Windows logs](https://github.com/strmt7/model-protocol-lab/actions/runs/46761142540/artifacts/15549522263)

## Remaining hardware and owner qualification

1. Preserve the Windows attempts as distinct observations. The
   portable workflow now isolates the existing FP32 fingerprint and
   BF16 generation tests in separate Python processes. Each child
   retains its output, exact numeric exit status and digest. The
   capability observation and both passing controls are required
   for the native step to pass; the separate full base layer still
   runs after a terminal native failure. Check the attempt-scoped
   artifact and exact commit before comparing machines. On a Windows
   host that actually advertises AVX512 BF16 and AMX BF16, use the
   same hash-pinned environment and isolated controls. See the
   [Windows precision receipt contract](STABILITY_CONTRACT.md#windows-native-precision-evidence).
   Do not infer an instruction-level cause from feature flags alone.
2. If the same native failure recurs, isolate the responsible native
   component with a minimal benign inference case and consult its
   upstream support guidance before choosing a compatible dependency
   or runtime dispatch mitigation. Re-run the complete Windows base
   layer on the affected capability class before claiming it qualified.
3. Restore the owner's GPU, record model and runtime versions, device
   and dtype, and execute the existing bounded ordinary CPU/GPU
   parity, cancellation and artifact checks. Do not promote
   simulated or CPU-only results to GPU claims.
4. Obtain an actual DeepSource inventory bound to the release
   candidate and satisfy the Findings guard. Resolve the native CPU
   dependency advisory with supported constraints or explicitly
   withhold that optional route. Rebuild and rehearse the exact final
   release artifact, then leave the publication decision to the owner.

## Architecture review and implementation steps

The December 2 structural review examined all 574 tracked paths in
`9466c8a`, Git tree `0902777f2dc417b73ac96b70265e24c90e18557c`. It
counted 522,890 physical text lines. All 415 Python files and 404,166
physical Python lines passed token classification and compilation on
CPython 3.11.18, 3.12.14 and 3.13.18. The product package contains 96
Python modules, 128,279 physical lines and 2,742 function definitions
including methods and nested functions. YAML and shell syntax, HTML
tokenization and the embedded JavaScript were checked separately.
The behavioral results below come from targeted execution controls.

The unconditional package import graph had 179 edges and no cycles.
It counts direct module-body imports. Deferred imports and backend
selection are resolved by the command that needs them. On this tree,
the CLI's main function spanned 1,777 lines with 151 control-flow
nodes including nested functions. Its parser declared 99 distinct
long options. The cancellation controls identified a concrete issue
in the hand-off from the core evaluator to optional measurements.
[Component responsibilities](explanation/architecture.md)

| Control | Before | Verified result |
| --- | --- | --- |
| Stop after a completed core run | Fixture perturbation dispatched two extra generations, position 24, whitespace 16, structured output nine, synthetic history four, few-shot three, prompt-only tool syntax nine and token healing two. | All ten checked optional paths dispatch zero extra calls and report `available: false` with `detail: cancelled`. The completed core decision remains and the command exits 130. |
| Stop during the first optional generation | The eight unwired stages received a different event. Template robustness and field ablation received the owner event and still marked incomplete sections as available. | Every checked path receives the owner event for its one in-flight request. It dispatches zero later generations and keeps the completed core evidence. |
| Stop during the instruction-hierarchy probe | The scripted control dispatched all 16 optional generations after either a stop at core completion or a stop during the first optional call. | A stop at core completion dispatches zero optional generations. A stop during the first optional request reaches that request and prevents the remaining 15. The initial result remains usable. |
| Stop during batch invariance | The probe continued tokenizing fixtures, and the stage could publish a result after a stop during solo or batched generation. | The probe skips later encodes and requests. A stop during the capability lookup, final solo request or batch call records `cancelled` and discards the interrupted outcome. |
| Stop during the core boundary text comparison | The evaluator decoded the retained output after a stop during boundary decoding and recorded a diagnostic result. | Either interrupted decode leaves the diagnostic unmeasured. The core answer, token boundary, and score remain recorded. |
| Stop during assistant prefill | The direct stage could tokenize after the event, and the CLI reported a generic unavailable detail. | The stage skips later preparation and requests. Completed candidate cells remain recorded, and the interrupted panel yields a cancelled comparison. |
| Stop during teacher-forced diagnostics | Choice preparation and precision scoring submitted callbacks after the event. A stop during the final alternate candidate could still yield a precision comparison. | Shared scoring, choice and precision checks stop later callbacks. The comparison is withheld and the primary decision remains. |
| Extreme values in teacher-forced reports | Finite logits saturated eight precision scores and eight expected-answer scores. Strict JSON writing failed in both controls. | Precision keeps its paired outcomes with an absent arm likelihood. Expected-answer scores record a fixed unavailable reason and abstain from aggregation. |
| Stop during the expected-answer diagnostic | A stop during alignment started five more callbacks. A stop during the last forward could publish an available diagnostic. | The recorded event stops later tokenizer and forward calls. Completed candidates stay visible and the active candidate is left out. |
| Stop during a synchronous serving request | The CPU adapter issued a second detokenization control after the main call set the event. | The pending observation raises `ExecutionCancelled`. A stop during either call leaves the row unmeasured. Completed calls retain their prior evidence shape. |
| Stop through the serving stage | The stage dropped its event before calling the adapter. Standalone and cache wrote an interrupted second row. Fidelity buffered and then lost its first complete row. | In all three controls the first row is recorded, the second leaves no row, and its auxiliary request never starts. |
| Serving resource limits | Fidelity dispatched all four requests even when the sink declined the first record. The cell quota applied only to standalone work. | Fidelity stopped at one request with either the byte rejection or a one-cell quota. A standalone and cache control stopped at two cells overall. |
| Two simultaneous CPU adapter probes | Both callers constructed an engine and received different identity objects with the same configuration fingerprint. | One engine is constructed. Both callers receive the same identity after capabilities are ready. An unsuccessful attempt releases initialization for a later retry. |

All ten ordinary CLI controls retained their call counts and identical
results JSON, HTML and journal bytes. An actual `SIGTERM` just after
the core on pinned SmolLM CPU removed both optional perturbation calls.
The four preceding requests and returned IDs matched exactly, as did
the recovery journal. Both commands reported a compatible core decision
and exited 130. [CPU setup and fixtures](REAL_CHECKPOINT_VALIDATION.md#reproduce-the-multi-turn-comparison)

A December 3 test sent `SIGTERM` when the first hierarchy generation
entered a real forward pass on the same checkpoint. The `bef5a36`
wheel completed all 16 optional generations. The updated command
cancelled the first optional generation and started no others. Both
commands exited 130 and produced the same four core requests, output
IDs, and journal bytes. An uninterrupted scripted comparison produced
byte-identical reports and journals.

The generated research page exposed 77 second-level headings before
two historical tag examples were marked as literal code. Parsing the
corrected page exposed 271 and resolved the link to the December review.
[Research page](RESEARCH_LOG.md#2026-12-02-comparison-refresh)

### Scoring memory and tokenizer work

The installed choice control decoded each of six distinct prompts five
times. On a 520-by-49,152 float32 CPU tensor, the scorer's float64
conversion decreased from 204,472,320 bytes to 3,145,728 bytes. All 35
exact score and refusal controls matched, and 1,980 additional strided
controls agreed around float32 rounding boundaries. The allocation
measurement covers the conversion for one CPU input shape.

1. Repeat the scoring controls on the exact staged source and installed
   wheel. Review causal target rows, full-tensor finiteness validation,
   and exact score bits together. Retain the refusal checks for non-finite
   values outside the target span and the comparison of contiguous and
   strided tensors across the four tested dtypes.
2. Keep prompt reuse inside one candidate-fixture scope on the built-in
   local backend. Check readiness under its request lock at every reuse.
   Verify that target and joint encodings, scoring inputs and outcomes
   match the ordinary run. The six-prompt CPU control reduced 174 codec
   calls to 126 with all 24 scoring forwards preserved.
3. Compare callback counts, submitted scoring positions, result reports
   and journals from both installed CPU wheels. Record the measured
   allocation and callback counts separately from process memory and
   checkpoint forward work.

### Implementation sequence

1. Keep the signal event owned by the run command. Pass it through the
   stage to the existing evaluator. Check it before stage dispatch and
   before attaching a summary. Keep an interrupted optional section
   distinct from the completed core decision.
2. Move the perturbation and healing measurements out of the main
   command's inline flow. Preserve option validation, candidate order,
   budgets, seeds and formatting inputs. Continue extracting bounded
   stage orchestration when a behavioral control can protect it.
3. Serialize initialization per offline CPU backend. Build the identity
   and capabilities before publishing them. Apply the same event at the
   primary and auxiliary synchronous engine boundaries. Leave the
   current observation unmeasured if cancellation occurs during a request.
   Stream completed fidelity rows to the sink before dispatching the
   next arm and share the remaining cell quota across all serving modes.
4. Exercise cancellation before optional dispatch and inside the first
   model request. Compare ordinary completion against the prior source
   using call counts, results JSON, the HTML report and the journal.
   Run wheel and sdist verification on the exact Git tree.
5. Keep JSON projection, HTML presentation, bundle verification and
   measurement scoring independently testable. Retain the report
   readers and arithmetic controls where they corroborate the producer.
6. Use `--measure-forward-work` to count submitted and returned forward
   positions for the primary CPU backend. Preserve separate phase counts
   and include batch padding. Cross-check the metrics with a forward
   hook and keep journal reuse outside the current invocation's work.
   The search, held-out, and diagnostic caps now reserve each request
   under the primary CPU backend's lock. Preserve that boundary when
   extending budget coverage to auxiliary checkpoints or other runtimes.
7. Use a matched checkpoint, candidate set and fixture split to compare
   selection, abstention and cost. Extend the candidate set after the
   native and small-correction baselines reproduce from the installed
   package. [December 2 research](RESEARCH_LOG.md#2026-12-02-comparison-refresh)

### Documentation and callable contracts

The December 3 callable inventory parsed 96 package modules and 2,765
function and method definitions at `045e09d`. It found 1,037 public-named
callables, including 14 methods with no docstring in the serving layer.
The inventory flagged 639 public-named callables whose prose omitted at
least one argument name. After the contract passes for execution, serving,
reports, fixture authoring, contamination checks, template probes, MCP
handlers, and experiment diagnostics, all 1,040 public-named callables
have a docstring. The argument-name inventory is down from 555 targets at the
diagnostic attribution checkpoint to 21. All 21 are in the two modules
whose raw source bytes bind the surface-noise and template-robustness
protocols. The usage guide documents these callable contracts.
[Surface-noise callables](USAGE.md#python-callable-contracts) ·
[Perturbation callables](USAGE.md#815-fixture-perturbation-robustness-perturbation)

Run the source inventory from a checkout to locate review targets.
The default form checks parameter names. The second form checks for an
explicit result section when the signature declares a return value.
The third form compares the declarations in an existing NumPy-style
Parameters section with signature order. It reports duplicate, missing,
unknown, unrecognized and misordered declarations without requiring
a multi-line section for a concise contract.
The preceding result-contract pass described 57 signatures across six
modules and reduced the inventory from 328 to 271 stylistic targets.
The additional 230 contracts across 56 modules now reduce that count
to 41 of 1,025 annotated public callables. All 96 original package
syntax trees match after removing docstrings. The 97-module final
inventory has 899 explicit public parameter sections with zero
declaration-review targets and no missing public docstrings. Preserve
the 29 raw-source-bound result targets and 12 concise existing
construction contracts; do not change a protocol identity or add
redundant prose to satisfy a lexical count. The 21 argument-name review
items remain in the byte-bound modules.

The structured-output and prompt-only tool-call pass describes the
fixture inputs, normalized schemas, response categories, and rate
denominators. The run-level pass describes the serving, prefix-cache,
confidentiality, and answer-collision results and their unavailable states.
Structured fixture admission and prompt assembly each validate nine
schemas once, down from twice. All 18 built-in structured and tool-call
fixtures retained their prompts and expected answers.

The structured stage also retains its admitted schemas for grading.
The two-candidate control reduced schema validation work from 27 calls
to nine while preserving candidate rates and all 14 direct classifier
outcomes in the replay. The public classifier still validates schemas
supplied by callers.

```sh
python tools/callable_contract_audit.py --source .
python tools/callable_contract_audit.py --source . --returns
python tools/callable_contract_audit.py --source . --sections
```

| Review pass | Source and documentation | Acceptance check |
| --- | --- | --- |
| Execution and serving | Local backend, model protocol, core evaluator, experiment entry point, result schema, and serving protocol. Update the architecture and reference navigation. | Describe input domains, return status, raises, cancellation, caps, and replay at the owning boundary. Review against the implementation and its backend tests. |
| Fixture and format authoring | Dataset loaders, authoring, contamination checks, format registry, rendering, inspection, and template export. Review the tutorial and fixture examples. | Exercise commands from a wheel with current synthetic inputs. Match exact prompt bytes, token IDs, split rules, and validation errors. |
| Experiment and report contracts | Search, confirmation, probes, report projection, comparison, and independent verification. Work through each diagnostic's entry point and usage anchor. | Reconcile configuration, planned and attempted counts, missing values, error statuses, and evidence redaction. Recheck real and synthetic report examples. |
| Command and tool reference | CLI help, exit codes, MCP tools, serving commands, and contributor tooling. | Compare live parsers and schemas with the reference, run install examples, and verify paths and anchors from the strict MkDocs output. |
| Readiness and research | README, validation, stability contract, support matrix, design indexes, research notes, and release ledger. | Check claims against exact commit receipts and pinned sources. Date evidence and link from the current recommendation or support scope. |

For each pass, read the implementation and relevant tests before rewriting.
Use the callable's signature names in order and describe the observed
return value, side effects, and failures. Give simple operations one clear
sentence. Use named sections for contracts that need further detail. Review
private helpers when their mutation, ordering, or error behavior matters to
their callers. Run the existing portability, documentation, and exact CI
gates for the resulting tree.
[Contributor conventions](https://github.com/strmt7/model-protocol-lab/blob/main/CONTRIBUTING.md#documentation-obligations) ·
[Public architecture](explanation/architecture.md) · [Command reference](reference/index.md)

The reference pass documents the report writer, matched depth curves,
comparators, and instrument callables. It checks the difference between a
returned unavailable status and a raised error. The needle guide keeps the
absent-arm baseline separate from the measured depth curves. A six-case
control had a flat curve and individual fixture flips.

A paired checkpoint run recorded six candidate-fixture observations. It
matched the decisions, prompt and output evidence, and score payloads
after accounting for the updated explanations. The two HTML checksums
each matched their own JSON report stamp.

The repetition scan matched 28,028 generated and structural controls.
Its paired GPT-2 replay matched all 62 measured repetition and date-line
cells, plus exact report and journal bytes. The long-text detector and
filler-order timings are scoped CPU microbenchmarks. The measured model
outcomes and forward receipts are separate controls.

The vLLM stop replay retained the exact outcomes and decode calls for
8,500 synthetic controls and 48 cases over actual tiny GPT-2 outputs.
Replay now keeps decoded lengths and one matched text. The synthetic
4,096-token control reduced traced peak allocations from 33.9 MB to
0.21 MB. The control still validates prefixes after the first match.

Distraction, needle, and instruction-distance sizing now rank only the
span candidates their encode budgets can reach. The bounded order
matched 15,264 prefixes of the full order, including sentence-boundary
ties and rounded estimates. Six runs over scripted tokenizers and the
pinned SmolLM tokenizer with scripted replies matched 97 records,
36,267 encode calls, and 936 generation calls. The input
and output token IDs, call order, and report hashes matched.

The three-target needle ranking microbenchmark used a
30,684-character stream. Median CPU time fell
from 16.63 to 0.81 ms, with traced peak allocations
falling from 4.51 to 0.17 MB. The ranking step
leaves the fixture encodes and generation token budgets intact.

#### Callable review order

Use the current inventory to choose a pass, then read the definitions and
representative callers before editing. The counts below identify the largest
remaining groups in this snapshot. Recompute them after each pass.

| Sequence | Remaining inputs to review | Implementation and acceptance |
| --- | --- | --- |
| 1. Source-bound APIs | `surfacenoise.py` and `perturbation.py` | Maintain the callable descriptions in the usage guide. A planned identity migration needs an explicit historical replay control. |
| 2. Callable result review | Prioritize multi-argument runtime, research, and reporting contracts in the result inventory. | Check return data, unavailable statuses, and exceptions. Keep concise descriptions for operations whose outcome fits one sentence. |
| 3. Contributor tooling | Release and observation scripts. | Use live CLI help and MCP schemas, then verify installation and documentation from the exact tree. |

Review code changes and text-only changes independently. For docstring-only
edits, compare Python syntax trees after removing docstrings and check that
parameter sections follow signature order. For behavior changes, reproduce
the old outcome first, add a targeted regression, and compare an ordinary
completed outcome against its paired control. Rebuild the reference site,
regenerate changed report examples, then run the exact pre-push gates.

### Fixture and template authoring

The CSV authoring reader and JSON runtime reader share the file admission
path. It opens a local file, checks the opened descriptor for regular-file
status, reads up to one byte beyond the limit, and decodes UTF-8 once.
The callers apply their own parser and report format-specific diagnostics.
Tests cover exact byte limits, quoted line breaks, invalid UTF-8,
non-regular paths, and recovery after write failures. Rehearse the example
fixture build and inspect the resulting split from the installed wheel.
[Dataset contract](USAGE.md#1-inspect-the-fixture-schema) ·
[CSV authoring](USAGE.md#9-authoring-fixtures-fixtures-build) ·
[Template export](USAGE.md#16-export-and-verify-a-transformers-template)

### Backend shutdown and test storage

A pinned tiny GPT-2 control queued a generation behind the adapter lock,
closed the adapter, then released the lock. The queued call submitted two
positions after close. The adapter now takes component references only
after the request owns the lock. Queued generation, batch generation,
scoring, healing, and tokenizer calls return the closed-adapter error.
Work already holding the lock can finish before shutdown. A request
whose adapter has no admission lock receives the established
uninitialized-backend error. The controls exercise both cache
policies, repeated close, and incomplete initialization.
[Python reentrant locks](https://docs.python.org/3/library/threading.html#rlock-objects)

The MCP sweep owns its backend under one lock through construction,
measurement, and cleanup. The two-call control observed one live backend
at a time. An injected tool failure released the adapter and preserved
the JSON-RPC error code. Keep cancellation and frame-order checks in the
stdio lane.
[MCP stdio cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/cancellation)

Two reporting mutation suites left about 32 MB of temporary source
copies per full test process. They now own those copies through each
test's cleanup context. The targeted unittest and pytest runs both
passed 66 tests and left the mutation directory empty.
[Unittest cleanup contexts](https://docs.python.org/3/library/unittest.html#unittest.TestCase.enterContext)

#### MCP request lifetime and client compatibility

One request event reaches the admitted probe. Sixteen scripted calls
completed with zero watcher threads left behind. A worker observed an
active sweep timeout, and an explicitly cancelled request waiting for
the lock completed with zero backend constructions.

Five legacy stdio replies kept their exact bytes. Four requests using
MCP 2026-07-28 completed with the required result metadata, and the
unsupported version returned -32022. The queue control cancelled a
completed modern reply that was waiting behind an earlier request and
observed the next reply in order. The legacy reply remained present.
A separate subprocess held stdout unread while sending a ping and a
cancellation. The server accepted both frames and exited after stdin
closed, within the shortened test drain. Repeat these controls from
an installed wheel and require the exact Linux and Windows runs.
[July 2026 discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover) ·
[Stdio cancellation](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio#cancellation)

A separate Coverage.py trace followed five installed-wheel MCP child
processes from the same `5cd2fc5` source. The stdio wire, queue and
unread-output controls added 17 statements and 13 branches beyond the
canonical parent trace. Their union reached 436 of 529 statements and
151 of 218 branches in `mcp_server.py`. The aggregate coverage gate
still uses the canonical suite receipt. To extend this check in CI,
capture child reports separately, match their source digest, and merge
the traces after the subprocesses exit. Preserve the uninstrumented pipe
test for the measured shutdown time.
[Coverage.py subprocess measurement](https://coverage.readthedocs.io/en/7.17.0/subprocess.html)

### Diagnostic attribution and comparison

Report the decision at the phase each diagnostic measures. Perturbation,
healing, instruction hierarchy, prefill, option position, history,
few-shot, repetition, distraction, leading claims, and date lines
compare against primary search. Either held-out outcome
means search found one candidate. Preserve the recorded run decision in
the output and use the search decision for flip and retention calculations.
Rehearse unchanged and changed winners under both held-out outcomes. A
healing stage with zero evaluated candidates reports an unavailable verdict
and omits the flip or stability badge, including when rendering older data.

Keep portfolio coverage bound to the search fixture IDs and candidate
names. Unequal or reordered IDs exclude that candidate. Verdict-only
legacy payloads retain their ordering requirement. Compare the pure cover
against the independent greedy oracle, including ties and unsolved fixtures.
[Diagnostic usage](USAGE.md#819-protocol-portfolio-portfolio) ·
[Research sources](RESEARCH_LOG.md#2026-12-03-protocol-portfolio-and-search-baselines)

### CLI startup dependencies

The CLI can use the defining modules for `run_experiment` and `save_report`.
Those imports resolve to the same callable objects exposed through the
public facades. On Python 3.12.14, the source-level control loaded 16 package
submodules for `--help` and `catalog`, down from 40, and 17 for `inspect`, down
from 41. All three commands matched stdout, stderr, and exit status in five
paired starts per command. The catalog regression exercises the ordinary
module entry point and checks its import boundary and output names.

The December 3 `45d90e4` checkpoint passed 10,685 local tests with five skips
and 95.47% coverage. Its source distribution passed all 207 selected modules
and rebuilt an identical wheel. The installed catalog passed the import
boundary check, and seven installed template pairs matched their input
IDs and prompt bytes.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/45d90e4abf7d9a6128b044e87d96f0748a0e4584) ·
[Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47166191750) · [Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47166191467)

### CPU receipt verification

In the recorded CPU control, the original writer rejected a cap receipt
with one missing submitted position. The original reader accepted it.
Report admission now shares the forward-work checks across report writes,
results parsing, and independent verification. A valid capped report and
the legacy sample both passed the reader control. The same control rejected
an inconsistent cap count and an invalid forward-work counter type.
The `647d13b` local gate ran 10,685 tests with five skips at 95.47%
coverage. Its source distribution passed all 207 selected modules and
rebuilt an identical wheel. The installed wheel passed all 14 checks on
the real CPU bundle and refused the one-position cap mismatch.
[Commit](https://github.com/strmt7/model-protocol-lab/commit/647d13b0dd59f88380eb1c22174966823c8277ec) ·
[Linux](https://github.com/strmt7/model-protocol-lab/actions/runs/47177018027) ·
[Windows](https://github.com/strmt7/model-protocol-lab/actions/runs/47177018032) ·
[Report verification contract](USAGE.md#5-run-a-bounded-experiment)

### Transport and artifact controls

- A queued MCP ping previously blocked the read loop behind a running
  tool, leaving its subsequent cancellation unread until the tool
  finished. The corrected transport preserves reply order and delivers
  the stop during the tool call. A second control delayed worker entry
  and verified that a pre-start stop launches zero tool handlers.
- An `exec-backends` experiment used an 8,192-byte sink limit and a
  10,240-byte reader limit. The earlier CPU path returned success
  while publishing a 24,544-byte file that the reader rejected.
  The bounded completion path retained a readable 2,114-byte journal,
  reported the budget reason and counted zero persisted observations.
  The ordinary report remains a single JSON document when it fits.
  [Serving record contract](SERVING_BACKENDS_DESIGN.md)
- The two-cell control also ran against the official llama.cpp b12182
  CPU binary and the pinned SmolLM checkpoint converted to float32
  GGUF. The old run attempted eight cells with four native completions.
  The corrected run attempted two cells and made one native completion.
  The retained requests and returned IDs matched exactly. The second
  retained cell records the unsupported keep arm.
  [Native CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b12182)
- The margin trajectory keeps its existing event sweep. Its scaling
  test counts executed Python lines in a child process. Doubling a
  frontier from 256 to 512 candidates took 17,697 and 35,361 lines
  in the sweep under CPython 3.12.14. The quadratic reference took
  274,714 and 1,073,690 lines. The test checks both curves and keeps
  the suite's coverage tracer installed.

## Runtime evidence

| Area | Executed evidence | Remaining scope |
| --- | --- | --- |
| Offline CLI, inspection, report and bundle verification | Linux CPython 3.11, 3.12, and 3.13. Hosted Windows 3.12 portable base suite. Wheel install and CLI smoke on Ubuntu, Windows, and macOS. | The deeper macOS matrix and Windows 3.11 and 3.13 retain the scope assigned by the ledger. |
| Local Hugging Face | SmolLM-360M-Instruct native ChatML on float32 CPU selected the same candidate on native-only and expanded multi-turn comparisons and passed 2/2 held-out fixtures. The exact installed 54f666b wheel reproduced 96 generated IDs and the JSON, HTML, and journal bytes. | GPU equivalence, precision envelopes, and licensed gated checkpoints require matching hardware and assets. |
| TinyLlama | The frozen Llama 3 battery generated all 60 search cells on CPU. Every candidate scored 0/12, yielding `no_candidate`. The killed-process resume control preserved the recorded evidence. | This is evidence for those hypotheses and fixtures. The checkpoint's native Zephyr format has its own scope. |
| Native llama.cpp | The verified b12182 build on float32 CPU produced a real non-EOS period stop. The control matched all 12 generated IDs and the stopped response preserved raw IDs `[33, 30]` with retained text `1`. | Reloaded target exports, broader model and device grids, keep-mode support, and aggregate fidelity require matched results. |
| vLLM | The verified window is vLLM 0.33.0 built from source on `CpuPlatform/cpu`. | A CUDA capability cell needs its own pinned build and producer/reader contracts before promotion. |

[CPU checkpoint evidence](REAL_CHECKPOINT_VALIDATION.md) · [Serving backend design](SERVING_BACKENDS_DESIGN.md)

## Development plan crosswalk

| Gate | Current status | Acceptance record for the next change |
| --- | --- | --- |
| G0 source and evidence | Versioned source hashes, exact Git trees, reproducible local artifacts, and official action receipts support the release process. | Record each new source SHA, inputs, environment, and procedure. Pin benchmarks to primary sources. |
| G1 contracts | Typed formats, fixtures, splits, observations, and report version admission are implemented. Legacy unstamped reports remain readable. | Prove round-trip of valid versions and clear refusal of a new unsupported version or invalid count. |
| G2 local adapter | The CPU adapter runs pinned GPT-2 and Llama-family checkpoints with local assets and explicit device selection. Render workers have deadlines and cleanup. | Validate a new adapter's identity, local-only loading, and raw output before publishing a support claim. |
| G3 resources | The core limits accepted recorded prompt and output tokens, checks the remaining allowance at dispatch, and reuses charged resume observations. | Give new optional probes explicit budgets and common cancellation. Record physical compute separately where available. |
| G4 probes and scores | Boundary and continuation evidence, likelihood alignment, calibrated stops, and independent replay are exercised. | Preserve exact raw IDs and run matched stopping and scoring controls for each added probe. |
| G5 split isolation | Search, winner freeze, and held-out confirmation are distinct. Ties and incomplete evidence cause abstention. | Seal distinct prospective task groups and verify the chosen candidate was frozen before confirmation. |
| G6 evidence | JSON, HTML, reports and bundle verification support portable offline use. Declared counts are checked with redacted reports. | Verify the relevant schema, arithmetic, raw-vs-redacted limits, and UI presentation from an installed wheel. |
| G7 target parity | The first target exports and reloads a versioned Transformers template. The pinned SmolLM CPU run verifies prompt bytes, IDs, and EOS behavior. | Verify one qualified target, then extend format and stop coverage by explicit tests. |
| G8 real checkpoints | Pinned positive and negative CPU results establish scoped support. | Add device, dtype, and checkpoint cells with matched fixtures and retained traces. |
| G9 comparisons | Native and expanded search have one matched CPU control, and related-work identities are pinned. | Preregister a wider fair-compute comparison and reproduce it from a clean environment. |
| G10 release | Executed packaging and platform proof exist. RR-05 still blocks exact hosted acceptance. | Obtain fresh exact release-policy, analyzer, and artifact evidence for the selected candidate. |

[Detailed gates](https://github.com/strmt7/model-protocol-lab/blob/main/DEVELOPMENT_PLAN.md#12-implementation-stages-and-acceptance-gates)

## Implementation steps for target parity

The Transformers target supports alternating user and assistant text
with one configured EOS. Its tokenizer-only export and readback matched
seven prompt byte and token-ID pairs. The independent CPU run used the
same emitted template. It matched all 48 length-capped IDs and all
four EOS-stopped prefixes and retained answers on pinned SmolLM.
Re-reporting the real ablation under four interpreter hash seeds also
produced a single ordered HTML section after the fix.
[Target usage](USAGE.md#16-export-and-verify-a-transformers-template) · [CPU target evidence](evidence/2026-12-02-template-export.json)

The next target or broader boundary model should follow the same steps.

1. Freeze one format hypothesis, tokenizer bytes, fixture set, and boundary.
   Choose a successful source report when the goal is to deploy a measured
   recommendation. Record its candidate and configuration fingerprints.
   Use a separate golden corpus for the exporter contract.
2. Define the data contract for the first target. Include the complete
   format fields, schema version, format fingerprint, tokenizer digest,
   target versions, and declared boundary. Restrict the supported roles
   and the kind of stop the selected target can encode.
3. Generate the target template from structural fields. Treat every marker
   and suffix as a literal. Preserve empty overrides, per-role endings,
   repeated BOS, and the open assistant suffix. Validate text-only
   alternating history before constructing the prompt.
4. Reload the emitted artifact through the target's ordinary interface.
   Compare UTF-8 prompt bytes and raw input IDs with the source renderer.
   Use explicit special-token settings on each path. Include empty and
   whitespace-sensitive turns, Unicode, marker spellings inside content,
   history length, and format-specific overrides in the corpus.
5. Verify declared stop handling separately. Keep a no-stop raw trace from
   the same checkpoint and sampling envelope, then apply the target stop.
   Compare the target's finish class, completing token, returned ID prefix,
   and retained answer. Record a length-capped control and an observed stop
   control. Add overlap or multi-ID cases only where the target represents
   them exactly.
6. Exercise failure cases. Alter an artifact field or template byte, change
   tokenizer data, supply an unknown schema or role, and use an unsupported
   stop. Verify each case produces a precise refusal and preserves any
   existing output file.
7. Run the reference conditions from the installed wheel. Store the source
   commit, target identity, artifact digest, counts, and stop observation.
   Report prompt parity and operational stop parity at their measured scope.
   [Export acceptance](https://github.com/strmt7/model-protocol-lab/blob/main/DEVELOPMENT_PLAN.md#17-export-formats-and-round-trip-parity)

## Token efficiency measurements

The installed 54f666b wheel ran native-only ChatML for 274 recorded
tokens across four cells. Expanded search spent 542 across eight cells.
The shared observations matched, the same candidate won, and both checks
passed 2/2 held-out fixtures. This describes one pinned checkpoint and
its four-fixture comparison. The extra search spent 268 tokens on the
two neighboring formats.

The installed 3c2bf4e wheel ran a second matched SmolLM control. Removing
the two demonstrations per fixture preserved final questions,
expected answers, fixture IDs, split, seeds, and generation caps. Native
ChatML with demonstrations scored 2/2 in search using 136 recorded tokens
and passed 2/2 held-out cases. Final-turn-only search scored 0/2 using
50 tokens, abstained, and left held-out untouched. The measured cost
reduction came with a different outcome on these fixtures.

The deterministic ablation control made 38 generations after reusing its
ranking baseline. The earlier path made 42. The repeated baselines cost
162 recorded tokens. Reports and retained prompt IDs, seeds, caps, and
output IDs matched across the control.

A real installed-wheel ablation on the same pinned CPU model went
from 30 to 26 calls and used 274 fewer recorded tokens. Its measurements
and recovery journal matched. The control also exposed varying order of
the load-bearing labels in HTML. Sorting those labels gives the same
presentation across interpreter hash seeds.

A December 3 SmolLM CPU control compared `87e5931` with reuse of the
completed main search. With `--family chatml --mutate --ablate-fields`,
the 26-call baseline dropped to 20 calls. The six skipped ranking
requests matched the main search in prompt IDs, seed and output cap.
They accounted for 332 prompt IDs and 72 output IDs. Every retained
request and returned ID matched, as did the report pair and recovery
journal bytes. The modified arms ran independently. A resumed run or
an incomplete or mismatched search keeps the independent ranking pass.
Forward hooks measured 4,380 fewer token positions on this uncached CPU
path. Enabling both prompt sweeps alongside ablation produced the same
savings, from 38 to 32 generations, with byte-identical artifacts.
[CPU setup and fixtures](REAL_CHECKPOINT_VALIDATION.md#reproduce-the-multi-turn-comparison)

A second December 3 SmolLM CPU control replaced `--ablate-fields`
with `--few-shot` in that command and compared with `bef5a36`. The
26-call baseline dropped to 24 calls. The two skipped requests
matched the selected template's live held-out confirmation. They
accounted for 114 prompt IDs, 24 output IDs, and 1,500 token positions
measured by forward hooks. Every retained request, returned ID, and
forward input length matched. The JSON, HTML, and journal were byte
identical. Both demo orders and the other templates' zero-shot arms
were measured separately.
[CPU setup and fixtures](REAL_CHECKPOINT_VALIDATION.md#reproduce-the-multi-turn-comparison)

With `--measure-forward-work` enabled, a replay of that few-shot run
recorded 288 submitted and returned forwards. It counted 4,380
positions for search, 1,500 for held-out confirmation, and 26,640 for
diagnostics. An independent forward hook agreed with all 32,520
positions. The requests, output IDs, HTML, and journal matched the
previous wheel. When `SIGTERM` stopped the first hierarchy generation,
the diagnostic receipt recorded one returned forward and 62 positions.
That request retained zero output IDs.

On the same pinned CPU workload, a search allowance of 1,475
positions admitted the first 678-position generation and refused the
next 798-position request. A held-out allowance of 737 positions
refused the first 738-position confirmation after all 4,380 search
positions had been submitted. On resume, the run reused six search
observations with a zero-position search cap, submitted 1,500 new
held-out positions, and preserved the compatible core decision with
a zero-position diagnostic cap. With phase caps set to 4,380, 1,500,
and 26,640, all 288 forwards fit and returned the same output IDs as
the uncapped control. Independent hooks confirmed the submitted
positions in each case.
[CPU setup and fixtures](REAL_CHECKPOINT_VALIDATION.md#reproduce-the-multi-turn-comparison)

With both prompt sweeps enabled, the installed `ce62600` wheel made
28 generation calls on the pinned SmolLM CPU workload. Reusing the
completed main result brought this to 20 calls and saved 446 prompt
IDs and 96 output IDs. The other requests and returned IDs matched
exactly. The sweep-only check produced byte-identical JSON, HTML and
recovery journals. The report navigation change updates the embedded
script and styles and the JSON's corresponding HTML digest. The removed
calls represent 5,880 full-prefix forward positions for this greedy,
uncached decode loop. That count comes from the recorded sequence lengths.

To reproduce the sweep comparison, use the same multi-turn CPU command
and add `--sensitivity-sweep --max-drop-bytes 1 --token-depth-sweep
--max-drop-tokens 1` to each arm. The main run selected ChatML and
passed both held-out fixtures. Both truncation arms returned
`no_candidate`. [CPU setup and fixtures](REAL_CHECKPOINT_VALIDATION.md#reproduce-the-multi-turn-comparison)

A short-fixture control identified two inapplicable depths. The
previous path generated once at each depth before reaching the
short fixture. The corrected path makes zero calls at those depths.
A second control cancelled during the first truncated generation and
confirmed that both depths are shown as unavailable and excluded from
the flip count.

An agent-context read returned 192 serialized bytes when it reused a
known complete range in the same session and revision. A forced read
returned 1,276 bytes for the same request. The saved output count measures
the tool response bytes. Keep agent read state outside the distributed artifacts.

### Request-local cache feasibility

A scratch CPU control used a fresh Transformers cache for each request.
It submitted the complete prompt once and one newly generated ID per later
forward. Torch 2.15.0 and Transformers 5.22.1 ran in float32 with eager
attention. Forward hooks counted submitted positions in both policies.

| Checkpoint and fixture scope | Matching output streams | Full-prefix positions | Cached positions |
| --- | ---: | ---: | ---: |
| Pinned SmolLM-360M-Instruct, few-shot run's retained requests | 24/24 | 32,520 | 2,842 |
| Pinned GPT-2, four context and output edges | 4/4 | 7,209 | 357 |
| Pinned SmolLM-360M-Instruct, unequal three-row batch | 3/3 | 2,997 | 507 |

The GPT-2 cases include a one-token output, EOS in the prompt, and a
request reaching the configured context limit. The parity evidence covers
the tested request IDs and library versions. Replaying all 24 SmolLM
requests on Transformers 4.57.1 also matched the full-prefix control and
the retained Transformers 5.22.1 output IDs. Submitted positions were
32,520 for full prefixes and 2,842 with a per-request cache in both
versions. Both versions also matched each row's raw output IDs in the
batch with prompt lengths 48, 154, and 164 and six output steps per row.
The opt-in `--request-cache` binds the policy to the backend and journal
identities and records it in the forward-work receipt. On both tested
Transformers versions the normal CLI account matched independent hooks at
398 search, 136 held-out, and 2,308 diagnostics positions. The recorded
selection, held-out outcome, and few-shot results matched the uncached
control. Determinism replay matched six search cells. A matching resume
reused those six cells and spent zero new search positions. The mismatched
policy refused the journal before generation.
The real batch and precision probes kept their generation policy matched
across arms. The padded batch submitted 122 prefill positions and 22
decode positions. Teacher-forced scoring kept its independent full
sequence forwards. The bfloat16 peer's positions stayed outside the
primary receipt.
[Transformers cache strategies](https://huggingface.co/docs/transformers/v5.22.1/en/kv_cache) ·
[Pinned checkpoints](REAL_CHECKPOINT_VALIDATION.md)

## Implementation steps for token and compute efficiency

The prefix-cache profile now sums shared trie-node counts during the
block aggregation traversal. Each shared prefix contributes one
cacheable position per passing prompt. The 4,340-cell replay matched the
former per-prompt walk and the stage now checks its observation total
against all candidate rows before producing a comparison.

1. Choose the smallest candidate set that answers the release question.
   Start with the checkpoint's declared native template and the same
   fixtures as any expanded comparison. Record the added candidates and
   the decision they can change before paying for their generations.
2. Keep the remaining token allowance at the generation boundary.
   Reserve accepted input length plus maximum output length before calling
   a backend. Account for actual input and retained output IDs. Charge a
   validated resumed record once and reuse it without another model call.
   Preserve interrupted records and the refusal reason.
3. Reuse measured baselines only within a matched comparison. Check the
   backend and weights, prompt IDs, seed, output cap, scoring rule, and
   cancellation state. A modified arm receives a fresh generation.
   Demonstrate any savings with a call trace and check exact retained
   observations and report bytes.
4. Carry the command cancellation signal through each remaining optional
   probe before it can load a model or call a backend. Extend one probe
   family at a time. Add controls for cancellation before dispatch and
   between cells, and verify the completed core decision remains usable.
5. Give optional instruments measurable budgets and visible cost. Measure
   reused prefill, raw decode, forward work, and retries where the backend
   exposes them. Keep recorded token IDs separate from hardware-forward
   totals. Show which optional probe used which allowance in its receipt.
6. Use bounded agent-context reads for source inspection. Reuse a complete
   covered range only in the same explicit session and revision. Use a
   forced read after truncation or context loss. Measure serialized response
   bytes and keep the successful forced read available for verification.
   [Run budgets](USAGE.md) · [Resource design](https://github.com/strmt7/model-protocol-lab/blob/main/DEVELOPMENT_PLAN.md#8-actual-compute-budget-accounting)
7. Scope the experimental CPU cache to one request. Bind the mode to the
   backend and journal identity. Reserve `R * (L + K - 1)` positions for
   `R` rows of padded width `L` and `K` positive output steps. Charge the
   initial `R * L` positions to prefill and `R` positions to each decode
   forward. Version the receipt and use it to reconstruct the replay
   policy. Exercise exact-fit and cap-minus-one requests, a padded batch,
   cancellation after submission, a fresh cache after cancellation,
   matching resume, and rejected policy mismatch. Repeat the pinned
   raw-ID controls from an installed wheel before promoting the mode.

## Implementation steps for checkpoint and GPU coverage

1. Record device make, VRAM, driver, OS, Python, Torch, Transformers, and
   runtime versions on the available host. Use an existing locked stack
   where its device support matches. Test explicit device admission with
   the smallest public checkpoint whose CPU evidence is already pinned.
2. Verify the checkpoint license and pinned asset hashes before the run.
   Keep weights and any license-gated credentials outside the checkout.
   Test CPU and GPU with the same canonical tokenizer, fixtures, format,
   seed, token caps, and stop settings. Log local fingerprints and
   sanitized environment metadata.
3. Start with float32 and a small context where the model fits. Verify
   actual backend device and peak memory. Repeat with the next supported
   precision as its own cell. Record failed loads, out-of-memory outcomes,
   unavailable features, and alternate precision explicitly.
4. Compare prompt IDs first. Then compare raw generated IDs, finish
   classes, retained text, exact-answer and boundary outcomes. Declare
   any numerical tolerance and its reason before measuring. Keep
   deterministic greedy controls distinct from stochastic comparisons.
5. Exercise cancellation during a real generation and resume from a
   preserved local journal. Verify that repeated and resumed runs retain
   the expected record, usage, and observation IDs. Record cancellation
   latency separately from completed generation times.
6. Repeat this process for each gated or larger model configuration the
   owner chooses to support. Preserve license restrictions on distributed
   artifacts. A vLLM GPU row needs its own tested requested and observed
   platform identity, a pinned upstream build, compatible configuration,
   and producer/reader parity.
7. Update the support table at the granularity that passed. Include model
   revision, device, dtype, runtime, fixture scope, and links to complete
   evidence. [Checkpoint validation](REAL_CHECKPOINT_VALIDATION.md) · [Serving design](SERVING_BACKENDS_DESIGN.md)

## Pinned comparison sources

| Reference | Reviewed coordinate | Shared measurement |
| --- | --- | --- |
| ChatLint | [ecb1a72, Apache-2.0](https://github.com/dimondevceo/ChatLint/tree/ecb1a727d0a734ea1880142d7c5320bd848801fb) | Static template structure on the same conversation shape and renderer. |
| llama.cpp autoparser | [b12182, MIT](https://github.com/ggml-org/llama.cpp/blob/fd27b2034905f8dadd8bd6d2cc44595f4929d391/docs/autoparser.md) | Delimiters and structured extraction on fixed prompt and completion bytes. |
| gBench | [d3e4283, Apache-2.0](https://github.com/google-deepmind/gbench/blob/d3e4283162d6c34353fa933284135d2a7ef3b9fe/docs/golden-set.md#chat-template-sensitivity-pairs) | Required and forbidden response text on matched deterministic endpoint requests. The published scope calls for a deliberate-corruption control. |
| Ingot | [@ingotai/scan 0.5.0 CLI metadata, MIT](https://registry.npmjs.org/@ingotai%2Fscan/0.5.0) | Parent-template restoration on a pinned derivative model pair. The hosted implementation remains unverified. |
| FormatSpread | [b7a4d63, MIT, ICLR 2024](https://github.com/msclar/formatspread/tree/b7a4d63b97a96c7004354dd8dfd28adf00b2d69b) | Format sensitivity on a shared task, candidate set, and inference budget. |

## Implementation steps for broader comparisons

1. Freeze a benchmark manifest before inference. Identify model and
   tokenizer revisions, task groups, corruption and severity, expected
   recovery criterion, conditions, seeds, budget, aggregation rules, and
   exclusions. Use fresh independently authored confirmation groups for
   broader claims.
2. Compare unchanged format, checkpoint-native template, metadata-only
   lookup, deterministic correction, and bounded search on matched tasks.
   Use the same prompt and answer when changing demonstration history.
   Hold the search and confirmation partitions fixed. Record a selected
   candidate or abstention for every method.
3. Measure repair, no-change success, false repair, accuracy and boundary
   failures, unsupported results, and abstentions. Report search and
   held-out denominators with token cost and wall time. Include incomplete
   rows and cap exhaustion in the accounting.
4. Compare external tools only on their shared measurements. ChatLint can
   check rendering structure. llama.cpp autoparser can check extraction on
   fixed template and completion bytes. gBench can share matched endpoint
   and response checks. Ingot can supply a parent-template baseline when
   the required pinned metadata is available. FormatSpread can provide a
   sensitivity comparison on a shared candidate set and compute budget.
5. Repeat from a clean installation. Retain auditable fixture revisions,
   methodology, digests, per-cell results and failure analysis. Extend
   coverage only after the small matched and reproducible trace succeeds.
   [Benchmark design](https://github.com/strmt7/model-protocol-lab/blob/main/DEVELOPMENT_PLAN.md#18-reproducible-benchmarking-and-related-work)

## Dependency update rehearsal

The December 5 review found four open automated dependency updates.
Each had a failed Linux and Windows workflow on its recorded head.
Review the affected contracts on the current `main`, rather than
adopting the stale grouped proposals.

1. Keep Torch 2.15.0's Linux CUDA 13.2.2 native closure and compatible
   SymPy–mpmath pair. Preserve the current CocoIndex and wrapper pins
   until their supported version ranges overlap. The proposed CLI
   update also lacks a required dependency. An expanded metadata sweep
   identified 11 distinct incompatibilities; the corrected scratch
   closures have no conflicts on maintained Python patch releases. The existing optional crawler
   closure requires CPython 3.11.5 or later in the 3.11 series; the
   installation guide states this floor separately from the lab.
2. Consume official release artifact hashes. The corrected seven lock
   files pass hash-enforced Linux pip dry runs. The proposed Playwright
   block did not match the published Linux wheel and was regenerated
   from official metadata. Install and test each corrected closure
   before adoption; the resolver is not proof of runtime compatibility.
   [Requirements update](https://github.com/strmt7/model-protocol-lab/pull/35) ·
   [Original CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46363382673)
3. The pinned CPU checkpoint replay with the corrected Transformers
   5.24.0 and NumPy 2.5.5 overlay preserves exact operation traces,
   precision and choice results, and all six template-conformance
   pairs. Separate interpreter environments ensure the rendering
   worker sees the same package version and installed source as its
   parent. Reports and journals differ only in runtime-bound identity
   fields and their verified checksum chains. Transformers now
   declares a cache argument on Llama forwards and deprecates the
   previous spelling. The reviewed adapter selects that explicit
   keyword and corresponding output field without retrying a model
   request. Actual 5.22.1 and 5.24.0 comparisons each preserve 274
   forward inputs, reports and journals; the 4.57.1 minimum preserves
   the choice panel and six conformance pairs. Both cache policies
   and the first-forward cancellation controls pass on CPU. The
   corrected developer and HF locks align all 15 common tool versions
   and their published hashes with PEP 751. The exact installed
   environments pass their active-roster and consistency checks.
   Repeat the complete Linux, Windows and artifact gates on this tree.
4. Rehearse the documentation toolchain independently from the vLLM
   extra. The official vLLM 0.34.0 CPU wheel requires Torch 2.14.0+cpu
   and Transformers >=5.16.1,<5.23.0, so it cannot share the corrected
   HF 5.24.0 closure. The host-specific CPU resolver selected 153
   wheels, including NumPy 2.3.5, and independently verified every
   selected artifact against official release metadata. The first
   native replay exposed a CUDA-linked TorchAudio wheel; replace
   it with the official CPU 2.11.0 wheel, whose stable ABI supports
   Torch 2.11 and later. The corrected actual CPU replay recorded
   17 agreeing cells, six fidelity fixtures, and cache reuse at
   128 tokens. The terminal abort remained unobserved. Keep the
   admission pin unchanged until the separate native install and
   full source/hosted gate is implemented. Retain package scopes.
   [TorchAudio compatibility](https://docs.pytorch.org/audio/stable/installation.html)
   [vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) ·
   [CPU installation](https://docs.vllm.ai/en/v0.34.0/getting_started/installation/cpu/)
   [Grouped update](https://github.com/strmt7/model-protocol-lab/pull/36) ·
   [Original CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46731235713)
5. Reconcile the CodeQL, Dependency Review and Scorecard action pins
   using their upstream tag commit IDs. The reviewed metadata retains
   the used inputs and existing permission boundaries. Confirm CodeQL
   and Scorecard on the exact new main SHA. Dependency Review executes
   on the next eligible pull request, so main-only development cannot
   substitute a push result for that dynamic check.
   [Actions update](https://github.com/strmt7/model-protocol-lab/pull/33) ·
   [Original CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46362339572)
6. Keep the Ruff hook, developer extra, both hashed developer closures,
   PEP 751 wheel, and license inventory aligned. The reviewed 0.17.6
   candidate includes one cross-lock assertion and an exact inventory
   check. Run both hooks and the full source gate after installation.
   [Ruff update](https://github.com/strmt7/model-protocol-lab/pull/32) ·
   [Original CI](https://github.com/strmt7/model-protocol-lab/actions/runs/46362324683)

Automated lock updates now separate Torch, Transformers, CocoIndex,
browser, and CLI dependency families before the general minor/patch
group. vLLM remains a distinct proposal instead of being bundled with
the documentation dependencies. This reduces the collisions observed
in the previous update without suppressing updates or relaxing the
existing cooldown. The first-match behavior and group scope are stated
in the [upstream options reference](https://docs.github.com/en/code-security/reference/supply-chain-security/dependabot-options-reference#groups).

### Completed source refactor and next implementation checkpoints

The declaration layer now lives in `cli_parser.py`. The historical
`cli.build_parser`, `parse_boundary` and `parse_boundary_map` imports
refer to the same callables, while `cli.py` retains execution ownership.
All 63 remaining dispatch definitions and three moved definitions are
unchanged. On each supported Python series, 21 parser nodes, 177
argument records and 63 help/default/error cases match the original
declarations. The focused suite passed 23 cases and 36 subtests,
including fresh-process import isolation. The callable changes are
described above and the full gate remains the exact release criterion.

1. Maintain the adopted development-tool closures independently of
   the measurement runtime. The actual scoped main index contains
   123 files, and two bounded searches recorded the selected
   runtime identity and source digest. Future lock or ABI changes
   require new verified installation and index state. The observed
   embedding snapshot is not a revision pin for future hub downloads.
2. Keep native vLLM CPU and HF development environments separate.
   The official CPU wheel's distinct Torch/Transformers bounds
   require a dedicated environment. The corrected 153-package CPU closure
   ran 17 concordant records, six fidelity fixtures, 13 stop-matrix
   rows, and a 128-token cache block. An initial CUDA-linked audio
   wheel failed native admission; the official CPU TorchAudio
   2.11.0 wheel uses the documented stable ABI and resolved it.
   The terminal abort result remains unobserved. The current
   admitted product version remains unchanged: the separate advisory
   audit found a known setuptools dependency blocker in the official
   CPU requirements. Obtain compatible fixed upstream constraints,
   re-resolve and audit the full native closure, then repeat the exact
   CPU, artifact and hosted checks. Do not infer GPU support.
   The release-policy implementation now reads exact candidate
   metadata and refuses the declared unqualified native dependency
   even if every product workflow succeeds. Current local readiness
   retains the blocker; historical evidence files remain dry-run
   observations, not authorization to publish. The runtime admission
   version is unchanged. Qualify a compatible upstream fixed
   dependency closure before revising this release fence.
3. Resolve the enumerated owner/external blockers only through their
   actual unblock conditions: DeepSource quota refill and a complete
   exact-commit inventory, a qualified native dependency closure or an
   explicit serve-scope decision, an owner decision on the historical
   secret-scan blob, and a patched pillow release. Perform GPU-specific
   capacity, dtype, serving and reproducibility confirmations only when
   the required resources and approvals exist. Re-run the release policy
   on one exact final candidate. Do not create a release, tag or package
   publication as part of development.

## Exact verification and release sequence

1. Keep development on `main` under the collaborative-swarm model: one
   single-writer coordinator makes tracked edits while read-only
   specialists research, review and verify in parallel. Check the working
   tree and preserve unrelated changes. Stage explicit file paths. Freeze
   the Git tree, run linters and focused controls, then execute the exact
   unittest coverage gate as the final local source check.
2. Compare the exact source tree again after the suite. Confirm the official
   parent before advancing `main`. Verify the remote commit and tree with
   an independent read after publication of the code checkpoint.
3. Run the documented local rehearsal against the exact SHA using the
   hashed environment. Collect the build and smoke receipts, executed
   sdist scope, manifest, SBOM, and reproducibility digests. Test the
   retained wheel in clean environments on Python 3.11, 3.12, and 3.13.
4. Read the completed hosted workflow and job attempts for that SHA. Check
   Linux exact coverage, native Windows execution chunks, cross-OS wheel
   smoke, CodeQL, Docs, secret scanning, Scorecard, and bounded Fuzz. Verify
   run, attempt, job, file digest, and source identity for stored receipts.
5. Keep RR-05 parked until the provider quota refills. Use the GitHub-only
   status diagnostic for the exact candidate; after a successful
   analysis, obtain the current complete inventory and release-policy result. Use the
   non-publishing readiness workflow after the required checks finish.
   Compare its original artifact with the published digest and retained
   receipt. A failed or absent required result keeps the candidate open.
6. Confirm the candidate's release version and artifact manifest. Review
   supported scope, license notices and clean-machine installation
   instructions. The owner controls the final publishing decision.
   [Working rules](https://github.com/strmt7/model-protocol-lab/blob/main/AGENTS.md) · [Release implementation](STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal)

### Local command sequence

Use the locked developer runtime and the separate build, documentation and
security tools described in the ledger. Run these commands from the root
of the exact source checkout.

```sh
git status --short --branch
MPL_EVIDENCE=$(mktemp -d)
export COVERAGE_FILE="$MPL_EVIDENCE/coverage.data"
ruff check model_protocol_lab tests examples tools
ruff format --check model_protocol_lab tests examples tools
mypy --strict model_protocol_lab
mypy -p tools
bandit -r model_protocol_lab/ -q
bandit -r tools -q
coverage run -m unittest discover -s tests -t .
coverage report --fail-under=95
coverage json -o "$MPL_EVIDENCE/coverage.json"
python tools/coverage_gate.py "$MPL_EVIDENCE/coverage.json"
python tools/diff_coverage_gate.py "$MPL_EVIDENCE/coverage.json" --base "$(git merge-base HEAD origin/main)"
```

Put generated coverage and rehearsal outputs in scratch space when building
the distribution. Run the separate exact rehearsal after the commit has
been verified on `main`.

```sh
sha=$(git rev-parse HEAD)
python tools/local_ci.py --sha "$sha" --json-out "$MPL_EVIDENCE/readiness.json" \
  --diagnostics-dir "$MPL_EVIDENCE/sdist-private"
```

The sdist lane installs from the archive and checks its origin in the new
virtual environment before executing the declared test scope from extracted
sources. These checks cover package installation and archive contents.
For a space-constrained rehearsal, `PIP_INDEX_URL` can name a local Simple
Repository API mirror of the required wheels. Keep hash enforcement and the
same lock files. The mirror can serve cached wheels from disk without an extra
copy of the compressed package set. Add `--work` when invoking the sdist scope
helper directly to retain bounded stdout and stderr tails from a failed test
process. The tails stay in local scratch because they may include fixture
content. The JSON scope receipt records the failure category.
[Python isolated mode](https://docs.python.org/3.12/using/cmdline.html#cmdoption-I) ·
[Simple Repository API](https://packaging.python.org/en/latest/specifications/simple-repository-api/)

An original CodeQL ZIP from the exact guard attempt can be supplied with
`--codeql-archive`. Preserve the original ZIP and its Actions metadata.
The original Windows native precision ZIP can also be checked separately
with the archive verifier or included in the local readiness receipt
using `--native-precision-archive`. See the
[Windows precision evidence contract](STABILITY_CONTRACT.md#windows-native-precision-evidence).
A verified archive proves its exact observed capability class, not
an unobserved hardware class or release authorization.
A modified ZIP fails integrity verification. The archived observation
records its historical timestamp. The live release result comes from
the exact attempt readback and current analyzer policy.
[Toolchain and receipt details](STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal)
