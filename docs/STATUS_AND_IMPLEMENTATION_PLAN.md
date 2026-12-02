# Status and implementation plan

Model Protocol Lab helps a model developer compare conversation formats
on a fixed local checkpoint. The stable workflow starts with a known
template, measures candidate replies and boundaries on frozen search
fixtures, and checks the sole winner on a separate held-out group. The
reports retain the evidence for a compatible, ambiguous, or abstaining
decision. [Product design](explanation/architecture.md) · [Usage](USAGE.md)

## Release decision

The 0.2.0 release decision remains with the repository owner. An exact
candidate needs the complete release-policy result, an executable
artifact rehearsal, and current analyzer evidence. RR-05 is parked.
GitHub Findings guard currently rejects the candidate on its DeepSource
leg. GitHub's CodeQL job and an authenticated archived observation
establish the scoped historical CodeQL result. The last local call to
the CodeQL analyses endpoint returned HTTP 403.
[Stable-release ledger](STABLE_RELEASE_LEDGER.md)

One worker will continue development directly on `main`. The active
source checkout is the place for tracked edits. Research, source review,
verification, and commits run in sequence. The hosted matrix supplies
platform evidence through the existing workflows.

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
| [3c2bf4e](https://github.com/strmt7/model-protocol-lab/commit/3c2bf4e6e6339c7ecce0ed4d2f4b1566f3140364) | Exact job and artifact identity, report admission, retained-ID dispatch budgets, cancellation, ablation reuse, and the owner's single-worker rule. | The corrected pre-push suite ran 10,662 tests with five skips and covered 66,937 of 70,091 points. Its controls include 420 focused and 36 integration recovery tests. |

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

## Implementation steps for token and compute efficiency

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

## Exact verification and release sequence

1. Keep development on `main` with a single worker. Check the working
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
5. Keep RR-05 parked until the owner resolves it. Once resolved, obtain the
   current exact-commit analyzer and release-policy result. Use the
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
ruff check model_protocol_lab tests examples
ruff format --check model_protocol_lab tests examples
mypy --strict model_protocol_lab
coverage run -m unittest discover -s tests -t .
coverage report --fail-under=95
coverage json -o "$MPL_EVIDENCE/coverage.json"
python tools/coverage_gate.py "$MPL_EVIDENCE/coverage.json"
```

Put generated coverage and rehearsal outputs in scratch space when building
the distribution. Run the separate exact rehearsal after the commit has
been verified on `main`.

```sh
sha=$(git rev-parse HEAD)
python tools/local_ci.py --sha "$sha" --json-out "$MPL_EVIDENCE/readiness.json"
```

An original CodeQL ZIP from the exact guard attempt can be supplied with
`--codeql-archive`. Preserve the original ZIP and its Actions metadata.
A modified ZIP fails integrity verification. The archived observation
records its historical timestamp. The live release result comes from
the exact attempt readback and current analyzer policy.
[Toolchain and receipt details](STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal)
