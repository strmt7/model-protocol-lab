# Model Protocol Lab development plan

Model Protocol Lab is a local tool for evaluating conversation formats on a
fixed model checkpoint. It renders each candidate explicitly, measures exact
answers and token boundaries, and confirms a sole search winner against
separate held-out fixtures. Results name the measured checkpoint, tokenizer,
backend, format and fixture population.

Use the status plan for current work, exact commit evidence, and the remaining
release sequence. The 0.1.0 review records the first release baseline. The
archived plan preserves the original proposal, task identifiers, and detailed
acceptance matrices.
[Current status and implementation plan](docs/STATUS_AND_IMPLEMENTATION_PLAN.md) ·
[0.1.0 readiness review](docs/RELEASE_READINESS_0.1.0.md) ·
[Archived proposal](https://github.com/strmt7/model-protocol-lab/blob/763bb9603bc27421cf5275f78a00d7b7c9fb17c6/DEVELOPMENT_PLAN.md)

## Current design decisions

- Qualify compatibility by the exact combination under test. Begin with the
  declared native template, then compare bounded format changes on the same
  public or explicitly supplied fixtures.
- Infer a search decision from exact answers and token boundaries. Freeze the
  unique passing candidate before evaluating held-out cases. Report abstention
  for ties, no eligible winner, and incomplete evidence.
- Accumulate measured work at the owning backend boundary. Apply cancellation
  and budget checks before admission, record attempted work, and reuse only
  validated observations from a matching journal.
- Keep verification independent. The verifier checks the schema and rebuilds
  supported conclusions from stored observations. The comparison report
  qualifies changes by the availability and provenance of both sides.
[Architecture](docs/explanation/architecture.md) ·
[Verified checkpoint measurements](docs/REAL_CHECKPOINT_VALIDATION.md)

## 1. Status and evidence vocabulary

| State | Meaning |
| --- | --- |
| Present source | A tracked implementation or test exists. |
| Verified | A revision, environment, procedure, inputs, and result support a specific claim. |
| Planned | Implementation or acceptance evidence remains open. |
| Unsupported | The public support contract declines the configuration or operation. |

Discover the current support scope in the stability contract. For each claim,
link the corresponding test, measured checkpoint, or exact artifact evidence.
[Stability contract](docs/STABILITY_CONTRACT.md)

## 2. Product scope and success criteria

An end-to-end local workflow inspects fixtures and model assets, evaluates
bounded candidates, confirms or abstains, and produces a readable report with
independently checkable evidence. The export path verifies its named target.
The offline CLI and bundle verifier remain usable before installing a model
runtime. Optional diagnostics expose completion, denominators, and withheld
results.
[Workflow and command contracts](docs/USAGE.md)

## 3. Design invariants

1. Preserve the continuation-only token IDs and explicit rendered prompt.
   Locate response boundaries on exact ID sequences. Store answer equality
   and boundary presence as independent observations.
2. Separate diagnostic generation from stop interpretation. Apply the declared
   generation budget and record cancellation, failure, or cap completion.
3. Isolate fixture groups and exact conversations across search and held-out
   sets. Tune candidates from search evidence. New tuning after a held-out
   read requires fresh confirmation fixtures.
4. Retain failed and unavailable evidence, with reasons, throughout reporting
   and replay. Candidate eligibility and comparison denominators must follow
   the recorded population.
5. Keep checkpoint data, payloads, and journals local. Export approved evidence
   deliberately and verify the final archive against its declared file scope.

## 4. Target architecture and responsibility boundaries

The fixture reader owns input admission, the renderer owns prompt bytes, and
the adapter owns inference and resource accounting. The experiment layer owns
search, freeze, confirmation, and probe scheduling. The report layer projects
observations into the canonical JSON and its bound HTML view. The verification
and export tools replay their own supported checks from those records.

The core, catalog and evidence tooling stay clear of heavyweight inference
imports on ordinary help, inspection and verification paths. Scope backend
support to a measured device, precision, architecture and runtime profile.
[Component ownership](docs/explanation/architecture.md#component-boundaries)

## 5. Versioned data contracts

Compare report versions against the current schema and supported reader
contracts. Bind replay to fixture identities, seeds, rendered tokens,
backend and configuration identity, budget, and generation policy. Preserve
compatible historical records and provide an explicit reader path for older
schemas whose evidence supports fewer checks.
[Result schema](docs/reference/index.md) · [Run and journal contracts](docs/USAGE.md)

## 8. Actual compute budget accounting

Distinguish planned limits, retained token counts, and positions submitted to
model forwards. Track completed and refused work by the phase that owns the
request. Reconcile raw decode, scoring, padding, and completed operations
with the receipt. Journal reuse consumes zero new model positions.

For `K` greedy output steps on a prompt of length `L`, full-prefix computation
submits `K * L + K * (K - 1) / 2` positions per row. An eligible request-local
cache submits `L + K - 1` per row. For batching, use the actual padded width and
row count. Those are algorithmic counts for full completed requests. Runtime
receipts record observed forwards, including partial or failed work.

Exercise exact-fit, refusal, cancellation, scoring, and padded batch cases.
Bind the request-cache policy to identity and replay. Any latency or hardware
claim needs its own measured control.
[Measured CPU cache controls](docs/STATUS_AND_IMPLEMENTATION_PLAN.md#request-local-cache-feasibility)

## 9. Scoring and alignment

### 9.3 Likelihood alignment

Use exact tokenizer alignment between the prompt and expected continuation
before comparing teacher-forced scores. Keep likelihood evidence separate
from greedy exact-answer and boundary outcomes.

### 9.4 Score comparability

Compare matched prompts, continuations and scoring policies. Report eligible
counts and alignment failures. Equal text can produce different token
sequences under another tokenizer or around a render boundary.

### 9.5 Alignment acceptance gate

Match computed scores against a deterministic reference with known logits,
then reproduce the supported cases on the installed runtime. Exercise
alignment failure, cancellation and budget refusal with the same schema.
[Likelihood diagnostic](docs/USAGE.md#8-experiment-diagnostics)

## 12. Implementation stages and acceptance gates

| Gate | Required evidence |
| --- | --- |
| G0 Source baseline | Tracked inventory, licenses, dependencies and a clean source distribution. |
| G1 Core contracts | Exact prompt and boundary fixtures, schema checks, valid failure states. |
| G2 Local adapter | Pinned supported checkpoint, explicit tokenizer, deterministic raw continuation tests. |
| G3 Work accounting | Observed forward work, reservations, caps, cancellation and resume reconciliation. |
| G4 Diagnostic measurements | Independent scorer and comparison controls with explicit populations. |
| G5 Search and confirmation | Isolated fixture groups, frozen winner and visible abstention. |
| G6 Evidence presentation | Bound report pair, readable states and scope-aware independent verification. |
| G7 Export | Verified target and round-trip prompt, ID and boundary metadata parity. |
| G8 Checkpoint matrix | Executed device, precision and model cells with reproducible inputs and outputs. |
| G9 Baselines | Fair, matched comparisons against native and small-correction choices. |
| G10 Release | Exact commit, portable gates, fresh analyzer evidence, reproducible artifacts and owner decision. |

The status plan names current evidence and open work per gate. Run the exact
source and package checks before assigning acceptance to a new candidate.
[Current gate status](docs/STATUS_AND_IMPLEMENTATION_PLAN.md) ·
[Release verification procedure](docs/STABLE_RELEASE_LEDGER.md)

## 17. Export formats and round-trip parity

Export versioned data and target-runtime templates within the supported role,
marker and boundary subset. Rebuild from the exported template and compare
prompt bytes, input IDs, assistant opening, special-token policy and
boundary metadata using the same tokenizer. Exercise multi-turn and Unicode
cases and retain a versioned export identity and diagnostics. Cross-runtime
generation parity requires a separate measured inference comparison.
[Template export](docs/USAGE.md#16-export-and-verify-a-transformers-template)

## 18. Reproducible benchmarking and related work

Compare the native template, unchanged baseline and a small deterministic
correction using the same checkpoint, fixture split, candidate set where
applicable, and declared work limits. Scope external tools to capabilities
that answer the same question. Record exact inputs, environment, prompt
parity, raw output, boundary detection, abstention, errors and consumed
positions. Keep grouped uncertainty and reporting denominators explicit.

Measure format, inference and export parity as named outcomes. Store the
retained public evidence and explain licensed or private input constraints.
Review failed and abstained examples before broadening a support claim.
[Comparison plan](docs/STATUS_AND_IMPLEMENTATION_PLAN.md#implementation-steps-for-broader-comparisons) ·
[Research log](docs/RESEARCH_LOG.md)

## 19. Continuous integration release and maintenance

Use the hashed developer lock for the exact local suite and the hosted Linux
and Windows gates. Rebuild in clean environments, validate installed wheel
behavior, run the declared source-distribution scope, and bind the manifest
and SBOM to the chosen commit. Track GitHub analyzer evidence independently
of source and platform tests. Re-run conformance and replay checks after
changes in tokenizer or backend dependencies.

The repository owner decides whether to publish after the full candidate
record is available. Update support and documentation with the resulting
exact measurements and retain the historical evidence for earlier releases.
[Validation evidence](VALIDATION.md) · [Release ledger](docs/STABLE_RELEASE_LEDGER.md)
