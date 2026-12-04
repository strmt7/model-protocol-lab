# Architecture

Model Protocol Lab tests how conversation framing affects a local model. It
keeps the checkpoint, task, and generation settings fixed while rendering
different chat formats. A format that recovers an exact answer and response
boundary on the held-out fixtures establishes compatibility for that model,
format, and fixture set. A failed trial establishes that outcome only for the
tested conditions. [Usage and interpretation](../USAGE.md)

## Data flow

1. **Validate fixtures.** Load bounded JSON or CSV input. Validate the message
   order and keep fixture IDs, groups, and identical message inputs from
   crossing the search and held-out split.
2. **Construct prompts.** Render each catalog candidate or configured mutation
   against each search conversation. Encode the rendered text into exact token
   IDs. The candidate defines the markers and whitespace the model receives.
3. **Measure search.** Run each request through the local adapter with a stable
   fixture seed and an explicit new-token limit. Record exact-answer equality
   and token-ID boundary presence as distinct fields.
4. **Freeze the winner.** One candidate must pass both checks on every search
   fixture to advance. The run abstains on ties or an empty winning set.
   Held-out confirmation evaluates that one frozen format.
5. **Export evidence.** Write `results.json` and self-contained `report.html`.
   The default JSON projects raw observations and probe-specific evidence
   into a public view. Use `--include-evidence` to retain the observations
   needed for deeper offline replay. The progress journal stays local to the
   run directory and records completed work as it arrives.

## Components

| Responsibility | Entry point or module | Contract |
| --- | --- | --- |
| Fixture admission and authoring | `datasets`, `fixtures build`, `fixtures fuzz` | Normalize and validate inputs, then produce an isolated split with explicit case identities. |
| Format rendering | `catalog`, `core.Format.render` | Frame an alternating conversation ending in a user turn and open the assistant reply. |
| Local model execution | `backends.LocalHFBackend` | Load local GPT-2 or Llama safetensors and a local tokenizer. Return raw greedy continuation IDs and preserve EOS tokens. |
| Candidate measurement | `core.evaluate`, `experiments_core.run_experiment` | Measure one candidate or the complete search and held-out procedure. Preserve incomplete observations and refuse invalid replay input. |
| Optional probes | `run` probe flags | Recompute diagnostics from recorded cells or run comparison arms under their documented fixture and resource rules. |
| Serving measurement | `exec-backends` | Probe stack, weights and configuration identity before measuring a loopback llama.cpp endpoint or an offline vLLM engine. Keep serving results under that identity. |
| Evidence output and review | `verify`, `pack`, `diff-reports`, `diff-backends` | Re-derive supported conclusions from retained evidence, seal a file manifest, compare report sections, or compare emulated stop policies. |
| Template parity | `template export`, `template verify` | Export a versioned Transformers template and check rendered bytes, input IDs, and boundary metadata from local assets. |
| Agent integration | `model-protocol-lab-mcp` | Expose the stdlib-only surface-noise tools and their records over MCP. |

The command list and option reference live with the current CLI. Each probe's
design and limitations are indexed with the architecture decisions.
[Usage](../USAGE.md) · [Architecture decisions](adr-index.md)

## Run and cancellation ownership

The `run` command owns the cancellation event and progress journal. Each
completed or attempted observation is recorded in evaluation order. The
journal binds the backend, candidate definitions, fixture split, and
measurement settings. Resume reuses validated observations and keeps their
original request seeds. A resumed result records how many cells were reused
and how many were generated in that invocation.

With a recorded-token cap, the ledger admits a planned request using its prompt
size and output limit and accounts for retained IDs. The optional primary CPU receipt
counts positions submitted to model forwards and the positions that returned.
It includes padding, scoring, and repeated full-prefix computation. Per-phase
caps govern search, held-out confirmation, and diagnostics independently.
Recovery consumes zero new forward positions for reused cells. Auxiliary
backend instances follow their own execution boundaries.

The opt-in CPU cache reuses key and value tensors within an eligible
request. Its receipt separates prefill from subsequent forwards and counts
the actual submitted positions. The cache ends with that request. Replay
checks both the generation policy and stored observations before reuse.

An optional probe shares the cancellation event where its execution path
supports cooperative stops. An interrupted probe may leave an unavailable
observation while completed search and held-out work remains usable. Probes
that rerun search compare against the search decision. They retain the
recorded run label so held-out confirmation remains visible.

The serving adapter publishes its engine and identity together. If a
synchronous operation finishes after cancellation, that observation stays
unmeasured and the adapter starts no follow-up request for it.
[Run budgets and resume](../USAGE.md#5-run-a-bounded-experiment) ·
[Implementation evidence](../STATUS_AND_IMPLEMENTATION_PLAN.md#architecture-review-and-implementation-steps)

## Evidence and release boundaries

| Record | What to check |
| --- | --- |
| Configuration digest and journal | Confirm the replay uses the same backend, fixture split, candidate definitions, seed, limits and measurement policy. |
| Report pair | Check the recorded HTML SHA-256 and use `verify` to re-derive conclusions for the evidence present in the JSON. Redaction can make some checks unavailable. |
| Sealed bundle | Check the archive manifest, digests and enclosed report. Choose a report-pair-only bundle when a recipient needs the reports without the journal. |
| Rehearsal manifest and SBOM | Match the whole artifact set to the source commit and reproducible build. Read the source-distribution and installed-wheel results separately. |

A pinned result establishes evidence for its exact checkpoint revision,
runtime, device, generation settings and fixtures. The compatibility,
performance and verification claims in the documentation name those
inputs. Package tooling, research crawlers, and documentation builders
run from a checkout with their own lock files. The local wheel can show
help, inspect fixtures and verify reports without loading a model.
[Independent verification](../USAGE.md#13-re-deriving-a-result-verify) ·
[Release evidence](../STABLE_RELEASE_LEDGER.md#3-local-release-rehearsal)

## Trust boundaries

Local model loading admits safetensors and built-in model architectures.
Chat-template checks scan input templates and isolate rendering in a bounded
worker. The serving HTTP client is restricted to the locally configured
llama.cpp endpoint. Imported reports are data. The verification and packing
tools check the stored evidence or file digests within their stated scopes.
[Security and data handling](../SECURITY.md)

## Where the records live

- Start a run or diagnose its output. [Usage](../USAGE.md) · [FAQ](../FAQ.md)
- Find a measured runtime and the exact evidence. [Checkpoint validation](../REAL_CHECKPOINT_VALIDATION.md) · [Validation record](https://github.com/strmt7/model-protocol-lab/blob/main/VALIDATION.md)
- Review the design sources and comparison history. [Architecture decisions](adr-index.md) · [Research log](../RESEARCH_LOG.md)
- Follow the latest work and release gates. [Status and implementation plan](../STATUS_AND_IMPLEMENTATION_PLAN.md) · [Changelog](https://github.com/strmt7/model-protocol-lab/blob/main/CHANGELOG.md)
