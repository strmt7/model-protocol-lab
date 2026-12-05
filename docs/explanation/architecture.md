# Architecture

Model Protocol Lab measures how conversation framing changes a local model's
response. A run varies the format while holding the checkpoint, fixture, and
generation settings fixed. The compatibility verdict applies to the tested
checkpoint, format, and fixtures. [Usage and interpretation](../USAGE.md)

## Measurement and evidence

1. **Validate inputs.** Admit bounded JSON or CSV from a regular file. Validate
   message order, then enforce disjoint IDs, groups, and identical conversations
   between search and held-out fixtures.
2. **Measure search.** Render each candidate against the search fixtures. The
   evaluator sends exact prompt IDs and fixture-derived seeds to the backend.
   It records answer equality and response-boundary detection independently.
3. **Confirm the frozen candidate.** Search advances one candidate if it passes
   both checks on every search fixture. Search abstains on ties or an empty
   winning set. The held-out step measures only that frozen candidate. Optional
   probe comparisons use the search decision as their baseline. The report keeps
   the actual held-out outcome as the run decision.
4. **Write evidence.** The journal records observations as they finish. The
   export writes `results.json` and a self-contained `report.html`. The evidence
   option retains the raw inputs needed for deeper offline checks. Default
   exports retain the summary and redact raw answer text.

## Component boundaries

| Responsibility | Entry point or module | Contract |
| --- | --- | --- |
| Command declarations | `cli_parser` | Construct the argument parser and convert pure boundary arguments without importing execution or report orchestration. The historical `cli` imports remain aliases. |
| Command execution | `cli.main`, `cli.console_main` | Dispatch validated arguments, own cancellation and preserve the console exit and stream contracts. |
| Fixture admission and authoring | `datasets`, `fixtures build`, `fixtures fuzz` | Normalize and validate inputs with explicit case identities and an isolated split. |
| Format rendering | `catalog`, `core.Format.render` | Frame an alternating conversation that ends in a user turn, then open its assistant reply. |
| Local model execution | `backends.LocalHFBackend` | Load a local tokenizer and supported safetensors. Return raw greedy continuation IDs including any generated EOS token. |
| Candidate measurement | `core.evaluate`, `experiments.run_experiment` | Evaluate one candidate or orchestrate search and confirmation. Keep incomplete rows and validate replay inputs. |
| Optional probes | `run` diagnostic flags | Reuse recorded observations or measure new arms under their specified fixtures and resource limits. Withhold comparisons when their required population is unavailable. |
| Report comparison | `diff-reports` | Compare recorded evidence from two runs by section, including protocols and the availability of each side. |
| Serving measurements | `exec-backends`, `diff-backends` | Execute serving checks after identifying the stack, weights, and configuration. With `diff-backends`, replay stop rules over supplied text using the local tokenizer. |
| Evidence review | `verify`, `pack` | Re-derive supported conclusions from retained observations and seal report files with a manifest of digests. |
| Template parity | `template export`, `template verify` | Export a versioned Transformers template and check rendered bytes, input IDs, and boundary metadata. |
| Agent integration | `model-protocol-lab-mcp` | Expose the stdlib-only surface-noise tools and their records over MCP. |

The current CLI reference and probe designs list the input domains and
comparability requirements. [Usage](../USAGE.md) · [Architecture decisions](adr-index.md)

## Search decisions

Primary search and diagnostic comparisons use the same decision rule for
passing candidates. One candidate advances. Ties and an empty passing set
lead to abstention. A diagnostic first checks whether its observations can
support a comparison. When stop-policy analysis excludes every candidate,
it records the comparison as unavailable with the excluded names. The
independent verifier derives the original search decision through its own
implementation.

## Run, resource, and cancellation ownership

The `run` command owns the cancellation event and progress journal. The journal
binds the backend identity and settings, candidate definitions, and fixture
split. Resume uses validated observations with their original request seeds.
The result reports reused cells and cells generated during the invocation.

The retained-token ledger admits requests using their prompt sizes and output
limits. The primary CPU backend can separately count submitted and returned
forward positions and enforce independent caps for search, held-out work, and
diagnostics. Forward work includes batch padding, scoring, and repeated prefix
computation. CPU request caching keeps key and value tensors inside a single
request. The journal binds the cache policy, and reused observations consume
zero new forward positions. Auxiliary backends own their resource limits.

The local backend lock covers admission through request completion. Shutdown
waits for admitted work and then clears the loaded components. A queued call
checks readiness under the same lock. The MCP server serializes each full sweep,
including backend construction and release. Its writer preserves reply order
while stdin handles cancellation and EOF. A cooperative cancellation can
leave an optional section unavailable while the completed search remains usable.
For a synchronous CPU serving request completed after cancellation, the adapter
records no measured outcome and starts no follow-up request.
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

The model adapter admits local safetensors and built-in architectures. Template
checks scan admitted template text and render it in a bounded worker. The serving
HTTP client uses its configured loopback llama.cpp endpoint. Imported reports
are data. Verification checks observations or file digests within the evidence
available in the report. [Security and data handling](../SECURITY.md)

## Where the records live

- Start a run or interpret its output. [Usage](../USAGE.md) · [FAQ](../FAQ.md)
- Find measured runtimes and exact evidence. [Checkpoint validation](../REAL_CHECKPOINT_VALIDATION.md) · [Validation record](https://github.com/strmt7/model-protocol-lab/blob/main/VALIDATION.md)
- Review design decisions and comparison history. [Architecture decisions](adr-index.md) · [Research log](../RESEARCH_LOG.md)
- Follow work and release gates. [Status and implementation plan](../STATUS_AND_IMPLEMENTATION_PLAN.md) · [Changelog](https://github.com/strmt7/model-protocol-lab/blob/main/CHANGELOG.md)
