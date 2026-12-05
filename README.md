# Model Protocol Lab

[![CI](https://github.com/strmt7/model-protocol-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/strmt7/model-protocol-lab/actions/workflows/ci.yml)
[![Codecov](https://img.shields.io/codecov/c/github/strmt7/model-protocol-lab?label=Codecov&logo=codecov)](https://codecov.io/gh/strmt7/model-protocol-lab)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/strmt7/model-protocol-lab/badge)](https://scorecard.dev/viewer/?uri=github.com/strmt7/model-protocol-lab)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Cite](https://img.shields.io/badge/cite-CITATION.cff-informational)](CITATION.cff)
[![cocoindex-code](https://img.shields.io/static/v1?label=&message=cocoindex-code&color=555&logo=github&logoColor=white)](https://github.com/cocoindex-io/cocoindex-code)
[![caveman](https://img.shields.io/static/v1?label=&message=caveman&color=555&logo=github&logoColor=white)](https://github.com/JuliusBrussee/caveman)
[![crawl4ai](https://img.shields.io/static/v1?label=&message=crawl4ai&color=555&logo=github&logoColor=white)](https://github.com/unclecode/crawl4ai)

**Compare conversation formats on a local language model.**

Model Protocol Lab helps developers and researchers test how a fixed
checkpoint answers the same fixtures under different formats. It records
exact token IDs and response boundaries, tests a sole search winner on
held-out fixtures, and abstains when the evidence cannot support a choice.

The 29-family catalog covers ChatML, Llama, Gemma, Qwen, DeepSeek and
other conversation formats, with bounded variations in BOS tokens,
prefixes and thinking markers. It works with checkpoints already on disk
and writes deterministic reports for the recorded evidence.

Completed raw generations reach the requested token count without an
implicit EOS stop. The lab finds response boundaries as token-ID
subsequences and records the output beyond each boundary.
[Comparison with nearby tools](#how-this-differs-from-nearby-tools)

## Status

**Stable release remains pending.** CI tests Linux x86-64 with the full suite
and a 95% combined line-and-branch coverage gate. Cross-OS smoke checks
installation and the offline CLI on macOS and Windows. The Windows lane
installs the hashed HF test stack and runs the manifest's base layer.
Checkpoint template rendering uses a worker deadline on all three
platforms. Some MCP and doctor resource limits depend on OS capabilities.
[Validation commands, counts and support limits](VALIDATION.md) · [Status and implementation plan](docs/STATUS_AND_IMPLEMENTATION_PLAN.md)

A CPU run with SmolLM-360M selected native ChatML against two prefix
variants and passed two independently authored held-out fixtures.
The evidence record includes the exact-token replay and the tie and
abstention controls. [Real-checkpoint validation](docs/REAL_CHECKPOINT_VALIDATION.md)

The optional vLLM serving dependency is not release-qualified because
its supported CPU release pins a dependency with unresolved advisories.
The release policy records this independently of successful CPU inference
and hosted product tests. See the [status and remaining gates](docs/STATUS_AND_IMPLEMENTATION_PLAN.md).

## Contents

- [Quick start](#quick-start)
- [Documentation](#documentation)
- [What the report looks like](#what-the-report-looks-like)
- [Capabilities](#capabilities)
- [How this differs from nearby tools](#how-this-differs-from-nearby-tools)
- [How to interpret a result](#how-to-interpret-a-result)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Privacy](#privacy)

## Quick start

Python 3.11 or newer is required.

```sh
python -m venv .venv
# Activate the environment with your operating system's usual command, e.g.:
#   source .venv/bin/activate        # POSIX
#   .venv\Scripts\activate           # Windows
python -m pip install -e .
python -m model_protocol_lab catalog
python -m model_protocol_lab inspect examples/fixtures.json
```

Expected output — `catalog` prints the 29-family catalog as JSON
(first entry shown; 28 more follow), and `inspect` prints one summary
line for the fixture file:

```json
[
  {
    "name": "chatml",
    "bos": "",
    "user_prefix": "<|im_start|>user\n",
    "assistant_prefix": "<|im_start|>assistant\n",
    "turn_end": "<|im_end|>\n",
    "repeat_bos": false,
    "user_turn_end": null,
    "assistant_turn_end": null,
    "open_suffix": null
  }
]
```

```json
{"search_cases": 2, "held_out_cases": 2, "valid": true, "contamination": {"worst_tier": "clean", "pairs": []}}
```

(A `model-protocol-lab` console script is installed as an equivalent entry point.)

Two install notes. The `hf` extra pulls in PyTorch: on Linux the default
PyPI wheel is the CUDA build and downloads several GB of NVIDIA libraries
with it. For a CPU-only machine, install the CPU wheel first
(`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`),
then the command above reuses it. And the full test suite is a separate,
optional verification step — it is thorough rather than quick:

```sh
python -m unittest discover -s tests -t .   # optional; expect roughly 20–55 minutes
```

User route: to run a model you also need the optional dependencies and a trusted,
already-downloaded checkpoint directory (the adapter never downloads models):

```sh
python -m pip install -e ".[hf]"
python -m model_protocol_lab doctor --model path/to/checkpoint --dataset examples/fixtures.json
```

Contributors: development uses a separate, hash-pinned setup (the locks CI installs) — see [CONTRIBUTING.md](CONTRIBUTING.md). The installs on this page are the user route: they run the tool, they are not the development environment, and their results are not gate-equivalent. The dev toolchain is not needed to run the tool.

`doctor` validates the checkpoint assets and fixture file before any run and
never loads model weights. It even suggests the exact `run` command to use
next, with limits fitted to the checkpoint's declared context window. Read
[docs/USAGE.md](docs/USAGE.md) before running a model — boundary token IDs must
be established from the **actual checkpoint tokenizer**.

After selecting a format, `template export` and `template verify` check
its prompt bytes and input IDs before you use it in Transformers.
[Export a measured format](docs/USAGE.md#16-export-and-verify-a-transformers-template)

No checkpoint handy? Generate the synthetic sample report (a scripted backend
stands in for a model; clearly labeled, deterministic):

```sh
python examples/make_sample_report.py
# then open examples/sample-report/report.html in a browser
```

Prefer authoring fixtures in a spreadsheet? Write one row per fixture as CSV
and compile it to the strict schema with the search/held-out discipline
enforced at build time:

```sh
python -m model_protocol_lab fixtures build examples/fixtures.csv --output /tmp/mpl-fixtures.json
# (a fresh path: fixtures build never overwrites an existing file)
```

## Documentation

The documentation is organised in four parts — tutorials, how-to
guides, reference and explanation — and published as a site at
https://strmt7.github.io/model-protocol-lab/. The same pages live in
this repository under [docs/](docs/index.md), starting from the
[documentation index](docs/index.md); [docs/USAGE.md](docs/USAGE.md)
remains the complete command reference. To build the site locally:
`python -m pip install --require-hashes -r requirements-docs.txt`, then
`mkdocs build --strict` (the documentation toolchain's own pinned lock —
the same file the Docs workflow installs). The build tooling is documentation-only —
the package itself keeps zero runtime dependencies in the core install;
measuring a checkpoint requires the optional `hf` extra
(torch/transformers/safetensors/jinja2).

## What the report looks like

Open `examples/sample-report/report.html` to explore a synthetic run. The
decision banner gives the outcome. The candidate table and per-fixture grid
show where the formats differ. The held-out section shows what the selected
format did on the separate confirmation fixtures. Follow the token-budget
chart to see where shortening the recorded continuations changes the decision.
Sort tables with their column heading buttons. The report is a self-contained
HTML file. Optional diagnostics appear when
the run supplies their data. [Interpret a result](#how-to-interpret-a-result) · [Command reference](docs/USAGE.md)

## Capabilities

**Compare formats on isolated fixtures.** The 29-family catalog includes
ChatML, Llama 3/4, Gemma 2/3/4, Qwen3/3.8, DeepSeek V3/R1/V4.1,
Mistral v0.3/Large, Phi-4, GLM-4/4.5/5.3, Kimi K2/K3, Kolibri-1,
LFM2.5, Nemotron 3.5, Muse Glimmer, Muse Spark, Laguna 2.1, Ling-3.1,
K2-Horizon, Hy4, MiniMax-M3, and Nanbeige 4.2. `catalog` prints the installed
framing fields. `run --mutate` adds bounded variants and `--boundary-map`
supplies candidate-specific boundary IDs. `fixtures build` authors a split
from CSV, and `fixtures fuzz` exercises the format and split rules.
[Fixture authoring](docs/USAGE.md#9-authoring-fixtures-fixtures-build)

**Control CPU work and recover interrupted runs.** Use `--max-total-tokens`
for the recorded-token allowance. Use `--measure-forward-work` to count
positions submitted and returned by the primary CPU backend. Set
`--max-search-forward-positions`, `--max-held-out-forward-positions`, or
`--max-diagnostic-forward-positions` to admit work within a phase cap.
`--resume` reuses verified journal observations. [Run budgets and resume](docs/USAGE.md#5-run-a-bounded-experiment)

**Investigate an outcome.** Reports cover failure causes, the token-budget
frontier, held-out budget floor, and emulated stop-policy changes. The
prompt-boundary mismatch rate counts pairs whose combined text yields different
IDs when re-encoded. `--include-evidence` retains raw answer and token traces.
`doctor` checks local assets and boundary IDs, with optional
`--reference-model`, `--template-probe`, and `--portability-matrix` checks.
[Report interpretation](docs/USAGE.md#6-read-the-outputs) · [Diagnostics](docs/USAGE.md#8-experiment-diagnostics)

### Optional run diagnostics

Find fixture controls, resource requirements, and output contracts in the
[probe reference](docs/USAGE.md#8-experiment-diagnostics).

| Question | Flags |
| --- | --- |
| Do other checkpoints, numeric precision, or batching change the outcome? | `--transfer-model`, `--precision`, `--batch-invariance` |
| Which prompt details affect the decision? | `--perturb`, `--token-healing`, `--ws-scan`, `--template-robustness`, `--ablate-fields`, `--sensitivity-sweep`, `--max-drop-bytes`, `--token-depth-sweep`, `--max-drop-tokens` |
| Do framing, demonstrations, or history change instruction following? | `--hierarchy`, `--prefill`, `--synth-history`, `--few-shot`, `--deliforge`, `--fake-turn`, `--confidentiality`, `--history-frame` |
| How do answers and stopping differ between candidates? | `--stop-cause`, `--verbosity`, `--refusals`, `--scorer-lens`, `--choice-audit`, `--logprob-diagnostic`, `--confidence`, `--answer-collision` |
| Can candidates share token prefixes or reproduce the same input IDs? | `--aliasing`, `--cache-profile`, `--cache-profile-block-size` |
| Do answer formats and text representations change behavior? | `--structured`, `--tool-call`, `--numform`, `--field-order`, `--canonical-form`, `--record-notation`, `--invisible-chars`, `--confusable-skeleton`, `--compatibility-form`, `--enumeration-convention`, `--typographic-emphasis` |
| Does placement, surrounding context, or framing of the task change the answer? | `--position`, `--repeat`, `--distract`, `--leading`, `--dateline`, `--multiturn`, `--needle`, `--placement`, `--rotate`, `--density`, `--negation`, `--instruction-distance`, `--prune-sweep` |

### Review and portability tools

- `diff-reports` compares two experiments, including configuration changes
  and supported diagnostic sections. `diff-backends` compares emulated stop
  behavior on one token stream supplied with `--prompt-text`, `--output-text`,
  and `--stops`. `debug` steps through the protocol locally.
  [Comparing two runs](docs/USAGE.md#12-comparing-two-runs-diff-reports) · [Debugger](docs/USAGE.md#10-interactive-protocol-debugger-debug)
- `verify` re-derives supported results from stored evidence. Use
  `--determinism` with a local model for an execution replay.
  `model-protocol-lab pack` seals an evidence manifest, with optional
  `--include` files or `--report-pair-only`. Use `verify --bundle` and
  `--expect-digest` to compare against a digest stored separately.
  [Verification and packing](docs/USAGE.md#13-re-deriving-a-result-verify)
- `exec-backends` measures a local llama.cpp server or an offline vLLM
  engine (`--stack vllm`). `surface-noise` measures text perturbations for
  one prompt. [Serving execution](docs/USAGE.md#865-serving-stack-measurement-exec-backends) · [Surface noise](docs/USAGE.md#14-surface-noise-self-consistency-probe-surface-noise)
- `template export` and `template verify` check a Transformers template
  against local tokenizer assets. Checkpoint loading through the optional
  Hugging Face adapter supports scoped GPT-2 and Llama safetensors models.
  [Template parity](docs/USAGE.md#16-export-and-verify-a-transformers-template) · [Measured checkpoint support](docs/REAL_CHECKPOINT_VALIDATION.md)

## How this differs from nearby tools

The lab tests a specific question on one local checkpoint. It measures
changes to role framing and response boundaries, confirms a sole search
winner on separate fixtures or abstains, and verifies the exported format's
prompt bytes and token IDs. Promptfoo and Inspect AI cover broader evaluation
and record keeping. ChatSpec and gBench overlap with template structure and
paired prompt checks. The references detail what each tool measures.
[December 2 comparison](docs/RESEARCH_LOG.md#2026-12-02-comparison-refresh)

**Exact token sequences in, exact token sequences out.** General harnesses
work at the string and message level: lm-eval takes task prompt strings and
applies the checkpoint's chat template only when asked —
`--apply_chat_template` is an opt-in flag, not the default
([interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md)) —
and vLLM and llama.cpp render the model's Jinja template, though both also
accept pre-tokenized input. Hand-rendering to text and encoding with
`add_special_tokens=False` is Hugging Face's own documented workflow for
avoiding duplicated special tokens
([chat_templating](https://huggingface.co/docs/transformers/main/en/chat_templating)).
What this lab adds is the pairing: a catalog of hand-rendered hypotheses from
*other* format families — ChatML measured on a Llama checkpoint — each diffed
token-for-token against the checkpoint's own template rendering, as the
primary measurement object. The question "weights or formatting?" cannot be
answered by a run that only ever applies the model's own formatting.

**Boundary measurement after generation, not a stop rule.** Token-ID
stopping itself is established practice — vLLM's
[`stop_token_ids`](https://docs.vllm.ai/en/v0.23.0/api/vllm/sampling_params/)
stops on token IDs, and HF's `StopStringCriteria` matches token sequences
internally — so this lab claims no novelty for working at the token level.
String-level stop rules additionally ship mitigations for
string↔tokenization mismatches (e.g. lm-eval's `MultiTokenEOSCriteria`
"tokenizers suck" lookback,
[vLLM's stop-buffer holdback](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/v1/engine/detokenizer.py),
HF's
[`StopStringCriteria` overhang matching](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/generation/stopping_criteria.py)).
The difference here is the use: generation runs a fixed token budget, and
the response boundary is then located *post hoc* as an explicit token-ID
subsequence in the recorded output, with the text-level cross-check
(`boundary_text_match`) reported as a named diagnostic when the two
disagree — so a tokenization mismatch shows up as evidence in the report
instead of silently changing the result.

**Exactly-N generation as a default, not a capability.** lm-eval appends
EOS to its stop sequences (when the tokenizer declares one); vLLM and
llama.cpp stop on EOS by default but ship the opt-out (`ignore_eos`,
`--ignore-eos` alongside `--predict N`), so exactly-N generation is
available in all three. This lab differs only in its default: it generates
exactly N tokens and observes where the boundary fell, so backend stop
behavior never decides the measurement.

**Abstention instead of ranking.** The selection rule is Chow's reject
rule (1970) — the core of selective prediction — applied to a decision it
is not usually applied to: chat-format hypotheses. Exactly one candidate
passing every search fixture is selected and frozen before held-out
evaluation; ties and failures abstain, and the held-out set is never used
to break them. The same rule is re-applied per arm across the probe
battery, so each instrument reports a winner or an abstention rather than
a ranking. No harness surveyed for this section (lm-eval, HELM, promptfoo,
DeepEval, Inspect) ships that rule for format selection; there is no
leaderboard here.

**Behavioural template probing, not just static template scanning.**
Static Jinja template scanners already ship elsewhere — promptfoo's
[ModelAudit](https://www.promptfoo.dev/docs/model-audit/scanners/) checks
GGUF chat templates for SSTI patterns, and
[Guardana](https://github.com/guardana/guardana/releases/tag/v0.2.0) has a
chat-template rule — so this lab claims no novelty for scanning template
source. Two things differ here. The firewall is fail-closed *inside the
measurement path*: a denied template is never rendered by the lab, rather
than flagged by a separate audit. And the template is also probed
behaviourally: word-swap sentinel pairs detect *content-conditional*
logic — a template that renders differently depending on what the user
said. No equivalent behavioural probe was found in the Jinja sandbox
documentation, ModelAudit's scanner catalog, or Guardana's release notes
(checked 2026-11-04).

**Replay and mirror-recomputed diffs for result files.** Content hashing
and independent re-implementation are established practice (DVC-style
manifests; N-version programming). This lab points both at evaluation
artifacts: `verify` replays a stored `results.json` through independent
code paths, and `diff-reports` recomputes both sides with an independent
mirror before comparing — with records carrying answer digests only, by
default. One caveat travels with the claim: the `pack` bundle seal is
unsigned, and signed attestation (the SLSA/Sigstore standard) is strictly
stronger; the seal proves bit-integrity only when its digest is kept
separately.

**Split hygiene at the content level.** Group-aware splitting and n-gram
decontamination are prior art (scikit-learn's GroupKFold; lm-eval's
decontamination). The combination here is narrower: the loader rejects
*identical message sequences* across the search/held-out split — content
level, not just ID or group level — and the CSV fixture builder refuses to
write a leaky file, round-tripping its output through the strict loader
before anything is saved.

**Falsification rules frozen in advance, denominators in the output.**
Each probe ships the falsification rule it was frozen with, its control
arms, and its denominators and abstention counts in the instrument's own
output, by default. "Frozen in advance" is the accurate phrase: the rules
are fixed in code and docs before a run, but they are not registered with
any independent registry, and no OSF-style pre-registration is claimed.

**Dynamic prompt probing next to static prompt scoring.** ctxray
([github.com/ctxray/ctxray](https://github.com/ctxray/ctxray), MIT, checked
2026-10-19) scores prompts deterministically from 30+ static features in
<50ms with zero LLM calls — the static tier. This lab's `surface-noise`
probe is the dynamic tier: it *executes* the prompt under a frozen set of
surface-noise perturbations and reports a per-operator verdict-stability
vector with minimal-flip counterfactuals — a measurement ctxray explicitly
does not do. The reported "nearest observed flip" is an upper bound over
the searched subset, never a guarantee; the academic precedents are CoIPO
(arXiv:2603.03314) — a training method for intrinsic prompt-noise
resistance, with its NoisyPromptBench benchmark — and the 2026 PCE
minimal-flip counterfactuals work (arXiv:2601.03156), both cited, not
claimed over.

**What this lab does not do:** benchmark general model quality, recover a
model's training template, serve inference, or train anything. The bundled
fixtures demonstrate the schema; they are not a scientifically sufficient
benchmark.

## How to interpret a result

`compatible_on_fixture_set` means the sole search winner also passed the
held-out cases for this configuration. `ambiguous` means several candidates
passed search. `no_candidate` means zero candidates passed search. Aggregate
comparisons require complete observations.

By default the primary measurement uses float32, greedy selection, and
full-prefix recomputation through the requested output length. EOS stays
in the raw continuation. `run --request-cache` opts into a fresh CPU cache
per request. `run --precision` adds a bfloat16 comparison. For CPU cost,
read the measured forward positions alongside the recorded prompt and
continuation IDs. [CPU forward work and caps](docs/USAGE.md#5-run-a-bounded-experiment)

## Repository layout

```text
model_protocol_lab/       Renderer, evaluator, catalog, loader, experiment, reports, CLI
tests/                    Core, workflow, adapter-integration, e2e and sample-report tests
examples/                 Fixture files (JSON + CSV) and a byte-deterministic sample report
docs/                     Usage, FAQ, research log, security guidance, site source
.github/workflows/       CI: lint, typecheck, tests on 3.11-3.13, packaging
DEVELOPMENT_PLAN.md       Architecture, milestones, test matrices and release gates
VALIDATION.md             Verification evidence and limitations
CHANGELOG.md              What changed and when
```

## Contributing

Contributions are welcome — start with [CONTRIBUTING.md](CONTRIBUTING.md)
for the development setup, the exact verification gate every change must
pass, and the conventions (evidence over claims, determinism, a stable
public CLI). Questions and problem reports follow [SUPPORT.md](SUPPORT.md);
security reports never go in public issues — see [SECURITY.md](SECURITY.md),
which points to the full policy in [docs/SECURITY.md](docs/SECURITY.md).
Discussion in project spaces follows [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Privacy

Reports stay on the local filesystem. By default, `results.json` excludes
raw observations and recorded answer text from the text-bound probes.
`--include-evidence` adds potentially sensitive token IDs, generated
text and traces. Summary metadata, candidate names, format markers and
fingerprints remain in the default JSON.

The `progress.jsonl` recovery journal retains full observations even
when the report pair is redacted. The default bundle includes the
journal when it is present. To share a redacted pair, inspect the
JSON and HTML, then use `model-protocol-lab pack REPORT_DIR
--report-pair-only`. The bundle preserves their selected evidence
profile. Keep reports, weights, credentials and personal configuration
out of source control.

See [docs/SECURITY.md](docs/SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under MIT — see [LICENSE](LICENSE). If you use this software, please cite it via [CITATION.cff](CITATION.cff).
