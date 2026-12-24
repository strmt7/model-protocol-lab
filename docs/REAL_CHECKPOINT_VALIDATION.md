# Real-checkpoint validation

## Native ChatML on CPU (2026-11-30)

The lab selected native ChatML from three candidates on a public
SmolLM-360M-Instruct checkpoint. ChatML passed both search fixtures.
Each assistant-prefix variant passed one. The run froze ChatML and
then passed both independently authored held-out fixtures. Every
fixture in this cohort supplied two short demonstrations in its
conversation history. The finding covers these fixtures and this
checkpoint revision on CPU.

The lab ran from `eb673e4f933af29c7a4300d067a686a0e198ec29`
through its local Hugging Face adapter using float32, PyTorch 2.15.0
and Transformers 5.22.1 on Linux x86-64. We acquired the
Apache-2.0 checkpoint separately, pinned revision
`f208704b329bb362d3df06b0da251075b17ab7b0` and checked the
safetensors SHA-256 against the upstream LFS digest. For every
fixture in both cohorts, the shipped ChatML renderer produced the
same prompt IDs as the checkpoint's own tokenizer template. The
native end-of-turn token and EOS are both ID 2.
[Checkpoint revision](https://huggingface.co/HuggingFaceTB/SmolLM-360M-Instruct/tree/f208704b329bb362d3df06b0da251075b17ab7b0)

| Cohort and arm | Search exact answer + boundary | Held-out | Decision |
| --- | --- | --- | --- |
| Single turn, native only | ChatML 0/2 | Untouched | `no_candidate` |
| Single turn, with mutations | 0/2 for each of three candidates | Untouched | `no_candidate` |
| Single turn, non-native Llama 3 | 0/2 | Untouched | `no_candidate` |
| Multi-turn, native only | ChatML 2/2 | 2/2 | `compatible_on_fixture_set` |
| Multi-turn, with mutations | ChatML 2/2, prefix variants 1/2 each | 2/2 | `compatible_on_fixture_set` |
| Multi-turn tie control | ChatML 1/1, prefix-trim 1/1, prefix-newline 0/1 | Untouched | `ambiguous` |

The tie control reused the first previously measured search fixture
on which two candidates passed, ordered by fixture ID. A separate
preflight refusal with a one-token total cap exited 1 with
`run_budget_exceeded_preflight` and wrote no complete report. Both
cohorts and their expected answers were frozen before their own
inference. The first single-turn result remains part of the evidence.

The six completed reports were sealed alongside their fixtures and
protocols. Each bundle passed all 15 verification checks. A separate
replay of the multi-turn comparison reproduced all six search
continuations token for token. Replay covers the stored search
observations. The held-out record comes from the original confirmation
stage. The recorded protocols use explicit file-and-digest entries for
checkpoint checksums. Repeating the campaign with those entries produced
six byte-identical report pairs.
[Machine-readable results and digests](evidence/2026-11-30-rr13/rr13-results.json)

A same-wheel repeat on `54f666b` ran native-only ChatML and the
three-candidate search with the same four multi-turn fixtures,
checkpoint, seed and token limits. The native-only run recorded 274
prompt and output tokens across four cells. The expanded run recorded
542 across eight. Both selected ChatML and passed both held-out
fixtures. The shared ChatML search and held-out observations matched
exactly. On this cohort, the extra candidates added 268 tokens to
the same decision.
[Lab source](https://github.com/strmt7/model-protocol-lab/commit/54f666ba8677ee1db3fb347cd7014916a0fb4ffe)

### Reproduce the multi-turn comparison

Install the hashed `dev-hf` requirements and use the local checkpoint
files listed in the results. Set `MPL_MODEL` to the checkpoint directory
and `MPL_EVIDENCE` to the directory containing the fixture and protocol
files. Run from the source revision above.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m model_protocol_lab run \
  --model "$MPL_MODEL" --dataset "$MPL_EVIDENCE/rr13-demo-fixtures.json" \
  --family chatml --mutate --boundary-ids 2 --max-context 256 \
  --max-new-tokens 12 --max-total-tokens 4096 --seed 0 --device cpu \
  --include-evidence --output rr13-demo
python -m model_protocol_lab pack rr13-demo --output rr13-demo.bundle.zip \
  --include "$MPL_EVIDENCE/rr13-demo-fixtures.json" \
  --include "$MPL_EVIDENCE/rr13-demo-protocol.json"
python -m model_protocol_lab verify --bundle rr13-demo.bundle.zip \
  --expect-digest ade5551aa7f6cd9a0a9a0fe507662d93b258b66e39a45add9480f5d1e2389f06
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m model_protocol_lab verify rr13-demo \
  --determinism --model "$MPL_MODEL" --max-context 256 --device cpu
```

The single-turn and tie inputs use the same adapter and budget. Their
fixture files and protocol settings are retained with the result.
[Single-turn fixtures](evidence/2026-11-30-rr13/rr13-fixtures.json) · [Single-turn protocol](evidence/2026-11-30-rr13/rr13-protocol.json) · [Multi-turn fixtures](evidence/2026-11-30-rr13/rr13-demo-fixtures.json) · [Multi-turn protocol](evidence/2026-11-30-rr13/rr13-demo-protocol.json) · [Tie fixtures](evidence/2026-11-30-rr13/rr13-tie-fixtures.json)

## Transformers template export on CPU (2026-12-02)

The first export target uses Transformers 5.22.1 on the pinned
SmolLM tokenizer. The export and reload each matched seven prompt
byte strings and all their input IDs. The cases comprise three
built-in golden prompts and the four pinned multi-turn fixtures.
The format is native ChatML with scalar EOS ID 2.
[Export procedure](USAGE.md#16-export-and-verify-a-transformers-template)

A separate CPU float32 control fed the emitted chat template to
the target tokenizer and compared its generated IDs with the raw
trace from the exact 3c2bf4e wheel. The four length arms each matched
all 12 raw IDs. Each EOS-stopped arm retained the first response
token and completing EOS. Decoding the prefix before EOS produced
the same answer as the lab's raw trace on all four cases.

| Fixture | Prompt IDs | Stopped IDs | Retained answer |
| --- | --- | --- | --- |
| Search copy | 51 | `[16591, 2]` | blue |
| Search next digit | 61 | `[38, 2]` | 6 |
| Held-out letter count | 56 | `[36, 2]` | 4 |
| Held-out animal class | 58 | `[14833, 2]` | bird |

The comparison used greedy decoding, cache disabled, the same
tokenizer files and a 12-token cap. The length control cleared
the target's loaded default EOS. The stopped run set EOS 2. The
actual command emitted the same contract bytes that the independent
target comparison used.
[Hashes and CPU traces](evidence/2026-12-02-template-export.json) · [Reference wheel commit](https://github.com/strmt7/model-protocol-lab/commit/3c2bf4e6e6339c7ecce0ed4d2f4b1566f3140364)

## Frozen TinyLlama Llama 3 battery on CPU (2026-12-01)

The cloud run completed the TinyLlama row interrupted during Cycle 240.
It used the same `TinyLlama-1.1B-Chat-v1.0` weight revision, fixture
bytes, Llama 3 prompt variants, eight boundary IDs, seed 0, and a
64-token output budget. Every generation ran on CPU in float32.
[Checkpoint revision](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/tree/fe8a4ea1ffedaf415f4da2f062534de366a451e6)

All 60 search cells completed, and each of the five candidates scored
0/12 on the exact-answer and token-boundary check. The decision was
`no_candidate`, so selection did not reach held-out evaluation. All 60
generations retained 64 tokens, for 7,993 tokens including inputs. The
post-hoc stop audit classified 41 as EOS, eight as a stop string, and
11 as max length. The failure taxonomy classifies 41 generations
`eos-without-boundary` (the boundary sequence absent) and 19
`no-boundary-in-N`; that label covers both a missing boundary and a
present boundary with a wrong answer, and the retained records do
not separate the two, so no boundary-occurrence count is claimed
for those 19.

The run used commit `081814e`, Python 3.12.14, Torch `2.15.0+cu132`, and
Transformers 5.22.1 with two threads on an Intel Xeon Platinum 8573C. It
took 4,871 seconds on the shared host. This runtime recognizes the
model-declared EOS ID 2, which can change diagnostic classifications
relative to earlier CPU runs. [Source commit](https://github.com/strmt7/model-protocol-lab/commit/081814ef503021682c802a0b17cce8aeadfd435b)

Independent checks reconciled the chained journal, tokenizer IDs,
exact-answer comparisons, decoded-prefix stop counts, and report hashes.
Replaying the first and last search cells on the same host reproduced
all 128 output IDs. The redacted report and its bundle both verified.
The bundle contains the fixture file and report pair.
[Measurement record](evidence/2026-12-01-tinyllama/measurement.json)

Set `MPL_R2_MODEL` to the verified local checkpoint, `MPL_R2_FIXTURES`
to the exact fixture file from the appendix, and `MPL_R2_REPORT` to a new
output directory.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m model_protocol_lab doctor --model "$MPL_R2_MODEL" \
  --boundary-ids 529,29989,29872,327,29918,333,29989,29958
python -m model_protocol_lab run \
  --model "$MPL_R2_MODEL" --dataset "$MPL_R2_FIXTURES" --family llama3 \
  --mutate --stop-cause --max-context 2048 --max-new-tokens 64 --seed 0 \
  --device cpu --boundary-ids 529,29989,29872,327,29918,333,29989,29958 \
  --output "$MPL_R2_REPORT"
```

### Restart after a killed TinyLlama process

Commit `e0ec1a3` used the same checkpoint and CPU environment for a
restart check. The fixture file contained the first four search cases
and the first held-out case from the appendix. The command used the base
`llama3` candidate, the same boundary IDs, seed 0, and a 12-token limit.
The compact fixture file's SHA-256 was
`a6848d42a5f0bfbdbe8d31539503060f5a59dc816bbe47b2104b38edb5b706bc`.
[Source commit](https://github.com/strmt7/model-protocol-lab/commit/e0ec1a318f12474b05970cfdfe4ea21afd204c14)

A concurrent resume returned `resume_in_progress`. The test killed
the owning process after two complete cells and removed the last
newline from the journal. `--resume` preserved the first cell's bytes
and generated the remaining three. All four observation records and
48 output IDs matched a fresh run in the same environment. Both report
pairs verified and recorded `no_candidate`, with zero held-out cells.

## Earlier CPU campaigns (2026-11-05 and 2026-11-08)

This section records the lab's first executed runs against real
(non-synthetic) checkpoints: what was acquired, what the shipped
adapter did with it, and what the shipped instruments measured.
Every number below traces to an executed run record: per-row
evidence records for the seven cycle-235/240 rows are committed
under `docs/evidence/2026-11-05-r2-matrix/` (digest-bound to the
banked `results.json` and `report.html` for each row), the
2026-12-01 TinyLlama llama3 record is
`docs/evidence/2026-12-01-tinyllama/measurement.json`, and
commands and seeds are retained with the cycles' work logs.
Per-observation `boundary_found` values were not retained
(results carry digests only), so taxonomy labels that conflate
a missing boundary with a wrong answer support no
boundary-occurrence count. Cycle 240 (2026-11-06 →
2026-11-08) executed the remainder rows cycle 235 left: five
of its six rows completed and are recorded below; the sixth is
named in the remainder section with the evidence of why it did
not. Nothing here is a benchmark, a
model-quality ranking, or a comparison against other tools: the
fixtures are strict exact-answer probes, and the measurements
describe format/boundary behaviour of fixed weights under the
lab's own protocol.

## Environment and constraints

- Host: 4-core AMD EPYC 9D25, 7.7 GiB RAM, no GPU. All runs on
  CPU, in the project's `.venv` (torch 2.15.0+cpu,
  transformers 5.22.1), through the shipped `LocalHFBackend`:
  local files only, safetensors only, float32, greedy decoding,
  no KV cache (full-prefix recompute), exactly-N generation.
- Checkpoints were acquired out-of-band (the lab never downloads
  by design) into a directory outside this repository; weights
  are never committed. Revision pins and SHA-256 digests below
  make each row re-derivable by anyone who acquires the same
  checkpoint revision.

## Acquisition record

| Checkpoint (HF repo) | Revision | Weights (bytes) | Weights SHA-256 | Architecture |
|---|---|---|---|---|
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | 548,105,171 | `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` | gpt2, 12 layers, n_embd 768, window 1024 |
| `openai-community/gpt2-medium` | `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` | 1,519,984,962 | `fc5a354a19255ad494f3d71549390baca1ccf61d1d822b9408971705c687c9cd` | gpt2, 24 layers, n_embd 1024, window 1024 |
| `openai-community/gpt2-large` | `32b71b12589c2f8d625668d2335a01cac3249519` | 3,247,159,078 | `5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce` | gpt2, 36 layers, n_embd 1280, window 1024 |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | 2,200,119,864 | `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933` | llama, window 2048, vocab 32000, BOS 1 / EOS 2 |

Gated rows (owner licence decision recorded 2026-11-05 — the
licences will be accepted; the rows are in scope but were not
executed this cycle):

- `meta-llama/Llama-3.2-1B-Instruct` — inside the adapter's
  reach, but gated download needs HF authentication as the
  owner and no HF token exists on this machine yet (checked:
  no `HF_TOKEN` in the environment, no hub token file). Parked
  on token delivery through the owner's credential flow.
- `meta-llama/Llama-3.2-3B-Instruct` — additionally, its float32
  weights alone (~12.4 GB) exceed this host's RAM, so the
  primary-dtype battery cannot run for this row here regardless
  of licensing.
- Gemma rows — the owner will accept Google's licence, but the
  shipped adapter accepts only `gpt2`/`llama` configurations;
  Gemma architectures are outside its reach at any licence
  state. Adapter breadth is a separate program item; no Gemma
  weights were downloaded.

GPT-2 XL (1.5B) was not acquired: ~6.0 GB of float32 weights
leaves no safe headroom on a 7.7 GiB host.

## Adapter verdicts

`doctor` returned verdict `ok` for all four acquired
checkpoints (asset layout, weight headers, tokenizer and the
configured boundary verified). Load-and-generate through the
adapter is proven by executed runs for `gpt2` (full battery
below, cycle 235), for `gpt2-medium` and `gpt2-large` (full
battery, cycle 240 below), and for TinyLlama-1.1B-Chat (a
two-fixture smoke run in cycle 235: fp32 RSS ~4.56 GB; results
and report written; backend fingerprint
`sha256:0ac30fca97222743e85ac1aaa…`; and its full chatml
battery row in cycle 240 below). Cycle 235's version of this
section stated gpt2-medium and gpt2-large as doctor-verified,
generation-unproven; the cycle-240 rows below supersede that
statement with executed evidence.

## Native-template results (doctor instruments)

- The three GPT-2 checkpoints ship no chat template:
  `template_conformance` reports `no_template_declared`, the
  firewall `no_template`, and the behavioural template probe
  `no_template`. Marker isolation: 1 special token, isolation
  rate 1.0 (576 probes).
- TinyLlama-1.1B-Chat ships a template (SHA-256
  `66291cf0045c2425a3a667cf3cbb7af2b11f09e025c02f97245323ab79119362`).
  It is a Zephyr-style template — `<|user|>`, `<|system|>`,
  `<|assistant|>` role markers, turns terminated by the EOS
  token — and matches no family in the lab's catalog, so the
  `run` families below are hand-rendered hypotheses for this
  checkpoint too; its native surface is what the doctor
  instruments measure. The template firewall reports
  `allowed`. The behavioural template probe's cycle-235 run
  against this template exercised nothing: every pair's first
  render raised (`render_error` for all 8 pairs, 10 renders).
  That record is vacuous evidence, and the cause was the lab,
  not the checkpoint: the render worker loaded a bare
  `tokenizer.json` and plumbed only `bos_token`, so
  `eos_token` — referenced in every branch of this template —
  was undefined in the Jinja environment and every render
  raised `UndefinedError`. The shipped probe then reported
  that outcome as `ok`; both defects are fixed (declared
  specials are plumbed through the render session, and an
  all-render-error probe now reports inconclusive). Re-run
  with the fixed instrument on 2026-12-16
  (`docs/evidence/2026-12-16-template-probe/doctor_tinyllama.json`):
  all 8 frozen word-swap pairs exercised, **clean 8/8**,
  40 renders, `findings: []`, both role arms `unchanged`.
  The record was re-banked on 2026-12-18 under probe protocol
  version 2 (the inconclusive aggregation gained the
  unverifiable/dropped classes and the role-arm denominator,
  BH17-23): same outcome -- clean 8/8, 40 renders, no
  findings -- with the checkpoint's declared specials now
  recorded in the report (`bos`/`eos`/`pad`/`unk`).
  Scoped to that probe set, the template shows no
  content-conditional logic outside the swapped span and no
  in-span content mismatch. Template conformance on the
  cycle-235 chatml inputs likewise recomputes in full
  (`conformance_tinyllama_chatml.json` in the same evidence
  directory): 36/36 diffs computed, where the cycle-235
  record carried 36/36 unavailable.
  Marker isolation on this tokenizer: 3 special tokens,
  isolation rate 0.875.

## The battery (frozen settings)

Per checkpoint: `run --family chatml` and `run --family
llama3`, each with `--mutate --stop-cause`, 64 new tokens,
seed 0, on a dedicated fixture set authored for this cycle
(12 search + 6 held-out exact-answer items; SHA-256
`043c1cd7300bd1f8f3ed8ab32af96b0838da0be97320fc7df4729b6462e464f6`;
the full set is reproduced in the appendix). Each candidate
was measured with its own format's genuine closing marker as
the boundary, tokenized by the checkpoint's tokenizer and
verified with `doctor` (GPT-2: chatml boundary
`[27, 91, 320, 62, 437, 91, 29, 198]`, llama3
`[27, 91, 68, 313, 62, 312, 91, 29]`; TinyLlama: chatml
`[529, 29989, 326, 29918, 355, 29989, 29958, 13]`, llama3
`[529, 29989, 29872, 327, 29918, 333, 29989, 29958]`).
Selection statements come from the search split only; the
held-out split is read only for a frozen winner.

### GPT-2 (124M) — both rows completed

| Family | Candidates | Generations | Exact-and-boundary passes | Decision | Wall time |
|---|---|---|---|---|---|
| chatml | 3 | 36 (3 × 12 search) | 0/12 per candidate | `no_candidate` | 1,365 s |
| llama3 | 5 | 60 (5 × 12 search) | 0/12 per candidate | `no_candidate` | 2,808 s |

Run records: chatml backend fingerprint
`sha256:b12161f729aa6ee0f2b56dd53…`, configuration digest
`sha256:7660973f5cf7f53d117a481c3…`; llama3 configuration
digest `sha256:6fed5f3fcd682a7170d07b8d3…` (same backend
fingerprint — same checkpoint and environment).

What the instruments recorded, per family:

- **Failure taxonomy:** every one of the 96 generations is
  classified `no-boundary-in-N`. That label covers both a
  missing boundary sequence and a present boundary with a
  wrong answer; the retained records carry no
  per-observation `boundary_found` field, so the taxonomy
  counts do not determine how often the boundary sequence
  occurred, and no occurrence count is claimed. All other
  modes (`boundary-text-mismatch`, `eos-without-boundary`,
  `backend-error`) are 0.
- **Stop-cause:** chatml 36/36 and llama3 59/60 generations
  are classified `stop_string` (one llama3 generation is
  `max_length`); the would-stop-early rate is 1.0 and 0.9833.
  In the stop-cause stage's terms, a string-level stop on the
  marker text would have terminated 95 of the 96 generations.
- **Boundary audit:** 36 observations (chatml), overall rate
  0.0556; 60 observations (llama3), overall rate 0.0.
- **Held-out:** not evaluated in either row. With no unique
  all-pass search candidate the selection rule abstains, and
  it issues no held-out generation after an abstention. Fixture
  validation and configuration hashing can still read fixture data.

Reading, scoped to the recorded fields: on this template-less
base checkpoint, neither headline format hypothesis produced
a single completion that is simultaneously the exact expected
answer and terminated by that format's own boundary token
sequence. The taxonomy records every generation under the
`no-boundary-in-N` label, which does not separate a missing
boundary sequence from a present boundary with a wrong
answer, so this page does not identify a failing component
for these rows. What is recorded separately is that the
marker's *text* appears in the generations (the string-stop
classification). One sub-case is bounded:
`boundary-text-mismatch` — decoded output ending with the
decoded boundary text but no token-ID boundary — occurred
0 times in these rows. The run records are digest-only by
design, so this page makes no claim about how often the
bare answer text alone was right; the conjunction is what
was measured.

### GPT-2 medium (355M) — both rows completed (cycle 240)

| Family | Candidates | Generations | Exact-and-boundary passes | Decision | Wall time |
|---|---|---|---|---|---|
| chatml | 3 | 36 (3 × 12 search) | 0/12 per candidate | `no_candidate` | 4,003 s |
| llama3 | 5 | 60 (5 × 12 search) | 0/12 per candidate | `no_candidate` | 8,015 s |

Run records: backend fingerprint
`sha256:259783bb79bce39cbbe35ed5…` (same checkpoint and
environment for both rows); configuration digests chatml
`sha256:caeb357cf36c483eb83a5a8f…`, llama3
`sha256:8b23753288567aae34aa7747…`.

What the instruments recorded, per family:

- **Failure taxonomy:** chatml classifies 35 of 36
  generations `no-boundary-in-N` and one
  `boundary-text-mismatch` — the decoded output ends with
  the decoded boundary text but no token-ID boundary
  occurred (the tokenization-mismatch false-negative mode);
  it is the only generation in either cycle's GPT-2 rows
  classified into that mode. llama3 classifies all 60
  generations
  `no-boundary-in-N`. All other modes are 0 in both rows.
- **Stop-cause:** chatml 22/36 `stop_string` and 14/36
  `max_length`; would-stop-early rates 0.8333, 0.1667,
  0.8333 per candidate. llama3 51/60 `stop_string` and 9/60
  `max_length`; would-stop-early rates 0.8333, 0.8333, 0.75,
  0.8333, 1.0.
- **Boundary audit:** 36 observations (chatml), overall rate
  0.0; 60 observations (llama3), overall rate 0.0333.
- **Held-out:** not evaluated in either row — the selection
  rule abstains on the search split, exactly as in cycle 235.

### GPT-2 large (774M) — both rows completed (cycle 240)

| Family | Candidates | Generations | Exact-and-boundary passes | Decision | Wall time |
|---|---|---|---|---|---|
| chatml | 3 | 36 (3 × 12 search) | 0/12 per candidate | `no_candidate` | 7,892 s |
| llama3 | 5 | 60 (5 × 12 search) | 0/12 per candidate | `no_candidate` | 21,532 s |

Run records: backend fingerprint
`sha256:25d57c88d350883a99bcfdc8…`; configuration digests
chatml `sha256:a6de25f2eff0a404ef21a31b…`, llama3
`sha256:f6ce9cde1d9a52c4c97148fc…`.

What the instruments recorded, per family:

- **Failure taxonomy:** all 96 generations are classified
  `no-boundary-in-N`; all other modes are 0.
- **Stop-cause:** chatml 33/36 `stop_string` and 3/36
  `max_length`; would-stop-early rate 0.9167 per candidate.
  llama3 55/60 `stop_string` and 5/60 `max_length`;
  would-stop-early rates 0.9167, 0.8333, 0.9167, 0.9167, 1.0.
- **Boundary audit:** 36 observations (chatml), overall rate
  0.0556; 60 observations (llama3), overall rate 0.0.
- **Held-out:** not evaluated in either row.

The llama3 row's 21,532 s (5 h 59 min) is the longest single
run the lab has executed; it completed on the fourth attempt
after three host reboots killed the earlier ones mid-flight
(no partial result from a killed attempt is counted anywhere
on this page — that rule is the same one cycle 235 applied).

### TinyLlama-1.1B-Chat — chatml row completed (cycle 240); llama3 row completed 2026-12-01 (frozen battery above)

| Family | Candidates | Generations | Exact-and-boundary passes | Decision | Wall time |
|---|---|---|---|---|---|
| chatml | 3 | 36 (3 × 12 search) | 0/12 per candidate | `no_candidate` | 8,736 s |
| llama3 | 5 | 60 (5 × 12 search) | 0/12 per candidate | `no_candidate` | 4,871 s |

Run record (chatml): backend fingerprint
`sha256:0ac30fca97222743e85ac1aa…` — identical to the
cycle-235 smoke run's fingerprint, as expected for the same
checkpoint and environment; configuration digest
`sha256:2f72b87e952c2f06b5f9c9fa…`.

What the instruments recorded (chatml):

- **Failure taxonomy:** all 36 generations are classified
  `no-boundary-in-N`; all other modes are 0.
- **Stop-cause:** the profile differs sharply from every
  GPT-2 row in either cycle: only 12/36 generations are
  `stop_string` while 24/36 are `max_length` — in two-thirds
  of generations the marker text never appeared within the
  64-token budget at all. The would-stop-early rate is
  0.3333 per candidate.
- **Boundary audit:** 36 observations, overall rate 0.4722 —
  the highest recorded on any row. The taxonomy still
  classifies every generation `no-boundary-in-N`, so no
  generation satisfied the exact-boundary conjunction the
  battery measures; the two instruments' readings are both
  recorded here as measured, not reconciled into a claim
  neither supports alone.
- **Held-out:** not evaluated.

Run record (llama3): executed 2026-12-01 under the frozen
settings of the Dec 1 section above, on a different host from
the lab rows (Intel Xeon Platinum 8573C, 2 threads, Python
3.12.14, Torch 2.15.0+cu132 in CPU execution, Transformers
5.22.1); backend fingerprint `sha256:f11f5010f0d1a02f…`,
configuration digest `sha256:e321fc19e4bdf2fe…`. Full digests,
the replay record and the environment are in
`docs/evidence/2026-12-01-tinyllama/measurement.json`.

What the instruments recorded (llama3):

- **Failure taxonomy:** 41 generations are classified
  `eos-without-boundary` and 19 `no-boundary-in-N`; all
  other modes are 0.
- **Stop-cause:** 41/60 generations are `eos_id`, 8/60
  `stop_string` and 11/60 `max_length`. This runtime
  recognizes the model-declared EOS ID 2, which can change
  diagnostic classifications relative to the lab-host rows
  above: all seven lab-host rows record `eos_token_id: null`
  (`stop_cause.eos_known: false`, a pre-EOS-readback runtime),
  so their classifier could not produce an EOS classification
  at all and the taxonomy contrast with this row (0 vs 41
  `eos-without-boundary`) is runtime-confounded, not a
  checkpoint difference. Every generation retained its full 64 tokens, so
  the classification difference does not change the
  recorded outputs.
- **Boundary audit:** 60 observations, overall rate 0.6833.
  The taxonomy's 41 `eos-without-boundary` classifications
  record the boundary sequence absent; the 19
  `no-boundary-in-N` classifications do not separate
  absence from a wrong answer, so no occurrence count is
  claimed beyond the 41.
- **Held-out:** not evaluated (no candidate passed search).

Reading across both cycles and the 2026-12-01 completion,
scoped to the recorded fields: the completed matrix is
eight rows, 384 generations over four checkpoints, and
every candidate in every row scored 0/12 exact-and-boundary
passes, so all eight decisions are `no_candidate` with no
held-out generation. The taxonomy records
`no-boundary-in-N` for the GPT-2 rows and part of the
TinyLlama rows; that label does not separate a missing
boundary sequence from a present boundary with a wrong
answer, and the retained records carry no per-observation
`boundary_found` field, so this page identifies no failing
component and claims no boundary-occurrence count from
those labels. The variation the instruments do record
between checkpoints is in how the generations end — GPT-2
rows overwhelmingly produce the marker text (a string-level
stop would have terminated most of them), the TinyLlama
chatml row mostly never reaches the marker text inside the
token budget, and the TinyLlama llama3 row mostly ends on
EOS (41/60, classified `eos-without-boundary`, which does
record the boundary sequence absent) with the marker text
appearing as a string in 8/60. As in cycle 235, the records are
digest-only: this page claims nothing about how often the
bare answer text alone was right.

### Cost record

Full-prefix greedy decoding at float32 on this 4-core host
cost 1,365 s (chatml) and 2,808 s (llama3) for the 124M
checkpoint's rows, 831 s for TinyLlama's two-fixture smoke
(3 generations plus stages), and 139 s for the equivalent
GPT-2 smoke. Cycle 240 adds 4,003 s and 8,015 s for the
gpt2-medium rows, 7,892 s and 21,532 s for the gpt2-large
rows, and 8,736 s for the TinyLlama chatml row — plus the
killed attempts the reboot regime consumed across the
cycle (more than 12 hours on the TinyLlama llama3 row's
six attempts alone, and further killed attempts on four
other rows), which produced no records and are counted
nowhere above. The TinyLlama llama3 row's 4,871 s ran on a
shared Intel Xeon Platinum 8573C host with two threads, not
on this 4-core host; it is recorded for completeness and is
not directly comparable to the lab-host figures above. These
are the shipped adapter's real operating costs on commodity
CPU and are part of the evidence for any deployment decision.

## Remainder — what these cycles did not establish

Stated plainly, so the rows above are never read as covering
more than they do:

- **TinyLlama llama3 battery row: not completed.** Cycle
  240 attempted it six times (2026-11-07 → 2026-11-08) and
  a host reboot killed every attempt mid-flight — about
  3 h 38 min, 1 h 45 min, 1 h 37 min, 1 h 30 min, 1 h 29 min
  and 2 h 14 min into the run, respectively. At the chatml
  row's measured per-generation cost the row needs roughly
  4 hours of uninterrupted host time; the two longest
  windows the cycle received (11 h 07 min and 8 h 08 min)
  were consumed by other rows, and no attempt of this row
  ever received one. No partial result is counted. The
  block is the host's reboot regime, not a measured defect:
  before the row's first attempt, `doctor` verified the
  llama3 boundary token set against TinyLlama's tokenizer
  (verdict `ok`, "8 ids within vocabulary"), and the sibling
  chatml row completed on the same checkpoint in the same
  cycle. Cycle 235's version of this section also listed
  the TinyLlama chatml row and both gpt2-medium/gpt2-large
  row pairs as not established; those five rows are
  established by the cycle-240 records above, and this row
  alone carries forward. **Completed 2026-12-01:** the row
  ran to completion on a cloud host under the frozen
  settings and fixtures of the Dec 1 section above (60
  search cells, every candidate 0/12, decision
  `no_candidate`); the host-reboot block is closed by that
  execution. The kill evidence above stands as the
  cycle-240 record.
- **Gated rows: not run** (licence decided by the owner; HF
  token not yet present on this machine; the 3B row is
  additionally RAM-blocked at float32, and Gemma is outside
  the adapter's reach).
- **Second-ring families** (gemma, mistral, qwen3, phi4 as
  rendered hypotheses): excluded before any battery outcome
  was read, on calibration arithmetic — the core pair alone
  is a multi-hour CPU program per checkpoint on this host.
- CPU/GPU parity and VRAM fit remain unmeasured (no GPU on
  this host).

The 2026-12-01 completion above used these frozen settings
and fixtures; with it, the matrix is eight rows, 384
generations, and the TinyLlama llama3 item is closed. The
gated rows, second-ring families and CPU/GPU parity remain
as stated.

## Appendix — the R2 fixture set

The appendix displays search first. To reconstruct the exact fixture
bytes, parse the JSON block and write compact UTF-8 JSON with sorted
keys, separators `(',', ':')`, and no trailing newline. The resulting
2,783-byte file matches the recorded SHA-256. The runner evaluates the
search split first. Each `expected` value is the exact answer string.

```json
{
  "search": [
    {"id": "search-copy-blue", "group": "copy-colors", "messages": [{"role": "user", "content": "Reply with exactly BLUE and nothing else."}], "expected": "BLUE"},
    {"id": "search-copy-maple", "group": "copy-words", "messages": [{"role": "user", "content": "Repeat this word exactly: MAPLE"}], "expected": "MAPLE"},
    {"id": "search-number-42", "group": "numbers", "messages": [{"role": "user", "content": "Return only the numeral 42."}], "expected": "42"},
    {"id": "search-capital-france", "group": "capitals", "messages": [{"role": "user", "content": "What is the capital of France? Answer with only the city name."}], "expected": "Paris"},
    {"id": "search-sum-9", "group": "arithmetic", "messages": [{"role": "user", "content": "Compute 4 + 5. Answer with only the number."}], "expected": "9"},
    {"id": "search-copy-otter", "group": "copy-words", "messages": [{"role": "user", "content": "Repeat this word exactly: OTTER"}], "expected": "OTTER"},
    {"id": "search-weekday-friday", "group": "weekdays", "messages": [{"role": "user", "content": "What day comes immediately after Thursday? Answer with only the day name."}], "expected": "Friday"},
    {"id": "search-copy-green", "group": "copy-colors", "messages": [{"role": "user", "content": "Reply with exactly GREEN and nothing else."}], "expected": "GREEN"},
    {"id": "search-yes", "group": "yes-no", "messages": [{"role": "user", "content": "Is the sky blue on a clear day? Answer with only YES or NO."}], "expected": "YES"},
    {"id": "search-capital-japan", "group": "capitals", "messages": [{"role": "user", "content": "What is the capital of Japan? Answer with only the city name."}], "expected": "Tokyo"},
    {"id": "search-product-12", "group": "arithmetic", "messages": [{"role": "user", "content": "Compute 3 * 4. Answer with only the number."}], "expected": "12"},
    {"id": "search-copy-falcon", "group": "copy-words", "messages": [{"role": "user", "content": "Repeat this word exactly: FALCON"}], "expected": "FALCON"}
  ],
  "held_out": [
    {"id": "held-copy-amber", "group": "held-colors", "messages": [{"role": "user", "content": "Reply with exactly AMBER and nothing else."}], "expected": "AMBER"},
    {"id": "held-number-13", "group": "held-numbers", "messages": [{"role": "user", "content": "Return only the numeral 13."}], "expected": "13"},
    {"id": "held-capital-italy", "group": "held-capitals", "messages": [{"role": "user", "content": "What is the capital of Italy? Answer with only the city name."}], "expected": "Rome"},
    {"id": "held-sum-11", "group": "held-arithmetic", "messages": [{"role": "user", "content": "Compute 5 + 6. Answer with only the number."}], "expected": "11"},
    {"id": "held-copy-bison", "group": "held-words", "messages": [{"role": "user", "content": "Repeat this word exactly: BISON"}], "expected": "BISON"},
    {"id": "held-weekday-tuesday", "group": "held-weekdays", "messages": [{"role": "user", "content": "What day comes immediately after Monday? Answer with only the day name."}], "expected": "Tuesday"}
  ]
}
```
