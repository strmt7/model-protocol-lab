# Reference

Use the command reference for accepted inputs, exit statuses, and output
formats. The live `model-protocol-lab --help` and each command's `--help`
show the options available in the installed version.

## Commands

| Task | Reference |
| --- | --- |
| Validate or author fixture files | [`inspect`](../USAGE.md#1-inspect-the-fixture-schema) · [`fixtures build` and `fixtures fuzz`](../USAGE.md#9-authoring-fixtures-fixtures-build) |
| Prepare a checkpoint and response boundary | [`doctor`](../USAGE.md#2-pre-flight-check-with-doctor) · [Local assets](../USAGE.md#3-prepare-a-local-model) · [Boundary IDs](../USAGE.md#4-establish-the-response-boundary) |
| Run a local comparison | [`run`, budgets, and resume](../USAGE.md#5-run-a-bounded-experiment) · [Reading results](../USAGE.md#6-read-the-outputs) · [Probe flags](../USAGE.md#8-experiment-diagnostics) |
| Compare reports or stop handling | [`diff-reports`](../USAGE.md#12-comparing-two-runs-diff-reports) · [`diff-backends`](../USAGE.md#11-differential-backend-stop-testing-diff-backends) |
| Inspect one protocol interactively | [`debug`](../USAGE.md#10-interactive-protocol-debugger-debug) |
| Recheck or package evidence | [`verify`, `pack`, and determinism checks](../USAGE.md#13-re-deriving-a-result-verify) |
| Test surface noise or a serving stack | [`surface-noise`](../USAGE.md#14-surface-noise-self-consistency-probe-surface-noise) · [`exec-backends`](../USAGE.md#865-serving-stack-measurement-exec-backends) |
| Export and verify a local template | [`template export` and `template verify`](../USAGE.md#16-export-and-verify-a-transformers-template) |

Run `model-protocol-lab catalog` for the installed list of format families as
JSON. For automation, see the exit codes, report structures, and portability
conditions. [Exit codes and output formats](../USAGE.md#15-exit-codes-and-output-formats) ·
[Stability contract](../STABILITY_CONTRACT.md)

## Project records

- Checkpoint support, scope, and reproducible commands. [Checkpoint validation](../REAL_CHECKPOINT_VALIDATION.md)
- Trust boundaries and rules for local models, fixtures, and reports. [Security and data handling](../SECURITY.md)
- Execution evidence and compatibility changes. [Validation](https://github.com/strmt7/model-protocol-lab/blob/main/VALIDATION.md) · [Changelog](https://github.com/strmt7/model-protocol-lab/blob/main/CHANGELOG.md)
- Troubleshooting and interpretation. [FAQ](../FAQ.md)
