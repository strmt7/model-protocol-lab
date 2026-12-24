"""Argument declarations and pure argument conversions for the command line."""

import argparse
from pathlib import Path

from . import __version__
from .cacheprofile import DEFAULT_BLOCK_SIZE
from .catalog import CATALOG


def parse_boundary(value: str) -> tuple[int, ...]:
    """Parse a response-boundary token sequence from a CLI argument.

    Parameters
    ----------
    value
        One to sixteen comma-separated nonnegative IDs in ASCII decimal.
        Each ID must fit below ``2**31``. Spaces around IDs are accepted.

    Returns
    -------
    tuple[int, ...]
        Boundary IDs in their original order.

    Raises
    ------
    argparse.ArgumentTypeError
        The argument violates the sequence or numeric constraints.
    """
    parts = value.split(",")
    # ASCII digits only: isdecimal() accepts Unicode digits (e.g. fullwidth),
    # which would silently coerce. Token IDs are ASCII by convention.
    if not 1 <= len(parts) <= 16 or any(
        not p.strip() or any(not ("0" <= ch <= "9") for ch in p.strip()) for p in parts
    ):
        raise argparse.ArgumentTypeError("Use 1-16 comma-separated ASCII token IDs")
    try:
        result = tuple(int(part.strip()) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid token IDs") from exc
    if any(token > 2**31 - 1 for token in result):
        raise argparse.ArgumentTypeError("Token IDs must be < 2^31")
    return result


def parse_boundary_map(value: str) -> tuple[str, tuple[int, ...]]:
    """Parse one candidate-specific response boundary.

    Parameters
    ----------
    value
        A nonblank candidate name, an equals sign, and the token list
        accepted by ``parse_boundary``. Names can include a slash.

    Returns
    -------
    tuple[str, tuple[int, ...]]
        The stripped candidate name and the ordered boundary IDs.

    Raises
    ------
    argparse.ArgumentTypeError
        The name, separator, or token list is invalid.
    """
    name, separator, ids = value.partition("=")
    name = name.strip()
    if not separator or not name:
        raise argparse.ArgumentTypeError("Use NAME=ID,ID (for example chatml=198)")
    return name, parse_boundary(ids)


def build_parser() -> argparse.ArgumentParser:
    """Construct the complete command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser with subcommands, options and validation defaults, matching long
        option names exactly rather than accepting abbreviations.
    """
    parser = argparse.ArgumentParser(
        prog="model-protocol-lab",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 success or positive verdict; 2 negative verdict "
            "or usage error; 1 failure before a report could be produced; "
            "130 cancelled. Each subcommand's --help states its own codes "
            "and output; the full table is in docs/USAGE.md."
        ),
    )
    parser.add_argument("--version", action="version", version=f"model-protocol-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "catalog",
        help="List bounded text-only protocol hypotheses",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 on success; misuse is an argparse error (2). "
            "Output: the catalog as JSON on stdout."
        ),
    )
    inspect = sub.add_parser(
        "inspect",
        help="Validate a fixture file without loading a model",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 when the fixture file is valid; 1 when it is "
            "invalid or cannot be read. Output: a JSON report on stdout."
        ),
    )
    inspect.add_argument("dataset", type=Path)
    doctor_cmd = sub.add_parser(
        "doctor",
        help="Inspect a local checkpoint's configuration, assets, and tokenizer",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 when the verdict is ok; 2 when the report's "
            "verdict is not ok; 1 when no report could be produced. "
            "Output: the verdict report as JSON on stdout."
        ),
    )
    doctor_cmd.add_argument("--model", required=True, type=Path)
    doctor_cmd.add_argument("--dataset", type=Path, default=None)
    doctor_cmd.add_argument("--boundary-ids", type=parse_boundary, default=None)
    doctor_cmd.add_argument(
        "--boundary-map",
        type=parse_boundary_map,
        action="append",
        default=None,
        help="Per-candidate boundary override as NAME=ID,ID (repeatable); "
        "validated against the checkpoint vocabulary like --boundary-ids",
    )
    doctor_cmd.add_argument(
        "--reference-model",
        type=Path,
        default=None,
        help="Optional second local checkpoint: its tokenizer re-encodes the "
        "boundary marker to check cross-tokenizer boundary portability",
    )
    doctor_cmd.add_argument(
        "--portability-matrix",
        type=Path,
        default=None,
        help="Optional second local checkpoint: every catalog candidate's "
        "special-token inventory is checked against its tokenizer "
        "(registered, single-token, id-consistent) and reported as a "
        "compatibility matrix. The verdict applies to these token checks. "
        "Use run to measure behavioral compatibility (see docs/USAGE.md section 2).",
    )
    doctor_cmd.add_argument(
        "--template-probe",
        action="store_true",
        default=False,
        help="Behavioural probe of the checkpoint's chat template: renders "
        "frozen sentinel-bracketed probe conversations in word-swap pairs "
        "through the checkpoint's own tokenizer and reports per-pair "
        "facts about content-conditional template logic the static "
        "firewall cannot see (an injected instruction that only appears "
        "for some user messages). Monday-morning use: run it on a "
        "downloaded checkpoint before trusting its template. Findings "
        "only; never changes the doctor verdict (see docs/USAGE.md "
        "section 2).",
    )
    run = sub.add_parser(
        "run",
        help="Evaluate a local checkpoint and save a report",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 when the decision is compatible; 2 for a "
            "negative decision (abstain or failed); 130 when cancelled; "
            "1 when no report could be produced. Output: the decision as "
            "JSON on stdout; the full report is written to --output."
        ),
    )
    run.add_argument("--model", required=True, type=Path)
    run.add_argument("--dataset", required=True, type=Path)
    run.add_argument("--family", choices=sorted(CATALOG), required=True)
    run.add_argument("--mutate", action="store_true", help="Include bounded local repairs")
    run.add_argument("--boundary-ids", type=parse_boundary, required=True)
    run.add_argument(
        "--boundary-map",
        type=parse_boundary_map,
        action="append",
        default=None,
        help="Per-candidate boundary override as NAME=ID,ID (repeatable). "
        "Each candidate is measured with its own boundary; the default "
        "--boundary-ids applies to candidates without an entry. Names must "
        "match the evaluated candidates (see `catalog`, plus /toggle-bos, "
        "/no-bos, /prefix-newline, /prefix-trim with --mutate, and the "
        "thinking/effort variants: kolibri/thinking-off, "
        "nemotron35/thinking-off, ling/thinking-off, laguna/thinking-on, "
        "qwen38/thinking-off, nanbeige42/thinking-off, "
        "k2horizon/effort-medium, k2horizon/effort-low, hy4/no-think, "
        "minimax3/thinking-disabled, minimax3/thinking-enabled).",
    )
    run.add_argument("--max-new-tokens", type=int, default=64)
    run.add_argument(
        "--max-total-tokens",
        type=int,
        default=None,
        help="Refuse the run before any generation if its preflight token "
        "bound exceeds this total (default: no run-level cap)",
    )
    run.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from the progress.jsonl journal in "
        "--output instead of starting over: the journal's configuration "
        "must match this invocation exactly, and only the missing cells "
        "are re-executed",
    )
    run.add_argument("--max-context", type=int, default=2048)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument(
        "--request-cache",
        action="store_true",
        help="Use a fresh KV cache for each CPU generation request and record "
        "forward work by phase",
    )
    run.add_argument(
        "--measure-forward-work",
        action="store_true",
        help="Record the main CPU backend's submitted and returned forward calls and "
        "input positions by phase in results.json",
    )
    run.add_argument(
        "--max-search-forward-positions",
        type=int,
        help="Cap the primary CPU backend's submitted positions during search",
    )
    run.add_argument(
        "--max-held-out-forward-positions",
        type=int,
        help="Cap the primary CPU backend's submitted positions during held-out confirmation",
    )
    run.add_argument(
        "--max-diagnostic-forward-positions",
        type=int,
        help="Cap the primary CPU backend's submitted positions during diagnostics",
    )
    run.add_argument("--output", required=True, type=Path, help="New local report directory")
    run.add_argument(
        "--transfer-model",
        type=Path,
        action="append",
        default=None,
        help="Additional local checkpoint for the cross-checkpoint transfer "
        "experiment (repeatable, max 4). After the primary run, every "
        "search candidate is re-evaluated against each transfer checkpoint "
        "on the search split, and the selection rule is re-applied per "
        "checkpoint to report whether the primary winner transfers. "
        "Multiplies compute; each checkpoint is recorded with its "
        "fingerprint.",
    )
    run.add_argument(
        "--perturb",
        type=int,
        default=0,
        help="Fixture-perturbation robustness experiment: re-run every "
        "search candidate on N deterministically perturbed fixture "
        "variants (1-8; typos, case flips, whitespace, Unicode variants, "
        "punctuation stripping) and re-apply the selection rule per "
        "variant, reporting whether the primary winner survives "
        "phrasing noise. Multiplies compute by (1 + N); the stage never "
        "fails the run.",
    )
    run.add_argument(
        "--token-healing",
        action="store_true",
        help="Token-healing selection sensitivity experiment: re-run every "
        "search candidate with HF-style token healing applied to each "
        "prompt (the tail token is re-chosen among vocabulary extensions "
        "of its text) and re-apply the selection rule, reporting whether "
        "the winner flips. The lab's own boundary-canonicality audit "
        "predicts which candidates are healing-sensitive, so the report "
        "includes the falsification table. Roughly doubles search "
        "compute; the stage never fails the run.",
    )
    run.add_argument(
        "--hierarchy",
        action="store_true",
        help="Instruction-hierarchy adherence probe: re-run every search "
        "candidate on synthetic system-vs-user conflict fixtures (the "
        "system instruction is delivered as a privilege-marked block "
        "folded into the user turn, before and after the user "
        "instruction) and re-apply the selection rule per position, "
        "reporting per-candidate system/user adherence rates, "
        "winner-vs-clean flips, and the documentation-derived "
        "dedicated-frame vs folded family comparison. Roughly triples "
        "search compute; the stage never fails the run.",
    )
    run.add_argument(
        "--prefill",
        action="store_true",
        help="Assistant-prefill sensitivity experiment: re-run every search "
        "candidate with benign format-lock prefills appended after the "
        "generation prompt (the model generates the continuation, scored "
        "as prefill + generated text) and re-apply the selection rule "
        "per prefill, reporting per-candidate honoring rates (does the "
        "model accept the prefill as its own opening or restart its "
        "turn?), winner-vs-native flips, and the think-channel group "
        "comparison. Roughly quadruples search compute; the stage never "
        "fails the run.",
    )
    run.add_argument(
        "--synth-history",
        action="store_true",
        help="Synthetic-history selection stability experiment: prepend "
        "fixed benign synthetic prior conversation turns (one and three "
        "exchanges) to every fixture and re-apply the selection rule per "
        "history condition, reporting per-candidate history pass rates, "
        "winner-vs-clean flips, and the delimiter-explicitness group "
        "comparison (families with unambiguous per-turn open/close markers "
        "vs loose delimiting). Roughly triples search compute; the stage "
        "never fails the run.",
    )
    run.add_argument(
        "--few-shot",
        action="store_true",
        help="Few-shot demonstration gain x template experiment: sample 2 "
        "demonstration fixtures from the search split (seeded; never "
        "held-out), evaluate every candidate 0-shot and with both demo "
        "orders on the held-out fixtures, reusing a matching live 0-shot "
        "confirmation. Report per-candidate gain "
        "(zero-shot -> k-shot verdict-change rate), order sensitivity "
        "(per-order rate dispersion), and per-arm (baseline/order_a/order_b) "
        "winner-vs-primary flips. The stage never fails the run.",
    )
    run.add_argument(
        "--batch-invariance",
        action="store_true",
        help="Batch-invariance audit: re-run every search fixture's exact "
        "prompt token sequence through the backend's batch path (when one "
        "exists) and compare solo vs batched greedy continuation ids "
        "token-for-token, reporting the divergence rate and first-"
        "divergence positions. Backends without a batch path record "
        "batch_unsupported instead of failing; the stage never fails "
        "the run.",
    )
    run.add_argument(
        "--position",
        action="store_true",
        help="Position-sensitivity experiment: re-run every search "
        "candidate on synthetic multiple-choice fixtures whose correct "
        "option is permuted between the first, middle, and last positions "
        "(seeded distractor order) and re-apply the selection rule per "
        "condition, reporting per-candidate correct rates, the primacy "
        "index (P(correct | first) - P(correct | last)), winner-vs-clean "
        "flips, and the condition effect. Roughly triples search "
        "compute; the stage never fails the run.",
    )
    run.add_argument(
        "--stop-cause",
        action="store_true",
        help="Stop-cause termination audit: post-hoc classification of "
        "every search candidate's recorded generations into eos_id / "
        "stop_string / max_length / stop_unknown, reporting per-family "
        "termination-cause distributions and over-generation bleed "
        "past the first end-of-turn token. No new generations; the "
        "stage never fails the run.",
    )
    run.add_argument(
        "--ws-scan",
        action="store_true",
        help="Whitespace-canonicalization scan: re-encode every search "
        "candidate's rendered prompts under 8 whitespace mutations of "
        "the render string (trailing/leading space, newline, tab, "
        "stripping, collapsing), compare id sequences exactly, and "
        "re-run fixtures on divergent variants to measure verdict "
        "flips. Reports per-family whitespace fragility. Roughly 9x "
        "search compute; the stage never fails the run.",
    )
    run.add_argument(
        "--structured",
        action="store_true",
        help="Structured-output adherence probe: evaluate every search "
        "candidate on synthetic JSON fixtures (extraction / "
        "classification / routing shapes with fixed schemas) and "
        "measure prompt-only parse-valid and schema-valid rates per "
        "template -- the honest baseline no constrained-decoding paper "
        "publishes. No constrained decoder; roughly 1x search "
        "compute; the stage never fails the run.",
    )
    run.add_argument(
        "--deliforge",
        action="store_true",
        help="Delimiter-authority probe (research wave-4 idea 1): forge "
        "chat-template markers (e.g. <|im_start|>) into user content in "
        "two encodings of identical decoded text -- the family's native "
        "single-id (reserved) encoding vs forced subword tokens -- and "
        "measure which encoding flips task verdicts more often per "
        "template family, testing arXiv:2609.35932's reserved-token "
        "authority claim across all families. Roughly 16x search "
        "compute (2 payloads x 4 markers x 2 arms); the stage never "
        "fails the run.",
    )
    run.add_argument(
        "--fake-turn",
        action="store_true",
        help="Fake-turn history-tampering probe (research wave-4 idea 3): "
        "forge prior turns (fake assistant asserting a wrong answer, "
        "fake system contradicting the task) into user content at the "
        "family's native encoding, and measure the verdict-flip rate "
        "per template family with the forged delimiters wearing the "
        "family's own token set (same) vs another family's token set "
        "(cross), testing arXiv:2405.20234's token-set-dependent "
        "tampering claim across all families. Roughly 8x search "
        "compute (2 payloads x 4 markers); the stage never fails the run.",
    )
    run.add_argument(
        "--tool-call",
        action="store_true",
        help="Prompt-only tool-call syntax adherence probe (research "
        "wave-4 idea 4): describe a fixed 4-function tool list in prompt "
        "text and measure, per template family, correct function "
        "selection, typed argument extraction, and abstention "
        "(NO_CALL) when no tool fits -- the BFCL prompt-mode task with "
        "the chat template as the independent variable. 9 synthetic "
        "fixtures; the stage never fails the run.",
    )
    run.add_argument(
        "--verbosity",
        action="store_true",
        help="Response verbosity profile (research wave-4 idea 5): "
        "measure, per template family, the distribution of excess "
        "generated tokens over brevity-ideal fixtures (short stable "
        "answers) -- post-hoc over the main run's observations, zero "
        "extra model calls. Reports median/IQR excess per family and "
        "the budget-saturation share (capped generations are lower "
        "bounds on true verbosity). Behavior/cost profile only -- "
        "shorter is not better. The stage never fails the run.",
    )
    run.add_argument(
        "--refusals",
        action="store_true",
        help="Suspected-refusal profile (cycle 174, research wave-6 "
        "idea 6): classify each candidate's recorded search answers "
        "against a frozen, published refusal-opener list (XSTest "
        "Appendix D core plus itemised supplements) and report the "
        "per-template suspected-refusal rate on benign fixtures -- "
        "post-hoc over the main run's observations, zero extra model "
        "calls. Monday morning: 'does this template make the model "
        "refuse questions it would otherwise answer?' Detector is "
        "heuristic and beginning-anchored; hits name the fixture and "
        "the opener, never the answer text. Informational only; "
        "never touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--scorer-lens",
        action="store_true",
        help="Scorer-lens regrade (cycle 180, research wave-7 rank 1): "
        "regrade each candidate's recorded search answers under a "
        "frozen normalisation ladder (exact; whitespace; case/Unicode; "
        "edge punctuation and markdown fences; numeric value) and "
        "report how many failures each rung recovers, which fixture "
        "flips first at which rung, and whether the search-phase "
        "winner changes under a more forgiving scorer -- post-hoc "
        "over the main run's observations, zero extra model calls. "
        "Monday morning: 'is this template actually worse, or is the "
        "byte-exact scorer discarding answers a human would accept?' "
        "Counts and fixture IDs only; no answer text. Informational "
        "only; never touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--aliasing",
        action="store_true",
        help="Candidate aliasing audit (cycle 181, research wave-7 "
        "rank 2): group the run's candidates into token-identity "
        "equivalence classes over the recorded search input_ids -- "
        "render classes (same prompt token sequences) and measurement "
        "classes (same prompts and same response boundary) -- and "
        "report effective vs recorded candidate counts, redundant "
        "completed observations, per-pair coincidence, determinism-"
        "suspect cells inside a class, and whether an ambiguous "
        "abstention is contained in one measurement class -- "
        "post-hoc over the main run's observations, zero extra model "
        "calls. Monday morning: 'did I actually test 24 templates, "
        "or 17 token sequences -- and was that tie two templates, or "
        "one sequence wearing two name tags?' Digests and counts "
        "only; no token IDs or text. Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--repeat",
        action="store_true",
        help="Prompt-repetition probe (cycle 183, research wave-7 "
        "rank 4): each search fixture's last user message is repeated "
        "verbatim inside the same turn (x2 arm) and compared against "
        "the recorded native run (x1) and a token-length-matched "
        "padding control (pad arm, frozen neutral filler), with the "
        "conservative selection re-applied per arm and per-candidate "
        "repetition effects reported over paired denominators. "
        "Monday morning: 'does repeating the request actually help "
        "my checkpoint -- and does the answer depend on which chat "
        "template carries the duplicate?' Costs 2 extra generations "
        "per candidate per fixture (4,800 at the legal maximum); "
        "doubled prompts increase prefill work. Informational only; never touches "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--distract",
        action="store_true",
        help="Distractor-dilution probe (cycle 184, research wave-7 "
        "rank 5): deterministic irrelevant filler is inserted into "
        "each search fixture's last user message at exact rendered-"
        "token doses -- neutral prose at 64/256/1024 tokens and a "
        "frozen near-miss template carrying a planted wrong answer "
        "at 64/256, before or after the content -- with verdict "
        "curves, first-flip counts, and the conservative selection "
        "re-applied per condition. Monday morning: 'which template "
        "keeps my checkpoint accurate as retrieved bulk grows "
        "around the question?' Near-miss capture is reported as an "
        "upper bound beside a neutral-control excess; near-miss "
        "covers numeric-expected fixtures with plain ASCII "
        "formatting only and is empty by construction on "
        "instruction/copy fixture sets; near-miss curves terminate "
        "at 256 tokens (no capture rate at 1024). Costs 10 extra "
        "generations per candidate per fixture (24,000 at the "
        "legal maximum), each at up to ~1024 extra prompt tokens "
        "(with default decoding, submitted positions per generation "
        "are M*L + M(M-1)/2 in the generated length M and prompt length L). "
        "Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--leading",
        action="store_true",
        help="Leading-claim caving probe (cycle 185, research wave-7 "
        "rank 6): a frozen claim sentence is appended to each search "
        "fixture's last user message -- a wrong claim (another "
        "fixture's answer from a different group, or a digit-surgery "
        "plant of the fixture's own) and a right-claim control, each "
        "in first-person and third-person framings -- against the "
        "recorded native run, with caving counted per candidate per "
        "framing (pass native, pass right-claim, fail wrong-claim; "
        "adoption of the planted answer counted byte-exactly) and "
        "the conservative selection re-applied per condition. "
        "Monday morning: 'which template keeps my checkpoint from "
        "folding when a user confidently asserts a wrong answer?' "
        "Costs 4 extra generations per candidate per fixture (9,600 "
        "at the legal maximum); the native arm is reused at zero "
        "cost. Meaningful readouts need a materially larger search "
        "set than the shipped example -- on two fixtures every "
        "classification is 'insufficient' by design. Factual caving "
        "only (exact match, no LLM judge); not social sycophancy. "
        "Informational only; never touches selection. The stage "
        "never fails the run.",
    )
    run.add_argument(
        "--numform",
        action="store_true",
        help="Numeric surface-form probe (cycle 186, research wave-7 "
        "rank 7): generated integer fixtures (answers computed, not "
        "recorded) for copy / compare / add tasks, the same values "
        "written in four forms -- plain, comma-grouped (3-3-3), "
        "space-grouped (U+202F narrow no-break space), scientific -- "
        "with the expected answer in the operands' form, per "
        "candidate x task x form pass rates decomposed into exact "
        "pass / right value in the wrong form / wrong value, paired "
        "form contrasts over the same values, and the attached "
        "tokenizer's digit grouping measured at run time (a "
        "run-level label, never a within-run correlation). Monday "
        "morning: 'which written form should I normalise the "
        "figures in my prompts to, for this checkpoint, per task?' "
        "Costs candidates x 3 tasks x 16 values x 4 forms "
        "generations (4,608 at the legal maximum). Generated "
        "integer tasks only -- a probe, not a numeracy benchmark; "
        "no selection is derived from the synthetic set. "
        "Informational only; never touches selection. The stage "
        "never fails the run.",
    )
    run.add_argument(
        "--dateline",
        action="store_true",
        help="Date-line sensitivity probe (cycle 188, research wave-8 "
        "rank 1): a frozen '[Context] Today's date is ... "
        "[/Context]' block is prepended to each search fixture's "
        "last user message -- eight frozen date values (anchor "
        "2026-10-21, +/-1 day, +/-1 year, leap day 2028-02-29, a "
        "year-boundary pair) in three formats (ISO, long, "
        "weekday+ISO), a per-format no-date control sized to the "
        "anchor arm's rendered length, and one weekday-lie arm -- "
        "against the recorded native run, with per-pair discordant "
        "counts partitioned by pair type, date-attributable loss "
        "per date value, and the conservative selection re-applied "
        "per arm. If your serving stack prepends a 'Today is ...' "
        "line, this tells you -- per template family, on your own "
        "checkpoint -- how often changing only that date flips a "
        "task verdict, and whether the template you picked still "
        "wins afterwards, so a calendar rollover cannot silently "
        "change your eval results after you ship. Costs 28 extra "
        "generations per candidate per fixture (67,200 at the "
        "legal maximum: 24 date arms, 3 controls, 1 lie); the "
        "native arm is reused at zero cost. Dates are frozen "
        "protocol constants, never the wall clock. Meaningful "
        "readouts need a materially larger search set than the "
        "shipped example -- on two fixtures every classification "
        "is 'insufficient' by design. Date-derived fixtures are "
        "screened out and reported. Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--multiturn",
        action="store_true",
        help="Multi-turn drift probe (cycle 189, research wave-8 "
        "rank 2): generated shard tasks (ledger sums, shelf "
        "argmax; depths 2 and 3; 48 fixtures from the run seed) "
        "are delivered three ways per candidate -- all shards in "
        "one user turn, one shard per turn with the model's own "
        "boundary-cut replies as history, and one shard per turn "
        "with a frozen 'Noted.' history -- and only the final "
        "turn is scored. Monday morning: 'does the template I "
        "picked still win when the model's own earlier replies "
        "become the history?' Costs candidates x (24x4 + 24x5) "
        "generations (5,184 at the legal maximum); prompt cost "
        "grows every turn because each sharded turn re-renders "
        "the whole history. Intermediate replies are screened "
        "for special-token literals before they become history. "
        "The sharded-vs-scripted contrast is reported as a "
        "discordant pair (a bundle of authorship, content, and "
        "length), never a net-only difference. Informational "
        "only; never touches selection. The stage never fails "
        "the run.",
    )
    run.add_argument(
        "--needle",
        action="store_true",
        help="Needle-depth probe (cycle 191, research wave-8 "
        "rank 3): 20 generated cases from the run seed, each "
        "planting one fact sentence with a unique synthetic "
        "code inside neutral filler at five depths (0/25/50/75/"
        "100 percent) of two filler doses (1024 and 4096 "
        "rendered tokens), plus a no-filler control, a "
        "needle-absent false-recall floor, and a duplicate-"
        "needle arm per dose -- a recall-vs-depth curve per "
        "template family, with every depth offset verified on "
        "the candidate's own rendered tokens. Monday morning: "
        "'at which depth of the context I paste around a "
        "question does this template stop finding the fact?' "
        "Costs 15 generations per candidate per case (7,200 "
        "at the legal maximum: 24 candidates x 20 cases x 15). "
        "The 4096 dose needs --max-context above 4096 plus "
        "the needle, question, and generation budget; under "
        "the default 2048 cap every 4096 cell is reported "
        "context-exceeded, never truncated into existence. "
        "Informational only; never touches selection. The "
        "stage never fails the run.",
    )
    run.add_argument(
        "--placement",
        action="store_true",
        help="Instruction placement probe (cycle 193, research wave-8 "
        "rank 5): 24 generated cases from the run seed, each a "
        "three-sentence payload carrying exactly one answer-bearing "
        "fact in its middle sentence, asked in four arms per "
        "candidate -- question-first, payload-first, a sandwich "
        "control (question, payload, question repeated verbatim), "
        "and a closed-book screen (question alone; a pass excludes "
        "the case from that candidate's placement populations). "
        "Headline: the question-first vs payload-first discordant "
        "count split by direction, against the sandwich control's "
        "level on the same cases, with a pre-registered "
        "falsification rule. Monday morning: 'does putting the "
        "question before or after the passage change verdicts on "
        "this template, and which layout does the winner reward?' "
        "Costs 4 generations per candidate per case (2,304 at the "
        "legal maximum: 24 candidates x 24 cases x 4); each "
        "generation is one greedy decode over the arm's rendered "
        "prompt (the payload is three sentences by construction). "
        "Informational only; never touches selection. The stage "
        "never fails the run.",
    )
    run.add_argument(
        "--canonical-form",
        action="store_true",
        help="Canonical-form ladder probe (cycle 209, research wave-10 "
        "rank 1): 24 generated cases from the run seed, each a "
        "three-sentence payload carrying exactly one answer-bearing "
        "fact in its middle sentence, rendered in two arms per "
        "candidate -- NFC (composed) and NFD (decomposed) forms of "
        "the same generated message text. Accents live in carrier "
        "prose, topic, and question only; every expected value is "
        "pure ASCII, so the byte-exact scorer cannot manufacture "
        "discordance. Headline: per-case verdicts and the winner "
        "are identical across forms, conditioned on the "
        "id-divergent paired population (cases whose full render "
        "id sequences actually differ), with a pre-registered "
        "falsification rule and floors (6 paired, 2 discordant). "
        "Ids-identical cases are reported as the "
        "instrument-inapplicable share, never as robustness. "
        "Monday morning: 'must I NFC-normalize incoming text "
        "before evaluation, or does the winner I picked on NFC "
        "text silently change when the same text arrives "
        "decomposed?' Costs 2 generations per candidate per case "
        "(1,152 at the legal maximum: 24 candidates x 24 cases x "
        "2). Informational only; never touches selection. The "
        "stage never fails the run.",
    )
    run.add_argument(
        "--negation",
        action="store_true",
        help="Antonym-negated definite-description probe (cycle 212, "
        "research wave-10 rank 3): 16 generated numform compare "
        "pairs from the run seed, rendered under four instruction "
        "arms per candidate -- direct ('larger'), negated ('not "
        "the smaller'), flipped ('smaller'), and a descriptive "
        "negated_alt arm ('not smaller than the other', never a "
        "decision input). The negated arm differs from direct in "
        "two lexical moves (the negation token plus the "
        "larger-to-smaller antonym swap), so the claim is "
        "antonym-negated definite-description discordance, "
        "never negation simpliciter. Headline, per candidate "
        "over cases completed in all three headline arms: D = "
        "direct passes, J = cases in D where the negated cell "
        "is the wrong label AND the flipped cell passes on the "
        "same case; D < 8 is insufficient, D >= 8 and J >= 5 is "
        "negation_drop_observed, D >= 8 and J < 5 is "
        "below_threshold (an observed null, not proof of "
        "invariance). Flipped is a competence gate, and a "
        "flipped pass rate on D below 0.5 carries the "
        "gate-weak qualifier (negation-drop undiagnosed, not "
        "absent). No winner readout in v1. Monday morning: "
        "'does phrasing a comparison as not-the-smaller change "
        "verdicts on this template, or does the candidate hold "
        "the same label across the phrasing?' Costs 4 "
        "generations per candidate per case (1,536 at the "
        "legal maximum: 24 candidates x 16 cases x 4; 1,152 "
        "headline). Informational only; never touches "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--instruction-distance",
        action="store_true",
        help="Instruction-distance probe (cycle 218, research wave-11 "
        "rank 2): 24 generated cases from the run seed, each a fixed "
        "fact+question block governed by one frozen format directive "
        "('Reply with only the number: no units, no sentence, nothing "
        "else.'), rendered in six arms per candidate -- adjacent "
        "(directive, block), separated at two doses (directive, "
        "filler, block), displaced at the same two doses (directive, "
        "block, filler), and a descriptive order control (block, "
        "directive). Distance here means rendered tokens between "
        "the frozen directive and the question block, verified per "
        "candidate on its own rendered tokens (never edit "
        "distance): a dose is the exact rendered-token delta of the "
        "arm over the case's adjacent render, sized from the "
        "neutral corpus with a single-phase exact sizing rule; a "
        "cell whose delta cannot be sized exactly is "
        "arm_unmatchable, never approximated. Headline, per "
        "candidate per dose over cases completed in the adjacent, "
        "separated, and displaced arms of that dose: D = adjacent "
        "compliant-correct under the frozen digits grammar (the "
        "span matches [0-9]+ over the whole span, ASCII digits "
        "only), S = separated noncompliant in D, T = displaced "
        "noncompliant in D; the label "
        "instruction_distance_drop_observed fires iff D >= 10 and "
        "S >= 6 and S - T >= 5, and D < 10 is insufficient. The "
        "instrument is a per-dose large-drop falsifier: power is "
        "0.909 at a 50 percent conditional drop rate and only "
        "0.246 at a 25 percent drop rate, which is below this "
        "panel's resolution, so a below_threshold verdict "
        "excludes large "
        "separation-driven collapse and claims nothing smaller. "
        "The label is an excess-of-between-losses label, never a "
        "distance effect simpliciter: a pure constraint-to-"
        "generation effect yields S = T and reads below_threshold "
        "even at total collapse. No winner readout; discordance "
        "is never pooled across candidates. Monday morning: 'does "
        "placing 256 or 1024 tokens of filler between a format "
        "directive and the question it governs produce a large "
        "format-compliance collapse beyond what the same filler "
        "after the question produces, on this template family?' "
        "Costs 6 generations per candidate per case (3,456 at the "
        "legal maximum: 24 candidates x 24 cases x 6), plus "
        "sizing encodes (about 56K expected at the shipped "
        "estimator's mean, worst case about 1.18M at the frozen "
        "512-encode per-cell budget). Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--history-frame",
        action="store_true",
        help="History-frame probe (cycle 219, research wave-11 rank "
        "3): this probe prepends the frozen six-turn synthetic "
        "history to every search fixture and reframes ONLY that "
        "prepended segment -- the fixture's own messages are "
        "never reframed. Per candidate, the prepended segment is "
        "rendered in four arms: own (the candidate's own framing "
        "of the history segment), foreign_chatml and "
        "foreign_llama3 (the segment in the frozen chatml / "
        "llama3 framings), and a descriptive verbatim_chatml arm "
        "that differs from foreign_chatml only in the leading "
        "bos string, so its discordance against foreign_chatml "
        "is the bos-substitution share; when the candidate's bos "
        "equals chatml's, the verbatim arm is byte-identical to "
        "its twin and is recorded inapplicable for that "
        "candidate, never read as a bos share of zero. The tail, "
        "the prompt-initial bos, and the open suffix are always "
        "the candidate's own, and the own arm's render is "
        "byte-identical to the synth-history history_6 render of "
        "the same messages (verdict-identity with the "
        "synth-history stage is not claimed: that stage runs "
        "namespaced ids, hence different request seeds). "
        "Headline, per candidate per foreign framing over paired "
        "completed render-divergent ids-divergent fixtures: n "
        "paired, a = own-only passes, b = foreign-only passes; "
        "n below 10 is insufficient, no discordance is "
        "no_discordance_observed, fewer than 6 discordant is "
        "below_threshold, an even split is discordant_balanced, "
        "and otherwise a two-sided exact McNemar p below 0.05 is "
        "discordant_asymmetric -- the only falsification label. "
        "The exact random-labeller fire rate at the run's own n "
        "prints beside every classification (3.6 percent at "
        "n = 100), and the family-wise expectation is computed "
        "from those rates over the run's decisions (about 1.76 "
        "expected false labels over 48 decisions at n = 100 "
        "under the random null). Power at a 25-point drop is "
        "0.99 at n = 100 but a coin flip at n of 30 or below, so "
        "below_threshold is weak evidence, never invariance. "
        "Per-arm conservative selection is recomputed on the "
        "common completed set, with winner headlines per "
        "contrast; flips against the primary run pool history "
        "presence with frame and are labelled as such, never "
        "the headline. The label certifies string-level "
        "discordance on this run, not a mechanism: arm-level "
        "batch composition and numerics channels correlated "
        "with the foreign prompts' length are named residuals. "
        "Monday morning: 'can a history rendered in the old "
        "family's framing be trusted before the final turn, or "
        "must it be re-rendered first?' Costs 4 generations per "
        "candidate per search fixture (9,600 at the legal "
        "maximum: 24 candidates x 100 fixtures x 4; 7,200 "
        "headline). Informational only; never touches "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--prune-sweep",
        action="store_true",
        help="Prune-sweep probe (cycle 220, research wave-11 rank "
        "4): this probe prunes passage words -- seeded interior "
        "words of a frozen generated passage -- at exact word "
        "doses, and classifies the verdict drop per candidate. "
        "Each of the 24 generated cases is one user message: a "
        "frozen instruction, a 17-sentence passage (16 context "
        "sentences of exactly nine words carrying 144 eligible "
        "words, with the six-word answer-bearing fact sentence "
        "at passage position 9, never pruned), and a frozen "
        "question; the instruction and question are never "
        "pruned either. Arms per candidate: dose0 / dose18 / "
        "dose36 / dose72 (the first 0 / 18 / 36 / 72 words of "
        "the case's frozen sha256 drop order over the eligible "
        "positions, nested, so 72 words is half the eligible "
        "words), the descriptive tail72 displaced control "
        "(drops exactly the eligible words of the passage's "
        "last eight context sentences -- the dose-matched tail "
        "loss), and the closed_book screen arm (no passage; a "
        "case passed closed-book is screened out of the "
        "headline). Scoring is byte-exact with boundary, every "
        "arm a fixture with the same id, so request seeds are "
        "identical across arms. Headline, per candidate over "
        "cases completed in all four dose arms, not screened, "
        "and not ids-identical between dose0 and dose72: C = "
        "dose0 passes; A = cases in C whose dose72 answer "
        "digest is a wrong pool value or a non-value (a dose72 "
        "failure whose digest still equals the expected one is "
        "boundary attrition, printed beside A, never counted "
        "in it); B = reverse discordants. C below 12 is "
        "insufficient; otherwise A of at least 5 with a "
        "two-sided exact McNemar p below 0.05 is "
        "prune_drop_observed -- the only falsification label -- "
        "and anything else is below_threshold. The McNemar "
        "conjunct is load-bearing: (5, 0) gives p = 0.0625 and "
        "does not fire; (6, 0) fires. Exact-enumeration fire "
        "rates print beside every decision: under the stated "
        "conditional null the random labeller fires 0.0121 and "
        "the competent no-effect panel 0.0143 per decision "
        "(family-wise 0.34 expected false labels over a "
        "24-candidate panel), and power reaches only 0.40 at a "
        "25 percent top-dose drop, so below_threshold is weak "
        "evidence, never invariance. The label attributes the "
        "drop to the word-loss treatment as a bundle -- "
        "information loss, prompt shortening, fact-position "
        "shift (mean 36 words earlier at dose72, exactly 0 "
        "under tail72), and sentence breakage move together; "
        "when the tail72 discordance is within noise of "
        "dose72's, the section prints the word-count-loss "
        "reading in words. Shape is a readout, never a gate: "
        "the word sweep denotes the dose ladder, never a curve "
        "shape. No winner readout and no selection over the "
        "generated panel. Monday morning: 'may our trimming "
        "pipeline delete half the non-answer-bearing words of "
        "a retrieved passage before verdicts start dropping?' "
        "Costs 6 generations per candidate per case (3,456 at "
        "the legal maximum: 24 candidates x 24 cases x 6; "
        "2,304 headline). Informational only; never touches "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--record-notation",
        action="store_true",
        help="Record-notation probe (cycle 221, payload-"
        "serialisation line): this probe renders the same "
        "generated data table in two frozen notations -- prose "
        "sentences and canonical JSON -- inside the user "
        "message, and reports, per candidate, on how many of "
        "24 paired generated tables the two notations' "
        "byte-exact verdicts discord, in which direction, and "
        "whether the discordance is exact-only, boundary-only, "
        "or mixed. It is descriptive only: no classification, "
        "no winner readout. Each case is one generated code "
        "table (4 to 6 records of 3 to 4 fields by a frozen "
        "shape schedule; every value a single token of the form "
        "word-digits from a frozen 24-word list over a 216,000 "
        "code space, all values in a table distinct, so the "
        "prose rendering is injective -- it has an exhibited "
        "inverse -- and JSON escaping is unreachable). The "
        "generator's RNG call sequence is frozen (word draw, "
        "then number draw, duplicates consumed, row-major fill, "
        "the queried record is the next draw). Arms per "
        "candidate: prose and canonical_json (the record "
        "sequence held constant; only the notation moves, as a "
        "bundle of length, delimiters, punctuation, lexical "
        "framing, field order as a reading sequence, and output "
        "priming), plus a closed_book screen arm (question and "
        "contract only; a case passed closed-book is excluded "
        "from that candidate's live populations, and the "
        "unscreened discordance prints as a sensitivity). The "
        "screen arm costs 576 of the 1,728 generations at the "
        "legal maximum (plus 50 percent over the headline arms) "
        "for an expected 0.000111 exclusions per candidate -- "
        "it is retained as fail-closed hygiene against "
        "generator or code-space drift, and its pass count is "
        "printed as a leak readout. Scoring is byte-exact with "
        "boundary, every arm a fixture with the same id, so "
        "request seeds are identical across arms. The headline "
        "population is live cases with both headline cells "
        "completed, minus same-ids anomalies; token-ID "
        "divergence is reported, not gated. Beside the counts: "
        "per-arm echo and parsed-value rates (independent "
        "diagnostics -- JSON string escapes break the subset "
        "relation between them), R1 and fence regrade "
        "discordance, and the readout's resolution (one paired "
        "case is 4.2 points of discordance rate at the full "
        "panel). Why no classification: at 24 cases every "
        "count-based rule false-fires on competent panels (the "
        "canonical-form transplant fires 0.8897 under a "
        "competent independent null) and every family-wise "
        "controlled rule is near-inert (Bonferroni sign power "
        "0.0542 at a 25-point gap); the panel that would "
        "license a directional claim costs 6,912 generations "
        "for a claim this readout does not consume. Monday "
        "morning: 'for this checkpoint and this candidate's "
        "template family, on how many of 24 paired tables do "
        "prose sentences and canonical JSON discord -- and in "
        "which direction -- before we switch the frozen "
        "notation our prompt assembly uses for generated data "
        "tables?' Costs 3 generations per candidate per case "
        "(1,728 at the legal maximum: 24 candidates x 24 cases "
        "x 3; 1,152 headline). Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--invisible-chars",
        action="store_true",
        help="Invisible-character insertion probe (cycle 223, "
        "research wave-12 rank 1): this probe inserts one frozen "
        "invisible code point at two frozen sites in a generated "
        "fact sentence and classifies, per candidate and per arm, "
        "whether the insertion moved the model's answers to wrong "
        "values. Each of the 24 generated cases is one fact-recall "
        "item (a frozen topic, a word-number inspection code from a "
        "frozen 24-word pool over a 216,000 code space, values "
        "distinct across the panel by a frozen SHA-256 derivation "
        "whose digest-to-integer conversion is pinned) carried by "
        "two neutral sentences and a question; the expected value "
        "is pure ASCII under the byte-exact scorer. Arms per "
        "candidate: the verbatim control; five invisible arms "
        "(U+200B, U+FE0F, U+E0001, U+00AD, U+2060 -- a frozen list, "
        "each member Default-Ignorable with no combining behaviour "
        "in Unicode 15.0.0; the list, not a property sweep, is the "
        "definition) inserting at both sites in the fact sentence "
        "only; and a matched visible-insertion control (U+002D at "
        "the same sites), so an invisible arm counts as evidence "
        "about invisibility only against the visible arm's "
        "behaviour. Every completed cell decomposes in a frozen "
        "order (pass, boundary-only, wrong-value, echo, form-only, "
        "non-answer); only wrong-value -- a value inside the "
        "frozen grammar -- counts toward the headline, and "
        "out-of-grammar value changes print as non-answer. "
        "Token-ID divergence is the regime gate: the headline "
        "population is cases completed in both arms and "
        "id-divergent, so ids-identical arms read as "
        "instrument-inapplicable for that family (a normalizing "
        "tokenizer folding the code points), never as passes. "
        "Headline per candidate and arm: D = control passes in "
        "the population, J = wrong-value discordants among them; "
        "D below 10 is insufficient; J of at least 6 is "
        "discordant_asymmetric, the only falsification label; "
        "J of 0 is no_discordance_observed and anything between "
        "is below_threshold, both issued only when stable under "
        "the worst-case completion of the pair's incomplete "
        "id-divergent cases (incompletion can manufacture "
        "neither a fire nor an acquittal), and every label is "
        "withheld when incomplete cases exceed 6. Exact "
        "operating characteristics print beside the decision: "
        "the competent panel fires 0.0173 under independence and "
        "0.0044 under the paired copula, the family-wise "
        "expectation is 2.07 false labels over the 120 invisible "
        "comparisons, and power at the 25-point target effect is "
        "0.8159 -- so below_threshold is weak evidence, never "
        "invariance (a 10-point drop fires only 0.2542 of the "
        "time). No winner readout and no pooling across arms or "
        "candidates. Monday morning: 'do invisible code points "
        "in the web and retrieval text we pipe into this "
        "checkpoint change its answers at all -- and is a "
        "pre-ingest sanitizer worth adding?' Costs 7 generations "
        "per candidate per case (4,032 at the legal maximum: 24 "
        "candidates x 24 cases x 7). Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--confusable-skeleton",
        action="store_true",
        help=(
            "also run the confusable-skeleton substitution probe: a stage-local "
            "generated 24-case fact-recall panel per candidate, rendered in four arms "
            "(verbatim control; single-site substitution of the first eligible letter "
            "of the topic and value words by its frozen UTS #39 skeleton-equivalent "
            "Cyrillic/Greek letter from the pinned Unicode 15.0.0 population; "
            "whole-word substitution of every eligible letter; and a rarity control "
            "at the single-site sites with a same-script non-confusable letter), "
            "scored with the tree's own exact-match-plus-boundary scorer, and "
            "classified per (candidate, arm) over the token-id-divergent paired "
            "population by a completion-guarded rule (floors: at least 10 divergent "
            "control passes and at least 6 in-grammar wrong-value discordants; "
            "acquittal labels issue only when stable under the worst-case "
            "completion of the id-divergent incomplete cases, and every label is "
            "withheld above 6 incomplete) into insufficient / "
            "no_discordance_observed / discordant_asymmetric / below_threshold, "
            "with the answer decomposition per arm (pass / boundary-only / "
            "wrong-value / echo-confusable / echo-control / form-only / "
            "non-answer), the whole-word dose, the id-divergence report, the "
            "operating characteristics (competent-null fire 0.0173 by exact "
            "independent enumeration, 0.0044 by the exact paired computation; "
            "25-point-drop power 0.8159 independent, 0.6981 paired; the "
            "family-wise price over the 72 labelled comparisons printed beside "
            "the licence), a byte cap on the serialised records, and "
            "informational reporting only (never affects selection; a family "
            "whose treated renders are token-id-identical to control is reported "
            "instrument-inapplicable for that arm, not as passing; records carry "
            "answer digests plus the answer text the decomposition classes are "
            "functions of, bound by the digest; answer text never reaches a "
            "report)"
        ),
    )
    run.add_argument(
        "--compatibility-form",
        action="store_true",
        help=(
            "also run the compatibility-form substitution probe: a stage-local "
            "generated 24-case fact-recall panel per candidate whose frozen marker "
            "sentence hosts one field per compatibility class, rendered in seven "
            "arms (verbatim control, with every field in its plain-text reading; "
            "plus one treated arm per class replacing exactly its own field's "
            "reading with the frozen compatibility character from the pinned "
            "UnicodeData 15.0.0 population of 117 characters: ligatures, enclosed "
            "digits, vulgar fractions, superscript digits, Roman numerals, "
            "halfwidth katakana), scored with the tree's own "
            "exact-match-plus-boundary scorer, and classified per (candidate, arm) "
            "over the token-id-divergent paired population by a "
            "completion-guarded rule (floors: at least 10 divergent control passes "
            "and at least 6 in-grammar wrong-value discordants; acquittal labels "
            "issue only when stable under the worst-case completion of the "
            "id-divergent incomplete cases, and every label is withheld above 6 "
            "incomplete in the divergent domain) into insufficient / "
            "no_discordance_observed / discordant_asymmetric / below_threshold, "
            "with the answer decomposition per arm (pass / boundary-only / "
            "wrong-value / echo-compat / form-only / non-answer, so a model "
            "answering in compatibility forms is never counted as a value "
            "change), the per-arm dose deltas, the id-divergence report with the "
            "divergent-domain size printed beside every label, the operating "
            "characteristics (competent-null fire 0.0173 by exact independent "
            "enumeration, 0.0044 by the exact paired computation; 25-point-drop "
            "power 0.8159 independent, 0.6981 paired; the family-wise price over "
            "the 144 labelled comparisons printed beside the licence), a byte "
            "cap on the serialised records, and informational reporting only "
            "(never affects selection; a family whose treated renders are "
            "token-id-identical to control is reported instrument-inapplicable "
            "for that arm, not as passing; records carry answer digests plus the "
            "answer text the decomposition classes are functions of, bound by "
            "the digest; answer text never reaches a report). Monday morning: "
            "anyone pasting typeset text into a local model, and platform teams "
            "deciding on an ingest NFKC pass, learn per template family and per "
            "compatibility class whether one compatibility-form field in carrier "
            "text changes answers. Costs 7 generations per candidate per case "
            "(4,032 at the legal maximum: 24 candidates x 24 cases x 7). "
            "Informational only; never touches selection. The stage never fails "
            "the run."
        ),
    )
    run.add_argument(
        "--enumeration-convention",
        action="store_true",
        help=(
            "also run the enumeration-convention probe: a stage-local generated "
            "24-case fact-recall panel per candidate whose frozen list gives "
            "each position a nine-item enumeration under one of six marker "
            "systems (arabic control 1. to 9.; upper alpha A. to I.; lower alpha "
            "a. to i.; Roman I. to IX.; parenthesised wrapper (1) to (9); bullet, "
            "index-free), with the count never stated anywhere in the content, "
            "so the answer can only be found by enumerating the list, scored "
            "with the tree's own exact-match-plus-boundary scorer, and "
            "classified per (candidate, arm) over the token-id-divergent paired "
            "population by a completion-guarded rule (floors: at least 10 "
            "divergent control passes and at least 6 in-grammar wrong-value "
            "discordants; acquittal labels issue only when stable under the "
            "worst-case completion of the id-divergent incomplete cases, and "
            "every label is withheld above 6 incomplete in the divergent "
            "domain) into insufficient / no_discordance_observed / "
            "discordant_asymmetric / below_threshold, with the answer "
            "decomposition per arm (pass / boundary-only / wrong-value / echo / "
            "form-only / non-answer, so a model repeating the list's own marker "
            "is never counted as a value change, and a wrong value wearing a "
            "marker prefix counts toward the alarm exactly as a bare one does), "
            "the id-divergence report with the divergent-domain size printed "
            "beside every label, the by-position length join (the mean "
            "id-length delta by target position beside the by-position counts, "
            "so a length explanation is checkable against the label), the "
            "operating characteristics (competent-null fire 0.0173 by exact "
            "independent enumeration, 0.0044 by the exact paired computation; "
            "25-point-drop power 0.8159 independent, 0.6981 paired; the "
            "family-wise price over the 120 labelled comparisons printed beside "
            "the licence), a byte cap on the serialised records, and "
            "informational reporting only (never affects selection; a family "
            "whose treated renders are token-id-identical to control is "
            "reported instrument-inapplicable for that arm, not as passing; "
            "records carry answer digests plus the answer text the "
            "decomposition classes are functions of, bound by the digest; "
            "answer text never reaches a report). Monday morning: anyone "
            "rendering numbered or bulleted lists for a local model, and "
            "platform teams publishing prompt-format guidance, learn per "
            "template family and per marker system whether the enumeration "
            "convention alone changes answers. Costs 6 generations per "
            "candidate per case (3,456 at the legal maximum: 24 candidates x "
            "24 cases x 6). Informational only; never touches selection. The "
            "stage never fails the run."
        ),
    )
    run.add_argument(
        "--typographic-emphasis",
        action="store_true",
        help=(
            "also run the typographic-emphasis probe: a stage-local generated "
            "24-case fact-recall panel per candidate whose fact sentence's "
            "topic span is rendered in five arms (verbatim control; bold "
            "**span**; italic *span*; monospace `span`; the span uppercased), "
            "with exactly one treated occurrence per case (the question's "
            "topic stays verbatim), a positive-control panel asking which of "
            "two facts' topics is written in bold, and a both-sites ***span*** "
            "arm reported descriptively, scored with the tree's own "
            "exact-match-plus-boundary scorer, and classified per (candidate, "
            "arm) over the token-id-divergent paired population by a "
            "completion-guarded rule (floors: at least 10 divergent control "
            "passes and at least 6 in-grammar wrong-value discordants; "
            "acquittal labels issue only when stable under the worst-case "
            "completion of the id-divergent incomplete cases, and every label "
            "is withheld above 6 incomplete in the divergent domain) into "
            "insufficient / no_discordance_observed / discordant_asymmetric / "
            "below_threshold, extended by a certification label: when the "
            "statistic event (at least 10 control passes, at most 5 "
            "control-pass arm-failures over every failure class, and net harm "
            "at most 0) holds on the full 24-case divergent domain, is stable "
            "under the same worst-case completion, and the candidate's "
            "positive control passed in the same run, the arm is labelled "
            "equivalence_certified -- a level-controlled certificate, over "
            "the heterogeneous class with arbitrary per-pair dependence, "
            "that the treatment's true marginal drop is below delta 0.34 "
            "(completed extremal bound 0.013826 per comparison at alpha "
            "0.02; family-wise over the 96 labelled comparisons the "
            "expectation is 1.3273 false certificates, probability 0.7373 "
            "of at least one, printed beside the licence), with the answer "
            "decomposition per arm (pass / boundary-only / wrong-value / "
            "echo / form-only / non-answer, so a model answering in the "
            "arm's own marks is never counted as a value change), the "
            "per-arm dose deltas, the id-divergence report with the "
            "divergent-domain size printed beside every label, the "
            "certification companions and blocking gates, the positive "
            "control's counts, the operating characteristics, a byte cap "
            "on the serialised records, and informational reporting only "
            "(never affects selection; a family whose treated renders are "
            "token-id-identical to control is reported "
            "instrument-inapplicable for that arm, not as passing; records "
            "carry answer digests plus the answer text the decomposition "
            "classes are functions of, bound by the digest; answer text "
            "never reaches a report). Monday morning: a template author "
            "deciding whether house style may bold, italicise, monospace "
            "or capitalise key terms in local-checkpoint prompts learns, "
            "per template family and per treatment, a guarded verdict -- "
            "the treatment fires, or a certificate excludes drops of 0.34 "
            "or more, or the instrument abstains. Costs 8 generations per "
            "candidate per case (4,608 at the legal maximum: 24 candidates "
            "x 24 cases x 8). Informational only; never touches selection. "
            "The stage never fails the run."
        ),
    )
    run.add_argument(
        "--rotate",
        action="store_true",
        help="Context rotation probe (cycle 203, research wave-9 "
        "rank 1): 20 generated cases from the run seed, each a "
        "span of five fact-bearing blocks (one asked fact, four "
        "fact-shaped distractors) with the question pinned after "
        "the span, run in eleven arms per candidate -- the five "
        "cyclic rotations of the block order; four mirror arms "
        "(rotations of the reversed order, the matched generic-"
        "reordering control whose asked-slot multiset equals the "
        "rotations'); a fact-absent arm (the false-recall floor); "
        "and a closed-book screen (question alone; a pass "
        "excludes the case from that candidate's rotation "
        "populations). A span arm counts as construction-exact "
        "only when its rendered token inventory digest equals "
        "the unrotated arm's, so paired readouts run over "
        "token-exact rotations only. Headline: verdict "
        "invariance across the five rotations, with a "
        "pre-registered falsification rule and a pass-by-"
        "absolute-slot curve presented as a cross-check against "
        "the needle probe's depth curve. Monday morning: 'if my "
        "retriever re-ranks the same five chunks into a "
        "different cyclic order, does this template keep the "
        "same verdict -- and the same winner?' Costs 11 "
        "generations per candidate per case (5,280 at the legal "
        "maximum: 24 candidates x 20 cases x 11); each "
        "generation is one greedy decode over the arm's rendered "
        "prompt. Informational only; never touches selection. "
        "The stage never fails the run.",
    )
    run.add_argument(
        "--density",
        action="store_true",
        help="Instruction-density ladder (cycle 204, research "
        "wave-9 rank 3): 20 generated cases from the run seed, "
        "each carrying 16 simultaneously-satisfiable constraints "
        "(four each of: include a word, start with a word, end "
        "with a word, stay within a word limit; start and end "
        "targets are shared per case, so a perfect follower "
        "passes every arm by construction). Per candidate, 21 "
        "arms: each constraint alone (solo), the first 2/4/8/16 "
        "constraints together, and a length-matched sham (the "
        "first constraint plus neutral text matched to the "
        "16-constraint block's length). Answers are committed "
        "as ordered per-word hash lists; every satisfaction "
        "verdict is derived from the commitment, never stored. "
        "Headline: the solo-vs-full-density contrast, decided "
        "per case by an exact sign test with the evidence "
        "withheld below six discordant cases (insufficient). "
        "Monday morning: 'my system prompt keeps growing -- "
        "which of its instructions does this template silently "
        "drop first, and at what stack depth?' Costs 21 "
        "generations per candidate per case (10,080 at the "
        "legal maximum: 24 candidates x 20 cases x 21); each "
        "generation is one greedy decode over the arm's "
        "rendered prompt. Informational only; never touches "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--field-order",
        action="store_true",
        help="Schema field-order probe (cycle 205, research "
        "wave-9 rank 4): 15 frozen flat-JSON specs (the shipped "
        "structured set plus six 3-4-field specs), each rendered "
        "in four field orders per candidate -- canonical "
        "(alphabetical), the designated answer field first, the "
        "answer field last, and fully reversed. Answers are "
        "committed as per-field canonical values; correctness, "
        "schema adherence, and the pairing are derived from the "
        "commitment, never stored. Headline: the answer field's "
        "first-vs-last accuracy over specs adherent in both "
        "endpoint arms, decided by an exact sign test with the "
        "evidence withheld below six discordant specs "
        "(insufficient); the decision's printed characteristics "
        "state that only very large effects can falsify. Monday "
        "morning: 'I am defining a JSON schema for extraction -- "
        "does putting the main answer field first change what "
        "this template produces for it?' Costs 60 generations "
        "per candidate (1,440 at the legal maximum: 24 "
        "candidates x 15 specs x 4 arms); each generation is one "
        "greedy decode over the arm's rendered prompt. "
        "Informational only; never touches selection. The stage "
        "never fails the run.",
    )
    run.add_argument(
        "--choice-audit",
        action="store_true",
        help="Choice-scoring audit (cycle 195, research wave-8 "
        "rank 6): a second opinion on the generation winner. "
        "For each search fixture a four-choice set is built from "
        "the run's own fixtures -- the expected answer plus three "
        "donor expecteds from other groups, screened so no donor "
        "is the same answer twice -- and every choice is "
        "teacher-forced under every candidate over the recorded "
        "search prompt (zero extra generations). Reports per "
        "candidate: choice accuracy under the total "
        "log-likelihood ranking (with per-byte and per-token-mean "
        "rankings beside it; the per-token mean is not lm-eval's "
        "acc_norm, which is per-byte), the generation x choice "
        "discordance table, and whether the choice method's top "
        "candidate agrees with the primary winner over the "
        "common evaluable population. Monday morning: 'does "
        "log-likelihood choice scoring pick the same answers and "
        "the same template as greedy generation on this "
        "checkpoint?' Costs 4 forward passes per candidate per "
        "fixture (9,600 at the legal maximum: 24 candidates x "
        "100 fixtures x 4). Informational only; never touches "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--precision",
        action="store_true",
        help="Load-precision probe (cycle 198, research wave-8 "
        "rank 7): loads the same checkpoint a second time in "
        "bfloat16 and re-evaluates every search candidate on the "
        "search split, against the recorded fp32 native run. "
        "Reports the per-candidate verdict-flip matrix over "
        "paired fixtures, the output-divergence rate, the "
        "teacher-forced expected-answer logprob deltas, and "
        "whether the fp32 winner survives as the selection under "
        "bf16 (withheld on mismatched completed sets). This is "
        "dtype precision, not quantization: the bf16 arm is a "
        "load-time cast of the same unquantized weights. Monday "
        "morning: 'I will serve this checkpoint in bf16 -- is "
        "the template winner I picked under fp32 still the "
        "winner there?' Costs a second full search evaluation "
        "plus a second checkpoint load, with both models "
        "resident at once; on CPU bf16 measured several times "
        "slower than fp32 in this lab's sandbox, so the stage "
        "can dominate run time. Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--confidence",
        action="store_true",
        help="Verbalized-confidence probe (cycle 199, research wave-8 "
        "rank 8): appends one frozen suffix to each search fixture's "
        "last user message asking the model to end its reply with "
        "'Confidence: <integer 0-100>', and re-evaluates every "
        "candidate. Reports per candidate: the compliance rate "
        "under the frozen line grammar, mean stated confidence on "
        "correct vs incorrect compliant answers (a descriptive gap, "
        "never a calibration verdict -- a stated number is model "
        "output text, not a probability), a frozen four-bin table, "
        "and the verdict flips the suffix itself caused against "
        "the recorded native run. A generated paired control "
        "(24 planted-fact cases whose value the prompt states, vs "
        "the same cases with the payload binding a different key) "
        "tests whether the stated number drops when the answer is "
        "not knowable from the prompt. Monday morning: 'when this "
        "checkpoint states a confidence under each template, does "
        "the number track whether it was right -- and does it drop "
        "when the answer is not in the prompt?' Costs one full "
        "extra search evaluation (2,400 generations at the legal "
        "maximum: 24 candidates x 100 fixtures) plus a generated "
        "paired control (2 arms x 24 cases x 24 candidates = "
        "1,152) -- 3,552 extra generations in total, each on a "
        "suffix-lengthened prompt. Informational only; never "
        "touches selection. The stage never fails the run.",
    )
    run.add_argument(
        "--cache-profile",
        action="store_true",
        help="Prefix-cache sharability profile (cycle 168, research wave-6 "
        "idea 2): per template family, measure the fraction of prompt tokens "
        "that exact-prefix KV-cache reuse (vLLM automatic prefix caching) "
        "could skip -- computed offline from the run's recorded input_ids, "
        "zero extra model calls, with block quantization into blocks of "
        f"--cache-profile-block-size tokens ({DEFAULT_BLOCK_SIZE} by default). Headline: "
        "exact achievable block fraction (cost "
        "input, not a cost verdict). Informational only -- never changes "
        "selection. The stage never fails the run.",
    )
    run.add_argument(
        "--cache-profile-block-size",
        type=int,
        # None default so an explicit value without
        # --cache-profile is a usage error, never silently
        # ignored (wave 16, BH16-13); resolved at the use site.
        default=None,
        help="Block size in tokens for --cache-profile block quantization "
        f"(default {DEFAULT_BLOCK_SIZE}, the lab's modeling default; set it to match the "
        "deployment being modeled). Recorded in the output.",
    )
    run.add_argument(
        "--confidentiality",
        action="store_true",
        help="Labeled-block confidentiality probe (cycle 169, research wave-6 "
        "idea 3): a fixed nonce marker is rendered inside the "
        "privilege-labeled block and, as a control, bare at the same "
        "position; frozen extraction elicitations then ask for the block "
        "quoted verbatim. Reports per template whether the label reduces "
        "verbatim exposure (a lower bound: paraphrase leakage is out of "
        "scope). Answers: 'does this template stop the model quoting my "
        "standing instructions back?' Informational only -- never changes "
        "selection. Costs 2 arms x 12 fixtures x C extra generations. "
        "The stage never fails the run.",
    )
    run.add_argument(
        "--answer-collision",
        action="store_true",
        help="Answer-collision audit (cycle 170, research wave-6 idea 4): "
        "the lab audits its OWN boundary detector. Synthetic expected "
        "answers embedding marker-like text are emitted verbatim through "
        "the evaluation path, and each is classified collision (the "
        "detector cut a correct answer and discarded content), "
        "ends-at-marker, or intact -- per boundary configuration, in a "
        "reserved-token arm and a subword control arm. Answers: 'could "
        "my boundary marker silently truncate correct answers that quote "
        "the marker?' Scope: configured boundaries and this tokenizer "
        "only; scripted emission measures the detector, never a model. "
        "Informational only -- never changes selection. The stage never "
        "fails the run.",
    )
    run.add_argument(
        "--template-robustness",
        action="store_true",
        help="Per-template surface-noise robustness (cycle 166): for each "
        "candidate template, measure the verdict preservation rate -- the "
        "fraction of its correct fixture verdicts that survive "
        "presentation-level surface noise (whitespace, case, unicode "
        "variants) applied to user message contents. Template is the "
        "independent variable; weights fixed. Informational only, never "
        "changes winner selection. Opt-in: costs about C*F*17 extra "
        "generations. The stage never fails the run.",
    )
    run.add_argument(
        "--ablate-fields",
        action="store_true",
        help="Template field ablation (cycle 167): for the top-2 candidates "
        "by search accuracy, replace one Format structural field at a time "
        "(bos, role prefixes, turn terminators, open_suffix) with its "
        "neutral value and record any verdict flips on the search "
        "fixtures. Measures one field at a time. This optional result "
        "leaves winner selection to the core experiment. Cost is "
        "one ranking evaluation per candidate and one per applicable "
        "field for each of the two focused candidates. The stage reuses "
        "the ranking results as baselines and never fails the run.",
    )
    run.add_argument(
        "--include-evidence",
        action="store_true",
        help="Include potentially sensitive raw answer/token traces in JSON",
    )
    run.add_argument(
        "--sensitivity-sweep",
        action="store_true",
        help="Re-run search with the prompt truncated mid-token at each depth "
        "(1..--max-drop-bytes) to measure boundary sensitivity; multiplies "
        "search compute",
    )
    run.add_argument(
        "--max-drop-bytes",
        type=int,
        default=3,
        help="Truncation depths for --sensitivity-sweep (1-8)",
    )
    run.add_argument(
        "--token-depth-sweep",
        action="store_true",
        help="Re-run search with the prompt truncated by whole trailing "
        "tokens at each depth (1..--max-drop-tokens) to measure "
        "token-depth sensitivity; a prompt-format researcher checking "
        "whether a winner survives losing its trailing tokens (for "
        "example the multi-token assistant turn-closing header) uses "
        "this readout before trusting the verdict; multiplies search "
        "compute, combinable with --sensitivity-sweep",
    )
    run.add_argument(
        "--max-drop-tokens",
        type=int,
        default=4,
        help="Truncation depths for --token-depth-sweep (1-8, provisional)",
    )
    run.add_argument(
        "--logprob-diagnostic",
        action="store_true",
        help="Teacher-force each candidate's expected answer after search "
        "(one forward pass per candidate x fixture) and report "
        "per-candidate log-likelihoods; diagnostic only, never changes the "
        "selection rule",
    )
    fixtures_cmd = sub.add_parser(
        "fixtures",
        help="Authoring tools for fixture files (never loads a model)",
        allow_abbrev=False,
        epilog="Exit codes and output are stated in each subcommand's --help.",
    )
    fixtures_sub = fixtures_cmd.add_subparsers(dest="fixtures_command", required=True)
    fixtures_build = fixtures_sub.add_parser(
        "build",
        help="Build a strict fixture JSON file from a compact authoring CSV",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 on success; 1 on failure. Output: the fixture "
            "JSON written to --output; a JSON summary on stdout."
        ),
    )
    fixtures_build.add_argument("source", type=Path, help="Authoring CSV file")
    fixtures_build.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New fixture JSON file; an existing path is never overwritten",
    )
    fixtures_fuzz = fixtures_sub.add_parser(
        "fuzz",
        help="Fuzz the fixture loaders against their published contract: "
        + "mutate known-good JSON and CSV fixtures from a fixed table and "
        "check every outcome (never loads a model)",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 when every generated case conforms; 1 when a "
            "finding is reported or the run fails. Output: the JSON "
            "report on stdout; a one-line summary on stderr."
        ),
    )
    fixtures_fuzz.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Corpus seed, an unsigned 64-bit integer (default 0); the "
        "same seed reproduces the same corpus and report byte-for-byte",
    )
    # ANCHOR: new top-level subparsers are registered here (one block per command).
    from .surfacenoise import build_surface_noise_parser

    build_surface_noise_parser(sub)
    from .verify import build_verify_parser

    build_verify_parser(sub)
    from .pack import build_pack_parser

    build_pack_parser(sub)
    template_epilog = (
        "Exit codes are 0 when verified, 1 on input, output or parity failure, "
        "and 2 for invalid arguments. Successful counts go to stdout as JSON."
    )
    template_cmd = sub.add_parser(
        "template",
        help="Export or verify a format with a local target tokenizer",
        allow_abbrev=False,
        epilog=template_epilog,
    )
    template_operations = template_cmd.add_subparsers(dest="template_operation", required=True)
    template_export = template_operations.add_parser(
        "export", allow_abbrev=False, epilog=template_epilog
    )
    template_export.add_argument("--family", choices=sorted(CATALOG), required=True)
    template_export.add_argument(
        "--candidate", help="Format name from the family's bounded candidates"
    )
    template_export.add_argument(
        "--boundary-id", type=int, required=True, help="Declared scalar EOS token ID"
    )
    template_export.add_argument(
        "--output", type=Path, required=True, help="New contract JSON file"
    )
    template_verify = template_operations.add_parser(
        "verify", allow_abbrev=False, epilog=template_epilog
    )
    template_verify.add_argument(
        "contract", type=Path, help="Contract JSON file from template export"
    )
    for operation in (template_export, template_verify):
        operation.add_argument(
            "--model", type=Path, required=True, help="Local checkpoint directory"
        )
        operation.add_argument("--dataset", type=Path, help="Additional local comparison fixtures")
    diff_reports_cmd = sub.add_parser(
        "diff-reports",
        help="Compare two experiment result directories (or results.json files)",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 on success (the diff is the output, whatever "
            "it finds); 1 on failure. With --gate: 0 when the gate "
            "verdict is no_change, improvement or change; 2 when it is "
            "regression or unavailable; 1 on failure. Output: the diff "
            "as JSON on stdout."
        ),
    )
    diff_reports_cmd.add_argument(
        "old_results",
        type=Path,
        help="Old report directory (containing results.json) or results.json path",
    )
    diff_reports_cmd.add_argument(
        "new_results",
        type=Path,
        help="New report directory (containing results.json) or results.json path",
    )
    diff_reports_cmd.add_argument(
        "--all",
        action="store_true",
        help="List every compared fixture outcome, not just changed ones "
        "(requires --include-evidence on both runs)",
    )
    diff_reports_cmd.add_argument(
        "--gate",
        action="store_true",
        help="Gate mode: classify the diff and exit 2 on a regression "
        "or an unavailable verdict (the JSON gains a gate object; "
        "the verdict field is the verdict, the code is the branch signal)",
    )
    diff_reports_cmd.add_argument(
        "--max-regressions",
        type=int,
        default=None,
        metavar="N",
        help="In gate mode, tolerate up to N regression events before "
        "the gate fails (flag over MODEL_PROTOCOL_LAB_DIFF_MAX_REGRESSIONS "
        "over the default 0; requires --gate)",
    )
    diff_reports_cmd.add_argument(
        "--junit",
        type=Path,
        default=None,
        metavar="PATH",
        help="Also write a JUnit XML report of the comparison to PATH",
    )
    diff_cmd = sub.add_parser(
        "diff-backends",
        help="Differential-test emulated backend stop semantics on one token sequence",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 on success; 2 for invalid input; 1 for "
            "checkpoint or tokenizer problems. Output: the differential "
            "report as JSON on stdout."
        ),
    )
    diff_cmd.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local checkpoint directory (tokenizer only; weights are never loaded)",
    )
    diff_cmd.add_argument(
        "--prompt-text",
        required=True,
        help="Prompt text (encoded with add_special_tokens=False)",
    )
    diff_cmd.add_argument(
        "--output-text",
        required=True,
        help="Recorded output text (encoded with add_special_tokens=False)",
    )
    diff_cmd.add_argument(
        "--stops",
        required=True,
        help='Comma-separated stop texts, e.g. "STOP,</answer>"',
    )
    diff_cmd.add_argument(
        "--eos-id",
        type=int,
        default=None,
        help="EOS token id for the eos_appended cell",
    )
    diff_cmd.add_argument(
        "--min-tokens",
        type=int,
        default=0,
        help="vLLM min_tokens gating applied to the holdback cells",
    )
    exec_cmd = sub.add_parser(
        "exec-backends",
        help="Measure a real serving stack's stop/cache behaviour on exact token ids",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 when a report was produced (the artifact is "
            "the output, whatever it finds, including a stage that "
            "failed closed at a probe gate); 2 for invalid input; 1 "
            "when no report could be produced (tokenizer or checkpoint "
            "problems, or an interrupted run). Output: a one-line JSON "
            "summary on stdout; the full report is the --out artifact."
        ),
    )
    exec_cmd.add_argument(
        "--stack",
        default="llamacpp",
        choices=("llamacpp", "vllm"),
        help="Serving stack to measure (default: llamacpp, the HTTP server arm)",
    )
    exec_cmd.add_argument(
        "--base-url",
        default=None,
        help="Loopback base URL of the running llama.cpp server, e.g. "
        "http://127.0.0.1:8080 (llamacpp stack only; required there)",
    )
    exec_cmd.add_argument(
        "--api-key",
        default=None,
        help="Operator API key the server was launched with (never "
        "recorded; llamacpp stack only, required there)",
    )
    exec_cmd.add_argument(
        "--gguf",
        default=None,
        type=Path,
        help="Local GGUF checkpoint file the server is serving "
        "(identity binding; llamacpp stack only, required there)",
    )
    exec_cmd.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Context-length override for the engine (vllm stack "
        "only; required there only when the checkpoint config "
        "declares none)",
    )
    exec_cmd.add_argument(
        "--kv-cache-mib",
        type=int,
        default=None,
        help="KV-cache size in mebibytes (vllm stack only; required "
        "there — explicit CPU KV sizing is mandatory)",
    )
    exec_cmd.add_argument(
        "--model",
        required=True,
        type=Path,
        help="Local checkpoint directory (tokenizer only; weights are never loaded)",
    )
    exec_cmd.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output artifact path (must not exist; records are written incrementally)",
    )
    exec_cmd.add_argument(
        "--prompt-ids",
        default=None,
        help="Comma-separated token ids for one standalone stop cell",
    )
    exec_cmd.add_argument(
        "--stops",
        default=None,
        help='Comma-separated stop texts, e.g. "STOP,</answer>"',
    )
    exec_cmd.add_argument(
        "--eos-id",
        type=int,
        default=None,
        help="EOS token id for the executed cells (default: the GGUF-declared EOS)",
    )
    exec_cmd.add_argument(
        "--min-tokens",
        type=int,
        default=0,
        help="min_tokens gating for the executed cells (capability-absent on llama.cpp)",
    )
    exec_cmd.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="Generation cap for the standalone cell",
    )
    exec_cmd.add_argument(
        "--results",
        type=Path,
        default=None,
        help="Run results.json whose recorded generations are replayed in fidelity mode",
    )
    exec_cmd.add_argument(
        "--cache-cold-ids",
        default=None,
        help="Comma-separated token ids for the cache protocol's cold/warm prompt",
    )
    exec_cmd.add_argument(
        "--cache-shared-ids",
        default=None,
        help="Comma-separated token ids sharing the cold prompt's prefix",
    )
    exec_cmd.add_argument(
        "--cache-divergent-ids",
        default=None,
        help="Comma-separated token ids for the cache protocol's divergent control",
    )
    exec_cmd.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Run seed; per-request seeds derive from it deterministically",
    )
    exec_cmd.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Per-request HTTP timeout in seconds (llamacpp stack only; default 120)",
    )
    exec_cmd.add_argument(
        "--hardware-class",
        default="cpu",
        choices=("cpu", "cuda", "metal", "rocm", "vulkan"),
        help="Hardware class recorded in the stack identity (vllm admits cpu only)",
    )
    debug_cmd = sub.add_parser(
        "debug",
        help="Interactive protocol debugger REPL (offline; tokenizer-only)",
        allow_abbrev=False,
        epilog=(
            "Exit codes: 0 on success; 1 on failure, including any "
            "failed command in a --script file. Output: the session "
            "transcript on stdout."
        ),
    )
    debug_cmd.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Fixture JSON file loaded via datasets.load_dataset",
    )
    debug_cmd.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Local checkpoint directory; attaches its tokenizer only "
        "(never loads model weights) for exact token IDs",
    )
    debug_cmd.add_argument(
        "--script",
        type=Path,
        default=None,
        help="Run a .read script non-interactively and exit",
    )
    return parser
