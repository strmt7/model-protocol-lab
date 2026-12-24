"""Docs-currency audit pins (Cycle 178, 2026-10-20).

Cycle 178 brought the user-facing docs back in line with the shipped
tree after a read-only swarm audit (researcher/verifier briefs in the
wave-7 round) found systematic drift: README Capabilities omitted
shipped probes and the `pack` command, the README sample-report
paragraph claimed sections the committed sample does not render,
USAGE sections 6 and 12 carried stale inventories, USAGE 8.33-8.36
sat physically after section 14, the FAQ stopped at the cycle-130
era, the CHANGELOG had no entries for cycles 164/166/167/172 (and no
Added entry for 165), VALIDATION's evidence header claimed
"cycles 10-153" while citing cycles 176-177, and its ruff line
stated a file count without the scope that produces it.

These tests pin the corrected state so the drift cannot silently
return. They do NOT pin historical snapshot sections (older
VALIDATION evidence blocks keep their own era's numbers, per the
standing snapshot rule).
"""

import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from tests._test_conventions import nonempty_glob

REPO_ROOT = Path(__file__).resolve().parent.parent
# NB: no .resolve() on sys.executable -- the project .venv python is a
# symlink, and resolving it would escape into the system bin directory.
BIN_DIR = Path(sys.executable).parent

README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
USAGE = (REPO_ROOT / "docs" / "USAGE.md").read_text(encoding="utf-8")
CHANGELOG = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
VALIDATION = (REPO_ROOT / "VALIDATION.md").read_text(encoding="utf-8")
SEALED = (REPO_ROOT / "docs" / "SEALED_BUNDLE_DESIGN.md").read_text(encoding="utf-8")

# Every stage/probe argument on the `run` subcommand (cli.py run
# block, lines 185-483): the README Capabilities section must name
# each one. Core plumbing (--model, --dataset, ...) is documented in
# Quick start / USAGE section 5 and intentionally not pinned here.
RUN_PROBE_FLAGS = [
    "--transfer-model",
    "--perturb",
    "--token-healing",
    "--hierarchy",
    "--prefill",
    "--synth-history",
    "--few-shot",
    "--batch-invariance",
    "--position",
    "--stop-cause",
    "--ws-scan",
    "--structured",
    "--deliforge",
    "--fake-turn",
    "--tool-call",
    "--verbosity",
    "--refusals",
    "--scorer-lens",
    "--aliasing",
    "--repeat",
    "--distract",
    "--leading",
    "--numform",
    "--dateline",
    "--multiturn",
    "--needle",
    "--placement",
    "--rotate",
    "--choice-audit",
    "--cache-profile",
    "--cache-profile-block-size",
    "--confidentiality",
    "--answer-collision",
    "--template-robustness",
    "--ablate-fields",
    "--include-evidence",
    "--sensitivity-sweep",
    "--max-drop-bytes",
    "--logprob-diagnostic",
    "--canonical-form",
    "--negation",
    "--instruction-distance",
    "--history-frame",
    "--prune-sweep",
    "--record-notation",
    "--invisible-chars",
    "--confusable-skeleton",
    "--compatibility-form",
    "--enumeration-convention",
]


class DocsCurrencyTests(unittest.TestCase):
    """Docs currency tests."""

    def test_callable_audit_records_public_contracts_in_signature_order(self):
        """Inspect lexical documentation targets without importing the audited package."""
        from tempfile import TemporaryDirectory

        from tools.callable_contract_audit import audit, audit_returns

        fixture = (
            "raise RuntimeError('audited source executed')\n"
            "def primary(first, /, *items, final=None, **options):\n"
            '    """Use first."""\n'
            "    def internal(hidden): pass\n"
            "class Public:\n"
            "    def run(self): pass\n"
            "class _Private:\n"
            "    def delegate(self, value): pass\n"
        )
        with TemporaryDirectory() as work:
            package = Path(work) / "model_protocol_lab"
            package.mkdir()
            (package / "example.py").write_text(fixture, encoding="utf-8")
            report = audit(Path(work))
            (package / "results.py").write_text(
                "def one() -> 'int':\n"
                '    """One example."""\n'
                "def stream() -> Iterator[str]:\n"
                '    """Stream an example.\n\n'
                "    Yields\n"
                "    ------\n"
                "    str\n"
                "        One value.\n"
                '    """\n'
                "def stop() -> typing.Never: pass\n"
                "def side_effect() -> None: pass\n"
                "def maybe() -> int | typing.Never:\n"
                '    """Return an optional result.\n\n'
                "    Returns:\n"
                "        The value when the call completes.\n"
                '    """\n',
                encoding="utf-8",
            )
            results = audit_returns(Path(work))
        self.assertEqual(
            report["totals"], {"modules": 1, "callables": 4, "public": 2, "missing": 1, "review": 1}
        )
        primary, method = report["modules"][0]["targets"]
        self.assertEqual(primary["name"], "primary")
        self.assertEqual(primary["unmentioned_parameters"], ["items", "final", "options"])
        self.assertEqual(method["name"], "Public.run")
        self.assertTrue(method["missing_docstring"])
        self.assertEqual(results["totals"], {"modules": 2, "value_annotations": 3, "review": 1})
        self.assertEqual(
            results["modules"],
            [
                {
                    "path": "model_protocol_lab/results.py",
                    "targets": [{"name": "one", "line": 1, "return_annotation": "int"}],
                }
            ],
        )

    def test_callable_audit_explicit_parameter_sections(self):
        """Review complete declarations without requiring sections for concise contracts."""
        from tempfile import TemporaryDirectory

        from tools.callable_contract_audit import audit_sections

        fixture = (
            "raise RuntimeError('audited source executed')\n"
            "def good(first, /, *items, final=None, **options):\n"
            '    """Read an explicit section.\n\n'
            "    Parameters\n"
            "    ----------\n"
            "    first, *items : object\n"
            "        A grouped declaration.\n"
            "    final\n"
            "        Keyword-only value.\n"
            "    **options\n"
            "        Other settings.\n\n"
            "    Returns\n"
            "    -------\n"
            "    int\n"
            "        Not a parameter.\n"
            '    """\n'
            "def wrong(first, second, third):\n"
            '    """Review this section.\n\n'
            "    Parameters\n"
            "    ----------\n"
            "    second\n"
            "    first\n"
            "    second\n"
            "    extra\n"
            "    42 : int\n"
            '    """\n'
            "def concise(value):\n"
            '    """Return value."""\n'
        )
        with TemporaryDirectory() as work:
            package = Path(work) / "model_protocol_lab"
            package.mkdir()
            (package / "example.py").write_text(fixture, encoding="utf-8")
            report = audit_sections(Path(work))
        self.assertEqual(report["totals"], {"modules": 1, "public": 3, "sections": 2, "review": 1})
        (module,) = report["modules"]
        (target,) = module["targets"]
        self.assertEqual(target["name"], "wrong")
        self.assertEqual(target["missing_parameters"], ["third"])
        self.assertEqual(target["unknown_parameters"], ["extra"])
        self.assertEqual(target["duplicate_parameters"], ["second"])
        self.assertEqual(target["unrecognized_declarations"], ["42 : int"])
        self.assertTrue(target["out_of_order"])

    def test_readme_names_every_run_probe_flag(self):
        """Readme names every run probe flag."""
        for flag in RUN_PROBE_FLAGS:
            self.assertIn(
                flag,
                README,
                f"README does not name run probe flag {flag}",
            )

    def test_readme_names_pack_and_fixtures_fuzz(self):
        # Both shipped without any README mention before cycle 178.
        """Readme names pack and fixtures fuzz."""
        self.assertIn("model-protocol-lab pack", README)
        self.assertIn("fixtures fuzz", README)

    def test_readme_canonicality_bullet_not_inverted(self):
        # boundary_audit.rate is n_problem / n_usable: the fraction
        # of pairs that do NOT re-encode. The pre-178 bullet called
        # the complementary (success) fraction the PBP rate.
        """Readme canonicality bullet not inverted."""
        self.assertRegex(README, r"whose combined text yields different\s+IDs when re-encoded")
        self.assertNotIn(
            "whose concatenated text re-encodes to the recorded ids",
            README,
        )

    def test_changelog_backfilled_cycles(self):
        # Cycles that shipped without entries, found by the audit.
        """Changelog backfilled cycles."""
        for cycle in (164, 166, 167, 172):
            self.assertIn(f"(cycle {cycle} ", CHANGELOG)
        # Cycle 165 had a Fixed heading but no Added heading for its
        # surface-noise feature.
        self.assertIn("### Added (cycle 165 ", CHANGELOG)

    def test_sealed_bundle_design_scopes_strict_claims(self):
        # F8: the pre-parse enforces disk/ZIP64 properties at the
        # EOCD record only; the design doc must say so.
        """Sealed bundle design scopes strict claims."""
        self.assertIn("ZIP64 sentinel", SEALED)
        self.assertNotIn("and ZIP64 is rejected", SEALED)

    def test_usage_stage_sections_inside_section_8(self):
        # Sections 8.33-8.36 sat after section 14 until cycle 178.
        """Usage stage sections inside section 8."""
        idx_833 = USAGE.index("### 8.33 ")
        idx_836 = USAGE.index("### 8.36 ")
        idx_sec9 = USAGE.index("## 9. ")
        self.assertLess(idx_833, idx_sec9)
        self.assertLess(idx_836, idx_sec9)

    def test_validation_header_covers_latest_cycle(self):
        # The first "## " section (index 1; index 0 is the title).
        # Bump the pinned range whenever a cycle updates the top
        # evidence section (179 -> 180 in cycle 180; 192 -> 195 in
        # cycle 195; 195 -> 199 in cycle 199; 199 -> 200 in cycle 200;
        # 201 -> 202 in cycle 202; 202 -> 203 in cycle 203;
        # 203 -> 204 in cycle 204; 204 -> 205 in cycle 205;
        # 205 -> 206 in cycle 206; 206 -> 207 in cycle 207;
        # 207 -> 208 in cycle 208; 208 -> 209 in cycle 209;
        # 209 -> 210 in cycle 210; 210 -> 211 in cycle 211;
        # 211 -> 212 in cycle 212; 212 -> 213 in cycle 213;
        # 213 -> 214 in cycle 214; 214 -> 215 in cycle 215;
        # 215 -> 216 in cycle 216; 216 -> 217 in cycle 217;
        # 217 -> 218 in cycle 218; 225 -> 226 in cycle 226;
        # 227 -> 228 in cycle 228; 228 -> 229 in cycle 229;
        # 229 -> 230 in cycle 230; 231 -> 232 in cycle 232;
        # 234 -> 235 in cycle 235; 235 -> 236 in cycle 236;
        # 236 -> 237 in cycle 237; 237 -> 238 in cycle 238;
        # 238 -> 239 in cycle 239; 239 -> 240 in cycle 240;
        # 240 -> 241 in cycle 241; 241 -> 242 in cycle 242;
        # 242 -> 243 in cycle 243; 243 -> 244 in cycle 244;
        # 244 -> 246 in cycle 246 — cycle 245 was a lock-only
        # change that did not update this section;
        # 246 -> 247 in cycle 247; cycle 287 split the December
        # 247-253 paragraphs from the historical 10-246 record
        # instead of extending the historical heading over them).
        """Validation header covers latest cycle."""
        sections = VALIDATION.split("\n## ")
        self.assertIn("cycles 247–253", sections[1])
        self.assertIn("executed 2026-12-17 → 2026-12-19", sections[1])
        self.assertIn("cycles 10–246", sections[2])
        self.assertNotIn("cycles 10–253", VALIDATION)


class ValidationRuffCountPinTests(unittest.TestCase):
    """Validation ruff count pin tests."""

    def test_validation_ruff_count_matches_live_ci_scope(self):
        # The claim lives in VALIDATION's historical continuous-
        # development section; its count is nevertheless maintained
        # against the live CI scope by this pin.
        """Validation ruff count matches live ci scope."""
        section = next(part for part in VALIDATION.split("\n## ") if "cycles 10–246" in part)
        match = re.search(r"\((\d+) files in that CI scope", section)
        self.assertIsNotNone(match, "VALIDATION section lost its scoped ruff count")
        claimed = int(match.group(1))  # type: ignore[union-attr]
        # Tool scripts sit beside the interpreter in a POSIX venv,
        # but in the Scripts subdirectory of a Windows installation,
        # with the .exe suffix (RR-18 follow-up).
        suffix = ".exe" if os.name == "nt" else ""
        candidates = (BIN_DIR / ("ruff" + suffix), BIN_DIR / "Scripts" / ("ruff" + suffix))
        exe = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
        self.assertTrue(exe.exists(), f"expected tool at {exe}")
        proc = subprocess.run(
            [
                str(exe),
                "format",
                "--check",
                "model_protocol_lab",
                "tests",
                "examples",
                "tools",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
        live = re.search(r"(\d+) files already formatted", proc.stdout)
        self.assertIsNotNone(live)
        self.assertEqual(
            claimed,
            int(live.group(1)),  # type: ignore[union-attr]
            "VALIDATION's ruff count drifted from the live CI-scope run",
        )


class MovementReviewDocsCoherenceTests(unittest.TestCase):
    """Movement-review + claims-sweep + wave-16 docs repairs
    stay repaired: the invalid boundary-occurrence derivation,
    the fabricated single-threaded directive, the ChatSpec
    misattribution, the eight-components count, the stale
    12-command census, and the vacuous TinyLlama probe claim
    cannot return."""

    def _doc(self, rel):
        return (REPO_ROOT / rel).read_text(encoding="utf-8")

    def test_no_invalid_boundary_occurrence_claims(self):
        forbidden = (
            "occurred in 0 of",
            "occurred in zero outputs",
            "failing component in every case",
            "does the token-ID boundary sequence occur",
            "sequence occurred in zero",
            "no content-conditional template logic detected",
            "template probe with no findings",
            "(8 word-swap pairs, no findings)",
            "(48 probes)",
        )
        for rel in (
            "docs/REAL_CHECKPOINT_VALIDATION.md",
            "docs/RESEARCH_LOG.md",
            "CHANGELOG.md",
            "docs/RELEASE_NOTES_0.2.0.md",
            "VALIDATION.md",
        ):
            text = self._doc(rel)
            for phrase in forbidden:
                self.assertNotIn(phrase, text, f"{phrase!r} returned in {rel}")

    def test_swarm_governance_restored(self):
        agents = self._doc("AGENTS.md")
        self.assertIn("## Collaborative swarm (standing owner requirement, 2026-10-19)", agents)
        self.assertNotIn("Single-threaded development", agents)
        status = self._doc("docs/STATUS_AND_IMPLEMENTATION_PLAN.md")
        self.assertIn("collaborative-swarm", status)
        self.assertNotIn("One worker will continue", status)
        self.assertNotIn("single worker", status)
        self.assertNotIn("single-worker", status)

    def test_command_census_matches_parser(self):
        from model_protocol_lab.cli_parser import build_parser

        parser = build_parser()
        names = set()
        for action in parser._actions:
            choices = getattr(action, "choices", None)
            if isinstance(choices, dict) and choices:
                names = set(choices)
        self.assertEqual(len(names), 13, names)
        stability = self._doc("docs/STABILITY_CONTRACT.md")
        self.assertIn("13 top-level", stability)
        self.assertIn("`template`", stability)
        for name in names:
            self.assertRegex(stability, rf"`{re.escape(name)}[` ]", name)
            self.assertRegex(USAGE, rf"`{re.escape(name)}[` ]", name)

    def test_exit_rows_corrected(self):
        self.assertIn("1 failure; misuse is an argparse error, 2", USAGE)
        self.assertIn(
            "| `template export`, `template verify` | runtime, tokenizer and "
            "exact prompt checks passed; export writes the contract | "
            "2 invalid arguments; 1 rejected input",
            USAGE,
        )
        self.assertIn("argument-validation refusal", USAGE)
        stability = self._doc("docs/STABILITY_CONTRACT.md")
        self.assertIn("3 probe unavailable", stability)
        self.assertNotIn("vocabulary is uniform", stability)

    def test_nine_components_named(self):
        self.assertIn("nine more components", CHANGELOG)
        self.assertNotIn("eight more components", CHANGELOG)
        for name in (
            "nvidia-cublas",
            "cuda-cupti",
            "cuda-nvrtc",
            "cuda-runtime",
            "cufft",
            "cufile",
            "cusolver",
            "cusparse",
            "nvtx",
        ):
            self.assertIn(name, CHANGELOG)

    def test_chatspec_misattribution_removed(self):
        research = self._doc("docs/RESEARCH_LOG.md")
        self.assertNotIn("ChatSpec", research)
        self.assertIn("| ChatLint |", research)

    def test_evidence_records_committed(self):
        records = sorted(nonempty_glob(REPO_ROOT / "docs/evidence/2026-11-05-r2-matrix", "*.json"))
        self.assertEqual(len(records), 7)
        rcv = self._doc("docs/REAL_CHECKPOINT_VALIDATION.md")
        self.assertIn("docs/evidence/2026-11-05-r2-matrix/", rcv)

    def test_tinyllama_probe_rebanked_evidence(self):
        """The restored TinyLlama probe claim must rest on the
        re-banked record, recomputed here: the cycle-235 record
        stays described as vacuous, and the clean verdict's
        numbers must match the committed 2026-12-16 evidence."""
        rcv = self._doc("docs/REAL_CHECKPOINT_VALIDATION.md")
        self.assertIn("vacuous evidence", rcv)
        self.assertIn("clean 8/8", rcv)
        self.assertIn("(576 probes)", rcv)
        self.assertIn("docs/evidence/2026-12-16-template-probe/doctor_tinyllama.json", rcv)
        evidence = REPO_ROOT / "docs/evidence/2026-12-16-template-probe"
        doctor = json.loads((evidence / "doctor_tinyllama.json").read_text(encoding="utf-8"))
        probe = doctor["template_probe"]
        self.assertEqual(probe["status"], "ok")
        self.assertEqual(probe["renders_used"], 40)
        self.assertEqual(probe["counts"]["clean"], 8)
        self.assertEqual(probe["counts"]["render_error"], 0)
        self.assertEqual(probe["findings"], [])
        self.assertTrue(all(arm["facts"] == ["unchanged"] for arm in probe["role_arms"]))
        conformance = json.loads(
            (evidence / "conformance_tinyllama_chatml.json").read_text(encoding="utf-8")
        )["template_conformance"]
        diffs = conformance["diffs"]
        self.assertEqual(len(diffs), 36)
        self.assertTrue(all(entry["status"] == "ok" for entry in diffs))
        validation = self._doc("VALIDATION.md")
        self.assertIn("clean 8/8 over 40 renders", validation)

    def test_claims_sweep_2026_12_24_repairs_stay_repaired(self):
        """Cycle-287 claims repairs cannot silently regress."""
        agents = self._doc("AGENTS.md")
        self.assertIn("tools/diff_coverage_gate.py", agents)
        handover = self._doc("docs/HANDOVER.md")
        self.assertNotIn("no existing complete `tools/local_ci.py`", handover)
        self.assertIn("Current-state pointer (updated 2026-12-24)", handover)
        release_notes = self._doc("docs/RELEASE_NOTES_0.2.0.md")
        self.assertIn("litellm 1.113.4", release_notes)
        self.assertNotIn("litellm 1.112.2; see", release_notes)
        self.assertIn("dependency window #59-#69", CHANGELOG)
        self.assertIn("Retrospective follow-up recorded in cycle 287", CHANGELOG)
        self.assertIn("`292ee247`", CHANGELOG)
        self.assertIn("`3a3fa6df`", CHANGELOG)


if __name__ == "__main__":
    unittest.main()
