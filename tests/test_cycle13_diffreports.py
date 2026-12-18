"""Cycle 13: `mpl diff-reports` -- deterministic comparison of two result dirs.

Covers ``model_protocol_lab/diffreports.py`` and the CLI wiring:

- decision flip and winner change (JSON + stderr summary);
- per-candidate verdict flips on search and held-out;
- per-fixture outcome diffs (changed-only default, ``--all`` for all);
- config-drift warnings (families, candidates, boundaries, max-new-tokens,
  model fingerprint, fixture sets);
- identical runs -> "no differences";
- missing evidence (no ``--include-evidence``) degrades loudly, never guesses;
- hostile/malformed ``results.json`` collapses to fixed error codes, no
  tracebacks, no hangs;
- determinism (same inputs -> byte-identical output) and JSON-serializability.

All result files are synthetic dicts; no model, no network.
"""

import json
import os
import sys
import time
import unittest

from model_protocol_lab.cli import main
from model_protocol_lab.diffreports import (
    MAX_RESULTS_BYTES,
    _config_snapshot,
    diff_reports,
    load_results,
    render_summary,
)


def _obs(fixture, ok, candidate="cand"):
    """Obs."""
    return {
        "candidate": candidate,
        "fixture": fixture,
        "input_ids": [],
        "output_ids": [],
        "answer": "a",
        "exact_match": ok,
        "boundary_found": ok,
        "boundary_text_match": ok,
        "raw_reason": None,
        "error": None,
        "status": "complete",
    }


def _summary(passes, planned):
    """Summary."""
    return {
        "status": "complete",
        "planned": planned,
        "attempted": planned,
        "aggregate_eligible": True,
        "exact_and_boundary_passes": passes,
        "rate": passes / planned if planned else None,
        "encoded_input_tokens": 0,
        "retained_output_tokens": 0,
        "failure_code": None,
    }


def _entry(name, passes, planned, outcomes=(), boundary=(198,)):
    """Entry."""
    observations = [_obs(fixture, ok, candidate=name) for fixture, ok in outcomes]
    return {
        "format": {"name": name},
        "candidate_fingerprint": "fp-" + name,
        "boundary_token_ids": list(boundary),
        "summary": _summary(passes, planned),
        "observations": observations,
    }


def _held_out(passes, planned, outcomes):
    """Held out."""
    return {
        "summary": _summary(passes, planned),
        "observations": [_obs(fixture, ok) for fixture, ok in outcomes],
    }


def _results(
    *,
    decision="compatible_on_fixture_set",
    winner="llama3",
    candidates=("llama3", "chatml"),
    passes=(2, 1),
    planned=2,
    outcomes=(("f1", True), ("f2", True)),
    held_outcomes=(("h1", True),),
    boundary=(198,),
    max_new_tokens=64,
    fingerprint="fp-backend-1",
):
    """Results.

    Producer-consistent by construction (BH17-13/16): each
    candidate's observation outcomes recompute its summary, the
    default has a unique search winner, and the held-out
    summary matches its rows -- so the stored decision binds.
    """
    planned = len(outcomes)
    search = []
    for name, p in zip(candidates, passes, strict=False):
        rows = [(fixture, index < p) for index, (fixture, _ok) in enumerate(outcomes)]
        search.append(_entry(name, p, planned, outcomes=rows, boundary=boundary))
    held_passes = sum(1 for _fixture, ok in held_outcomes if ok)
    held = _held_out(held_passes, len(held_outcomes), held_outcomes) if winner is not None else None
    return {
        "schema_version": 1,
        "seed": 0,
        "max_new_tokens": max_new_tokens,
        "boundary_token_ids": list(boundary),
        "backend_fingerprint": fingerprint,
        "decision": decision,
        "selected_candidate": winner,
        "search": search,
        "held_out": held,
    }


def _write_results(tmp_path, name, payload):
    """Write results."""
    directory = tmp_path / name
    directory.mkdir()
    (directory / "results.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def _run_cli(old, new, capsys, *extra):
    """Run cli."""
    code = main(["diff-reports", str(old), str(new), *extra])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


# ---------------------------------------------------------------------------
# Core comparisons
# ---------------------------------------------------------------------------
class _CaptureShim:
    """Minimal pytest-capsys stand-in: redirect_stdout/stderr + readouterr()."""

    def __init__(self) -> None:
        import contextlib
        import io

        self._out = io.StringIO()
        self._err = io.StringIO()
        self._out_ctx = contextlib.redirect_stdout(self._out)
        self._err_ctx = contextlib.redirect_stderr(self._err)

    def __enter__(self) -> "_CaptureShim":
        """Acquire both streams, restoring the first if the second fails."""
        from contextlib import ExitStack

        with ExitStack() as stack:
            stack.enter_context(self._out_ctx)
            stack.enter_context(self._err_ctx)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc: object) -> None:
        """Restore the captured streams in reverse acquisition order."""
        self._stack.close()

    def readouterr(self):
        """Readouterr."""
        # pytest CaptureResult shape: .out / .err
        from types import SimpleNamespace

        return SimpleNamespace(out=self._out.getvalue(), err=self._err.getvalue())


class DiffreportsTests(unittest.TestCase):
    """unittest entry point; pytest runs TestCase classes natively."""

    def setUp(self) -> None:
        """Set up the test fixture."""
        import tempfile
        from pathlib import Path

        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp_path = Path(self._td.name)
        self._cap = self.enterContext(_CaptureShim())
        # capsys stand-in exposing readouterr(); helpers call it directly.
        from types import SimpleNamespace

        self.capsys = SimpleNamespace(readouterr=self._cap.readouterr)

    def test_decision_and_winner_flip(self):
        """Test decision and winner flip."""
        old = _results()
        new = _results(decision="no_candidate", winner=None, passes=(0, 0))
        code, payload, err = _run_cli(
            _write_results(self.tmp_path, "old", old),
            _write_results(self.tmp_path, "new", new),
            self.capsys,
        )
        assert code == 0
        assert payload["decision"] == {
            "old": "compatible_on_fixture_set",
            "new": "no_candidate",
            "changed": True,
        }
        assert payload["winner"] == {"old": "llama3", "new": None, "changed": True}
        summary = payload["summary"]
        assert summary["decision_changed"] is True
        assert summary["winner_changed"] is True
        assert summary["identical"] is False
        assert "Decision: compatible_on_fixture_set -> no_candidate" in err
        assert "Winner: llama3 -> (none)" in err

    @staticmethod
    def test_winner_change_same_decision():
        """Test winner change same decision."""
        old = _results(winner="llama3")
        new = _results(winner="chatml")
        payload = diff_reports(old, new)
        assert payload["winner"]["changed"] is True
        assert payload["winner"]["old"] == "llama3"
        assert payload["winner"]["new"] == "chatml"
        assert payload["decision"]["changed"] is False

    @staticmethod
    def test_verdict_flips_search_and_held_out():
        """Test verdict flips search and held out."""
        old = _results()
        new = _results(decision="held_out_failed", passes=(1, 0), held_outcomes=(("h1", False),))
        payload = diff_reports(old, new)
        flips = {
            (change["stage"], change["candidate"]): (change["old"], change["new"])
            for change in payload["candidate_verdicts"]
        }
        assert flips[("search", "llama3")] == ("pass", "fail")
        # chatml was already failing (1/2) and still fails (0/2)
        assert ("search", "chatml") not in flips
        assert flips[("held_out", "llama3")] == ("pass", "fail")
        assert payload["summary"]["candidates_changed_status"] == 1

    @staticmethod
    def test_absent_candidate_verdict_flip():
        """Test absent candidate verdict flip."""
        old = _results(candidates=("llama3", "chatml"), passes=(2, 2))
        new = _results(candidates=("llama3",), passes=(2,))
        payload = diff_reports(old, new)
        flips = {
            (change["stage"], change["candidate"]): (change["old"], change["new"])
            for change in payload["candidate_verdicts"]
        }
        assert flips[("search", "chatml")] == ("pass", "absent")

    @staticmethod
    def test_malformed_summary_verdict_unknown():
        """Test malformed summary verdict unknown."""
        old = _results()
        new = _results()
        new["search"][0]["summary"] = {"planned": "two"}  # hostile shape
        payload = diff_reports(old, new)
        flips = {
            (change["stage"], change["candidate"]): (change["old"], change["new"])
            for change in payload["candidate_verdicts"]
        }
        assert flips[("search", "llama3")] == ("pass", "unknown")

    @staticmethod
    def test_fixture_diffs_changed_only_by_default():
        """Test fixture diffs changed only by default."""
        old = _results()
        new = _results(passes=(1, 0))
        payload = diff_reports(old, new)
        changed = [entry for entry in payload["fixture_diffs"] if entry["old"] != entry["new"]]
        # llama3 flipped on f2, chatml flipped on f1
        assert {(e["candidate"], e["fixture"]) for e in changed} == {
            ("llama3", "f2"),
            ("chatml", "f1"),
        }
        assert all(e["old"] == "pass" and e["new"] == "fail" for e in changed)
        assert payload["summary"]["fixtures_flipped"] == 2
        # default lists only changed fixtures
        assert payload["fixture_diffs"] == changed
        assert payload["fixture_diffs_include_unchanged"] is False

    @staticmethod
    def test_all_flag_lists_unchanged_fixtures():
        """Test all flag lists unchanged fixtures."""
        old = _results()
        new = _results(passes=(1, 0))
        payload = diff_reports(old, new, all_fixtures=True)
        assert payload["fixture_diffs_include_unchanged"] is True
        # 2 search candidates x 2 fixtures + 1 held-out fixture
        assert len(payload["fixture_diffs"]) == 5
        unchanged = [e for e in payload["fixture_diffs"] if e["old"] == e["new"]]
        assert len(unchanged) == 3
        # summary still counts only actual flips
        assert payload["summary"]["fixtures_flipped"] == 2

    @staticmethod
    def test_fixture_diffs_deterministic_order():
        """Test fixture diffs deterministic order."""
        old = _results()
        new = _results(outcomes=(("f1", False), ("f2", False)))
        first = diff_reports(old, new, all_fixtures=True)
        second = diff_reports(old, new, all_fixtures=True)

        def keys(payload):
            """Keys."""
            return [(e["stage"], e["candidate"], e["fixture"]) for e in payload["fixture_diffs"]]

        assert keys(first) == sorted(keys(first))
        assert keys(first) == keys(second)

    @staticmethod
    def test_malformed_observations_skipped_and_counted():
        """Test malformed observations skipped and counted."""
        old = _results()
        new = _results()
        new["search"][0]["observations"].append({"fixture": "fx"})  # missing flags
        new["search"][0]["observations"].append("not-a-dict")
        payload = diff_reports(old, new)
        assert payload["evidence"]["skipped_observations"] == {"old": 0, "new": 2}
        # Skipped junk is counted, and it contradicts the
        # summary's attempted count, so that verdict degrades
        # to unknown and identical cannot hold (BH17-16).
        assert payload["summary"]["identical"] is False
        assert payload["summary"]["decision_unbound"] is True

    @staticmethod
    def test_identical_runs_no_differences():
        """Test identical runs no differences."""
        run = _results()
        payload = diff_reports(run, json.loads(json.dumps(run)))
        assert payload["summary"]["identical"] is True
        assert payload["config_drift"] == []
        assert payload["candidate_verdicts"] == []
        assert payload["fixture_diffs"] == []
        summary = render_summary(payload)
        assert "No differences: the two runs are identical" in summary

    def test_identical_runs_via_cli(self):
        """Test identical runs via cli."""
        run = _results()
        path = _write_results(self.tmp_path, "run", run)
        code, payload, err = _run_cli(path, path, self.capsys)
        assert code == 0
        assert payload["summary"]["identical"] is True
        assert "no differences" in err.lower()

    @staticmethod
    def test_drift_families_and_candidates():
        """Test drift families and candidates."""
        old = _results(candidates=("llama3", "chatml/mutate"), passes=(2, 2))
        new = _results(candidates=("llama3", "gemma"), passes=(2, 2))
        payload = diff_reports(old, new)
        drift = _drift_fields(payload)
        assert drift["families"]["old"] == ["chatml", "llama3"]
        assert drift["families"]["new"] == ["gemma", "llama3"]
        assert drift["candidates"]["old"] == ["chatml/mutate", "llama3"]
        assert "families" in drift and "candidates" in drift
        assert payload["summary"]["config_drift_warnings"] == len(payload["config_drift"])
        rendered = render_summary(payload)
        assert "WARNING: run configurations differ" in rendered
        assert "families" in rendered

    @staticmethod
    def test_drift_boundaries_max_tokens_fingerprint():
        """Test drift boundaries max tokens fingerprint."""
        old = _results()
        new = _results(boundary=(198, 271), max_new_tokens=128, fingerprint="fp-backend-2")
        payload = diff_reports(old, new)
        drift = _drift_fields(payload)
        assert drift["max_new_tokens"] == {"field": "max_new_tokens", "old": 64, "new": 128}
        assert drift["backend_fingerprint"]["old"] == "fp-backend-1"
        assert drift["backend_fingerprint"]["new"] == "fp-backend-2"
        assert drift["boundaries"]["old"] == {
            "chatml": [198],
            "llama3": [198],
        }
        assert drift["boundaries"]["new"] == {
            "chatml": [198, 271],
            "llama3": [198, 271],
        }
        assert payload["summary"]["identical"] is False

    @staticmethod
    def test_drift_fixture_sets():
        """Test drift fixture sets."""
        old = _results()
        new = _results(outcomes=(("f1", True), ("f9", True)))
        payload = diff_reports(old, new)
        drift = _drift_fields(payload)
        assert drift["fixtures:search"]["old"] == ["f1", "f2"]
        assert drift["fixtures:search"]["new"] == ["f1", "f9"]
        # differing fixture sets are flagged, not silently unioned
        assert payload["summary"]["config_drift_warnings"] >= 1

    @staticmethod
    def test_drift_field_order_is_fixed():
        """Test drift field order is fixed."""
        old = _results()
        new = _results(boundary=(1,), max_new_tokens=1, fingerprint="x", candidates=("other",))
        payload = diff_reports(old, new)
        fields = [entry["field"] for entry in payload["config_drift"]]
        expected = [
            "families",
            "candidates",
            "max_new_tokens",
            "boundaries",
            "backend_fingerprint",
        ]
        assert [f for f in fields if not f.startswith("fixtures:")] == expected

    @staticmethod
    def test_missing_evidence_degrades_loudly():
        """Test missing evidence degrades loudly."""
        old = _results()
        new = _results()
        for entry in new["search"]:
            entry.pop("observations", None)
        new["held_out"].pop("observations", None)
        payload = diff_reports(old, new)
        assert payload["evidence"] == {
            "old": True,
            "new": False,
            "skipped_observations": {"old": 0, "new": 0},
            "dropped_entries": {"old": 0, "new": 0},
        }
        assert payload["fixture_diffs"] == []
        # verdicts still compare (summaries are always present)
        assert payload["candidate_verdicts"] == []
        # but the runs are not "identical": the per-fixture axis was never compared
        assert payload["summary"]["identical"] is False
        rendered = render_summary(payload)
        assert "Per-fixture comparison unavailable" in rendered
        assert "new run has no --include-evidence observations" in rendered

    @staticmethod
    def test_both_sides_missing_evidence():
        """Test both sides missing evidence."""
        old = _results()
        new = _results()
        for result in (old, new):
            for entry in result["search"]:
                entry.pop("observations", None)
            result["held_out"].pop("observations", None)
        payload = diff_reports(old, new)
        assert payload["evidence"]["old"] is False
        assert payload["evidence"]["new"] is False
        assert payload["summary"]["identical"] is True  # everything comparable matches

    def test_hostile_inputs_fixed_codes(self):
        """Test hostile inputs fixed codes."""
        _expect_code(self.tmp_path, "a.json", "{not json", "results_invalid_json")
        _expect_code(
            self.tmp_path, "b.json", '{"decision": 1, "search": []}', "results_wrong_shape"
        )
        _expect_code(self.tmp_path, "c.json", "[]", "results_not_an_object")
        _expect_code(self.tmp_path, "d.json", '{"decision": "x"}', "results_wrong_shape")
        _expect_code(
            self.tmp_path,
            "e.json",
            '{"decision": "x", "search": [], "dup": 1, "dup": 2}',
            "results_duplicate_field",
        )
        _expect_code(
            self.tmp_path,
            "f.json",
            '{"decision": "x", "search": [], "v": NaN}',
            "results_nonfinite_number",
        )
        _expect_code(self.tmp_path, "g.json", b"\xff\xfe{", "results_not_utf8")

    def test_hostile_inputs_too_large(self):
        """Test hostile inputs too large."""
        path = self.tmp_path / "big.json"
        with path.open("wb") as handle:
            handle.write(b'{"decision": "x", "search": [], "pad": "')
            handle.write(b"y" * (MAX_RESULTS_BYTES + 8))
            handle.write(b'"}')
        with self.assertRaises(ValueError) as excinfo:
            load_results(path)
        assert str(excinfo.exception) == "results_too_large"

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX FIFO support required")
    def test_hostile_inputs_not_regular_file(self):
        """Test hostile inputs not regular file."""
        fifo = self.tmp_path / "fifo.json"
        os.mkfifo(fifo)
        with self.assertRaises(ValueError) as excinfo:
            load_results(fifo)
        assert str(excinfo.exception) == "results_not_regular_file"

    def test_hostile_inputs_directory_named_results_json(self):
        """A directory wearing the results.json name is not-regular.

        Windows shape (RR-18 follow-up): os.open on the directory
        raises instead of succeeding so the fstat can refuse it.
        Simulate that open on any platform and require the same
        not-regular code.
        """
        from pathlib import Path
        from unittest import mock

        inner = self.tmp_path / "results.json"
        inner.mkdir()
        real_open = os.open

        def fake_open(path, flags, *args, **kwargs):
            """Raise PermissionError for the directory, delegate else."""
            if Path(path) == inner:
                raise PermissionError(13, "Access is denied")
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(os, "open", fake_open), self.assertRaises(ValueError) as excinfo:
            load_results(self.tmp_path)
        assert str(excinfo.exception) == "results_not_regular_file"

    def test_hostile_inputs_missing(self):
        """Test hostile inputs missing."""
        with self.assertRaises(ValueError) as excinfo:
            load_results(self.tmp_path / "nope.json")
        assert str(excinfo.exception) == "results_path_missing"
        with self.assertRaises(ValueError) as excinfo:
            load_results(self.tmp_path / "nope-dir")
        assert str(excinfo.exception) == "results_path_missing"

    def test_hostile_inputs_deep_nesting(self):
        """Test hostile inputs deep nesting."""
        path = self.tmp_path / "deep.json"
        path.write_text('{"decision": "x", "search": [' + "[" * 4000, encoding="utf-8")
        with self.assertRaises(ValueError) as excinfo:
            load_results(path)
        assert str(excinfo.exception) in ("results_invalid_json", "results_nesting_too_deep")

    def test_hostile_inputs_directory_resolution(self):
        """Test hostile inputs directory resolution."""
        run = _results()
        old = _write_results(self.tmp_path, "old", run)
        new = _write_results(self.tmp_path, "new", run)
        code, payload, _err = _run_cli(old, new, self.capsys)
        assert code == 0
        assert payload["summary"]["identical"] is True
        # a directory without results.json fails with a fixed code, no traceback
        empty = self.tmp_path / "empty"
        empty.mkdir()
        code = main(["diff-reports", str(empty), str(new)])
        captured = self.capsys.readouterr()
        assert code == 1
        assert "Traceback" not in captured.err
        assert "diff-reports:" in captured.err

    def test_malformed_cli_reports_fixed_code_no_traceback(self):
        """Test malformed cli reports fixed code no traceback."""
        bad = self.tmp_path / "bad.json"
        bad.write_text("{oops", encoding="utf-8")
        good = _write_results(self.tmp_path, "good", _results())
        code = main(["diff-reports", str(good), str(bad)])
        captured = self.capsys.readouterr()
        assert code == 1
        assert "Traceback" not in captured.err
        assert "results_invalid_json" in captured.err
        assert "(new input)" in captured.err

    @staticmethod
    def test_stderr_sanitizes_hostile_identifiers():
        """Test stderr sanitizes hostile identifiers."""
        old = _results(candidates=("llama3", "chatml"), passes=(2, 2))
        new = _results(candidates=("llama3", "chatml"), passes=(2, 2))
        evil = "chatml\x1b[31mPWNED\x07"
        new["search"][1]["format"]["name"] = evil
        new["search"][1]["observations"][0]["fixture"] = "f1\x1b[2J"
        new["search"][1]["observations"][0]["exact_match"] = False
        new["search"][1]["observations"][0]["boundary_found"] = False
        payload = diff_reports(old, new)
        rendered = render_summary(payload)
        assert "\x1b" not in rendered
        assert "\x07" not in rendered
        # the sanitized identifiers are still present (readable, not dropped)
        assert "PWNED" in rendered
        # JSON output is ASCII-safe
        text = json.dumps(payload, ensure_ascii=True)
        assert "\x1b" not in text

    @staticmethod
    def test_determinism_byte_identical():
        """Test determinism byte identical."""
        old = _results()
        new = _results(decision="no_candidate", winner=None, passes=(0, 1))
        first = json.dumps(
            diff_reports(old, new, old_label="a", new_label="b"),
            indent=2,
            ensure_ascii=True,
            sort_keys=True,
        )
        second = json.dumps(
            diff_reports(
                json.loads(json.dumps(new)),
                json.loads(json.dumps(old)),
                old_label="b",
                new_label="a",
            ),
            indent=2,
            ensure_ascii=True,
            sort_keys=True,
        )
        # argument order changes the content legitimately, but same order repeats
        third = json.dumps(
            diff_reports(old, new, old_label="a", new_label="b"),
            indent=2,
            ensure_ascii=True,
            sort_keys=True,
        )
        assert first == third
        assert first != second  # direction matters, deterministically

    @staticmethod
    def test_payload_json_serializable():
        """Test payload json serializable."""
        old = _results()
        new = _results(decision="ambiguous", winner=None)
        payload = diff_reports(old, new, all_fixtures=True)
        json.dumps(payload, indent=2, ensure_ascii=True, sort_keys=True, allow_nan=False)

    def test_cli_accepts_results_json_paths_directly(self):
        """Test cli accepts results json paths directly."""
        old = _write_results(self.tmp_path, "old", _results()) / "results.json"
        new = _write_results(self.tmp_path, "new", _results()) / "results.json"
        code, payload, _err = _run_cli(old, new, self.capsys)
        assert code == 0
        assert payload["summary"]["identical"] is True

    def test_cli_summary_counts_and_exit_zero_with_differences(self):
        """Test cli summary counts and exit zero with differences."""
        old = _results()
        new = _results(passes=(0, 1))
        code, payload, err = _run_cli(
            _write_results(self.tmp_path, "old", old),
            _write_results(self.tmp_path, "new", new),
            self.capsys,
        )
        assert code == 0  # differences are the useful output, not a failure
        assert payload["summary"]["fixtures_flipped"] == 2
        assert "Summary:" in err
        assert "2 fixture(s) flipped" in err

    def test_cli_all_flag(self):
        """Test cli all flag."""
        old = _results()
        new = _results(passes=(1, 0))
        code, payload, _err = _run_cli(
            _write_results(self.tmp_path, "old", old),
            _write_results(self.tmp_path, "new", new),
            self.capsys,
            "--all",
        )
        assert code == 0
        assert payload["fixture_diffs_include_unchanged"] is True
        assert len(payload["fixture_diffs"]) == 5

    @staticmethod
    def test_stderr_sanitizes_hostile_decision_strings():
        """Test stderr sanitizes hostile decision strings."""
        old = _results(decision="compatible_on_fixture_set\x1b[31mPWNED\x1b[0m")
        new = _results(decision="\x1b]0;pwned\x07no_candidate")
        payload = diff_reports(old, new)
        rendered = render_summary(payload)
        assert "\x1b" not in rendered
        assert "\x07" not in rendered
        assert "PWNED" in rendered  # readable text survives; escapes do not
        assert "Decision:" in rendered

    @staticmethod
    def test_stderr_sanitizes_hostile_source_labels():
        """Test stderr sanitizes hostile source labels."""
        old = _results()
        new = _results()
        payload = diff_reports(old, new, old_label="old\x1b[2J", new_label="new\x07evil")
        rendered = render_summary(payload)
        assert "\x1b" not in rendered
        assert "\x07" not in rendered
        assert "evil" in rendered

    @staticmethod
    def test_config_snapshot_dedup_scales():
        """Test config snapshot dedup scales."""
        count = 50_000
        result = {
            "decision": "compatible_on_fixture_set",
            "search": [{"format": {"name": f"cand-{i:06d}"}} for i in range(count)],
        }
        start = time.perf_counter()
        snapshot = _config_snapshot(result)
        elapsed = time.perf_counter() - start
        assert elapsed < 10, f"_config_snapshot took {elapsed:.1f}s on {count} names"
        assert len(snapshot["candidates"]) == count
        assert snapshot["candidates"] == sorted(f"cand-{i:06d}" for i in range(count))
        assert snapshot["families"] == sorted({f"cand-{i:06d}" for i in range(count)})

    @staticmethod
    def test_planned_count_drift_flags_silent_mismatch():
        """Test planned count drift flags silent mismatch."""
        old = _results(held_outcomes=(("h1", True), ("h2", True)))
        new = _results(
            outcomes=tuple((f"f{i}", True) for i in range(50)),
            passes=(50, 49),
            held_outcomes=tuple((f"h{i}", True) for i in range(50)),
        )
        payload = diff_reports(old, new)
        drift = _drift_fields(payload)
        assert drift["planned:llama3"] == {"field": "planned:llama3", "old": 2, "new": 50}
        assert drift["planned:chatml"] == {"field": "planned:chatml", "old": 2, "new": 50}
        # RR-09 (W2 push 4): the held-out stage's counts are compared
        # under the same rule -- this fixture feeds the same planned
        # value to the held-out summary, so its planned and attempted
        # counts drift too; the grown fixture sets add two more
        # warnings (6 total).
        assert drift["held_out_planned:llama3"] == {
            "field": "held_out_planned:llama3",
            "old": 2,
            "new": 50,
        }
        assert drift["held_out_attempted:llama3"] == {
            "field": "held_out_attempted:llama3",
            "old": 2,
            "new": 50,
        }
        assert payload["summary"]["identical"] is False
        assert payload["summary"]["config_drift_warnings"] == 6
        rendered = render_summary(payload)
        assert "planned:llama3" in rendered
        assert "2 -> 50" in rendered

    @staticmethod
    def test_stderr_sanitizes_hostile_planned_drift_field():
        """Test stderr sanitizes hostile planned drift field."""
        evil = "llama3\x1b[31mPWNED\x07"
        old = _results(candidates=(evil, "chatml"), passes=(2, 1))
        new = _results(
            candidates=(evil, "chatml"),
            outcomes=tuple((f"f{i}", True) for i in range(50)),
            passes=(50, 49),
        )
        payload = diff_reports(old, new)
        drift = _drift_fields(payload)
        assert f"planned:{evil}" in drift  # hostile field reaches the payload
        rendered = render_summary(payload)
        assert "\x1b" not in rendered  # but never reaches stderr raw
        assert "\x07" not in rendered
        assert "PWNED" in rendered  # readable text survives; escapes do not
        assert "planned:" in rendered

    @staticmethod
    def test_evidence_asymmetry_is_not_identical():
        """Test evidence asymmetry is not identical."""
        old = _results()
        new = _results()
        for entry in new["search"]:
            entry.pop("observations", None)
        new["held_out"].pop("observations", None)
        payload = diff_reports(old, new)
        assert payload["summary"]["identical"] is False
        assert payload["summary"]["evidence_asymmetric"] is True
        rendered = render_summary(payload)
        assert "Per-fixture comparison unavailable" in rendered
        assert "new run has no --include-evidence observations" in rendered

    @staticmethod
    def test_identical_summary_names_compared_axes():
        """Test identical summary names compared axes."""
        run = _results()
        rendered = render_summary(diff_reports(run, json.loads(json.dumps(run))))
        assert "No differences: the two runs are identical on every compared axis" in rendered
        assert "per-fixture evidence" in rendered  # both sides carry evidence
        assert "decision" in rendered and "configuration" in rendered


# ---------------------------------------------------------------------------
# Per-fixture outcome diffs
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Config drift
# ---------------------------------------------------------------------------


def _drift_fields(payload):
    """Drift fields."""
    return {entry["field"]: entry for entry in payload["config_drift"]}


# ---------------------------------------------------------------------------
# Missing evidence
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Hostile / malformed inputs: fixed codes, no tracebacks, no hangs
# ---------------------------------------------------------------------------


def _expect_code(tmp_path, filename, data, code):
    """Expect code."""
    path = tmp_path / filename
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)
    try:
        load_results(path)
    except ValueError as exc:
        assert str(exc) == code, f"{filename}: got {exc!r}, want {code!r}"
    else:
        raise AssertionError(f"{filename}: expected ValueError({code})")


# ---------------------------------------------------------------------------
# Determinism, serialization, CLI plumbing
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Red-team findings 2-5 (cycle 13): regression pins
# ---------------------------------------------------------------------------


class TestDiffreportsFixtureCleanup(unittest.TestCase):
    """Verify the fixture's process-wide resources even when setup raises."""

    def test_second_capture_acquisition_failure_restores_first_stream(self):
        """An exception during stderr capture must undo the stdout redirection."""

        class RefusedCapture:
            def __enter__(self):
                """Simulate a failed second resource acquisition."""
                raise RuntimeError("deliberate capture failure")

            def __exit__(self, *exc):
                """The failed acquisition must not require release."""
                raise AssertionError("unacquired resource unexpectedly released")

        before_out, before_err = sys.stdout, sys.stderr
        shim = _CaptureShim()
        shim._err_ctx = RefusedCapture()
        try:
            with self.assertRaises(RuntimeError):
                shim.__enter__()
            restored = sys.stdout is before_out and sys.stderr is before_err
        finally:
            sys.stdout, sys.stderr = before_out, before_err
        self.assertTrue(restored)

    def test_setup_failure_restores_streams_and_removes_directory(self):
        """An unsuccessful setup must not hide later test output or retain files."""
        from pathlib import Path

        class FailedSetup(DiffreportsTests):
            def setUp(self):
                """Acquire the ordinary fixture, then stop before the test body."""
                super().setUp()
                raise RuntimeError("deliberate setup failure")

            def runTest(self):
                """The failed setup prevents this body from running."""
                raise AssertionError("test body unexpectedly ran")

        before_out, before_err = sys.stdout, sys.stderr
        case = FailedSetup("runTest")
        result = unittest.TestResult()
        try:
            case.run(result)
            removed = not Path(case._td.name).exists()
            streams_restored = sys.stdout is before_out and sys.stderr is before_err
        finally:
            # A regression must not contaminate the rest of the enclosing suite.
            sys.stdout, sys.stderr = before_out, before_err
            case._td.cleanup()
        self.assertEqual((result.testsRun, len(result.errors)), (1, 1))
        self.assertTrue(removed)
        self.assertTrue(streams_restored)


if __name__ == "__main__":
    unittest.main()
