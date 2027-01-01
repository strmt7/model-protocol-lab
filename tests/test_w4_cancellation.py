"""W4 push 5 (ORCH-02): one cancellation lifetime for the whole run.

Regression-first pins for the single-lifetime design (readiness
brief section 4): the CLI's signal handlers stay installed from
the experiment through the final report save; the first signal
sets the shared event and a second one restores the default
disposition and re-raises; the diagnosis sections degrade to
their cancelled shapes without secondary loads; transfer and
batch stages receive the owner event instead of private ones;
the MCP server honours ``notifications/cancelled`` through a
per-request registry and sets every outstanding event at stdio
EOF. Expected values come from the brief and the audit's
acceptance text, never from the pre-fix behaviour.
"""

import io
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from model_protocol_lab import cli as cli_module
from model_protocol_lab import core, doctor, experiments, mcp_server
from model_protocol_lab.backends import LocalHFBackend  # noqa: F401  (patch anchor)
from model_protocol_lab.core import Event, Fixture, Message

REPO_ROOT = Path(__file__).resolve().parent.parent
MPL = [sys.executable, "-m", "model_protocol_lab"]
BOUNDARY = (999,)
MAX_NEW_TOKENS = 40
EXPECTED = {"S1": "GREEN", "S2": "BLUE", "H1": "RED", "H2": "CYAN"}
BEHAVIOR = {("cand-B", "S2"): "fail"}


class ScriptedBackend:
    """Deterministic backend: ord-encode; pass text + boundary, padded."""

    fingerprint = "w4-cancellation"

    def __init__(self, expected, behavior=None):
        """Init."""
        self._expected = dict(expected)
        self._behavior = dict(behavior or {})
        self.generate_calls = 0
        self.encode_calls = 0

    def encode(self, text):
        """Encode."""
        self.encode_calls += 1
        return tuple(map(ord, text))

    @staticmethod
    def decode(token_ids):
        """Decode."""
        return "".join(map(chr, token_ids))

    def generate(self, input_ids, *, max_new_tokens, seed, cancel):
        """Generate."""
        self.generate_calls += 1
        prompt = self.decode(input_ids)
        candidate = next((n for n in ("cand-A", "cand-B") if f"[{n}]" in prompt), None)
        fixture = next((fid for fid in self._expected if f"question-{fid}" in prompt), None)
        if candidate is None or fixture is None:
            return core.Generation((), "error", "unknown_request")
        mode = self._behavior.get((candidate, fixture), "pass")
        expected = self._expected[fixture]
        text = expected + chr(BOUNDARY[0]) if mode == "pass" else expected + "WRONG"
        ids = tuple(map(ord, text))
        assert len(ids) <= max_new_tokens
        return core.Generation(ids + (1,) * (max_new_tokens - len(ids)), "limit")


def _formats():
    """Formats."""
    return tuple(
        core.Format(
            name=name,
            bos="",
            user_prefix=f"[{name}]U:",
            assistant_prefix="A:",
            turn_end="\n",
        )
        for name in ("cand-A", "cand-B")
    )


def _cases():
    """Cases."""
    return tuple(
        Fixture(
            id=fid,
            messages=(Message(role="user", content=f"question-{fid}"),),
            expected=EXPECTED[fid],
            group="g",
        )
        for fid in ("S1", "S2")
    )


class TransferStageCancelTests(unittest.TestCase):
    """Test transfer stage cancel."""

    def test_preset_event_means_zero_factory_calls(self):
        """Test preset event means zero factory calls."""
        cancel = Event()
        cancel.set()
        factory_calls = []

        def factory(ckpt):
            """Factory."""
            factory_calls.append(ckpt)
            return ScriptedBackend(EXPECTED, BEHAVIOR)

        outcomes = experiments.transfer_stage(
            factory,
            ("ck1", "ck2"),
            _formats(),
            _cases(),
            boundary=BOUNDARY,
            max_new_tokens=MAX_NEW_TOKENS,
            cancel=cancel,
        )
        self.assertEqual(factory_calls, [])
        self.assertEqual(
            outcomes,
            {
                "ck1": {"cand-A": None, "cand-B": None},
                "ck2": {"cand-A": None, "cand-B": None},
            },
        )

    def test_event_set_mid_stage_stops_further_work(self):
        """Test event set mid stage stops further work."""
        cancel = Event()
        factory_calls = []
        backends = []

        def factory(ckpt):
            """Factory."""
            factory_calls.append(ckpt)
            if ckpt == "ck2":
                cancel.set()
            backend = ScriptedBackend(EXPECTED, BEHAVIOR)
            backends.append(backend)
            return backend

        outcomes = experiments.transfer_stage(
            factory,
            ("ck1", "ck2", "ck3"),
            _formats(),
            _cases(),
            boundary=BOUNDARY,
            max_new_tokens=MAX_NEW_TOKENS,
            cancel=cancel,
        )
        # ck1 evaluated fully; ck2 was constructed (its factory set
        # the event) but never evaluated; ck3 was never constructed.
        self.assertEqual(factory_calls, ["ck1", "ck2"])
        self.assertEqual(backends[0].generate_calls, 4)
        self.assertEqual(backends[1].generate_calls, 0)
        self.assertEqual(outcomes["ck1"], {"cand-A": True, "cand-B": False})
        self.assertEqual(outcomes["ck2"], {"cand-A": None, "cand-B": None})
        self.assertEqual(outcomes["ck3"], {"cand-A": None, "cand-B": None})

    def test_no_cancel_keeps_existing_behaviour(self):
        """Test no cancel keeps existing behaviour."""
        outcomes = experiments.transfer_stage(
            lambda ckpt: ScriptedBackend(EXPECTED, BEHAVIOR),
            ("ck1",),
            _formats(),
            _cases(),
            boundary=BOUNDARY,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        self.assertEqual(outcomes, {"ck1": {"cand-A": True, "cand-B": False}})


class _BatchBackend:
    """Backend with a batch path; records which event each call saw."""

    fingerprint = "w4-batch"

    def __init__(self, on_solo=None):
        """Init."""
        self.solo_calls = 0
        self.batch_calls = 0
        self.seen_events = []
        self._on_solo = on_solo

    def generate(self, input_ids, *, max_new_tokens, seed, cancel):
        """Generate."""
        self.solo_calls += 1
        self.seen_events.append(cancel)
        if self._on_solo is not None:
            self._on_solo(self.solo_calls)
        return core.Generation((7, 8), "limit")

    def generate_batch(self, prompts, *, max_new_tokens, seed, cancel):
        """Generate batch."""
        self.batch_calls += 1
        self.seen_events.append(cancel)
        return tuple((7, 8) for _ in prompts)


class BatchStageCancelTests(unittest.TestCase):
    """Test batch stage cancel."""

    def test_preset_event_means_zero_generations(self):
        """Test preset event means zero generations."""
        cancel = Event()
        cancel.set()
        backend = _BatchBackend()
        out = experiments.batch_stage(
            backend, {"p1": (1, 2), "p2": (3, 4)}, max_new_tokens=8, seed=1, cancel=cancel
        )
        self.assertEqual(out, {"available": False, "detail": "cancelled"})
        self.assertEqual((backend.solo_calls, backend.batch_calls), (0, 0))

    def test_owner_event_reaches_every_call(self):
        """Test owner event reaches every call."""
        cancel = Event()

        def trip(call_no):
            """Trip."""
            if call_no == 1:
                cancel.set()

        backend = _BatchBackend(on_solo=trip)
        out = experiments.batch_stage(
            backend, {"p1": (1, 2), "p2": (3, 4)}, max_new_tokens=8, seed=1, cancel=cancel
        )
        self.assertEqual(out, {"available": False, "detail": "cancelled"})
        self.assertEqual(backend.solo_calls, 1)
        self.assertEqual(backend.batch_calls, 0)
        self.assertTrue(all(event is cancel for event in backend.seen_events))

    def test_no_cancel_keeps_existing_behaviour(self):
        """Test no cancel keeps existing behaviour."""
        backend = _BatchBackend()
        out = experiments.batch_stage(backend, {"p1": (1, 2)}, max_new_tokens=8, seed=1)
        self.assertTrue(out["available"])
        self.assertEqual((backend.solo_calls, backend.batch_calls), (1, 1))


class ConsoleWrapperTests(unittest.TestCase):
    """Lane C F3 unit contract: the console wrappers swallow a
    closed-pipe error (discarding the descriptor) and keep the
    command's status, while any other OSError still raises."""

    def _dead_stream(self, error):
        class Dead:
            def write(self, text):
                raise error

            def flush(self):
                raise error

            def fileno(self):
                raise OSError("no fd")

        return Dead()

    def test_stderr_closed_pipe_is_swallowed_and_discarded(self):
        import errno
        from unittest import mock

        from model_protocol_lab import cli

        wrapper = cli._ConsoleStderr(self._dead_stream(OSError(errno.EPIPE, "gone")))
        with mock.patch.object(cli.platform_caps, "discard_closed_output") as discard:
            self.assertEqual(wrapper.write("diagnostic"), len("diagnostic"))
            discard.assert_called_once()
            # Dead from here on: writes and flushes are no-ops.
            self.assertEqual(wrapper.write("more"), 4)
            wrapper.writelines(["a", "b"])
            wrapper.flush()

    def test_stderr_other_oserror_raises(self):
        import errno

        from model_protocol_lab import cli

        wrapper = cli._ConsoleStderr(self._dead_stream(OSError(errno.ENOSPC, "full")))
        with self.assertRaises(OSError):
            wrapper.write("diagnostic")
        with self.assertRaises(OSError):
            wrapper.flush()

    def test_stdout_closed_pipe_raises_stdout_closed(self):
        import errno

        from model_protocol_lab import cli

        wrapper = cli._ConsoleStdout(self._dead_stream(OSError(errno.EPIPE, "gone")))
        with self.assertRaises(cli._StdoutClosed):
            wrapper.write("payload")
        with self.assertRaises(cli._StdoutClosed):
            wrapper.flush()

    def test_stdout_other_oserror_reraises(self):
        import errno

        from model_protocol_lab import cli

        wrapper = cli._ConsoleStdout(self._dead_stream(OSError(errno.ENOSPC, "full")))
        with self.assertRaises(OSError) as write_error:
            wrapper.write("payload")
        self.assertEqual(write_error.exception.errno, errno.ENOSPC)
        with self.assertRaises(OSError) as flush_error:
            wrapper.flush()
        self.assertEqual(flush_error.exception.errno, errno.ENOSPC)

    def test_stderr_flush_closed_pipe_discards(self):
        import errno
        from unittest import mock

        from model_protocol_lab import cli

        wrapper = cli._ConsoleStderr(self._dead_stream(OSError(errno.EPIPE, "gone")))
        with mock.patch.object(cli.platform_caps, "discard_closed_output") as discard:
            wrapper.flush()
            discard.assert_called_once()
            self.assertEqual(wrapper.write("later"), len("later"))

    def test_console_wrappers_delegate_unknown_attributes(self):
        from model_protocol_lab import cli

        class Stream:
            marker = "delegated"

            def write(self, text):
                return len(text)

            def flush(self):
                return None

        stdout = cli._ConsoleStdout(Stream())
        stderr = cli._ConsoleStderr(Stream())
        self.assertEqual(stdout.marker, "delegated")
        self.assertEqual(stderr.marker, "delegated")
        self.assertEqual(stdout.write("abc"), 3)
        self.assertEqual(stderr.write("abcd"), 4)

    def test_console_main_flushes_stderr_on_system_exit(self):
        """argparse exits through SystemExit: console_main still
        flushes the stderr wrapper before re-raising."""
        import io
        from unittest import mock

        from model_protocol_lab import cli

        err = io.StringIO()
        with (
            mock.patch.object(cli.sys, "stdout", io.StringIO()),
            mock.patch.object(cli.sys, "stderr", err),
            mock.patch.object(cli, "main", side_effect=SystemExit(2)),
            self.assertRaises(SystemExit),
        ):
            cli.console_main()


class DoctorCancelTests(unittest.TestCase):
    """Test doctor cancel."""

    def test_conformance_preset_event_loads_nothing(self):
        """Test conformance preset event loads nothing."""
        cancel = Event()
        cancel.set()
        out = doctor.template_conformance(
            "/nonexistent-checkpoint", _formats(), _cases(), cancel=cancel
        )
        self.assertEqual(out, {"status": "unavailable", "detail": "cancelled", "diffs": []})

    def test_firewall_preset_event_loads_nothing(self):
        """Test firewall preset event loads nothing."""
        cancel = Event()
        cancel.set()
        out = doctor.template_firewall("/nonexistent-checkpoint", cancel=cancel)
        self.assertEqual(out, {"status": "unavailable", "detail": "cancelled", "findings": []})

    def test_marker_isolation_preset_event_loads_nothing(self):
        """Test marker isolation preset event loads nothing."""
        cancel = Event()
        cancel.set()
        out = doctor.marker_isolation(
            "/nonexistent-checkpoint", _formats(), _cases(), cancel=cancel
        )
        self.assertEqual(out, {"status": "unavailable", "detail": "cancelled", "probes": []})

    def test_marker_isolation_stops_between_tokenizations(self):
        """Cancel after a baseline encode and withhold partial measurements."""
        cancel = Event()
        tokenizer = mock.Mock(all_special_ids=(29,), added_tokens_decoder={})

        def encode(_text, **_options):
            cancel.set()
            return [29]

        tokenizer.encode.side_effect = encode
        with (
            mock.patch.object(doctor, "_directory", return_value=Path("/checkpoint")),
            mock.patch.object(doctor, "_build_primary_tokenizer", return_value=tokenizer),
        ):
            result = doctor.marker_isolation("/checkpoint", _formats(), _cases(), cancel=cancel)
        self.assertEqual(result, {"status": "unavailable", "detail": "cancelled", "probes": []})
        tokenizer.encode.assert_called_once()

    def test_marker_isolation_case_boundary_check_stops_before_next_case(self):
        """Cancel landing exactly at a case boundary stops
        before the next case's baseline encode (lane F F4):
        the per-case check is the only guard in that window --
        without it the next case spends a baseline encode
        before the per-marker check fires. The encode count
        is the discriminating assertion."""
        from model_protocol_lab.control_tokens import HOSTILE_MARKER_STRINGS

        cancel = Event()
        tokenizer = mock.Mock(all_special_ids=(29,), added_tokens_decoder={})
        calls = {"n": 0}
        case_one_encodes = 1 + len(HOSTILE_MARKER_STRINGS)

        def encode(_text, **_options):
            calls["n"] += 1
            if calls["n"] == case_one_encodes:
                cancel.set()
            return [29]

        tokenizer.encode.side_effect = encode
        with (
            mock.patch.object(doctor, "_directory", return_value=Path("/checkpoint")),
            mock.patch.object(doctor, "_build_primary_tokenizer", return_value=tokenizer),
        ):
            result = doctor.marker_isolation("/checkpoint", _formats()[:1], _cases(), cancel=cancel)
        self.assertEqual(result, {"status": "unavailable", "detail": "cancelled", "probes": []})
        self.assertEqual(calls["n"], case_one_encodes)

    def test_conformance_cancelled_mid_sweep_discards_partial(self):
        """Test conformance cancelled mid sweep discards partial."""
        cancel = Event()

        class FakeSession:
            """Fake session."""

            def __init__(self, *args, **kwargs):
                """Init."""

            def start(self):
                """Start."""

            def __enter__(self):
                """Enter."""
                return self

            def __exit__(self, *exc):
                """Exit."""
                return False

            def close(self):
                """Close."""

            def encode(self, text):
                """Encode."""
                return (1, 2, 3)

            def render(self, messages):
                """Render."""
                cancel.set()
                return "rendered"

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8"
            )
            (root / "tokenizer.json").write_text('{"added_tokens": []}', encoding="utf-8")
            with mock.patch.object(doctor, "RenderSession", FakeSession):
                out = doctor.template_conformance(root, _formats(), _cases(), cancel=cancel)
        self.assertEqual(out, {"status": "unavailable", "detail": "cancelled", "diffs": []})


class CancelHandlerTests(unittest.TestCase):
    """Test cancel handler."""

    def test_first_signal_sets_second_restores_and_reraises(self):
        """Test first signal sets second restores and reraises."""
        cancel = Event()
        handler = cli_module._make_cancel_handler(cancel)
        handler(signal.SIGTERM, None)
        self.assertTrue(cancel.is_set())
        with (
            mock.patch.object(cli_module.signal, "signal") as sig_mock,
            mock.patch.object(cli_module.signal, "raise_signal") as raise_mock,
        ):
            handler(signal.SIGTERM, None)
        sig_mock.assert_called_once_with(signal.SIGTERM, signal.SIG_DFL)
        raise_mock.assert_called_once_with(signal.SIGTERM)


class _DispatchFakeBackend:
    """Backend double for in-process CLI dispatch tests."""

    fingerprint = "w4-cancel-dispatch"

    def __init__(self, *args, **kwargs):
        """Init."""


class CliCancelDispatchTests(unittest.TestCase):
    """Test cli cancel dispatch."""

    def _fixture_file(self, directory):
        """Fixture file."""
        path = Path(directory) / "fixture.json"
        path.write_text(
            json.dumps(
                {
                    "search": [
                        {
                            "id": "s1",
                            "group": "g1",
                            "messages": [{"role": "user", "content": "hi"}],
                            "expected": "yo",
                        }
                    ],
                    "held_out": [
                        {
                            "id": "h1",
                            "group": "g2",
                            "messages": [{"role": "user", "content": "hey"}],
                            "expected": "yo",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return path

    def _canned_cancelled_result(self):
        """Canned cancelled result."""
        search = tuple(
            Fixture(
                id=fid,
                messages=(Message(role="user", content=f"question-{fid}"),),
                expected=EXPECTED[fid],
                group="gs",
            )
            for fid in ("S1", "S2")
        )
        held = tuple(
            Fixture(
                id=fid,
                messages=(Message(role="user", content=f"question-{fid}"),),
                expected=EXPECTED[fid],
                group="gh",
            )
            for fid in ("H1", "H2")
        )
        split = core.Split(search=search, held_out=held)
        preset = Event()
        preset.set()
        result = experiments.run_experiment(
            ScriptedBackend(EXPECTED, BEHAVIOR),
            _formats(),
            split,
            boundary=BOUNDARY,
            max_new_tokens=MAX_NEW_TOKENS,
            seed=7,
            cancel=preset,
        )
        assert result["decision"] == "cancelled"
        return result

    def test_signal_during_experiment_skips_diagnosis_loads(self):
        """Test signal during experiment skips diagnosis loads."""
        from model_protocol_lab import backends as backends_module

        canned = self._canned_cancelled_result()
        saved = {}

        def stub_run(*args, **kwargs):
            """Stub run."""
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
            assert kwargs["cancel"].is_set()
            return canned

        def stub_save(result, *args, **kwargs):
            """Stub save."""
            saved["result"] = result
            saved["handler_at_save"] = signal.getsignal(signal.SIGINT)
            return (Path("results.json"), Path("report.html"))

        with TemporaryDirectory() as tmp:
            fixture = self._fixture_file(tmp)
            output = Path(tmp) / "out"
            argv = [
                "run",
                "--model",
                str(tmp),
                "--dataset",
                str(fixture),
                "--output",
                str(output),
                "--family",
                "chatml",
                "--boundary-ids",
                "999",
                "--max-new-tokens",
                "40",
                "--seed",
                "7",
            ]
            before = signal.getsignal(signal.SIGINT)
            out, err = io.StringIO(), io.StringIO()
            with (
                mock.patch.object(backends_module, "LocalHFBackend", _DispatchFakeBackend),
                mock.patch.object(cli_module, "run_experiment", stub_run),
                mock.patch.object(cli_module, "save_report", stub_save),
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                code = cli_module.main(argv)
            self.assertEqual(code, 130)
            result = saved["result"]
            self.assertEqual(result["template_conformance"]["detail"], "cancelled")
            self.assertEqual(result["template_firewall"]["detail"], "cancelled")
            self.assertEqual(result["marker_isolation"]["detail"], "cancelled")
            # The cooperative handler was still installed while the
            # report was being saved, and the previous disposition
            # is back afterwards: one lifetime, start to report.
            self.assertTrue(callable(saved["handler_at_save"]))
            self.assertIsNot(saved["handler_at_save"], before)
            self.assertEqual(signal.getsignal(signal.SIGINT), before)

    def test_signal_after_core_skips_optional_generation(self):
        from model_protocol_lab import backends as backends_module

        constructed = []

        class Backend(_DispatchFakeBackend):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.generations = 0
                constructed.append(self)

            @staticmethod
            def encode(text):
                return tuple(map(ord, text))

            @staticmethod
            def decode(ids):
                return "".join(map(chr, ids))

            def generate(self, input_ids, *, max_new_tokens, seed, cancel):
                self.generations += 1
                ids = (ord("y"), ord("o"), 999)
                return core.Generation(ids + (1,) * (max_new_tokens - len(ids)), "limit")

        def finish_core_then_signal(*args, **kwargs):
            result = experiments.run_experiment(*args, **kwargs)
            self.assertEqual(result["decision"], "compatible_on_fixture_set")
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
            self.assertTrue(kwargs["cancel"].is_set())
            return result

        with TemporaryDirectory() as tmp:
            fixture = self._fixture_file(tmp)
            output = Path(tmp) / "out"
            args = [
                "run",
                "--model",
                tmp,
                "--dataset",
                str(fixture),
                "--output",
                str(output),
                "--family",
                "chatml",
                "--boundary-ids",
                "999",
                "--max-new-tokens",
                "8",
                "--prefill",
                "--precision",
                "--template-robustness",
            ]
            with (
                mock.patch.object(backends_module, "LocalHFBackend", Backend),
                mock.patch.object(cli_module, "run_experiment", finish_core_then_signal),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                code = cli_module.main(args)
            self.assertEqual(code, 130)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["decision"], "compatible_on_fixture_set")
            self.assertFalse(result["prefill"]["available"])
            self.assertFalse(result["precision"]["available"])
            self.assertEqual(
                result["template_robustness"], {"available": False, "detail": "cancelled"}
            )
            (primary,) = constructed
            self.assertEqual(primary.generations, 2)


class McpCancelTests(unittest.TestCase):
    """Test mcp cancel."""

    def _double(self, started, record):
        """Double."""

        def handler(arguments):
            """Handler."""
            started.set()
            event = mcp_server.current_call_event()
            record["saw_event"] = event is not None
            if event is not None:
                record["was_set"] = event.wait(timeout=10)
            return {"ok": True}

        return handler

    def test_notification_sets_the_registered_event(self):
        """Test notification sets the registered event."""
        started = threading.Event()
        record = {}
        frame = {
            "jsonrpc": "2.0",
            "id": "req-1",
            "method": "tools/call",
            "params": {"name": "probe_surface_noise_stability", "arguments": {}},
        }
        with mock.patch.dict(
            mcp_server.TOOLS["probe_surface_noise_stability"],
            {"handler": self._double(started, record)},
        ):
            worker = threading.Thread(target=lambda: mcp_server.handle_request(frame))
            worker.start()
            self.assertTrue(started.wait(timeout=10))
            reply = mcp_server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": "req-1"},
                }
            )
            self.assertIsNone(reply)
            worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertEqual(record, {"saw_event": True, "was_set": True})

    def test_duplicate_in_flight_id_cancels_both_calls(self):
        """Test duplicate in-flight id cancels both calls (BH12-4)."""
        first = mcp_server._register_call("dup-1")
        second = mcp_server._register_call("dup-1")
        try:
            self.assertIsNot(first, second)
            mcp_server._cancel_call("dup-1")
            self.assertTrue(first.is_set())
            self.assertTrue(second.is_set())
        finally:
            mcp_server._complete_call("dup-1", first)
            mcp_server._complete_call("dup-1", second)
        self.assertEqual(mcp_server._IN_FLIGHT, {})

    def test_notification_for_unknown_id_is_a_noop(self):
        """Test notification for unknown id is a noop."""
        reply = mcp_server.handle_request(
            {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": "nobody"},
            }
        )
        self.assertIsNone(reply)

    def test_cancelled_frame_with_an_id_is_a_request(self):
        """Test cancelled frame with an id is a request."""
        reply = mcp_server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "notifications/cancelled",
                "params": {"requestId": 5},
            }
        )
        self.assertEqual(reply["error"]["code"], -32601)

    def test_eof_grace_is_one_shared_window(self):
        """Test eof grace is one shared window (BH12-3).

        Three staggered calls ignore their cancellation events.
        The documented contract is ONE bounded grace for all
        in-flight calls, then cancel-all: the last call's event
        must be set at the grace bound (~2s), not after a
        per-worker sequence of grace joins (~4s), and the drain
        that follows is likewise one shared window (serve returns
        at ~12s, not ~14s).
        """
        sleeps = {"w1": 1.9, "w2": 3.8, "w3": 20.0}
        events = {}
        marks = {}

        def handler(arguments):
            """Handler."""
            name = arguments["name"]
            events[name] = mcp_server.current_call_event()
            time.sleep(sleeps[name])
            return {"ok": name}

        lines = "".join(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": f"g{i}",
                    "method": "tools/call",
                    "params": {
                        "name": "probe_surface_noise_stability",
                        "arguments": {"name": name},
                    },
                }
            )
            + "\n"
            for i, name in enumerate(("w1", "w2", "w3"), start=1)
        )
        fake_stdin = mock.Mock()
        fake_stdin.buffer = io.BytesIO(lines.encode("utf-8"))
        fake_stdout = mock.Mock()
        fake_stdout.buffer = io.BytesIO()
        t0 = time.monotonic()

        def watch():
            """Watch."""
            while time.monotonic() - t0 < 15:
                for name, event in list(events.items()):
                    if event is not None and event.is_set() and name not in marks:
                        marks[name] = time.monotonic() - t0
                time.sleep(0.02)

        watcher = threading.Thread(target=watch, daemon=True)
        with (
            mock.patch.dict(
                mcp_server.TOOLS["probe_surface_noise_stability"],
                {"handler": handler},
            ),
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(sys, "stdout", fake_stdout),
        ):
            watcher.start()
            code = mcp_server.serve([])
            elapsed = time.monotonic() - t0
        self.assertEqual(code, 0)
        self.assertIn("w3", marks)
        self.assertLess(marks["w3"], 3.0)
        self.assertLess(elapsed, 13.0)
        self.assertTrue({"g1", "g2", "g3"}.isdisjoint(mcp_server._IN_FLIGHT))

    def test_stdio_ping_does_not_block_cancellation_or_reorder_replies(self) -> None:
        started = threading.Event()
        lines = iter(
            (
                self._wire_frame(
                    id="work",
                    method="tools/call",
                    params={"name": "probe_surface_noise_stability"},
                ),
                self._wire_frame(id="ping", method="ping"),
                b"not json\n",
                self._wire_frame(method="notifications/cancelled", params={"requestId": "work"}),
            )
        )
        first = next(lines)

        def read_after_start(_limit: int) -> bytes:
            self.assertTrue(started.wait(timeout=5))
            return next(lines, b"")

        def handler(_arguments: object) -> dict[str, bool]:
            event = mcp_server.current_call_event()
            assert event is not None
            started.set()
            return {"saw_cancellation": event.wait(timeout=1)}

        reader = mock.Mock()
        reader.buffer.readline.side_effect = self._wire_reader(first, read_after_start)
        writer = io.StringIO()
        with (
            mock.patch.dict(
                mcp_server.TOOLS["probe_surface_noise_stability"], {"handler": handler}
            ),
            mock.patch.object(sys, "stdin", reader),
            mock.patch.object(sys, "stdout", writer),
        ):
            self.assertEqual(mcp_server.serve([]), 0)
        replies = [json.loads(line) for line in writer.getvalue().splitlines()]
        self.assertEqual([reply["id"] for reply in replies], ["work", "ping", None])
        self.assertTrue(replies[0]["result"]["saw_cancellation"])
        self.assertEqual(replies[2]["error"]["code"], -32700)

    def test_modern_cancellation_suppresses_a_queued_reply(self) -> None:
        """Retire a cancelled completed response without delaying later requests."""
        allow_first = threading.Event()
        second_queued = threading.Event()
        cancellation_processed = threading.Event()
        real_cancel_call = mcp_server._cancel_call

        def track_cancellation(request_id):
            # The reader thread yields frames ahead of the read loop, so
            # releasing "first" merely after yielding the cancellation
            # frame races the loop's processing of it: under load the
            # writer can retire the queued "second" reply before the
            # cancellation is recorded. Signal only once the loop has
            # actually recorded the cancellation.
            real_cancel_call(request_id)
            cancellation_processed.set()

        real_thread = threading.Thread
        version = {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}

        def tool_frame(request_id):
            return self._wire_frame(
                id=request_id,
                method="tools/call",
                params={
                    "_meta": version,
                    "name": "probe_surface_noise_stability",
                    "arguments": {"case": request_id},
                },
            )

        def track_queued_reply(*, target, args, daemon):
            def call():
                target(*args)
                if isinstance(args[0], dict) and args[0]["id"] == "second":
                    second_queued.set()

            return real_thread(target=call, daemon=daemon)

        def handler(arguments):
            case = arguments["case"]
            if case == "first":
                self.assertTrue(allow_first.wait(timeout=5))
            return {"case": case}

        def frames():
            yield tool_frame("first")
            yield tool_frame("second")
            self.assertTrue(second_queued.wait(timeout=5))
            yield self._wire_frame(method="notifications/cancelled", params={"requestId": "second"})
            self.assertTrue(cancellation_processed.wait(timeout=5))
            allow_first.set()
            yield self._wire_frame(id="ping", method="ping", params={"_meta": version})

        lines = iter(frames())
        reader = mock.Mock()
        reader.buffer.readline.side_effect = lambda _limit: next(lines, b"")
        writer = io.StringIO()
        with (
            mock.patch.object(mcp_server.threading, "Thread", side_effect=track_queued_reply),
            mock.patch.object(mcp_server, "_cancel_call", side_effect=track_cancellation),
            mock.patch.dict(
                mcp_server.TOOLS["probe_surface_noise_stability"], {"handler": handler}
            ),
            mock.patch.object(sys, "stdin", reader),
            mock.patch.object(sys, "stdout", writer),
        ):
            self.assertEqual(mcp_server.serve([]), 0)
        replies = [json.loads(line) for line in writer.getvalue().splitlines()]
        self.assertEqual([reply["id"] for reply in replies], ["first", "ping"])
        self.assertEqual(replies[0]["result"], {"case": "first", "resultType": "complete"})
        self.assertEqual(replies[1]["result"], {"resultType": "complete"})
        self.assertEqual(mcp_server._IN_FLIGHT, {})

    def test_stdio_reads_cancellation_and_eof_with_unread_output(self) -> None:
        """A blocked reply leaves input and bounded shutdown available."""
        program = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from model_protocol_lab import mcp_server
mcp_server._EOF_GRACE_SECONDS = 0.10
mcp_server._EOF_DRAIN_SECONDS = 0.20
markers = Path(sys.argv[2])
write_response = mcp_server._write_response
handle_request = mcp_server.handle_request

def handler(_arguments):
    return {"content": [{"type": "text", "text": "x" * (4 * 1024 * 1024)}]}

def publish(*args, **kwargs):
    markers.joinpath("writer-started").touch()
    return write_response(*args, **kwargs)

def dispatch(frame, **kwargs):
    value = handle_request(frame, **kwargs)
    if frame.get("method") == "notifications/cancelled":
        markers.joinpath("cancelled").touch()
    return value

mcp_server.TOOLS["probe_surface_noise_stability"]["handler"] = handler
mcp_server._write_response = publish
mcp_server.handle_request = dispatch
raise SystemExit(mcp_server.serve([]))
"""
        with (
            TemporaryDirectory() as scratch,
            subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", program, str(REPO_ROOT), scratch],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ) as child,
        ):
            assert child.stdin is not None and child.stderr is not None
            markers = Path(scratch)
            try:
                child.stdin.write(
                    self._wire_frame(
                        id="work",
                        method="tools/call",
                        params={"name": "probe_surface_noise_stability"},
                    )
                )
                child.stdin.flush()
                expires = time.monotonic() + 8
                while not markers.joinpath("writer-started").is_file():
                    self.assertIsNone(child.poll())
                    self.assertLess(time.monotonic(), expires)
                    time.sleep(0.01)
                child.stdin.write(self._wire_frame(id="ping", method="ping"))
                child.stdin.write(
                    self._wire_frame(method="notifications/cancelled", params={"requestId": "work"})
                )
                child.stdin.close()
                self.assertEqual(child.wait(timeout=5), 0)
                self.assertTrue(markers.joinpath("cancelled").is_file())
                self.assertEqual(child.stderr.read(), b"")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)

    def test_stdio_can_cancel_before_the_worker_enters_a_tool(self) -> None:
        approaching_handler = threading.Event()
        cancellation_delivered = threading.Event()
        original = mcp_server.handle_request
        lines = iter(
            (
                self._wire_frame(method="notifications/cancelled", params={"requestId": "work"}),
                self._wire_frame(id="ping", method="ping"),
            )
        )

        def read_after_dispatch(_limit: int) -> bytes:
            self.assertTrue(approaching_handler.wait(timeout=5))
            return next(lines, b"")

        def dispatch(frame, **kwargs):
            if frame["method"] == "tools/call":
                approaching_handler.set()
                self.assertTrue(cancellation_delivered.wait(timeout=5))
            reply = original(frame, **kwargs)
            if frame["method"] == "notifications/cancelled":
                cancellation_delivered.set()
            return reply

        reader = mock.Mock()
        reader.buffer.readline.side_effect = self._wire_reader(
            self._wire_frame(
                id="work",
                method="tools/call",
                params={"name": "probe_surface_noise_stability"},
            ),
            read_after_dispatch,
        )
        writer = io.StringIO()
        handler = mock.Mock(return_value={"executed": True})
        with (
            mock.patch.dict(
                mcp_server.TOOLS["probe_surface_noise_stability"], {"handler": handler}
            ),
            mock.patch.object(mcp_server, "handle_request", side_effect=dispatch),
            mock.patch.object(sys, "stdin", reader),
            mock.patch.object(sys, "stdout", writer),
        ):
            self.assertEqual(mcp_server.serve([]), 0)
        handler.assert_not_called()
        self.assertEqual(
            json.loads(writer.getvalue()), {"jsonrpc": "2.0", "id": "ping", "result": {}}
        )
        self.assertNotIn("work", mcp_server._IN_FLIGHT)

    @staticmethod
    def _wire_frame(**fields: object) -> bytes:
        return (json.dumps({"jsonrpc": "2.0", **fields}) + "\n").encode("utf-8")

    @staticmethod
    def _wire_reader(first, later):
        frames = iter((first,))

        def read(limit):
            initial = next(frames, None)
            return later(limit) if initial is None else initial

        return read

    def test_eof_sets_outstanding_events(self):
        """Test eof sets outstanding events."""
        started = threading.Event()
        record = {}
        line = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "req-9",
                "method": "tools/call",
                "params": {"name": "probe_surface_noise_stability", "arguments": {}},
            }
        )
        fake_stdin = mock.Mock()
        fake_stdin.buffer = io.BytesIO((line + "\n").encode("utf-8"))
        fake_stdout = mock.Mock()
        fake_stdout.buffer = io.BytesIO()
        with (
            mock.patch.dict(
                mcp_server.TOOLS["probe_surface_noise_stability"],
                {"handler": self._double(started, record)},
            ),
            mock.patch.object(sys, "stdin", fake_stdin),
            mock.patch.object(sys, "stdout", fake_stdout),
        ):
            code = mcp_server.serve([])
        self.assertEqual(code, 0)
        self.assertEqual(record, {"saw_event": True, "was_set": True})


def _toolkit_available() -> bool:
    """Toolkit available."""
    import importlib.util

    return all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "safetensors", "tokenizers", "numpy")
    )


def _build_checkpoint(root: Path) -> Path:
    """Build a tiny deterministic GPT-2 checkpoint (no network)."""
    import numpy as np
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as _BLDec
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel

    root.mkdir(parents=True, exist_ok=True)
    n_embd, n_layer, n_pos, vocab = 64, 2, 1024, 267
    rng = np.random.default_rng(7)
    tensors: dict = {}
    tensors["transformer.wte.weight"] = rng.normal(0, 0.02, (vocab, n_embd)).astype(np.float32)
    tensors["transformer.wpe.weight"] = rng.normal(0, 0.02, (n_pos, n_embd)).astype(np.float32)
    for i in range(n_layer):
        p = f"transformer.h.{i}"
        tensors[f"{p}.ln_1.weight"] = np.ones(n_embd, dtype=np.float32)
        tensors[f"{p}.ln_1.bias"] = np.zeros(n_embd, dtype=np.float32)
        tensors[f"{p}.attn.c_attn.weight"] = rng.normal(0, 0.02, (n_embd, 3 * n_embd)).astype(
            np.float32
        )
        tensors[f"{p}.attn.c_attn.bias"] = np.zeros(3 * n_embd, dtype=np.float32)
        tensors[f"{p}.attn.c_proj.weight"] = rng.normal(0, 0.02, (n_embd, n_embd)).astype(
            np.float32
        )
        tensors[f"{p}.attn.c_proj.bias"] = np.zeros(n_embd, dtype=np.float32)
        tensors[f"{p}.ln_2.weight"] = np.ones(n_embd, dtype=np.float32)
        tensors[f"{p}.ln_2.bias"] = np.zeros(n_embd, dtype=np.float32)
        tensors[f"{p}.mlp.c_fc.weight"] = rng.normal(0, 0.02, (n_embd, 4 * n_embd)).astype(
            np.float32
        )
        tensors[f"{p}.mlp.c_fc.bias"] = np.zeros(4 * n_embd, dtype=np.float32)
        tensors[f"{p}.mlp.c_proj.weight"] = rng.normal(0, 0.02, (4 * n_embd, n_embd)).astype(
            np.float32
        )
        tensors[f"{p}.mlp.c_proj.bias"] = np.zeros(n_embd, dtype=np.float32)
    tensors["transformer.ln_f.weight"] = np.ones(n_embd, dtype=np.float32)
    tensors["transformer.ln_f.bias"] = np.zeros(n_embd, dtype=np.float32)
    save_file(tensors, str(root / "model.safetensors"))
    vocab_map = {bytes([i]).decode("latin-1"): i for i in range(256)}
    for i in range(10):
        vocab_map[f"tok{i}"] = 256 + i
    vocab_map["<|eos|>"] = 266
    tok = Tokenizer(BPE(vocab=vocab_map, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = _BLDec()
    tok.add_special_tokens(["<|eos|>"])
    tok.save(str(root / "tokenizer.json"))
    # BH29-10: an undeclared-defaults GPT2 checkpoint no longer
    # constructs; declare the non-GPT2 class serving would load
    # without registering <|endoftext|> defaults.
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"})
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GPT2LMHeadModel"],
                "model_type": "gpt2",
                "n_positions": n_pos,
                "n_ctx": n_pos,
                "n_embd": n_embd,
                "n_layer": n_layer,
                "n_head": 2,
                "vocab_size": vocab,
            }
        )
    )
    return root


def _write_dataset(path: Path, *, search: int = 24, held_out: int = 4) -> Path:
    """Write dataset."""

    def fixtures(prefix, count, word):
        """Fixtures."""
        return [
            {
                "id": f"{prefix}-{i}",
                "group": f"g-{prefix}",
                "messages": [
                    {"role": "user", "content": f"Reply with exactly {word}{i} and nothing else."}
                ],
                "expected": f"{word}{i}",
            }
            for i in range(count)
        ]

    path.write_text(
        json.dumps({"search": fixtures("s", search, "W"), "held_out": fixtures("h", held_out, "H")})
    )
    return path


class _ProgressStalled(AssertionError):
    """A child made no progress within the stall budget (BH19-37)."""


def _parse_cpu_ticks(stat_text: str) -> int | None:
    """utime+stime ticks from a /proc/<pid>/stat line, or None.

    The comm field may contain spaces and parentheses, so fields
    are counted from the last ``)``: state is field 3, utime field
    14 and stime field 15, i.e. remainder indices 11 and 12.
    """
    try:
        remainder = stat_text.rsplit(")", 1)[1].split()
        return int(remainder[11]) + int(remainder[12])
    except (IndexError, ValueError):
        return None


def _child_cpu_ticks(pid: int) -> int | None:
    """Child CPU ticks via /proc, or None where /proc is absent."""
    try:
        return _parse_cpu_ticks(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8"))
    except OSError:
        return None


def _await_progress(
    observe,
    *,
    stall_budget: float = 180.0,
    absolute_cap: float = 1800.0,
    poll_interval: float = 0.1,
    progress_limit=None,
    clock=time.monotonic,
    sleep=time.sleep,
):
    """Wait until ``observe()`` reports done, by progress not wall time.

    BH19-37: a fixed wall-clock deadline expires on a saturated
    host even while the child is advancing — host speed is not a
    property of the code under test. ``observe()`` returns
    ``(done, progress)``; the wait fails only after ``stall_budget``
    seconds with no *advance* in the progress token, or after
    ``absolute_cap`` seconds however much progress was made (the
    test job's CI timeout is 180 minutes, so the cap still leaves
    the failure attributable to this wait). An exception from
    ``observe`` — a dead child — propagates immediately. Clock and
    sleep are injected so the logic is unit-testable without a
    real child.

    BH20-36: token *change* is not progress — an oscillating or
    decreasing token (a spinning child's CPU ticks are monotone,
    so for that caller ``progress_limit`` bounds total CPU ticks
    consumed without reaching the marker: CPU time, unlike wall
    time, is not inflated by host saturation). Budgets must be
    finite (NaN silently degraded to cap-only), and the poll
    sleep never overshoots the nearer deadline.
    """
    for value in (stall_budget, absolute_cap, poll_interval):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("stall budget, absolute cap and poll interval must be positive")
    # BH21-6: the progress limit is a budget too — NaN never
    # fires (token > NaN is always False), inf disables it, and
    # bool is not a tick count.
    if progress_limit is not None and (
        isinstance(progress_limit, bool)
        or not isinstance(progress_limit, (int, float))
        or not math.isfinite(progress_limit)
        or progress_limit < 0
    ):
        raise ValueError("progress limit must be a finite non-negative number")
    start = clock()
    last_progress_at = start
    last_token = None
    while True:
        done, token = observe()
        now = clock()
        advanced = False
        if token is not None:
            if last_token is None:
                advanced = True
            else:
                try:
                    advanced = bool(token > last_token)
                except TypeError:
                    advanced = token != last_token
            if advanced:
                last_token = token
                last_progress_at = now
        if done:
            return token
        if progress_limit is not None and token is not None and token > progress_limit:
            raise _ProgressStalled(
                f"progress limit {progress_limit!r} exceeded without completion "
                f"(last progress {token!r}, elapsed {now - start:.1f}s)"
            )
        elapsed = now - start
        since_progress = now - last_progress_at
        if since_progress >= stall_budget:
            raise _ProgressStalled(
                f"no progress for {since_progress:.1f}s "
                f"(stall budget {stall_budget:.0f}s, elapsed {elapsed:.1f}s, "
                f"last progress {last_token!r})"
            )
        if elapsed >= absolute_cap:
            raise _ProgressStalled(
                f"absolute cap {absolute_cap:.0f}s reached "
                f"(elapsed {elapsed:.1f}s, {since_progress:.1f}s since last "
                f"progress, last progress {last_token!r})"
            )
        sleep(min(poll_interval, stall_budget - since_progress, absolute_cap - elapsed))


def _journal_token(journal: Path) -> tuple[int, int]:
    """(complete lines, byte size) — a partial line is progress too.

    BH20-36: line count alone reads a child mid-write of a long
    line as stalled; size growth is monotone progress.
    """
    try:
        raw = journal.read_bytes()
    except OSError:
        return (0, -1)
    return (raw.count(b"\n"), len(raw))


def _await_exit(proc, fail) -> int:
    """Wait for child exit by progress (CPU ticks), not wall time."""

    def observe():
        returncode = proc.poll()
        if returncode is not None:
            return True, returncode
        return False, _child_cpu_ticks(proc.pid)

    try:
        return _await_progress(observe)
    except _ProgressStalled as stalled:
        proc.kill()
        fail(f"child never exited: {stalled}")
        raise AssertionError("unreachable") from stalled


class ProgressDeadlineTests(unittest.TestCase):
    """BH19-37: the stall deadline logic, on a fake clock."""

    def _run(self, observe, **kwargs):
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        result = _await_progress(
            lambda: observe(now[0]),
            clock=lambda: now[0],
            sleep=sleep,
            poll_interval=10.0,
            **kwargs,
        )
        return result, now[0]

    def test_slow_but_progressing_child_passes(self) -> None:
        # One journal line per 100 s: 400 s total, past the old
        # 180 s wall deadline, never stalled for 180 s.
        token, elapsed = self._run(lambda t: (t >= 400, int(t // 100)))
        self.assertEqual(token, 4)
        self.assertEqual(elapsed, 400.0)

    def test_stalled_child_fails_at_the_stall_budget(self) -> None:
        with self.assertRaisesRegex(_ProgressStalled, "no progress for 180"):
            self._run(lambda t: (False, 1))

    def test_progressing_child_still_hits_the_absolute_cap(self) -> None:
        with self.assertRaisesRegex(_ProgressStalled, "absolute cap"):
            self._run(lambda t: (False, int(t)), stall_budget=180.0, absolute_cap=100.0)

    def test_dead_child_fails_fast(self) -> None:
        def observe(t):
            if t >= 20:
                raise AssertionError("run exited 3 before signalling point")
            return False, 0

        with self.assertRaisesRegex(AssertionError, "exited 3"):
            self._run(observe)

    def test_cpu_ticks_parse_past_a_parenthesised_comm(self) -> None:
        fields = ["S"] + ["0"] * 10 + ["30", "12"] + ["0"] * 30
        self.assertEqual(_parse_cpu_ticks(f"123 (my (odd) proc) {' '.join(fields)}"), 42)
        self.assertIsNone(_parse_cpu_ticks("not a stat line"))
        self.assertIsNone(_child_cpu_ticks(2**30))

    def test_oscillating_or_decreasing_token_is_not_progress(self) -> None:
        # BH20-36: token change without advance stalls.
        with self.assertRaisesRegex(_ProgressStalled, "no progress"):
            self._run(lambda t: (False, int(t // 10) % 2))
        with self.assertRaisesRegex(_ProgressStalled, "no progress"):
            self._run(lambda t: (False, 1000 - int(t)))

    def test_progress_limit_bounds_spinning_child(self) -> None:
        # Monotone CPU ticks with no completion hit the CPU budget,
        # not the 1800 s wall cap.
        with self.assertRaisesRegex(_ProgressStalled, "progress limit"):
            self._run(lambda t: (False, int(t * 100)), progress_limit=5000)

    def test_progress_limit_boundary_and_validation(self) -> None:
        # D22-7 mutant kills: token == limit is not exceeded
        # (> not >=); the BH21-6 finite/non-negative/non-bool
        # validation of progress_limit itself is pinned.
        token, _elapsed = self._run(
            lambda t: (t >= 20, 5000 if t < 20 else 5000),
            progress_limit=5000,
        )
        self.assertEqual(token, 5000)
        with self.assertRaisesRegex(_ProgressStalled, "progress limit"):
            self._run(lambda t: (False, 5001), progress_limit=5000)
        for bad in (float("nan"), float("inf"), -1, True, "5000"):
            with self.subTest(progress_limit=bad), self.assertRaises(ValueError):
                self._run(lambda t: (True, 1), progress_limit=bad)
        # Zero is a valid limit: token 0 done passes, token 1 stalls.
        token, _elapsed = self._run(lambda t: (True, 0), progress_limit=0)
        self.assertEqual(token, 0)

    def test_nonfinite_budgets_refused(self) -> None:
        for kwargs in (
            {"stall_budget": float("nan")},
            {"absolute_cap": float("inf")},
            {"stall_budget": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self._run(lambda t: (True, 1), **kwargs)

    def test_nonfinite_poll_interval_refused(self) -> None:
        with self.assertRaises(ValueError):
            _await_progress(lambda: (True, 1), poll_interval=float("nan"))

    def test_poll_never_overshoots_stall_budget(self) -> None:
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        with self.assertRaises(_ProgressStalled):
            _await_progress(
                lambda: (False, 1),
                stall_budget=25.0,
                poll_interval=100.0,
                clock=lambda: now[0],
                sleep=sleep,
            )
        self.assertEqual(now[0], 25.0)

    def test_journal_token_counts_partial_line_growth(self) -> None:
        with TemporaryDirectory() as tmp:
            journal = Path(tmp) / "progress.jsonl"
            self.assertEqual(_journal_token(journal), (0, -1))
            journal.write_text('{"a": 1}\n{"b": ', encoding="utf-8")
            first = _journal_token(journal)
            journal.write_text('{"a": 1}\n{"b": 22', encoding="utf-8")
            second = _journal_token(journal)
            self.assertEqual(first[0], second[0])
            self.assertGreater(second, first)


@unittest.skipUnless(_toolkit_available(), "HF toolkit not installed")
@unittest.skipUnless(os.name == "posix", "SIGTERM delivery to a child process is POSIX-only")
class RealSignalCliTests(unittest.TestCase):
    """Brief 4.3: real SIGTERM against the real CLI, three arms.

    POSIX-only: on Windows, Popen.send_signal(SIGTERM) is
    TerminateProcess — the child dies with exit code 1, no handler
    runs, and no cancelled report can be written (RR-18 follow-up).
    Windows console control events reach only processes in the
    sender's own console group, so this delivery route does not
    exist there at all.
    """

    @classmethod
    def setUpClass(cls) -> None:
        """Set up the test fixture."""
        cls._tmp = tempfile.mkdtemp(prefix="mpl_w4_cancel_")
        cls.addClassCleanup(shutil.rmtree, cls._tmp, True)
        cls.model = _build_checkpoint(Path(cls._tmp) / "model")
        cls.dataset = _write_dataset(Path(cls._tmp) / "data.json")

    def _spawn(self, tmp: str, name: str):
        """Spawn."""
        import os

        output = Path(tmp) / name
        marker = Path(tmp) / f"{name}.ready"
        env = dict(os.environ)
        env["MODEL_PROTOCOL_LAB_TEST_SIGNAL_READY_FILE"] = str(marker)
        proc = subprocess.Popen(
            [
                *MPL,
                "run",
                "--model",
                str(self.model),
                "--dataset",
                str(self.dataset),
                "--family",
                "chatml",
                "--mutate",
                "--boundary-ids",
                "266",
                "--max-new-tokens",
                "48",
                "--max-context",
                "1024",
                "--output",
                str(output),
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def observe():
            if marker.exists():
                return True, _child_cpu_ticks(proc.pid)
            if proc.poll() is not None:
                self.fail(f"run exited {proc.returncode} before the ready marker")
            # Progress is the child burning CPU towards the marker;
            # where /proc is absent the token never changes and the
            # stall budget is the wall deadline it replaces.
            return False, _child_cpu_ticks(proc.pid)

        # BH20-36: CPU ticks alone cannot tell computing from
        # spinning, so bound total CPU consumed before the marker
        # (300 CPU-seconds; saturation inflates wall, not CPU).
        try:
            ticks_per_second = os.sysconf("SC_CLK_TCK")
        except (ValueError, OSError, AttributeError):
            ticks_per_second = 100
        initial_ticks = _child_cpu_ticks(proc.pid)
        progress_limit = (
            initial_ticks + 300 * ticks_per_second if initial_ticks is not None else None
        )
        try:
            _await_progress(observe, progress_limit=progress_limit)
        except _ProgressStalled as stalled:
            proc.kill()
            self.fail(f"ready marker never appeared: {stalled}")
        return proc, output

    def _await_cells(self, proc, output, minimum_records=4):
        """Wait until the run is observably mid-search.

        The progress journal gains one line per completed cell, so
        signalling after ``minimum_records`` lines is mid-run
        however fast the host is. The fixed-sleep version of this
        trigger raced the run's completion on fast CI runners: the
        search finished inside the sleep, the decision stood, and
        the (correct) exit code was the verdict's 2, not 130 -- the
        two arms below failed on every GitHub leg while passing
        locally. The wait itself is progress-based (BH19-37): it
        fails only after 180 s with no new journal line (or a
        generous absolute cap), so a saturated host that is still
        advancing cells is not a failure — the old 180 s wall
        deadline expired under CPU saturation while the run was
        making progress.
        """
        journal = output / "progress.jsonl"

        def observe():
            lines, size = _journal_token(journal)
            if lines >= minimum_records:
                return True, (lines, size)
            if proc.poll() is not None:
                self.fail(f"run exited {proc.returncode} before signalling point")
            return False, (lines, size)

        try:
            _await_progress(observe)
        except _ProgressStalled as stalled:
            proc.kill()
            self.fail(f"progress journal never reached the signalling point: {stalled}")

    def test_sigterm_mid_run_drains_to_a_cancelled_report(self):
        """Test sigterm mid run drains to a cancelled report."""
        from model_protocol_lab.diffreports import load_results

        with TemporaryDirectory() as tmp:
            proc, output = self._spawn(tmp, "mid")
            self._await_cells(proc, output)
            proc.send_signal(signal.SIGTERM)
            returncode = _await_exit(proc, self.fail)
            self.assertEqual(returncode, 130)
            result = load_results(output)
            self.assertEqual(result["decision"], "cancelled")
            self.assertEqual(result["template_conformance"]["detail"], "cancelled")
            self.assertEqual(result["template_firewall"]["detail"], "cancelled")
            self.assertEqual(result["marker_isolation"]["detail"], "cancelled")

    def test_sigterm_before_generation_means_zero_completed_cells(self):
        """Test sigterm before generation means zero completed cells."""
        with TemporaryDirectory() as tmp:
            proc, output = self._spawn(tmp, "early")
            proc.send_signal(signal.SIGTERM)
            returncode = _await_exit(proc, self.fail)
            self.assertEqual(returncode, 130)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["decision"], "cancelled")
            completed = sum(
                1
                for entry in result["search"]
                for obs in entry.get("observations", [])
                if obs["status"] == "completed"
            )
            self.assertEqual(completed, 0)

    def test_sigterm_during_backend_init_does_not_orphan_the_claim(self):
        """SIGTERM in the claim+init window drains, never orphans.

        Movement review 2026-12-16: the handlers installed only
        after backend construction, so SIGTERM during the load
        killed the process by default disposition and left the
        claimed output directory behind, refusing every retry.
        The handlers' own contract covers the WHOLE command
        (cli.py ORCH-02 comment), claim and init included.
        """
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "init"
            init_marker = Path(tmp) / "init.started"
            wrapper = Path(tmp) / "slow_init.py"
            wrapper.write_text(
                "import sys, time\n"
                "from pathlib import Path\n"
                "from model_protocol_lab import backends\n"
                "\n"
                "MARKER = Path(sys.argv[1])\n"
                "\n"
                "class SlowBackend:\n"
                "    fingerprint = 'slow-init'\n"
                "    eos_token_id = None\n"
                "    def __init__(self, *args, **kwargs):\n"
                "        MARKER.write_text('started')\n"
                "        time.sleep(5)\n"
                "    def encode(self, text):\n"
                "        return tuple(map(ord, text))\n"
                "    @staticmethod\n"
                "    def decode(token_ids):\n"
                "        return ''.join(map(chr, token_ids))\n"
                "    def generate(self, *args, **kwargs):\n"
                "        raise AssertionError('cancelled run must not generate')\n"
                "\n"
                "backends.LocalHFBackend = SlowBackend\n"
                "from model_protocol_lab.cli import console_main\n"
                "sys.argv = ['model-protocol-lab'] + sys.argv[2:]\n"
                "raise SystemExit(console_main())\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(wrapper),
                    str(init_marker),
                    "run",
                    "--model",
                    str(self.model),
                    "--dataset",
                    str(self.dataset),
                    "--family",
                    "chatml",
                    "--boundary-ids",
                    "266",
                    "--max-new-tokens",
                    "48",
                    "--max-context",
                    "1024",
                    "--output",
                    str(output),
                ],
                cwd=REPO_ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            def observe_init():
                if init_marker.exists():
                    return True, _child_cpu_ticks(proc.pid)
                if proc.poll() is not None:
                    self.fail(f"wrapper exited {proc.returncode} before backend init")
                return False, _child_cpu_ticks(proc.pid)

            try:
                _await_progress(observe_init)
            except _ProgressStalled as stalled:
                proc.kill()
                self.fail(f"backend init never started: {stalled}")
            proc.send_signal(signal.SIGTERM)
            returncode = _await_exit(proc, self.fail)
            self.assertEqual(returncode, 130)
            result = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["decision"], "cancelled")

    def test_second_sigterm_is_a_hard_exit(self):
        """Test second sigterm is a hard exit."""
        with TemporaryDirectory() as tmp:
            proc, output = self._spawn(tmp, "twice")
            self._await_cells(proc, output)
            proc.send_signal(signal.SIGTERM)
            time.sleep(0.3)
            proc.send_signal(signal.SIGTERM)
            returncode = _await_exit(proc, self.fail)
            self.assertEqual(returncode, -signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
