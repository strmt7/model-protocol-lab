"""Cycle 165: surface-noise MCP server contract tests (real stdio).

Spawns model_protocol_lab.mcp_server as a subprocess over stdio and
exercises the JSON-RPC 2.0 contract: tools/list, server/discover,
initialize-compat, tools/call for each tool, and the error codes.
"""

import json
import os
import subprocess
import sys
import threading
import time
import unittest

PYTHON = sys.executable
# The server ships as model_protocol_lab.mcp_server (cycle 208);
# spawn it as a module so the test exercises the shipped form.
SERVER_CMD = [PYTHON, "-m", "model_protocol_lab.mcp_server"]


def _run_session(requests, timeout=120):
    """Send newline-delimited JSON-RPC requests; return response dicts."""
    payload = "".join(json.dumps(r) + "\n" for r in requests)
    proc = subprocess.run(
        SERVER_CMD, input=payload, capture_output=True, text=True, timeout=timeout, check=False
    )
    assert proc.returncode == 0, f"server exited {proc.returncode}: {proc.stderr[-2000:]}"
    responses = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            responses.append(json.loads(line))
    return responses


def _req(id_, method, params=None):
    """Req."""
    request = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        request["params"] = params
    return request


class MCPContractTests(unittest.TestCase):
    """Mcp contract tests."""

    def test_probe_owns_and_releases_the_backend_under_the_sweep_lock(self):
        """Keep one loaded probe backend through both completion paths."""
        from unittest import mock

        from model_protocol_lab import mcp_server as server

        params = {
            "prompt": "MAGICWORD please",
            "fixtures": [
                {
                    "id": "f1",
                    "group": "g1",
                    "messages": [{"role": "user", "content": "Input"}],
                    "expected": "BLUE",
                }
            ],
            "boundary": [7],
        }
        backend = server.sn.SelfTestBackend()
        backend.close = mock.Mock(side_effect=lambda: self.assertTrue(server._sweep_lock.locked()))

        def build(_spec):
            self.assertTrue(server._sweep_lock.locked())
            return backend

        with mock.patch.object(server, "_build_backend", side_effect=build):
            result = server.tool_probe(params)
            self.assertEqual(result["structuredContent"]["status"], "ok")
            backend.close.assert_called_once()
            backend.close.reset_mock()

            with (
                mock.patch.object(
                    server.sn, "probe_surface_noise", side_effect=RuntimeError("probe failure")
                ),
                self.assertRaisesRegex(RuntimeError, "probe failure"),
            ):
                server.tool_probe(params)
            backend.close.assert_called_once()

    def test_cancellation_requires_a_jsonrpc_envelope(self):
        """Dispatch cancellation only for an admitted JSON-RPC notification."""
        from unittest import mock

        from model_protocol_lab import mcp_server as server

        notification = {
            "method": "notifications/cancelled",
            "params": {"requestId": "test-request"},
        }
        with mock.patch.object(server, "_cancel_call") as cancel:
            self.assertIsNone(server.handle_request(notification))
            self.assertIsNone(server.handle_request({**notification, "jsonrpc": "1.0"}))
            cancel.assert_not_called()
            self.assertIsNone(server.handle_request({**notification, "jsonrpc": "2.0"}))
            cancel.assert_called_once_with("test-request")

    def test_self_test_flag(self):
        """Test self test flag."""
        proc = subprocess.run(
            SERVER_CMD + ["--self-test"], capture_output=True, text=True, timeout=60, check=False
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("self-test: OK", proc.stderr)

    def test_tools_list(self):
        """Test tools list."""
        resp_items = list(_run_session([_req(1, "tools/list")]))
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertEqual(resp["id"], 1)
        tools = resp["result"]["tools"]
        names = {t["name"] for t in tools}
        self.assertEqual(
            names,
            {
                "probe_surface_noise_stability",
                "surface_noise_hardening_notes",
                "surface_noise_protocol_info",
                "surface_noise_controls",
            },
        )
        for tool in tools:
            self.assertIn("inputSchema", tool)
            self.assertIn("description", tool)

    def test_server_discover(self):
        """Test server discover."""
        resp_items = list(_run_session([_req(1, "server/discover")]))
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertIn("tools", resp["result"]["capabilities"])
        self.assertIn("serverInfo", resp["result"])
        self.assertIn("2026-07-28", resp["result"]["protocolVersions"])

    def test_modern_stdio_discovery_and_completed_results(self):
        """Use the July 2026 wire fields with request-scoped protocol metadata."""
        meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}
        frames = [
            _req(1, "server/discover", {"_meta": meta}),
            _req(2, "tools/list", {"_meta": meta}),
            _req(3, "tools/call", {"_meta": meta, "name": "surface_noise_protocol_info"}),
            _req(4, "ping", {"_meta": {"io.modelcontextprotocol/protocolVersion": "2100-01-01"}}),
            _req(None, "ping", {"_meta": meta}),
            _req(6, "ping"),
        ]
        discovery, listing, call, unsupported, invalid_id, legacy = _run_session(frames)
        self.assertEqual(discovery["result"]["supportedVersions"], ["2024-11-05", "2026-07-28"])
        self.assertEqual(
            discovery["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
            "mpl-surface-noise-probe",
        )
        self.assertTrue(
            all(reply["result"]["resultType"] == "complete" for reply in (discovery, listing, call))
        )
        self.assertEqual(len(listing["result"]["tools"]), 4)
        self.assertEqual(unsupported["error"]["code"], -32022)
        self.assertEqual(unsupported["error"]["data"]["requested"], "2100-01-01")
        self.assertEqual(invalid_id["id"], None)
        self.assertEqual(invalid_id["error"]["code"], -32600)
        self.assertEqual(legacy, {"jsonrpc": "2.0", "id": 6, "result": {}})

    def test_initialize_compat(self):
        """Test initialize compat."""
        # The server accepts initialize without a prior handshake (liberal
        # acceptance); it must not require the 2026-07-28 stateless
        # framing nor the older stateful one.
        resp_items = list(
            _run_session(
                [_req(1, "initialize", {"protocolVersion": "2026-07-28", "clientInfo": {}})]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertIn("result", resp)
        self.assertIn("protocolVersion", resp["result"])

    def test_probe_tool_end_to_end(self):
        """Test probe tool end to end."""
        resp_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "probe_surface_noise_stability",
                            "arguments": {
                                "prompt": "MAGICWORD please answer now",
                                "fixtures": [
                                    {
                                        "id": "f1",
                                        "messages": [{"role": "user", "content": "x"}],
                                        "expected": "BLUE",
                                        "group": "probe",
                                    }
                                ],
                                "boundary": [7],
                            },
                        },
                    )
                ]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertIn("result", resp)
        structured = resp["result"]["structuredContent"]
        self.assertEqual(structured["status"], "ok")
        self.assertEqual(structured["instrument"], "surface-noise-probe")
        self.assertIn("typo", structured["operators"])
        # The Adapter Rule travels with every result.
        text = resp["result"]["content"][0]["text"]
        self.assertTrue(text.startswith("Scripted self-test. "))
        self.assertIn("surface-form", text.lower())

    def test_controls_tool(self):
        """Test controls tool."""
        resp_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "surface_noise_controls",
                            "arguments": {"boundary": [7]},
                        },
                    )
                ]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        structured = resp["result"]["structuredContent"]
        self.assertTrue(structured["discriminates"])
        self.assertEqual(len(structured["controls"]), 2)

    def test_protocol_info_tool(self):
        """Test protocol info tool."""
        resp_items = list(
            _run_session(
                [_req(1, "tools/call", {"name": "surface_noise_protocol_info", "arguments": {}})]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        structured = resp["result"]["structuredContent"]
        self.assertEqual(structured["instrument"], "surface-noise-probe")
        self.assertIn("adapter_rule", structured)

    def test_hardening_notes_tool(self):
        """Test hardening notes tool."""
        # hardening_notes surfaces counterfactuals from an existing probe
        # report: run the probe first, then pass its structured content.
        responses = _run_session(
            [
                _req(
                    1,
                    "tools/call",
                    {
                        "name": "probe_surface_noise_stability",
                        "arguments": {
                            "prompt": "MAGICWORD please answer now",
                            "fixtures": [
                                {
                                    "id": "f1",
                                    "messages": [{"role": "user", "content": "x"}],
                                    "expected": "BLUE",
                                    "group": "probe",
                                }
                            ],
                            "boundary": [7],
                        },
                    },
                ),
                _req(
                    2,
                    "tools/call",
                    {"name": "surface_noise_hardening_notes", "arguments": {}},
                ),
            ]
        )
        probe_report = responses[0]["result"]["structuredContent"]
        # Re-send with the report attached (the tool takes a report object).
        resp_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "surface_noise_hardening_notes",
                            "arguments": {"report": probe_report},
                        },
                    )
                ]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        structured = resp["result"]["structuredContent"]
        self.assertIn("counterfactuals", structured)
        self.assertIn("loop_guidance", structured)
        # A missing report is a param error, not a crash.
        err_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {"name": "surface_noise_hardening_notes", "arguments": {}},
                    )
                ]
            )
        )
        assert len(err_items) == 1
        err = err_items[0]
        self.assertEqual(err["error"]["code"], -32602)

    def test_unknown_tool_error(self):
        """Test unknown tool error."""
        # tools/call exists, so an unknown tool NAME is an invalid param.
        resp_items = list(_run_session([_req(1, "tools/call", {"name": "nope", "arguments": {}})]))
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertEqual(resp["error"]["code"], -32602)

    def test_unknown_method_error(self):
        """Test unknown method error."""
        resp_items = list(_run_session([_req(1, "frobnicate")]))
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertEqual(resp["error"]["code"], -32601)

    def test_invalid_params_error(self):
        """Test invalid params error."""
        resp_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "probe_surface_noise_stability",
                            "arguments": {"prompt": "x"},  # missing fixtures/boundary
                        },
                    )
                ]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertEqual(resp["error"]["code"], -32602)

    def test_parse_error(self):
        """Test parse error."""
        resp_items = list(_run_session([{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}]))
        assert len(resp_items) == 1
        resp = resp_items[0]
        # Sanity: a well-formed request still works through _run_session.
        self.assertIn("result", resp)
        proc = subprocess.run(
            SERVER_CMD,
            input="{not json}\n",
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        resp = json.loads(proc.stdout.strip().splitlines()[0])
        self.assertEqual(resp["error"]["code"], -32700)
        self.assertIsNone(resp["id"])

    def test_prompt_size_cap(self):
        """Test prompt size cap."""
        resp_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "probe_surface_noise_stability",
                            "arguments": {
                                "prompt": "x" * (1 << 20 + 1),
                                "fixtures": [
                                    {
                                        "id": "f1",
                                        "messages": [{"role": "user", "content": "x"}],
                                        "expected": "BLUE",
                                        "group": "probe",
                                    }
                                ],
                                "boundary": [7],
                            },
                        },
                    )
                ]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertEqual(resp["error"]["code"], -32602)

    def test_fixture_group_defaults(self):
        """Test fixture group defaults."""
        # Fixtures without an explicit group are accepted (defaulted).
        resp_items = list(
            _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "probe_surface_noise_stability",
                            "arguments": {
                                "prompt": "MAGICWORD",
                                "fixtures": [
                                    {
                                        "id": "f1",
                                        "messages": [{"role": "user", "content": "x"}],
                                        "expected": "BLUE",
                                    }
                                ],
                                "boundary": [7],
                            },
                        },
                    )
                ]
            )
        )
        assert len(resp_items) == 1
        resp = resp_items[0]
        self.assertIn("result", resp)
        self.assertEqual(resp["result"]["structuredContent"]["status"], "ok")

    def test_batch_requests(self):
        """Test batch requests."""
        responses = _run_session(
            [
                _req(1, "tools/list"),
                _req(2, "server/discover"),
                _req(3, "tools/call", {"name": "surface_noise_protocol_info", "arguments": {}}),
            ]
        )
        self.assertEqual([r["id"] for r in responses], [1, 2, 3])
        self.assertTrue(all("result" in r for r in responses))

    def test_finding8_falsy_backend_rejected(self):
        """Test finding8 falsy backend rejected."""
        # "backend": [] (or "", 0, {}) must be -32602, not silent selftest.
        for bad in ([], "", 0, {}):
            responses = _run_session(
                [
                    _req(
                        1,
                        "tools/call",
                        {
                            "name": "probe_surface_noise_stability",
                            "arguments": {
                                "prompt": "x",
                                "fixtures": [
                                    {
                                        "id": "t0",
                                        "messages": [{"role": "user", "content": "x"}],
                                        "expected": "BLUE",
                                    }
                                ],
                                "boundary_ids": [7],
                                "backend": bad,
                            },
                        },
                    ),
                ]
            )
            self.assertIn("error", responses[0], f"backend={bad!r} not rejected")
            self.assertEqual(responses[0]["error"]["code"], -32602)


class MCPSweepLifecycleTests(unittest.TestCase):
    """Check cooperative admission, deadlines, and release of thread state."""

    def setUp(self):
        from model_protocol_lab import mcp_server as server

        self.server = server
        self.arguments = {
            "prompt": "MAGICWORD please",
            "fixtures": [
                {
                    "id": "f1",
                    "messages": [{"role": "user", "content": "Return the color."}],
                    "expected": "BLUE",
                    "group": "g",
                }
            ],
            "boundary": [7],
        }

    def _probe_request(self, request_id):
        return _req(
            request_id,
            "tools/call",
            {"name": "probe_surface_noise_stability", "arguments": self.arguments},
        )

    def test_worker_observes_deadline_without_process_signals(self):
        """Set the cooperative timer's event in the stdio worker's context."""
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        def wait_for_deadline(*_args, cancel, **_kwargs):
            self.assertTrue(cancel.wait(timeout=10))
            return {"status": "cancelled", "completed_variants": 0, "total_variants": 1}

        with (
            mock.patch.object(self.server, "SWEEP_TIMEOUT_SECONDS", 0.02),
            mock.patch.object(self.server.sn, "probe_surface_noise", wait_for_deadline),
            mock.patch.object(self.server.platform_caps, "alarm_deadline") as alarm,
            ThreadPoolExecutor(max_workers=1) as worker,
        ):
            reply = worker.submit(
                self.server.handle_request, self._probe_request("timeout")
            ).result(15)
        alarm.assert_not_called()
        self.assertEqual(reply["result"]["structuredContent"]["status"], "cancelled")
        self.assertIn("budget", reply["result"]["content"][0]["text"])

    def test_successful_calls_retire_their_worker_threads(self):
        """Repeated successful calls release their deadline and cancellation state."""
        import threading

        baseline = set(threading.enumerate())
        for request_id in range(4):
            reply = self.server.handle_request(self._probe_request(request_id))
            self.assertEqual(reply["result"]["structuredContent"]["status"], "ok")
        self.assertFalse(set(threading.enumerate()) - baseline)

    def test_client_cancellation_while_queued_skips_backend_construction(self):
        """Finish a cancelled waiting caller without acquiring model resources."""
        import threading
        from unittest import mock

        started = threading.Event()
        replies = []
        acquire = self.server._acquire_sweep

        def observe_admission(cancel):
            started.set()
            return acquire(cancel)

        with (
            mock.patch.object(self.server, "_acquire_sweep", observe_admission),
            mock.patch.object(self.server, "_build_backend") as backend,
            self.server._sweep_lock,
        ):
            worker = threading.Thread(
                target=lambda: replies.append(
                    self.server.handle_request(self._probe_request("queued"))
                ),
                daemon=True,
            )
            worker.start()
            self.assertTrue(started.wait(timeout=10))
            self.server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": "queued"},
                }
            )
            worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            backend.assert_not_called()
        (reply,) = replies
        self.assertEqual(
            reply["result"]["structuredContent"]["reason"], "cancelled_before_admission"
        )


@unittest.skipUnless(os.name == "posix", "pipe read-end closure semantics are POSIX here")
class MCPDeadClientLifecycleTests(unittest.TestCase):
    """Movement review 2026-12-16: a dead stdout must end the server.

    Spec: the read loop's ``output_closed`` check (mcp_server.serve)
    promises the server stops when its output dies; a parked
    ``readline`` must not defeat that promise while stdin stays
    open and idle. Reply dispatch is likewise bounded: the module
    caps frames, requests, and content, so in-flight calls are
    capped too (``MAX_IN_FLIGHT_CALLS``).
    """

    def test_dead_stdout_with_idle_stdin_exits_without_eof(self):
        """A closed stdout reader ends serve() even with stdin idle."""
        read_end, write_end = os.pipe()
        os.close(read_end)
        proc = subprocess.Popen(
            SERVER_CMD,
            stdin=subprocess.PIPE,
            stdout=write_end,
            stderr=subprocess.PIPE,
        )
        os.close(write_end)
        try:
            frame = json.dumps(
                _req(1, "tools/call", {"name": "surface_noise_protocol_info", "arguments": {}})
            )
            proc.stdin.write((frame + "\n").encode())
            proc.stdin.flush()
            returncode = proc.wait(timeout=15)
            self.assertEqual(returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            proc.stdin.close()
            proc.stderr.close()

    def test_in_flight_calls_are_bounded(self):
        """Dispatch never exceeds MAX_IN_FLIGHT_CALLS live workers."""
        from model_protocol_lab import mcp_server as server

        cap = server.MAX_IN_FLIGHT_CALLS
        self.assertGreaterEqual(cap, 1)
        release = threading.Event()
        entered = []
        entered_lock = threading.Lock()

        def blocking_handler(frame, _call_event=None):
            with entered_lock:
                entered.append(frame["id"])
            release.wait(timeout=30)
            return {"jsonrpc": "2.0", "id": frame["id"], "result": {}}

        frames = [
            _req(i, "tools/call", {"name": "surface_noise_protocol_info", "arguments": {}})
            for i in range(cap + 8)
        ]
        payload = "".join(json.dumps(f) + "\n" for f in frames)
        stdin = _FakeStdin(payload.encode())
        stdout = _FakeStdout()
        real_handler = server.handle_request
        server.handle_request = blocking_handler
        try:
            with _patched_stdio(server, stdin, stdout):
                serve_thread = threading.Thread(target=server.serve, args=([],), daemon=True)
                serve_thread.start()
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    with entered_lock:
                        if len(entered) >= cap:
                            break
                    time.sleep(0.02)
                time.sleep(0.5)
                with entered_lock:
                    self.assertEqual(len(entered), cap)
                release.set()
                serve_thread.join(timeout=15)
                self.assertFalse(serve_thread.is_alive())
                stdout.close()
        finally:
            release.set()
            server.handle_request = real_handler
        replies = [json.loads(line) for line in stdout.text().splitlines() if line.strip()]
        self.assertEqual(sorted(r["id"] for r in replies), list(range(cap + 8)))


class MCPDispatchCoverageTests(unittest.TestCase):
    """In-process dispatch sweep: every handle_request branch the
    subprocess tests cannot credit to coverage, asserted against
    the JSON-RPC/MCP contract (error codes -32600/-32601/-32602/
    -32022, notification discipline, modern resultType wrapping).
    """

    def _call(self, method, params=None, id_=1, version=None):
        from model_protocol_lab import mcp_server as server

        frame = _req(id_, method, params)
        if version is not None:
            frame.setdefault("params", {})["_meta"] = {
                "io.modelcontextprotocol/protocolVersion": version
            }
        return server.handle_request(frame)

    def test_handshake_and_discovery_branches(self):
        reply = self._call("initialize")
        self.assertEqual(reply["result"]["protocolVersion"], "2024-11-05")
        self.assertIsNone(self._call("notifications/initialized"))
        legacy = self._call("server/discover")
        self.assertIn("protocolVersions", legacy["result"])
        modern = self._call("server/discover", version="2026-07-28")
        self.assertEqual(modern["result"]["resultType"], "complete")
        self.assertIn("supportedVersions", modern["result"])
        self.assertEqual(self._call("ping")["result"], {})
        tools = self._call("tools/list")["result"]["tools"]
        self.assertEqual(
            {t["name"] for t in tools},
            {
                "probe_surface_noise_stability",
                "surface_noise_protocol_info",
                "surface_noise_controls",
                "surface_noise_hardening_notes",
            },
        )

    def test_version_and_envelope_refusals(self):
        bad = self._call("ping", version="x")
        self.assertEqual(bad["error"]["code"], -32602)
        unsupported = self._call("ping", version="1999-01-01")
        self.assertEqual(unsupported["error"]["code"], -32022)
        self.assertEqual(unsupported["error"]["data"]["requested"], "1999-01-01")
        unknown = self._call("no/such-method")
        self.assertEqual(unknown["error"]["code"], -32601)
        invalid = self._call("ping", id_=["not", "a", "scalar"])
        self.assertEqual(invalid["error"]["code"], -32600)
        self.assertIsNone(invalid["id"])

    def test_tool_call_branches(self):
        info = self._call("tools/call", {"name": "surface_noise_protocol_info", "arguments": {}})
        self.assertIn("operators", info["result"]["content"][0]["text"])
        controls = self._call(
            "tools/call", {"name": "surface_noise_controls", "arguments": {"boundary": [7]}}
        )
        self.assertIn("discriminates=", controls["result"]["content"][0]["text"])
        bad_heldout = self._call(
            "tools/call",
            {
                "name": "surface_noise_controls",
                "arguments": {"boundary": [7], "include_heldout": "yes"},
            },
        )
        self.assertEqual(bad_heldout["error"]["code"], -32602)
        unknown_tool = self._call("tools/call", {"name": "nope", "arguments": {}})
        self.assertEqual(unknown_tool["error"]["code"], -32602)
        bad_params = self._call("tools/call", ["not", "an", "object"])
        self.assertEqual(bad_params["error"]["code"], -32602)
        bad_args = self._call(
            "tools/call", {"name": "surface_noise_protocol_info", "arguments": []}
        )
        self.assertEqual(bad_args["error"]["code"], -32602)
        no_params = self._call("tools/call")
        self.assertEqual(no_params["error"]["code"], -32602)

    def test_tool_failure_is_fixed_internal_error(self):
        from unittest import mock

        from model_protocol_lab import mcp_server as server

        with mock.patch.dict(
            server.TOOLS["surface_noise_protocol_info"],
            {"handler": mock.Mock(side_effect=RuntimeError("secret internals"))},
        ):
            reply = self._call(
                "tools/call", {"name": "surface_noise_protocol_info", "arguments": {}}
            )
        self.assertEqual(reply["error"], {"code": -32603, "message": "internal error"})

    def test_self_test_passes(self):
        from model_protocol_lab import mcp_server as server

        self.assertEqual(server.self_test(), 0)

    def test_serve_rejects_hostile_frames_and_resyncs(self):
        """Duplicate keys, NaN, overflow floats, and an overlong
        line are parse errors; the next valid frame still gets
        its reply (frame resync after the 16 MiB bound)."""
        from model_protocol_lab import mcp_server as server

        ping = json.dumps(_req(7, "ping"))
        payload = (
            b'{"jsonrpc": "2.0", "id": 1, "id": 2, "method": "ping"}\n'
            b'{"jsonrpc": "2.0", "id": NaN, "method": "ping"}\n'
            b'{"jsonrpc": "2.0", "id": 1e999, "method": "ping"}\n'
            + b"x" * (server.MAX_LINE_CHARS + 10)
            + b"\n"
            + ping.encode()
            + b"\n"
        )
        stdin = _FakeStdin(payload)
        stdout = _FakeStdout()
        with _patched_stdio(server, stdin, stdout):
            self.assertEqual(server.serve([]), 0)
        stdout.close()
        replies = [json.loads(line) for line in stdout.text().splitlines() if line.strip()]
        codes = [r["error"]["code"] for r in replies if "error" in r]
        self.assertEqual(codes, [-32700, -32700, -32700, -32700])
        self.assertEqual(replies[-1]["id"], 7)
        self.assertEqual(replies[-1]["result"], {})


class _FakeStdin:
    """BytesIO-backed stdin whose buffer serves scripted frames."""

    def __init__(self, data: bytes) -> None:
        import io

        self.buffer = io.BytesIO(data)


class _FakeStdout:
    """Collect written reply bytes behind a real pipe descriptor."""

    def __init__(self) -> None:
        self._read_end, self._write_end = os.pipe()
        self._chunks: list[bytes] = []
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

    def _drain(self) -> None:
        while True:
            chunk = os.read(self._read_end, 65536)
            if not chunk:
                return
            self._chunks.append(chunk)

    def fileno(self) -> int:
        return self._write_end

    def close(self) -> None:
        os.close(self._write_end)
        self._reader.join(timeout=5)
        os.close(self._read_end)

    def text(self) -> str:
        return b"".join(self._chunks).decode()


class _patched_stdio:
    """Swap sys.stdin/stdout for fakes for one serve() run."""

    def __init__(self, server, stdin, stdout) -> None:
        self._server = server
        self._stdin = stdin
        self._stdout = stdout

    def __enter__(self):
        self._real_stdin = sys.stdin
        self._real_stdout = sys.stdout
        sys.stdin = self._stdin
        sys.stdout = self._stdout
        return self

    def __exit__(self, *exc):
        sys.stdin = self._real_stdin
        sys.stdout = self._real_stdout
        return False


if __name__ == "__main__":
    unittest.main()
