#!/usr/bin/env python3
"""misti against the stub server: budgets, both presets started and stopped through the API.

Run: python -I tools/misti/tests/test_misti.py   (standard library only, no GPU)
Written by an AI agent (Claude).
"""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import misti  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class MistiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = json.loads((HERE.parent / "misti.example.json").read_text(encoding="utf-8"))
        cfg["server_exe"] = [sys.executable, "-I", str(HERE / "stub_server.py")]
        cfg["server_dir"] = cls.tmp.name
        cfg["path_prepend"] = []
        cfg["log_dir"] = str(Path(cls.tmp.name) / "logs")
        cfg["vars"] = {"PACK": "model.basalt", "PROFILE": "x.prof", "CVEC": "cvec.gguf"}
        cfg["stop_timeout_s"] = 10
        cfg["presets"]["crash"] = {"label": "crash", "kind": "solo", "args": ["--stub-exit-after", "3"]}
        path = Path(cls.tmp.name) / "cfg.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        cls.cfg = misti.load_config(str(path))
        cls.mon = misti.Monitor(cls.cfg)
        cls.httpd = misti.ThreadingHTTPServer(("127.0.0.1", 0), misti.make_handler(cls.mon))
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.mon.stop()
        cls.httpd.shutdown()
        time.sleep(0.5)
        try:
            cls.tmp.cleanup()
        except OSError:
            pass

    # -- pure logic

    def test_budget_rule(self):
        p = self.cfg["presets"]["multistream"]
        rows = {(r["slots"], r["subagent_ctx"]): r for r in misti.budget_table(self.cfg, p)}
        self.assertEqual(rows[(4, 65536)]["orchestrator_ctx"], 327680)
        self.assertEqual(rows[(5, 65536)]["orchestrator_ctx"], 262144)
        self.assertEqual(rows[(6, 65536)]["orchestrator_ctx"], 196608)
        self.assertEqual(rows[(4, 131072)]["orchestrator_ctx"], 131072)
        self.assertTrue(rows[(4, 131072)]["allowed"])
        self.assertFalse(rows[(5, 131072)]["allowed"])
        self.assertFalse(rows[(6, 131072)]["allowed"])
        with self.assertRaises(misti.LaunchError):
            misti.resolve_launch(self.cfg, "multistream", {"slots": 5, "subagent_ctx": 131072})

    def test_command_multistream(self):
        spec = misti.resolve_launch(self.cfg, "multistream",
                                    {"slots": 5, "subagent_ctx": 65536, "reserve_mib": 2048,
                                     "drafter": "mtp", "port": 9123})
        a = spec["argv"]
        self.assertIn("-kvu", a)
        self.assertEqual(a[a.index("-np") + 1], "5")
        self.assertEqual(a[a.index("--kv-unified-per-slot") + 1], "262144")
        self.assertEqual(a[a.index("-c") + 1], "524288")
        self.assertEqual(a[a.index("--vram-reserve-mib") + 1], "2048")
        self.assertEqual(a[a.index("--port") + 1], "9123")
        self.assertEqual(a[a.index("--spec-type") + 1], "draft-mtp")
        self.assertIn("--metrics", a)
        self.assertIn("blk\\.([0-9]|[1-3][0-9])\\.ffn_(gate|up|down)_exps\\.weight=CPU", a)
        self.assertEqual([b["budget"] for b in spec["budgets"]], [262144] + [65536] * 4)
        self.assertEqual(spec["budgets"][0]["role"], "orchestrator")

    def test_command_solo_dflash2(self):
        spec = misti.resolve_launch(self.cfg, "solo-512k", {})
        a = spec["argv"]
        self.assertNotIn("-kvu", a)
        self.assertEqual(a[a.index("-md") + 1], "model.basalt#dflash2")
        self.assertEqual(a[a.index("--vram-reserve-mib") + 1], "1024")
        self.assertEqual(spec["env"]["GGML_CUDA_BASALT_ON"], "q8prompt,hcprompt,qsarows,pleprompt,gdnreplay,gdnreplaycut,qsadec")

    def test_metrics_parse(self):
        m = misti.parse_metrics("# HELP x\nllamacpp:tokens_predicted_total 42\nllamacpp:n_decode_total{a=\"b\"} 3\n")
        self.assertEqual(m["tokens_predicted_total"], 42)
        self.assertEqual(m["n_decode_total"], 3)

    # -- through the API, with the stub server as the child

    def _run_preset(self, preset, options, n_slots):
        port = free_port()
        options = dict(options, port=port)
        st, j = call(self.base, "/api/start", {"preset": preset, "options": options})
        self.assertEqual(st, 200, j)
        pid = j["pid"]
        st, j = call(self.base, "/api/start", {"preset": preset, "options": options})
        self.assertEqual(st, 400, "a second start must be refused while running")
        deadline = time.time() + 30
        S = None
        while time.time() < deadline:
            S = call(self.base, "/api/state")[1]
            if S["state"] in ("ready", "busy") and len(S["slots"]) == n_slots and S["totals"]["generated_tokens"] > 0:
                break
            time.sleep(0.5)
        self.assertIn(S["state"], ("ready", "busy"), S)
        self.assertEqual(S["pid"], pid)
        self.assertEqual(len(S["slots"]), n_slots)
        self.assertEqual(S["alias"], "Qwen4-35B-A3B")
        self.assertGreater(S["totals"]["generated_tokens"], 0)
        b = call(self.base, "/api/budgets")[1]
        self.assertTrue(b["running"])
        self.assertEqual(len(b["slots"]), n_slots)
        log = call(self.base, "/api/log?tail=5")[1]
        self.assertTrue(log["lines"])
        st, j = call(self.base, "/api/stop", {})
        self.assertEqual(st, 200, j)
        self.assertEqual(call(self.base, "/api/state")[1]["state"], "stopped")
        self.assertFalse(misti.port_in_use(port), "the child must be gone after stop")
        return S

    def test_presets_endpoint(self):
        st, j = call(self.base, "/api/presets")
        self.assertEqual(st, 200)
        self.assertIn("multistream", j["presets"])
        self.assertEqual(j["defaults"]["reserve_mib"], 1024)

    def test_start_stop_both_presets(self):
        S = self._run_preset("solo-512k", {"drafter": "dflash2"}, 1)
        self.assertEqual(S["slots"][0]["budget"], 524288)
        S = self._run_preset("multistream", {"slots": 4, "subagent_ctx": 65536, "drafter": "none"}, 4)
        self.assertEqual(S["slots"][0]["budget"], 327680)
        self.assertEqual(S["slots"][1]["role"], "subagent 1")
        st, _ = call(self.base, "/api/stop", {})
        self.assertEqual(st, 200)  # stopping when nothing runs is a no-op

    def test_zz_crash_is_reported(self):
        st, j = call(self.base, "/api/start", {"preset": "crash", "options": {"port": free_port()}})
        self.assertEqual(st, 200, j)
        deadline = time.time() + 20
        S = None
        while time.time() < deadline:
            S = call(self.base, "/api/state")[1]
            if S["state"] == "stopped" and S["exit_code"] is not None:
                break
            time.sleep(0.5)
        self.assertEqual(S["state"], "stopped")
        self.assertEqual(S["exit_code"], 3)
        self.assertIn("exited with code 3", S["message"])
        time.sleep(1.5)  # let the poller read the last log lines
        S = call(self.base, "/api/state")[1]
        self.assertTrue(any("BROKE" in n["line"] for n in S["notes"]), S["notes"])

    def test_page_served(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as r:
            html = r.read().decode()
        self.assertIn("<script>", html)
        self.assertNotIn("<!--MISTI_MARK-->", html)

    def test_cross_origin_refused(self):
        req = urllib.request.Request(self.base + "/api/stop", data=b"{}", method="POST",
                                     headers={"Origin": "http://evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 403)


if __name__ == "__main__":
    unittest.main(verbosity=2)
