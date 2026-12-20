#!/usr/bin/env python3
"""A stand-in for llama-server, for testing misti without a GPU.

Accepts llama-server's command line (ignores what it does not need) and serves
/health, /props, /slots and /metrics with the field names the fork's server uses
(tools/server/server-context.cpp server_slot::to_json, server-task.cpp metrics).
Slots run fake requests: a prompt phase, then a decode phase, then idle.

Standard library only. Written by an AI agent (Claude).
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def arg(argv, names, default=None):
    for i, a in enumerate(argv):
        if a in names and i + 1 < len(argv):
            return argv[i + 1]
    return default


class Sim:
    def __init__(self, n_slots, n_ctx, load_s):
        self.n_ctx = n_ctx
        self.t0 = time.time()
        self.load_s = load_s
        self.lock = threading.Lock()
        self.task_id = 0
        self.prompt_total = 0
        self.gen_total = 0
        self.gen_seconds = 0.0
        self.drafted = 0
        self.accepted = 0
        self.slots = [{"id": i, "busy": False, "task": None, "n_prompt": 0, "processed": 0,
                       "n_dec": 0, "t_next": time.time() + random.uniform(0.5, 3)} for i in range(n_slots)]
        threading.Thread(target=self._run, daemon=True).start()

    def ready(self):
        return time.time() - self.t0 >= self.load_s

    def _run(self):
        while True:
            time.sleep(0.25)
            if not self.ready():
                continue
            now = time.time()
            with self.lock:
                for s in self.slots:
                    if not s["busy"]:
                        if now >= s["t_next"]:
                            self.task_id += 1
                            s.update(busy=True, task=self.task_id, n_prompt=random.randint(2000, 60000),
                                     processed=0, n_dec=0, n_max=random.randint(200, 1500))
                        continue
                    if s["processed"] < s["n_prompt"]:
                        step = min(s["n_prompt"] - s["processed"], 6000)  # ~24k tok/s
                        s["processed"] += step
                        self.prompt_total += step
                    elif s["n_dec"] < s["n_max"]:
                        step = random.randint(10, 18)  # ~40-70 tok/s
                        s["n_dec"] += step
                        self.gen_total += step
                        self.gen_seconds += 0.25
                        self.drafted += 20
                        self.accepted += random.randint(8, 16)
                    else:
                        s["busy"] = False
                        s["t_next"] = now + random.uniform(1, 5)
                        if random.random() < 0.2:
                            print(f"srv  slot {s['id']}: draft acceptance rate = {random.uniform(0.5, 0.8):.3f}",
                                  flush=True)

    def slots_json(self):
        out = []
        with self.lock:
            for s in self.slots:
                r = {"id": s["id"], "n_ctx": self.n_ctx, "speculative": True, "is_processing": s["busy"]}
                if s["task"] is not None:
                    r.update({
                        "id_task": s["task"],
                        "n_prompt_tokens": s["n_prompt"],
                        "n_prompt_tokens_processed": s["processed"],
                        "n_prompt_tokens_cache": 0,
                        "params": {},
                        "next_token": [{"has_next_token": s["busy"], "has_new_line": False,
                                        "n_remain": -1, "n_decoded": s["n_dec"]}],
                    })
                out.append(r)
        return out

    def metrics_text(self):
        with self.lock:
            busy = sum(1 for s in self.slots if s["busy"])
            rows = [
                ("prompt_tokens_total", self.prompt_total),
                ("prompt_seconds_total", self.prompt_total / 24000.0),
                ("tokens_predicted_total", self.gen_total),
                ("tokens_predicted_seconds_total", self.gen_seconds),
                ("spec_decode_num_draft_tokens_total", self.drafted),
                ("spec_decode_num_accepted_tokens_total", self.accepted),
                ("requests_processing", busy),
            ]
        lines = []
        for k, v in rows:
            lines.append(f"# TYPE llamacpp:{k} counter")
            lines.append(f"llamacpp:{k} {v}")
        return "\n".join(lines) + "\n"


def main():
    argv = sys.argv[1:]
    port = int(arg(argv, ["--port"], "8080"))
    host = arg(argv, ["--host"], "127.0.0.1")
    n_slots = int(arg(argv, ["-np", "--parallel"], "1"))
    n_ctx = int(arg(argv, ["-c", "--ctx-size"], "4096"))
    alias = arg(argv, ["--alias", "-a"], "stub")
    exit_after = float(arg(argv, ["--stub-exit-after"], "0"))
    if exit_after > 0:  # imitate a crash: print a failure line, exit with code 3
        def die():
            time.sleep(exit_after)
            print("error: stub crashed on purpose (BROKE)", flush=True)
            os._exit(3)
        threading.Thread(target=die, daemon=True).start()
    load_s = float(arg(argv, ["--stub-load-seconds"], "1.5"))
    print("stub llama-server argv: " + " ".join(argv), flush=True)
    sim = Sim(n_slots, n_ctx, load_s)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _out(self, code, body, ctype="application/json"):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if not sim.ready():
                return self._out(503, json.dumps({"error": {"code": 503, "message": "Loading model"}}))
            p = self.path.split("?")[0]
            if p == "/health":
                return self._out(200, json.dumps({"status": "ok"}))
            if p == "/slots":
                return self._out(200, json.dumps(sim.slots_json()))
            if p == "/metrics":
                return self._out(200, sim.metrics_text(), "text/plain; version=0.0.4")
            if p == "/props":
                return self._out(200, json.dumps({"model_alias": alias, "total_slots": n_slots,
                                                  "default_generation_settings": {"n_ctx": n_ctx}}))
            self._out(404, json.dumps({"error": "not found"}))

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    print(f"main: server is listening on http://{host}:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
