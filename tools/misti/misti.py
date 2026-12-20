#!/usr/bin/env python3
"""misti: a small local launcher and live monitor for llama-server.

Standard library only. Serves one page on 127.0.0.1 and a JSON API:

  GET  /                 the monitor page (ui/index.html)
  GET  /api/state        process state, preset, health, slots, speeds, GPU memory, notes
  GET  /api/presets      presets, choices and the budget table
  GET  /api/budgets      per-slot context budgets of the running preset
  GET  /api/log?tail=N   last N lines of the server log
  POST /api/command      {preset, options} -> the command that /api/start would run
  POST /api/start        {preset, options}
  POST /api/stop

Machine-specific values (paths) live in the config file given with --config,
outside the repository. See misti.example.json and README.md.

Written by an AI agent (Claude). The idea of the monitor (what it shows) follows
the monitor of the MIT-licensed Basalt engine; no code was copied from it.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
UI_FILE = HERE / "ui" / "index.html"
MARK_FILE = HERE / "assets" / "misti-mark.svg"

NOTE_PATTERNS = re.compile(r"draft acceptance|guard: the card|BROKE|error", re.IGNORECASE)
SPARK_SECONDS = 120


# ----------------------------------------------------------------------------- config

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.setdefault("total_ctx", 524288)
    cfg.setdefault("min_orchestrator_ctx", 131072)
    cfg.setdefault("model_alias", "")
    cfg.setdefault("vars", {})
    cfg.setdefault("env", {})
    cfg.setdefault("path_prepend", [])
    cfg.setdefault("drafters", {"none": {"label": "none", "args": []}})
    cfg.setdefault("defaults", {})
    cfg["defaults"].setdefault("reserve_mib", 1024)
    cfg["defaults"].setdefault("port", 8080)
    cfg["defaults"].setdefault("drafter", next(iter(cfg["drafters"])))
    cfg.setdefault("stop_timeout_s", 20)
    if "presets" not in cfg or not cfg["presets"]:
        raise SystemExit("config has no presets")
    return cfg


def orchestrator_budget(total: int, slots: int, sub_ctx: int) -> int:
    return total - (slots - 1) * sub_ctx


def budget_table(cfg: dict, preset: dict) -> list:
    """All (slots, subagent ctx) combinations of a multistream preset."""
    rows = []
    for n in preset.get("slot_choices", []):
        for sub in preset.get("subagent_ctx_choices", []):
            orch = orchestrator_budget(cfg["total_ctx"], n, sub)
            ok = orch >= cfg["min_orchestrator_ctx"]
            rows.append({
                "slots": n, "subagent_ctx": sub, "orchestrator_ctx": orch, "allowed": ok,
                "why": "" if ok else
                f"orchestrator would get {max(orch, 0):,} tokens, under the {cfg['min_orchestrator_ctx']:,} minimum",
            })
    return rows


class LaunchError(ValueError):
    pass


def resolve_launch(cfg: dict, preset_id: str, options: dict) -> dict:
    """Turn a preset + options into argv, env changes and per-slot budgets."""
    presets = cfg["presets"]
    if preset_id not in presets:
        raise LaunchError(f"unknown preset {preset_id!r}")
    preset = presets[preset_id]
    d = cfg["defaults"]
    try:
        reserve = int(options.get("reserve_mib", d["reserve_mib"]))
        port = int(options.get("port", d["port"]))
    except (TypeError, ValueError):
        raise LaunchError("reserve_mib and port must be integers")
    if not (0 <= reserve <= 65536):
        raise LaunchError("reserve_mib out of range")
    if not (1 <= port <= 65535):
        raise LaunchError("port out of range")
    drafter = str(options.get("drafter", d["drafter"]))
    if drafter not in cfg["drafters"]:
        raise LaunchError(f"unknown drafter {drafter!r}")

    total = int(cfg["total_ctx"])
    kind = preset.get("kind", "solo")
    extra: list = []
    if kind == "multistream":
        try:
            n = int(options.get("slots", preset.get("slot_choices", [4])[0]))
            sub = int(options.get("subagent_ctx", preset.get("subagent_ctx_choices", [65536])[0]))
        except (TypeError, ValueError):
            raise LaunchError("slots and subagent_ctx must be integers")
        if n not in preset.get("slot_choices", [n]):
            raise LaunchError(f"slots must be one of {preset.get('slot_choices')}")
        if sub not in preset.get("subagent_ctx_choices", [sub]):
            raise LaunchError(f"subagent_ctx must be one of {preset.get('subagent_ctx_choices')}")
        orch = orchestrator_budget(total, n, sub)
        if orch < cfg["min_orchestrator_ctx"]:
            raise LaunchError(f"{n} slots x {sub:,} leaves the orchestrator {max(orch, 0):,} tokens "
                              f"(minimum {cfg['min_orchestrator_ctx']:,})")
        budgets = [{"id": 0, "role": "orchestrator", "budget": orch}]
        budgets += [{"id": i, "role": f"subagent {i}", "budget": sub} for i in range(1, n)]
        # unified KV: the slots share one pool; the server has a single per-slot cap,
        # set to the largest (orchestrator) budget. The others are advisory.
        extra = ["-np", str(n), "-kvu", "--kv-unified-per-slot", str(orch)]
    else:
        n = 1
        budgets = [{"id": 0, "role": "orchestrator", "budget": total}]
        extra = ["-np", "1"]

    subst = {f"<{k}>": str(v) for k, v in cfg["vars"].items()}
    subst["<RESERVE>"] = str(reserve)
    subst["<PORT>"] = str(port)

    def fill(a: str) -> str:
        for k, v in subst.items():
            a = a.replace(k, v)
        return a

    args = [fill(a) for a in cfg["base_args"]]
    args += [fill(a) for a in preset.get("args", [])]
    args += [fill(a) for a in cfg["drafters"][drafter].get("args", [])]
    args += extra
    if "--metrics" not in args:
        args.append("--metrics")
    left = [a for a in args if re.search(r"<[A-Z_]+>", a)]
    if left:
        raise LaunchError(f"unfilled placeholders in arguments: {left}")

    exe = cfg.get("server_exe")
    if exe:
        exe_argv = [fill(x) for x in (exe if isinstance(exe, list) else [exe])]
    else:
        name = "llama-server.exe" if os.name == "nt" else "llama-server"
        exe_argv = [str(Path(cfg.get("server_dir", ".")) / name)]

    env_add = {k: fill(str(v)) for k, v in cfg["env"].items()}
    env_add.update({k: fill(str(v)) for k, v in preset.get("env", {}).items()})
    return {
        "preset": preset_id, "preset_label": preset.get("label", preset_id), "kind": kind,
        "options": {"slots": n, "subagent_ctx": budgets[-1]["budget"] if n > 1 else None,
                    "reserve_mib": reserve, "drafter": drafter, "port": port},
        "argv": exe_argv + args, "env": env_add, "budgets": budgets, "port": port,
        "reserve_mib": reserve, "total_ctx": total,
    }


def command_line(argv: list) -> str:
    return subprocess.list2cmdline(argv) if os.name == "nt" else " ".join(
        a if re.fullmatch(r"[\w./:=,+-]+", a) else "'" + a.replace("'", "'\\''") + "'" for a in argv)


# ----------------------------------------------------------------------------- polling helpers

def http_get(url: str, timeout: float = 2.0):
    """Returns (status, body text) or (None, error text)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8", "replace")
        except Exception:
            body = ""
        return e.code, body
    except Exception as e:  # connection refused, timeout, ...
        return None, str(e)


def parse_metrics(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0].split("{")[0]
        if ":" in name:
            name = name.split(":", 1)[1]
        try:
            out[name] = float(parts[-1])
        except ValueError:
            pass
    return out


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def query_gpu():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            return None
        line = r.stdout.strip().splitlines()[0]
        used, total, name = [x.strip() for x in line.split(",", 2)]
        return {"used_mib": int(float(used)), "total_mib": int(float(total)), "name": name, "t": time.time()}
    except Exception:
        return None


# ----------------------------------------------------------------------------- the monitor

class SlotTrack:
    """Per-slot speeds from successive /slots samples (1 s granularity)."""

    def __init__(self):
        self.task = None
        self.t_start = None
        self.t_dec = None
        self.dec0 = 0
        self.prompt_tps = None
        self.decode_tps = None
        self.counted = False


class Monitor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.launch: dict | None = None
        self.log_path: Path | None = None
        self.log_file = None
        self.started_at = None
        self.ready_at = None
        self.exit_code = None
        self.stopping = False
        self.health = None
        self.props = None
        self.slots_raw = []
        self.metrics = {}
        self.gpu = None
        self.tracks: dict = {}
        self.requests = 0
        self.spark = collections.deque(maxlen=SPARK_SECONDS)
        self.notes = collections.deque(maxlen=60)
        self.log_pos = 0
        self.message = ""
        threading.Thread(target=self._gpu_loop, daemon=True).start()
        threading.Thread(target=self._poll_loop, daemon=True).start()

    # -- lifecycle

    def start(self, preset_id: str, options: dict) -> dict:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                raise LaunchError("a server is already running; stop it first")
            spec = resolve_launch(self.cfg, preset_id, options or {})
            if port_in_use(spec["port"]):
                raise LaunchError(f"port {spec['port']} is already in use by another program")
            log_dir = Path(self.cfg.get("log_dir", HERE / "logs"))
            log_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = log_dir / time.strftime(f"misti-%Y%m%d-%H%M%S-{preset_id}.log")
            env = os.environ.copy()
            env.update(spec["env"])
            if self.cfg["path_prepend"]:
                env["PATH"] = os.pathsep.join(self.cfg["path_prepend"] + [env.get("PATH", "")])
            self.log_file = open(self.log_path, "ab")
            self.log_file.write(("# misti: " + command_line(spec["argv"]) + "\n").encode())
            self.log_file.flush()
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NEW_PROCESS_GROUP  # so CTRL_BREAK reaches only this child
            cwd = self.cfg.get("server_dir") if self.cfg.get("server_dir") and Path(self.cfg["server_dir"]).is_dir() else None
            try:
                self.proc = subprocess.Popen(spec["argv"], stdout=self.log_file, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, env=env, cwd=cwd, creationflags=flags)
            except OSError as e:
                self.log_file.close()
                self.log_file = None
                raise LaunchError(f"could not start the server: {e}")
            self.launch = spec
            self.started_at = time.time()
            self.ready_at = None
            self.exit_code = None
            self.stopping = False
            self.health = self.props = None
            self.slots_raw, self.metrics, self.tracks = [], {}, {}
            self.requests = 0
            self.spark.clear()
            self.notes.clear()
            self.log_pos = 0
            self.message = f"started pid {self.proc.pid}"
            return {"ok": True, "pid": self.proc.pid, "command": command_line(spec["argv"]),
                    "log": str(self.log_path)}

    def stop(self) -> dict:
        with self.lock:
            proc = self.proc
            if not proc or proc.poll() is not None:
                return {"ok": True, "message": "not running"}
            self.stopping = True
        # Only the process this launcher started (and, on Windows, its own process group).
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.terminate()
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=self.cfg["stop_timeout_s"])
            how = "stopped"
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
            how = "killed after timeout"
        with self.lock:
            self.exit_code = proc.returncode
            self.stopping = False
            self.message = how
            if self.log_file:
                self.log_file.close()
                self.log_file = None
        return {"ok": True, "message": how, "exit_code": proc.returncode}

    # -- background loops

    def _gpu_loop(self):
        while True:
            g = query_gpu()
            with self.lock:
                self.gpu = g if g else (self.gpu and {**self.gpu, "stale": True})
            time.sleep(2)

    def _poll_loop(self):
        while True:
            t0 = time.time()
            try:
                self._poll_once()
            except Exception as e:  # never let the poller die
                self.message = f"poll error: {e}"
            time.sleep(max(0.2, 1.0 - (time.time() - t0)))

    def _poll_once(self):
        with self.lock:
            proc, spec = self.proc, self.launch
        if not proc:
            return
        self._read_log()
        if proc.poll() is not None:
            with self.lock:
                if self.exit_code is None:
                    self.exit_code = proc.returncode
                    self.message = f"server exited with code {proc.returncode}"
                if self.log_file:
                    self.log_file.close()
                    self.log_file = None
            self.spark.append(0.0)
            return
        base = f"http://127.0.0.1:{spec['port']}"
        # /slots and /metrics go through the server's task queue and can wait behind a
        # long prompt batch, so they get more time than /health.
        st, body = http_get(base + "/health", 2.0)
        health = {"status": st, "body": body[:200]}
        slots, metrics, props = None, None, None
        if st == 200:
            s2, b2 = http_get(base + "/slots", 5.0)
            if s2 == 200:
                try:
                    slots = json.loads(b2)
                except ValueError:
                    pass
            s3, b3 = http_get(base + "/metrics", 5.0)
            if s3 == 200:
                metrics = parse_metrics(b3)
            if self.props is None:
                s4, b4 = http_get(base + "/props", 5.0)
                if s4 == 200:
                    try:
                        props = json.loads(b4)
                    except ValueError:
                        pass
        now = time.time()
        with self.lock:
            self.health = health
            if st == 200 and self.ready_at is None:
                self.ready_at = now
            if props is not None:
                self.props = props
            if metrics is not None:
                self.metrics = metrics
            if slots is not None:
                self.slots_raw = slots
                self._track(slots, now)
            agg = sum((t.decode_tps or 0) for sid, t in self.tracks.items()
                      if self._slot_phase(sid) == "generating")
            self.spark.append(round(agg, 2))

    def _track(self, slots: list, now: float):
        for s in slots:
            sid = s.get("id", 0)
            tr = self.tracks.setdefault(sid, SlotTrack())
            task = s.get("id_task")
            busy = bool(s.get("is_processing"))
            nt = (s.get("next_token") or [{}])[0]
            ndec = int(nt.get("n_decoded", 0) or 0)
            nproc = int(s.get("n_prompt_tokens_processed", 0) or 0)
            if task is not None and task != tr.task and busy:
                tr.task, tr.t_start, tr.t_dec, tr.dec0 = task, now, None, 0
                tr.prompt_tps = tr.decode_tps = None
                tr.counted = False
            if busy and task == tr.task:
                if not tr.counted:
                    tr.counted = True
                    self.requests += 1
                if ndec > 0 and tr.t_dec is None:
                    tr.t_dec, tr.dec0 = now, ndec
                    dt = now - (tr.t_start or now)
                    if dt > 0.5 and nproc > 0:
                        tr.prompt_tps = nproc / dt
                elif ndec == 0 and tr.t_start and now - tr.t_start > 0.5 and nproc > 0:
                    tr.prompt_tps = nproc / (now - tr.t_start)
                if tr.t_dec is not None and now - tr.t_dec > 0.5:
                    tr.decode_tps = (ndec - tr.dec0) / (now - tr.t_dec)

    def _slot_phase(self, sid) -> str:
        for s in self.slots_raw:
            if s.get("id") == sid:
                if not s.get("is_processing"):
                    return "idle"
                nt = (s.get("next_token") or [{}])[0]
                return "generating" if (nt.get("n_decoded") or 0) > 0 else "reading prompt"
        return "idle"

    def _read_log(self):
        path = self.log_path
        if not path or not path.exists():
            return
        try:
            with open(path, "rb") as f:
                f.seek(self.log_pos)
                chunk = f.read(1 << 20)
        except OSError:
            return
        if not chunk:
            return
        cut = chunk.rfind(b"\n")
        if cut < 0:
            return
        self.log_pos += cut + 1
        for raw in chunk[:cut].splitlines():
            line = raw.decode("utf-8", "replace").rstrip()
            if NOTE_PATTERNS.search(line):
                self.notes.append({"t": time.time(), "line": line[:400]})

    def log_tail(self, n: int) -> list:
        path = self.log_path
        if not path or not path.exists():
            return []
        n = max(1, min(n, 2000))
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 256 * 1024))
            data = f.read()
        return [l.decode("utf-8", "replace") for l in data.splitlines()[-n:]]

    # -- views

    def server_state(self) -> str:
        if not self.proc:
            return "stopped"
        if self.proc.poll() is not None:
            return "stopped"
        if self.stopping:
            return "stopping"
        if not self.health or self.health.get("status") != 200:
            return "loading"
        return "busy" if any(s.get("is_processing") for s in self.slots_raw) else "ready"

    def budgets(self) -> dict:
        with self.lock:
            spec = self.launch if self.proc and self.proc.poll() is None else None
            return {"running": spec is not None,
                    "preset": spec and spec["preset"],
                    "total_ctx": spec["total_ctx"] if spec else self.cfg["total_ctx"],
                    "slots": spec["budgets"] if spec else []}

    def state(self) -> dict:
        with self.lock:
            spec = self.launch
            running = bool(self.proc and self.proc.poll() is None)
            budgets = {b["id"]: b for b in (spec["budgets"] if spec else [])}
            slots = []
            for s in self.slots_raw if running else []:
                sid = s.get("id", 0)
                nt = (s.get("next_token") or [{}])[0]
                tr = self.tracks.get(sid)
                used = int(s.get("n_prompt_tokens", 0) or 0) + int(nt.get("n_decoded", 0) or 0)
                b = budgets.get(sid, {"role": f"slot {sid}", "budget": s.get("n_ctx")})
                slots.append({
                    "id": sid, "role": b["role"], "budget": b["budget"], "n_ctx": s.get("n_ctx"),
                    "phase": self._slot_phase(sid), "task": s.get("id_task"),
                    "used": used, "n_prompt": s.get("n_prompt_tokens", 0),
                    "n_prompt_cached": s.get("n_prompt_tokens_cache", 0),
                    "n_decoded": nt.get("n_decoded", 0),
                    "over_budget": bool(b["budget"]) and used > b["budget"],
                    "prompt_tps": tr and tr.prompt_tps and round(tr.prompt_tps, 1),
                    "decode_tps": tr and tr.decode_tps and round(tr.decode_tps, 2),
                    "speculative": s.get("speculative"),
                })
            m = self.metrics
            avg = None
            if m.get("tokens_predicted_seconds_total"):
                avg = m.get("tokens_predicted_total", 0) / m["tokens_predicted_seconds_total"]
            drafts = m.get("spec_decode_num_draft_tokens_total")
            acc = (m.get("spec_decode_num_accepted_tokens_total", 0) / drafts) if drafts else None
            props = self.props or {}
            return {
                "now": time.time(),
                "state": self.server_state(),
                "pid": self.proc.pid if running else None,
                "exit_code": self.exit_code,
                "message": self.message,
                "preset": spec and {"id": spec["preset"], "label": spec["preset_label"],
                                    "options": spec["options"], "command": command_line(spec["argv"])},
                "alias": props.get("model_alias") or self.cfg.get("model_alias") or "",
                "port": spec and spec["port"],
                "started_at": self.started_at if running else None,
                "ready_at": self.ready_at if running else None,
                "health": self.health if running else None,
                "reserve_mib": spec["reserve_mib"] if spec else self.cfg["defaults"]["reserve_mib"],
                "gpu": self.gpu,
                "slots": slots,
                "totals": {
                    "requests": self.requests,
                    "prompt_tokens": int(m.get("prompt_tokens_total", 0)),
                    "generated_tokens": int(m.get("tokens_predicted_total", 0)),
                    "avg_decode_tps": avg and round(avg, 2),
                    "draft_acceptance": acc and round(acc, 3),
                    "processing": int(m.get("requests_processing", 0)),
                },
                "spark": list(self.spark),
                "notes": list(self.notes)[-30:],
                "log": str(self.log_path) if self.log_path else None,
            }

    def presets(self) -> dict:
        out = {}
        for pid, p in self.cfg["presets"].items():
            entry = {"label": p.get("label", pid), "kind": p.get("kind", "solo"),
                     "description": p.get("description", "")}
            if entry["kind"] == "multistream":
                entry["slot_choices"] = p.get("slot_choices", [])
                entry["subagent_ctx_choices"] = p.get("subagent_ctx_choices", [])
                entry["budgets"] = budget_table(self.cfg, p)
            out[pid] = entry
        return {"presets": out, "total_ctx": self.cfg["total_ctx"],
                "min_orchestrator_ctx": self.cfg["min_orchestrator_ctx"],
                "drafters": {k: v.get("label", k) for k, v in self.cfg["drafters"].items()},
                "defaults": self.cfg["defaults"]}


# ----------------------------------------------------------------------------- HTTP

def make_handler(mon: Monitor):
    class Handler(BaseHTTPRequestHandler):
        server_version = "misti"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(min(n, 1 << 16)) or b"{}")
            except ValueError:
                raise LaunchError("body is not JSON")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                try:
                    html = UI_FILE.read_text(encoding="utf-8")
                except OSError:
                    return self._send(500, b"ui/index.html missing", "text/plain")
                mark = MARK_FILE.read_text(encoding="utf-8") if MARK_FILE.exists() else ""
                html = html.replace("<!--MISTI_MARK-->", mark)
                return self._send(200, html.encode(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self._json(200, mon.state())
            if u.path == "/api/presets":
                return self._json(200, mon.presets())
            if u.path == "/api/budgets":
                return self._json(200, mon.budgets())
            if u.path == "/api/log":
                q = parse_qs(u.query)
                try:
                    n = int(q.get("tail", ["200"])[0])
                except ValueError:
                    n = 200
                return self._json(200, {"log": str(mon.log_path) if mon.log_path else None,
                                        "lines": mon.log_tail(n)})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            # Simple CSRF guard: browsers send Origin on cross-site POSTs.
            origin = self.headers.get("Origin")
            if origin and not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", origin):
                return self._json(403, {"error": "cross-origin request refused"})
            try:
                if u.path == "/api/start":
                    b = self._body()
                    return self._json(200, mon.start(str(b.get("preset", "")), b.get("options") or {}))
                if u.path == "/api/command":
                    b = self._body()
                    spec = resolve_launch(mon.cfg, str(b.get("preset", "")), b.get("options") or {})
                    return self._json(200, {"command": command_line(spec["argv"]), "env": spec["env"],
                                            "budgets": spec["budgets"]})
                if u.path == "/api/stop":
                    return self._json(200, mon.stop())
            except LaunchError as e:
                return self._json(400, {"ok": False, "error": str(e)})
            self._json(404, {"error": "not found"})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="misti launcher and monitor")
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    mon = Monitor(cfg)
    httpd = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(mon))
    httpd.daemon_threads = True
    print(f"misti: http://127.0.0.1:{a.port}/", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        print("misti: shutting down; stopping the server it started (if any)", flush=True)
        mon.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
