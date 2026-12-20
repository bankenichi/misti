# misti launcher and monitor

A small local launcher and live monitor for `llama-server` from this fork.
One Python file (standard library only) starts the server with a preset and
watches it; one self-contained HTML page (inline CSS and JS, works offline)
shows what it is doing.

> Written by an AI agent (Claude), at the project owner's request. The idea of
> the monitor (which numbers to show) follows the monitor of the MIT-licensed
> Basalt engine; no code was copied from it.

## Run

```
python -I tools/misti/misti.py --config <your-config.json> [--port 8090]
```

then open `http://127.0.0.1:8090/`. The launcher binds to 127.0.0.1 only.
`Ctrl+C` stops the launcher and the server it started.

The config holds machine-specific paths, so keep your copy **outside the
repository**. Start from [`misti.example.json`](misti.example.json):

| key | meaning |
|---|---|
| `server_dir` | folder with `llama-server` (also the child's working folder) |
| `server_exe` | optional list overriding the executable, e.g. `["python", "-I", "stub_server.py"]` |
| `path_prepend` | folders put in front of the child's `PATH` (CUDA runtime) |
| `log_dir` | each start writes `misti-<date>-<time>-<preset>.log` here |
| `vars` | values for `<NAME>` placeholders in the arguments (`<PACK>`, `<PROFILE>`, `<CVEC>`) |
| `base_args`, `env` | arguments and environment of every launch; `<RESERVE>` and `<PORT>` come from the form |
| `drafters` | extra arguments per drafter (DFlash2 from the pack, MTP, none) |
| `presets` | the presets; a new one needs no code change |
| `total_ctx`, `min_orchestrator_ctx` | 524,288 and 131,072 by default |

## Presets and the budget rule

* **Solo 512k**: one slot with the whole 524,288-token context (`-np 1`).
* **Multistream**: 4, 5 or 6 slots sharing one unified KV pool
  (`-np N -kvu -c 524288`). Slot 0 is the **orchestrator** and gets the lion's
  share; the others are subagents with 64k or 128k each:

  `orchestrator = 524,288 − (slots − 1) × subagent context`

  | slots | subagent 64k | subagent 128k |
  |---|---|---|
  | 4 | 327,680 | 131,072 |
  | 5 | 262,144 | not allowed (0) |
  | 6 | 196,608 | not allowed (−131,072) |

  Combinations that leave the orchestrator under 131,072 tokens are disabled.
  The server has one per-slot limit, `--kv-unified-per-slot`, which misti sets
  to the orchestrator's budget; the subagent budgets are **advisory**: a
  client harness reads them from `GET /api/budgets`, and the monitor colours a
  slot that goes over its budget.

## Endpoints

| method | path | |
|---|---|---|
| GET | `/` | the monitor page |
| GET | `/api/state` | process state (stopped / loading / ready / busy / stopping), preset, health, slots with speeds and budgets, totals, 2-minute decode sparkline, GPU memory, notes |
| GET | `/api/presets` | presets, choices, budget table, drafters, defaults |
| GET | `/api/budgets` | `{running, preset, total_ctx, slots: [{id, role, budget}]}` |
| GET | `/api/log?tail=N` | last N lines of the current server log |
| POST | `/api/command` | `{preset, options}` → the command and environment `/api/start` would use |
| POST | `/api/start` | `{preset, options: {slots, subagent_ctx, reserve_mib, drafter, port}}` |
| POST | `/api/stop` | stops the server this launcher started (Ctrl+Break / SIGTERM, then kill after `stop_timeout_s`) |

POSTs from another origin are refused.

## Where the numbers come from

* `/health`, `/props`, `/slots` and `/metrics` of the running server, polled once a second
  (misti adds `--metrics`). Per-slot prompt and decode tok/s are measured from
  successive `/slots` samples, so they have about one second of granularity.
* Average decode tok/s and draft acceptance come from the server's `/metrics` counters.
* GPU memory from `nvidia-smi` every 2 s; the reserve is drawn as a hatched band
  at the right end of the bar.
* The notes panel shows raw server log lines containing `draft acceptance`,
  `guard: the card`, `BROKE` or `error`.

## Tests (no GPU needed)

```
python -I tools/misti/tests/test_misti.py      # starts/stops both presets against tests/stub_server.py
python -I tools/misti/tests/check_page_js.py   # node --check on the page's script
```

`tests/stub_server.py` imitates `llama-server`'s `/health`, `/props`, `/slots`
and `/metrics` with the field names the fork's server uses.
