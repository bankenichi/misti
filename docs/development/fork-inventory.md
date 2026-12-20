# Fork functionality inventory

This is the reviewer-facing list of the fork's own features: where each one hooks into files that upstream also owns,
which backends run it, which tests would notice if it vanished, and how to see at run time that it is engaged. The hook
sites that matter most are also a machine-readable table, checked by a script and by CI (see "How to use").

Why it exists: the upstream merge `dce2c2b08` (2026-08-21) silently dropped the CUDA dispatch of the TQ3_1S / TQ4_1S weight
types from `ggml/src/ggml-cuda/ggml-cuda.cu`. The operations then ran on the CPU, results stayed correct, no test failed,
and the loss was found four months later. A hook that is lost this way is invisible to a build and to the existing tests.

## How to use

**What there is**

| Piece | What it is |
|---|---|
| `docs/development/fork-hooks.tsv` | One row per hook site: `feature_id`, `file`, `scope`, `regex`, `min_count`, `status`, `note`. |
| `docs/development/fork-orphans.tsv` | Fork-owned files that some other source file must reference (a file nobody includes or calls is dead code). |
| `scripts/check-fork-hooks.py` | Python standard library only. Reads the tables, cuts each row's scope out of the file, counts the regex matches (comments are removed first), prints one line per failure. Exit status 1 if a `required` row is below `min_count` or its file or scope is missing. |
| `.github/workflows/fork-hooks.yml` | Runs the script on every push and pull request, on a plain Linux runner, without a build. |
| this file | The explanation: what each feature is, where it hooks in, what notices a loss. |

**When to run it**

- Before an upstream merge is committed and again on the merged result: `python scripts/check-fork-hooks.py`. Every failure
  is a hook the merge dropped or moved: restore it, or, if the hook really moved, edit its row and say why in the commit.
- Whenever you change a file that has rows in the table.
- To check a commit without a checkout: `--ref <git ref>` (reads the files with `git show`). `--features a,b` restricts the
  run to feature ids, `--files <regex>` to files whose path matches, `-v` prints the rows that hold,
  `--known-loss-as-required` shows what a tree that restored the known losses would do. `--tsv <path>` uses another table.

**Adding a hook**: when you add code inside a file that upstream also owns, add a row in the same commit.

- `file`: path from the repository root.
- `scope`: `(file)` for the whole file; otherwise a function, struct, namespace or array initializer name, optionally
  followed by ` > case LABEL` to take only the statements of one `case` (`ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT`
  selects the type list of MUL_MAT and MUL_MAT_ID in the CUDA backend). Steps are separated by ` > `. A scope that is not
  found is an error for that row; the script never falls back to the whole file.
- `regex`: a Python regular expression counted in the scope. Prefer an identifier that proves the hook (a type name
  inside the right `case` list, a call to a fork function) over a name that occurs all over a large file. String literals
  count (an environment variable name inside `getenv("...")` matches), comments do not.
- `min_count`: the number of matches the hook needs, usually 1.
- `status`: `required` or `known-loss`. `note`: one line of context, free text without tabs.
- Check the new row on the working tree, and check that it does not already hold at the upstream merge base
  (`--ref 4f96610ea --features <id>`), otherwise it proves nothing about the fork.

**`known-loss`** marks a hook the fork once had and does not have today. The row stays in the table so the loss is
visible in every run: it is listed in the output, it does not fail the run, and if the hook comes back the output says
"restored: flip to required". Never delete a row to make the check pass: restore the hook, or mark the row `known-loss`
with a note (and an entry under "Known losses") when the loss is accepted.

**GPU check (maintainer, before merging to `main`)**: the script reads source text only. Whether CUDA still *accepts* an
operation is checked on a machine with a GPU: `test-backend-ops support -b CUDA0` on a CUDA build, compared with the
types and ops this inventory says CUDA runs; a `yes` that became `no` is a fallback to the CPU.

### What the check does not catch

- A hook that is present but wrong: a `case` label that returns `false`, a changed condition, a kernel that computes
  something else, a label guarded by an `#if` that is off in the build.
- Run-time engagement on a GPU: whether the optimized path is really taken. A row only proves that the dispatch text is
  there; use the "Engagement" lines of the entries (`GGML_SCHED_DEBUG=2`, `GGML_CUDA_OP_TIMING`, the log lines) for that.
- Anything with no row. Entries marked "Hook table rows: none" and every hook line of an entry that the table does not
  cover are only prose. A feature added without rows is not protected.
- Moves and renames: a hook that moved to another function fails its row until the table is updated. That is intended, but
  it means the table needs a person to look.
- Anything outside C-like sources, CMake, Python and shell text (a binary, a generated file, a changed build flag).

## Known losses

All of these are rows with status `known-loss`. Output is unaffected in each case: the work runs on the CPU or the
facility is simply not there. "Since" is the merge commit that dropped it.

| What is lost | Since | What it means for a user |
|---|---|---|
| CUDA dispatch of TQ3_1S / TQ4_1S weights: the `case` labels in `ggml_backend_cuda_device_supports_op` for MUL_MAT, MUL_MAT_ID and GET_ROWS, the call of the TQ mat-vec kernel, the load-time conversion to q8_0. The include of `mmvq-tq.cuh` is gone as well, so `mmvq-tq.cu` and `mmvq-tq.cuh` are dead code. HIP shares the file and is affected the same way *(inferred)*. | `dce2c2b08` | A model quantized to TQ3_1S or TQ4_1S runs its weight matrix products on the CPU even with a GPU present: correct results, much lower speed. Dequantization kernels in `convert.cu` still exist. |
| TQ3_1S / TQ4_1S weights on Metal (`N_R0_TQ*`, the rotation and matrix-multiply kernels) and on Vulkan (pipelines for dequantization, mat-vec, copy, set-rows; the shader files `dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp` remain, unwired) | `dce2c2b08` | CPU only on those backends. |
| TurboQuant KV types (TURBO2_0, TURBO3_0, TURBO4_0) on Metal (set-rows, flash attention dequantization, TurboFlash) and on Vulkan (pipelines; `dequant_turbo3_0.comp` remains, unwired). Only `GGML_OP_TURBO_WHT` survives on both. | `dce2c2b08` | A turbo KV cache needs CUDA or the CPU. The convergence ledger names four backends for TurboQuant KV but proves only CUDA. |
| `test-backend-ops` cases for TQ weights (`test_set_rows_tq4_1s` was dropped; the type lists never had TQ3_1S / TQ4_1S for MUL_MAT, MUL_MAT_ID, GET_ROWS) | `dce2c2b08` | No test can notice the first row above. |
| `gguf-py` constants for TQ3_1S, TQ4_1S, TURBO2_0 / 3_0 / 4_0 and PQ2_0M | `dce2c2b08` | The Python tools cannot name these types. (PQ2_0, PTQ1_0, PQ1_0 and S1_32 are present.) |
| The `ASM_MASM` branch of `project("ggml" ...)` and the `CMP0194` policy block in `ggml/CMakeLists.txt` | `dce2c2b08` | `AGENTS.md` says they are kept; they are not. A Visual Studio generator build with MSVC may warn or fail (not verified; CI uses Ninja). |

Not losses, so not rows: the Metal GDN raw-gate and rows variants were dropped on purpose and `supports_op` refuses them
(`docs/development/upstream-convergence-2026-12.md`); the L8V verify kernel is documented as unreachable; the group-32
rotation data and `turbo-matrices.h` are abandoned experiments (listed as known orphans).

## Verification of this version

On `origin/main` (`51e8c951b`): `python scripts/check-fork-hooks.py` exits 0 and ends with

```
fork-hooks summary: 415 rows checked on working tree: 400 required ok, 0 FAIL, 15 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 5 known
```

Would the check have caught the August loss? With the TQ CUDA rows treated as required (`--known-loss-as-required`), restricted to
the rows of `tq-weights` in `ggml-cuda.cu` (the rows of other files describe things that did not exist in the same form then):

```
$ python scripts/check-fork-hooks.py --ref 'dce2c2b08^1' --features tq-weights --files 'ggml-cuda/ggml-cuda\.cu|mmvq-tq' --known-loss-as-required
fork-hooks: checking dce2c2b08^1, table fork-hooks.tsv
fork-hooks summary: 5 rows checked on dce2c2b08^1: 5 required ok, 0 FAIL, 0 known-loss still lost, 0 known-loss restored; orphan files: 0 warnings, 0 known
(exit status 0)

$ python scripts/check-fork-hooks.py --ref dce2c2b08 --features tq-weights --files 'ggml-cuda/ggml-cuda\.cu|mmvq-tq' --known-loss-as-required
fork-hooks: checking dce2c2b08, table fork-hooks.tsv
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT] /case GGML_TYPE_TQ3_1S:/ found 0, expected >= 1
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_backend_cuda_device_supports_op > case GGML_OP_MUL_MAT] /case GGML_TYPE_TQ4_1S:/ found 0, expected >= 1
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_backend_cuda_device_supports_op > case GGML_OP_GET_ROWS] /case GGML_TYPE_TQ[34]_1S:/ found 0, expected >= 2
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu [ggml_cuda_mul_mat] /\bggml_cuda_mul_mat_tq\b/ found 0, expected >= 1
FAIL tq-weights ggml/src/ggml-cuda/ggml-cuda.cu /mmvq-tq\.cuh/ found 0, expected >= 1
WARN-ORPHAN tq-weights ggml/src/ggml-cuda/mmvq-tq.cu, ggml/src/ggml-cuda/mmvq-tq.cuh: no source file matches /mmvq-tq/ -- the include and the calls were lost at dce2c2b08; both files are dead code
fork-hooks summary: 5 rows checked on dce2c2b08: 0 required ok, 5 FAIL, 0 known-loss still lost, 0 known-loss restored; orphan files: 1 warnings, 0 known
(exit status 1)
```

Run over the whole `tq-weights` feature instead, `dce2c2b08^1` holds except two rows for `gguf_normalize_legacy_private_type`, a
function that did not exist yet; at `dce2c2b08` the merge also dropped the CPU type traits and dot products of the TQ types
(restored later by the convergence work), so those rows fail there as well.

The same run on Linux in CI (`.github/workflows/fork-hooks.yml`) gives the same counts as the local run on Windows.

## Reading an entry

1. Before an upstream merge, and again before merging to `main`, check every hook line below whose file the merge changed:
   the proving identifier must still appear in the named function or switch. A merge conflict resolved in favour of upstream
   is the usual way a hook disappears. The hook table does this for the lines it covers (each entry says how many rows).
2. A feature whose hook sites moved is not lost, but this document and the table must be updated in the same change.
3. "Notices GPU fallback?" says whether an existing test would fail if the CUDA path silently fell back to the CPU.
   Today the answer is "no" for almost every feature: `test-backend-ops` counts an unsupported op as not supported, not as
   failed, CI has no GPU, and the fork's CUDA tests print a skip when no device is present.
4. "Engagement" is the cheapest way to see, in a real run, that the optimized path is used.

General engagement tools: `GGML_SCHED_DEBUG=2` (upstream; prints the scheduler splits and which backend each node was
assigned to), `GGML_CUDA_OP_TIMING` (fork; per-op CUDA timing report), `test-backend-ops support -b <backend>` (yes/no per
op/type case, no allocation), the load-time log of the model loader, and the `llama_moe_cache:` / `kv tail` log lines
listed in the entries.

Basis: `main` compared with the upstream merge base (`4f96610ea`): 824 files changed, 419 of them fork-owned (files that
do not exist upstream). Derived from that diff, the fork-owned file list, the docs under `docs/` and commit subjects. Hook
sites were collected with a regex scan of upstream-owned files and then read by hand. Statements marked *(inferred)* come
from reading code or identifier counts, not from a doc or a run. Statements marked *(not determined)* could not be
established from the repository alone. Features that exist only on the `feat/basalt-port` branch are in section J; their rows
are in that branch's table and reach `main` with it.

Areas: A. Quantization types and KV types · B. MoE, memory and streaming · C. KV extras and recurrent (GDN) kernels ·
D. Speculative decoding, draft heads, models · E. Server and CLI features · F. CUDA-only knobs · G. CPU · H. Other
backends · I. Loader · J. Branch-only features (`feat/basalt-port`) · K. Build.

---

## A. Quantization types and KV types

Type ids (`ggml/include/ggml.h`): PQ2_0 = 142, PTQ1_0 = 143, PQ1_0 = 144, PQ2_0M = 145 (Prism); TURBO2_0/3_0/4_0 = 240–242
(KV cache only); TQ3_1S = 243, TQ4_1S = 244 (weights); S1_32 = 245; `GGML_TYPE_COUNT` = 246. File types: `MOSTLY_PQ2_0` 128,
`MOSTLY_PTQ1_0` 129, `MOSTLY_PQ1_0` 130 (in `include/llama.h`; `LLAMA_FTYPE_MOSTLY_TQ3_1S` = 240 and TQ4_1S next to it).
Legacy raw ids 45 and 46 normalize to 243 and 244; raw 43 is upstream F8_E4M3; raw 44 is rejected; raw 42 is the upstream
group-64 Q2_0 and group-128 is detected by tensor span (`gguf_normalize_legacy_private_type`,
`gguf_normalize_legacy_q2_0_type42` in `ggml/src/gguf.cpp`).

### turbo-kv-types — TurboQuant KV cache types (TURBO2_0, TURBO3_0, TURBO4_0)
- Hook table rows: 37 required, 3 known-loss.
- Surface: `--cache-type-k` / `--cache-type-v` with the turbo types (registered in the KV type list and `common_parse_kv_cache_type` in `common/arg.cpp`; the exact spellings were not checked for this draft); types above; env `TURBO_LAYER_ADAPTIVE`, `TURBO_WHT`.
- Fork-owned files: `ggml/src/ggml-turbo-quant.c`, `ggml/src/ggml-cuda/turbo-quant.cuh`, `turbo-wht.cu/.cuh`, `src/turbo-rotation-data.h`; test `tests/test-turbo-quant.c`, `tests/test-turbo4-codebook.cpp`.
- Hook sites: `ggml/src/ggml.c` type traits (`[GGML_TYPE_TURBO3_0]`) · `ggml/src/ggml-cpu/ggml-cpu.c` CPU traits (`[GGML_TYPE_TURBO3_0]`, `ggml_vec_dot_dequant_f32`) · `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_backend_cuda_device_supports_op` `case GGML_OP_SET_ROWS` (TURBO2/3/4) · `ggml/src/ggml-cuda/set-rows.cu` · `ggml/src/ggml-cuda/convert.cu` `ggml_get_to_fp16_cuda` · `ggml/src/ggml-cuda/fattn.cu` `ggml_cuda_fattn_kv_type_supported` and `FATTN_VEC_CASES_ALL_D_ALWAYS(TURBO3_0, TURBO3_0)` (and the TURBO2, Q8_0 and F16 pairs) · `ggml/src/ggml-cuda/fattn-vec*` instances · `src/llama-kv-cache.cpp` `llama_kv_type_is_turbo`, `TURBO_LAYER_ADAPTIVE` · `src/llama-graph.cpp` `llm_graph_context::build_attn_mha` · `common/arg.cpp` `GGML_TYPE_TURBO3_0` in the KV type list.
- Backends: CPU, CUDA (and HIP through the shared CUDA sources) *(inferred for HIP)*. **Not Metal, not Vulkan** (see the convergence ledger row "TurboQuant KV", which lists Metal and Vulkan but only proves CUDA; the code has no turbo type in the Metal or Vulkan KV paths. Only `GGML_OP_TURBO_WHT` exists there).
- Tests: `test-backend-ops` `test_set_rows` TURBO2/3/4 cases; `test-turbo-quant`; `test-turbo4-codebook`; `test-fa-tail`, `test-kv-tail`. Notices GPU fallback? No.
- Engagement: `GGML_SCHED_DEBUG=2` shows `SET_ROWS` / `FLASH_ATTN_EXT` on the CUDA backend; KV buffer size line in the cache init log.
- Doc: `docs/development/bonsai-dspark-turboquant.md`, `docs/development/upstream-convergence-ledger.md`.

### turbo-wht-op — `GGML_OP_TURBO_WHT` (Walsh-Hadamard rotation op for turbo KV)
- Hook table rows: 16 required.
- Surface: op `GGML_OP_TURBO_WHT` (appended last in the op enum), API `ggml_turbo_wht`, env `TURBO_WHT`.
- Fork-owned files: `ggml/src/ggml-cuda/turbo-wht.cu/.cuh`, `ggml/src/ggml-metal/turbo-wht.h`, `ggml/src/ggml-vulkan/vulkan-shaders/turbo_wht.comp`.
- Hook sites: `ggml/include/ggml.h` · `ggml/src/ggml.c` (`ggml_turbo_wht`) · `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_turbo_wht`) · `ggml/src/ggml-cpu/ggml-cpu.c` · `ggml/src/ggml-cuda/ggml-cuda.cu` `ggml_cuda_compute_forward` and `supports_op` (`GGML_OP_TURBO_WHT`) · `ggml/src/ggml-metal/ggml-metal-device.m` (`case GGML_OP_TURBO_WHT`), `ggml-metal-ops.cpp` (`ggml_metal_op_turbo_wht`), `kernels/misc.metal` (`kernel_turbo_wht`) · `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`pipeline_turbo_wht`, `ggml_vk_turbo_wht`).
- Backends: CPU, CUDA, Metal, Vulkan.
- Tests: `test-backend-ops` `test_turbo_wht` (several group sizes). Notices GPU fallback? Only when run with `-b CUDA0` etc. and compared with the support matrix; not in CI.
- Doc: `docs/development/upstream-convergence-ledger.md`.

### turbo-innerq — InnerQ channel calibration for turbo KV
- Hook table rows: 6 required.
- Surface: env `TURBO_INNERQ`; CUDA tables `d_innerq_*`.
- Fork-owned files: `ggml/src/ggml-cuda/turbo-innerq.cu/.cuh`.
- Hook sites: `ggml/src/ggml-cuda/set-rows.cu` (`turbo_innerq_check_finalize`, `d_innerq_calibrating`, `d_innerq_active`).
- Backends: CUDA. (The pre-2026-08 `innerq_scale` / `turbo_group` code in `src/llama-graph.cpp` is gone; whether CPU applies the InnerQ scale is *(not determined)*.)
- Tests: none found that cover InnerQ. Notices GPU fallback? No.
- Doc: `docs/development/bonsai-dspark-turboquant.md`.

### pq2-0m-kv — PQ2_0M (Prism 2-bit with metadata) used as a KV type
- Hook table rows: 13 required, 1 known-loss.
- Surface: `--cache-type-k/-v pq2_0m`, type id 145.
- Hook sites: `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_vec_dot_pq2_0m_q8_0` in `quants.c`), `ggml/src/ggml-cuda/set-rows.cu` (`quantize_f32_pq2_0m_block` in `cpy-utils.cuh`), `ggml/src/ggml-cuda/fattn-common.cuh` (`vec_dot_fattn_vec_KQ_pq2_0m`, `dequantize_V_pq2_0m`), FA vec instances, `ggml/src/ggml-cuda/ggml-cuda.cu` `supports_op` `SET_ROWS` (`ne[0] % 64` / `% 128` and F32 source), `ggml/src/ggml-metal/ggml-metal-device.m`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (FA, copy), `common/arg.cpp` (`GGML_TYPE_PQ2_0M`).
- Backends: CPU, CUDA, Metal, Vulkan.
- Tests: `test-backend-ops` type lists include PQ2_0M. Notices GPU fallback? No.
- Doc: `docs/development/upstream-prism-convergence.md`.

### tq-weights — TQ3_1S / TQ4_1S weight types (WHT-rotated 4.0 / 5.0 bpw)
- Hook table rows: 15 required, 9 known-loss.
- Surface: `llama-quantize TQ3_1S|TQ4_1S` (`tools/quantize/quantize.cpp`), types 243/244, env (historical, now unused on `main`) `GGML_TQ_NATIVE`, `GGML_TQ_CONVERT_Q8`.
- Fork-owned files: `ggml/src/ggml-cuda/mmvq-tq.cu`, `mmvq-tq.cuh` (**not referenced by anything on `main`**), `ggml/src/ggml-vulkan/vulkan-shaders/dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp` (**not wired**).
- Hook sites present: `ggml/src/ggml.c` (`[GGML_TYPE_TQ3_1S]` traits) · `ggml/src/ggml-cpu/ggml-cpu.c` (`[GGML_TYPE_TQ3_1S]`, `ggml_vec_dot_tq3_1s_q8_0`, `ggml_vec_dot_tq4_1s_q8_0`) · `ggml/src/ggml-quants.c` (`ggml_validate_row_data`) · `ggml/src/ggml-cuda/convert.cu` (`k_dequantize_tq4_1s_warp`, dequant only) · `ggml/src/gguf.cpp` (`gguf_normalize_legacy_private_type`) · `src/llama-model-loader.cpp` · `src/llama-quant.cpp` (`llama_ftype_get_default_type`) · `tools/quantize/quantize.cpp`.
- **Hook sites missing (known gap)**: `ggml/src/ggml-cuda/ggml-cuda.cu` has no `GGML_TYPE_TQ3_1S` / `TQ4_1S` in the `MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS` branches of `ggml_backend_cuda_device_supports_op`, no `ggml_cuda_mul_mat_tq` call and no include of `mmvq-tq.cuh`. The CUDA dispatch was dropped by the August 2026 upstream merge. Also missing: Metal and Vulkan kernels, the `gguf-py` TQ constants and any `test-backend-ops` case.
- Backends: **CPU only** (correct, slower). CUDA, Metal, Vulkan fall back to the CPU through `supports_op` returning false.
- Tests: `test-gguf`, `test-quantize-fns` (CPU round trip). No `test-backend-ops` case. Notices GPU fallback? No.
- Engagement: `GGML_SCHED_DEBUG=2`: `MUL_MAT` of a TQ weight shows on the CPU backend; `test-backend-ops support -b CUDA0` would show "no" once TQ cases are added to the type list.
- Doc: `docs/development/upstream-convergence-ledger.md` (row "TQ3/TQ4 weights"), `docs/development/pre-convergence-baseline-2026-08-21.md`.

### pq2-0 — Prism PQ2_0 (2.13 bpw, group 128)
- Hook table rows: 39 required.
- Surface: `llama-quantize PQ2_0`, type 142, ftype 128; env `GGML_CUDA_PQ2_J128`, `GGML_CUDA_PQ2_MC_MIN`, `GGML_CUDA_PQ2_SPLITK`, `PQ2_SGEMM`; macro `GGML_CUDA_Q8_1_PQ2` (compile-time); Metal `GGML_METAL_PQ2_*`; SYCL `GGML_SYCL_*` XMX knobs.
- Fork-owned files: `ggml/src/ggml-cuda/mmvq-pq2_0.cuh`, `mmq-pq2-j128.cuh`, `ggml/src/ggml-sycl/pq2_xmx.cpp/.hpp`, `ggml/src/ggml-vulkan/vulkan-shaders/dequant_pq2_0.comp`, `dequant_pq2_0m.comp`; test `tests/test-pq2-row-shapes.cpp`.
- Hook sites: `ggml/src/ggml.c`, `ggml/src/ggml-common.h` (`block_pq2_0`), `ggml/src/ggml-quants.c`, `ggml/src/ggml-cpu/quants.c`, `arch/x86/quants.c`, `arch/x86/repack.cpp` (`ggml_gemv_pq2_0_4x8_q8_0`, `ggml_gemm_pq2_0_4x8_q8_0`), `arch/arm/*`, `llamafile/sgemm.cpp` (`pq2k_sg_dpbusd`, `PQ2_SGEMM`), `ggml/src/ggml-cuda/convert.cu`, `getrows.cu`, `mmq.cu` (`ggml_cuda_mul_mat_q_switch_type`), `mmq.cuh`, `mmq-config-*.cuh` (all arch configs), `mmq-load-tiles.cuh` (`ggml_cuda_mmq_load_tiles_pq2_0`), `mmvq.cu`, `vecdotq.cuh` (`vec_dot_pq2_0_q8_1`), `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_pq2_0_ordered`, `supports_op` MUL_MAT / MUL_MAT_ID / GET_ROWS), `ggml/src/ggml-metal/ggml-metal-device.m`, `ggml-metal-ops.cpp`, `kernels/mul_mv.metal`, `mul_mm.metal`, `ggml/src/ggml-sycl/*` (`mmvq.cpp`, `ggml-sycl.cpp`), `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `src/llama-quant.cpp`, `src/llama-model-loader.cpp`.
- Backends: CPU, CUDA, Metal, SYCL, Vulkan.
- Tests: `test-backend-ops` (type lists include PQ2_0), `test-pq2-row-shapes`, `test-quantize-fns`. Notices GPU fallback? No.
- Engagement: `GGML_CUDA_OP_TIMING` shows `mul_mat_vec_pq2_0` / `mul_mat_q` kernels *(inferred from op names)*; `test-backend-ops support -b CUDA0`.
- Doc: `docs/development/upstream-prism-convergence.md`, `docs/development/ternary-performance-tuning.md`.

### ptq1-0-pq1-0 — Prism ternary PTQ1_0 (1.75 bpw) and PQ1_0
- Hook table rows: 34 required.
- Surface: `llama-quantize PTQ1_0`; types 143/144, ftypes 129/130; env `GGML_CUDA_PTQ1_J128`, `GGML_CUDA_PTQ1_KS`, `GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH`, `GGML_METAL_PTQ1_*`, `GGML_SYCL_PTQ1_*` (many).
- Fork-owned files: `ggml/src/ggml-cuda/mmvq-ptq1_0.cuh`, `ggml/src/ggml-sycl/ptq1-t2.cpp/.hpp`, `ternsycl/*`, `w8a8.cpp/.hpp`, `xe2-dpas.hpp`, `ggml/src/ggml-vulkan/vulkan-shaders/ptq1_0.glsl`, `dequant_ptq1_0.comp`, `mul_mat_vec_ptq1_0.comp`, `mul_mat_vecq_ptq1_0.comp`; tests `tests/test-ptq1_0-element-map.cpp`, `test-ptq1_0-cuda-dot.cpp`.
- Hook sites: `ggml/src/ggml.c`, `ggml-common.h`, `ggml-quants.c`, `ggml-cpu/quants.c`, `arch/*/quants.c`, `ggml/src/ggml-cuda/common.cuh` (`ptq1_0_trit`), `convert.cu` (`dequantize_block_ptq1_0`), `getrows.cu`, `mmq.cu` (`ggml_cuda_should_use_mmq`), `mmq.cuh`, `mmq-load-tiles.cuh`, `mmvq.cu`, `vecdotq.cuh` (`vec_dot_ptq1_0_q8_1`), `ggml-cuda.cu` (`supports_op` MUL_MAT_ID and GET_ROWS), Metal (`ggml-metal-device.cpp` `ggml_metal_ptq1_multicol_enabled`, `ggml-metal-ops.cpp`), SYCL (`ggml-sycl.cpp` `ggml_sycl_try_ptq1_multi`, `reorder_qw_ptq1_0`), Vulkan (`ggml-vulkan.cpp`), `src/llama-quant.cpp`, `src/llama-model-loader.cpp`.
- Backends: CPU, CUDA, Metal, SYCL, Vulkan (PQ1_0: CPU, CUDA, Metal, Vulkan, a few SYCL files).
- Tests: `test-backend-ops` type lists, `test-ptq1_0-element-map`, `test-ptq1_0-cuda-dot`. Notices GPU fallback? No (and `test-ptq1_0-cuda-dot` is skipped without a device).
- Doc: `docs/development/upstream-prism-convergence.md`.

### s1-32 — S1_32 binary-factor type (sign bits with scale; carrier for factored experts)
- Hook table rows: 18 required.
- Surface: type 245, env `GGML_S1_32_DOT` (CPU kernel mode), `GGML_CUDA_S1_32_MMQ`, `GGML_CUDA_S1_32_STREAM_K`.
- Hook sites: `ggml/src/ggml.c` (`[GGML_TYPE_S1_32]`) · `ggml-cpu/ggml-cpu.c` (`ggml_backend_cpu_set_s1_32_dot_mode`, traits) · `ggml-cpu/quants.c`, `arch/x86/quants.c` (`ggml_vec_dot_s1_32_q8_0`, `_f32`) · `ggml-quants.c` (`quantize_s1_32`) · `ggml/src/ggml-cuda/mmq.cu` (`GGML_CUDA_S1_32_MMQ`), `mmq.cuh`, `mmq-config-ampere.cuh`, `mmq-load-tiles.cuh` (`ggml_cuda_mmq_load_tiles_s1_32`), `mmvq.cu`, `getrows.cu`, `convert.cu`, `vecdotq.cuh`, `ggml-cuda.cu` (`supports_op`; the env `GGML_CUDA_S1_32_MMQ` is read in `mmq.cu`, `ggml-cuda.cu` only names it in a comment) · Metal `supports_op` (`ggml-metal-device.m`), SYCL and Vulkan `supports_op` · `src/llama-model.cpp` (`check_factor_bank_types`) · `src/llama-quant.cpp` (`tensor_allows_quantization`: skipped by the quantizer).
- Backends: CPU, CUDA, SYCL and Vulkan are listed in `supports_op`, Metal `supports_op` mentions the type *(whether those backends have a real kernel rather than a CPU fallback is not determined)*.
- Tests: `test-s1-32`, `test-factored-experts`, `test-packed-experts`, `test-backend-ops` (many `mul_mat`, `mul_mat_id`, `get_rows` cases for S1_32). Notices GPU fallback? Only with a GPU run of `test-backend-ops` compared with a support snapshot.
- Doc: `docs/development/packed-factor-experts.md`.

### factored-experts — packed / factored expert tensors (U and V banks plus scales)
- Hook table rows: 12 required.
- Surface: GGUF tensors `LLM_TENSOR_FFN_{DOWN,GATE_UP}_EXPS_{U,V}` and their `_SCALE` tensors (`src/llama-arch.cpp` / `.h`); `TENSOR_NO_SCALE`; per-model loaders.
- Fork-owned files: `src/llama-factored.h`; tests `tests/test-factored-experts.cpp`, `test-factored-model.cpp`, `test-packed-experts.cpp`.
- Hook sites: `src/llama-arch.cpp` / `.h` (tensor ids and names) · `src/llama-model.cpp` (`llama_model_base::create_tensor_factored_exps`, `create_tensor_factored_ffn`) · `src/llama-model-loader.cpp` / `.h` (`TENSOR_NO_SCALE`, `lazy_read::add_streamed`) · models that call the loaders: `src/models/granite-moe.cpp`, `olmoe.cpp`, `qwen35.cpp`, `qwen35moe.cpp`, `qwen4exp.cpp` (`create_tensor_factored_exps` / `create_tensor_factored_ffn`; `build_factored_ffn` in `qwen35.cpp`).
- Backends: backend-independent graph code; the S1_32 kernels above supply the math.
- Tests: as above. `test-factored-experts` prints "not supported, skipped" for any node a backend refuses and continues. Notices GPU fallback? No (it reports a skip).
- Doc: `docs/development/packed-factor-experts.md`.

### fwht-prism — fused FWHT activation rotation for Prism types
- Hook table rows: 11 required.
- Surface: env `GGML_CUDA_FWHT_FUSION`, `GGML_CUDA_FWHT_FUSION_PQ2`, `GGML_CUDA_FWHT_MMQ`, `GGML_CUDA_FWHT_MMQ_GLU`, `GGML_CUDA_FWHT_NT`, `GGML_CUDA_FWHT_LEGACY`, `GGML_CUDA_NORM_FWHT_FUSION`, `GGML_CUDA_NORM_FWHT_Q8`.
- Fork-owned files: none dedicated (code lives in upstream-named files).
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_fwht_q8`, `ggml_cuda_try_glu_fwht_mmq`, `ggml_cuda_hadamard_feeds_ptq1`, `ggml_cuda_fwht_q8_find_uses`) · `fusion.cuh` · `fwht.cu` / `fwht.cuh` (`ggml_cuda_op_fwht_signed`) · `ggml-cuda.cu` `ggml_cuda_graph_evaluate_and_capture` (calls `ggml_cuda_try_fwht_q8`, `ggml_cuda_try_glu_fwht_mmq`) · `mmq.cu`, `mmvq.cu`, `quantize.cu` (`fwht_quantize_q8_1`), `norm.cu` (`ggml_cuda_op_add_rms_norm_fwht_fused`) · `src/llama-context.cpp` (`llama_verify_hadamard_graph`).
- Backends: CUDA.
- Tests: `tests/test-prism-hadamard-skip.cpp`. Notices GPU fallback? No.
- Doc: `docs/development/hadamard-tied-output.md`; the env knobs have no doc on `main` *(not documented)*.

### mmq-iq1-m — IQ1_M MMQ path
- Hook table rows: 4 required.
- Hook sites: `ggml/src/ggml-cuda/mmq.cu` (`ggml_cuda_mul_mat_q_switch_type`), `mmq.cuh` (`VDR_IQ1_M_Q8_1_MMQ`), `mmq-load-tiles.cuh` (`ggml_cuda_mmq_load_tiles_iq1_m`), `mmq-config-ampere.cuh`, `vecdotq.cuh`, and `ggml/src/ggml-cuda/template-instances/mmq-instance-iq1_m.cu`.
- Backends: CUDA. Tests: `test-backend-ops` MUL_MAT with IQ1_M (upstream type lists). Notices GPU fallback? No. Doc: `docs/development/upstream-prism-convergence.md` *(inferred: the feature came with the Prism lineage)*.

### hopper-q1 — Q1 mat-mul on Hopper
- Hook table rows: 2 required.
- Surface: env `GGML_HOPPER_Q1_DISABLE`.
- Fork-owned files: `ggml/src/ggml-cuda/mmq-hopper-q1.cu`.
- Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_mul_mat_q1_hopper` in `ggml_cuda_mul_mat`, `ggml_cuda_mul_mat_cublas`).
- Backends: CUDA (Hopper only *(inferred from the name)*). Tests: none found. Notices GPU fallback? No. Doc: not documented.

### ggml-type-gguf-normalize — GGUF type id normalization and the type count
- Hook table rows: 5 required.
- Hook sites: `ggml/src/gguf.cpp` (`gguf_normalize_legacy_private_type`, `gguf_normalize_legacy_q2_0_type42`, `gguf_init_from_reader`) · `ggml/src/ggml.c` (`GGML_TYPE_COUNT` guards) · `ggml/src/ggml-quants.c` (`ggml_validate_row_data`) · `ggml/src/ggml-rpc/ggml-rpc.cpp` (`rpc_server::deserialize_tensor`, `GGML_TYPE_COUNT`) · `tools/quantize/quantize.cpp` (`parse_ggml_type`) · `src/llama-quant.cpp` · `tools/llama-bench/llama-bench.cpp`.
- `gguf-py/gguf/constants.py` carries PQ2_0 (142), PTQ1_0 (143), PQ1_0 (144) and S1_32 (245) and their file types. It has **no** TQ3_1S, TQ4_1S, TURBO or PQ2_0M constant (known loss, see "Known losses").
- Tests: `test-gguf` (TQ3_1S mentions), `test-quantize-fns`. Notices GPU fallback? n/a. Doc: `AGENTS.md` (type id policy).

---

## B. MoE, memory and streaming

### moe-cache — GPU expert cache for host-resident MoE experts (upstream base, fork extensions)
- Hook table rows: 14 required.
- The cache itself (`src/llama-moe-cache.cpp` / `.h`, `docs/moe-cache.md`, `--moe-cache-mib`, `--moe-cache-cpu-share`) exists upstream; the fork extends it (profiles, hosted op, prefill streaming, Basalt calls). Identifier counts, merge base → `main`: `moe_cache_size` 21 → 23, `moe_cache_cpu_share` 9 → 9, `moe_cache_profile` 0 → 8, `llama_moe_profile` 0 → 31, `moe_host_op` 0 → 10, `moe_stream` 0 → 10, `ggml_moe_host` 0 → 20.
- Surface: `--moe-cache-mib`, `--moe-cache-cpu-share` (upstream), `--moe-cache-profile`, `--moe-cache-profile-save` (fork); env `LLAMA_ARG_MOE_CACHE_PROFILE`, `LLAMA_ARG_MOE_CACHE_PROFILE_SAVE`; `GGML_SCHED_PREFETCH_EXPERTS`.
- Fork-owned files: `common/expert-profile.cpp` / `.h`, `src/llama-moe-profile.cpp` / `.h`, `src/llama-moe-host.cpp` / `.h`. (`src/llama-moe-cache.cpp` is upstream-owned and carries fork code, so it is a hook file.)
- Hook sites: `common/arg.cpp` (`moe_cache_size`) · `common/common.cpp` · `common/common.h` · `common/speculative.cpp` (`common_base_params_to_speculative`) · `include/llama.h` (`moe_cache_size`, `moe_cache_cpu_share`, `moe_cache_profile`) · `src/llama-context.cpp` (`llama_context::llama_context`, `sched_copy_experts`, `graph_compute`, 32 mentions) · `src/llama-context.h` · `src/llama-cparams.h` · `src/llama-graph.cpp` (`llm_graph_context::build_moe_ffn`, `build_lora_mm_id`) · `src/llama-graph.h`.
- Backends: any GPU backend that can host the cache; the scheduler path is generic *(inferred)*; CUDA is the exercised one.
- Tests: `tests/test-moe-profile.cpp`, `tests/test-expert-profile.cpp`. Notices GPU fallback? No.
- Engagement: log lines `llama_moe_cache: <tag>: hits = …, misses = …, hit rate = …` (printed at context teardown), `llama_moe_cache: warm-up …`, `llama_moe_cache: direct I/O …`.
- Doc: `docs/moe-cache.md`.

### moe-host-op — `GGML_OP_MOE_HOST` (hosted MoE op: publish / gather experts)
- Hook table rows: 20 required (5 of them added with `feat/basalt-port`: `moe_host_op` in `include/llama.h` and `common/common.h`, the CPU pool's `basalt::platform::lock_resident`, and the adaptive tier's `LLAMA_MOE_CACHE_ADAPT` and `tier_window` in `src/llama-moe-cache.cpp`).
- Basalt's adaptive tier (Basalt port round K3, D1a; on by default when the hosted MoE runs on one cache, `LLAMA_MOE_CACHE_ADAPT=0` keeps the LRU's admission of every miss): each expert's routed entries are counted, and a round swaps the most-routed missed experts for the least-routed resident ones (Basalt's `SwapRanker`, `src/llama-moe-tier.cpp`), at most Basalt's cap for the probed host link a round, the counts decaying by 0.85 a round; the admitter copies the swaps. Engagement: stderr line `llama_moe_cache: adaptive tier: at most N swaps a round (X GB/s link)`; with `LLAMA_MOE_CACHE_STATS=N` also `moe-cache-stats: adaptive tier: ...` every N hosted graphs.
- Surface: `--moe-host-op`, env `LLAMA_ARG_MOE_HOST_OP`; API `ggml_moe_host_publish`, `ggml_moe_host_gather`, `struct ggml_moe_host`.
- Fork-owned files: `ggml/src/ggml-cuda/moe-host.cu` / `.cuh`, `src/llama-moe-host.cpp` / `.h`.
- Hook sites: `ggml/include/ggml.h` (`ggml_moe_host_*`) · `ggml/src/ggml.c` (`ggml_moe_host_stream_impl`) · `ggml/src/ggml-impl.h` (`ggml_get_moe_host_params`) · `ggml/src/ggml-cpu/ggml-cpu.c` (`GGML_OP_MOE_HOST` in `ggml_compute_forward` and `ggml_get_n_tasks`) · `ggml/src/ggml-cpu/ggml-cpu.cpp` `ggml_backend_cpu_device_supports_op` (`GGML_OP_MOE_HOST`: CPU refuses it) · `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_compute_forward`, `ggml_backend_cuda_device_supports_op`, `ggml_cuda_graph_check_compability`) · `src/llama-moe-cache.cpp` (`build_lookup`, `build_experts`) · `common/arg.cpp`, `common/common.cpp`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-cparams.h`.
- Backends: CUDA (CPU explicitly does not support it).
- Tests: `tests/test-moe-host.cpp` (asserts the CPU refuses the ops and that the device supports them when one exists; **it is the only existing test that would notice a lost CUDA `supports_op` branch, and only on a GPU**).
- Engagement: log `llama_moe_cache: hosted MoE admissions: N batches, … on a second stream`.
- Doc: `docs/moe-cache.md`, `docs/development/basalt-port.md`.

### moe-stream — prefill streaming of experts on a second stream
- Hook table rows: 21 required (11 added with `feat/basalt-port`: `get_stream_scales` in `llm_graph_context::build_lora_mm_id` and `src/llama-moe-cache.h`, `kStreamAllMinDefault` in `src/llama-moe-cache.cpp`, `moe_stream` in `include/llama.h`; design d: `test-moe-cache-loan` in `tests/CMakeLists.txt`, `LLAMA_MOE_CACHE_LOAN_REFILL` in `src/llama-moe-cache.cpp`, `serve/loan_moves.cpp` in `src/basalt/CMakeLists.txt`; prefill row 4a: `LLAMA_MOE_STREAM_INPLACE` and `init_stream_inplace` in `src/llama-moe-cache.cpp`, `basalt_slot_map_of` and `gu.blobs` in `ggml/src/ggml-cuda/basalt-experts.cu`), 2 orphan rows (`src/llama-moe-cache-lru.h`, Basalt's `loan_moves.hpp`).
- Opt-in `LLAMA_MOE_CACHE_LOAN_REFILL=1` (Basalt port design d, not yet measured): before the ring's lend, the experts their layers used lately trade places out of the lent slots (Basalt's `plan_routed_trades`, their bytes moved slot to slot), and after the prompt the lent slots are refilled with the experts the lend took (Basalt's order and batches of a loan's return, through the hosted MoE's admitter when it runs). The residency table lives in `src/llama-moe-cache-lru.h`. Tests: `tests/test-moe-cache-loan.cpp` (CPU). Engagement: log `llama_moe_cache: loans: N experts traded out of the lent slots, M refilled after`.
- In place (Basalt port prefill row 4a, on by default): the ring uploads only the uncached experts; each ring entry carries a slot map on the cache device (an expert's cache slot, or its ring slot), and the layer's products read the whole banks through `get_rows(slot map, selected)` instead of copying the cached experts into the ring. `LLAMA_MOE_STREAM_INPLACE=0` keeps the copies. The Basalt glue (`a4x2prompt`) runs on the bank through a per-expert pointer table; ggml-cuda's own path takes the slots as ids. Engagement: log `llama_moe_cache: prefill streaming in place`.
- Surface: `--moe-stream`, env `LLAMA_ARG_MOE_STREAM`; `GGML_MOE_HOST_STREAM_RECORD/WAIT/RECORDED`; ggml API `ggml_moe_host_stream_wait`, `ggml_moe_host_stream_done`.
- Hook sites: `ggml/include/ggml.h` (`GGML_MOE_HOST_STREAM_*`) · `ggml/src/ggml.c` · `ggml/src/ggml-impl.h` · `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_graph_check_compability`: `GGML_MOE_HOST_STREAM_WAIT_OP`, `..._DONE_OP`) · `src/llama-moe-cache.cpp` (`llama_moe_cache::stream_begin`) · `src/llama-context.cpp` (`llama_context::llama_context` sets `cparams.moe_stream`) · `common/arg.cpp`, `include/llama.h`, `src/llama-cparams.h`.
- Backends: CUDA. Tests: `tests/test-moe-host.cpp` (skips with "prefill streaming needs device events" when absent). Notices GPU fallback? Only on a GPU.
- Engagement: log `llama_moe_cache: prefill streaming: N graphs, … ring lends, … GiB uploaded`.
- Doc: `docs/development/spec-auto-and-stream-prefetch.md`, `docs/moe-cache.md`.

### prompt-layer-major — the layer-major prompt order (Basalt port prefill row 4b)
- Hook table rows: 38 required (`LLAMA_PROMPT_LAYER_MAJOR`, `lm_prefix(` in `llama_context::decode`, `lm_cur.replay` in `process_ubatch`, `lm_cur.boundary` in `graph_params`; `lm_boundary` in `src/llama-graph.h` and both builders; `lm_expand_inputs(` in `src/llama-graph.cpp`; `replay_seek(` in `src/llama-memory.h` and the four memory contexts; `lm_begin(` in `src/llama-moe-cache.cpp`; since f8fed32c6 the structural gate (`supports_layer_range()` in `src/llama-model.h` and `src/models/models.h`, `supports_replay()` in the memory headers and the hybrids), `range_has_ple` in `src/models/qwen4exp.cpp`, the ON/OFF line, the per-batch line, `LLAMA_PROMPT_LAYER_MAJOR_CHECK`, `lm_check_boundary(`, the graph-reuse generation `lm_gen`, the prefill streaming totals line and `stream_totals(`, the cache's ring sizing (`lm_layers`, `stream_n_max`, `lend_n_buf`, the ring back to 2 at `lm_end`), `llama_layer_major_batches(` in `src/llama-ext.h`, `test_layer_major(` in `tests/test-llama-archs.cpp`).
- Opt-in `LLAMA_PROMPT_LAYER_MAJOR=g` with `--moe-stream`, decided once at load by the context (the one owner; the cache reads no environment variable): a target context whose model builds layer ranges (`supports_layer_range`: qwen4exp with or without per-layer embeddings, qwen35moe) and whose memory replays a batch (`supports_replay`). A batch of P pieces runs the layers in groups of g, each group over every piece, so a layer's streamed experts are uploaded once a batch; the per-layer embedding block is built in the group that holds its layer; the residual rows cross groups in a boundary tensor lent from the cache slots below the ring; the cache's ring holds 2g entries only inside a layer-major batch (2 otherwise); the memory contexts save each piece's placement and return to it (`replay_save`, `replay_seek`). Falls back to the piece order, counted by reason, when a check fails (taps, embeddings, MTP chain, non-causal, several sequences, a KV host tail, a small first piece, no room for the boundary).
- Engagement: stderr at load `llama_context: layer-major prompt order ON: groups of g layers ...` or `OFF (LLAMA_PROMPT_LAYER_MAJOR=g): <reason>`; per batch `llama_context: layer-major batch N: P pieces of up to T tokens, G groups of g layers`; per batch `prefill streaming totals: ... GiB uploaded`; the exit counters (batches, graphs, batches that ran piece by piece). A job asserts the per-batch line on every layer-major arm.
- Backends: CUDA for the speed (the streamed MoE cache); the order itself on any backend in check mode (`LLAMA_PROMPT_LAYER_MAJOR_CHECK=1`, the boundary the context's own). Tests: `test-layer-major` (`test-llama-archs --layer-major`, the CPU backend: qwen4exp with its per-layer embedding block in the first group and in a later one, qwen35moe, every group size; every logit equal to the piece order's and both prompt batches counted).
- Doc: `docs/development/basalt-port.md` (Round K3, prefill row 4b).

### elastic-kv — the elastic KV and the card budget (Basalt port round B)
- Hook table rows: 30 required (Basalt's `vmm.cpp` and `GGML_CUDA_ELASTIC` in `ggml/src/ggml-cuda/CMakeLists.txt`; the five `ggml_backend_elastic_*` procs, `ggml_cuda_elastic_free(` and `ggml_cuda_elastic_clear(` in `ggml-cuda.cu`; `llama_elastic_request::current()`, `n_cap = elastic_cap(cells.size())` in `find_slot`, `elastic_need(` in `prepare` and both state restores, `n_shift = elastic_cap(get_size())` in the shift graph in `src/llama-kv-cache.cpp`; the request scope, `elastic_kv->settle(` and `llama_elastic_trim(` in `src/llama-context.cpp`; `kv_elastic`, `vram_reserve_mib` and `llama_elastic_trim(` in `include/llama.h`; `--kv-elastic` and `--vram-reserve-mib` in `common/arg.cpp`, the two cparams in `common/common.cpp`; three `llama_elastic_trim(` calls in the server; `llama-elastic.cpp` and `llama-elastic-arena.cpp` in `src/CMakeLists.txt`; `test-elastic-arena.cpp`; `elastic_settle/shrink/grow(` in `src/llama-moe-cache.cpp`; `n_retired` in `src/llama-moe-cache-lru.h`; `llama_elastic_yield/settle(ctx_tgt)` around the draft's load in `common/speculative.cpp` and the projector's in the server, the two declarations in `include/llama.h`, `elastic_peer` in `src/llama-context.cpp`; the hosted op's miss slot, the group's last slot instead of slot 0, in `moe-host.cu` and `src/llama-moe-cache.cpp`). Orphan rows for `basalt-elastic.cu(h)` and `llama-elastic.h`.
- Opt-in `--kv-elastic` (env `LLAMA_ARG_KV_ELASTIC`) with `--vram-reserve-mib N` (default 1,024): the attention KV reserves address space for n_ctx and backs Basalt's floor (32,768 cells) at start; `prepare` grows it by Basalt's step (16,384) when the ubatches need cells; the cells come from the free VRAM above the reserve, then from the MoE cache's first slots (retired from the LRU and the loans). `llama_elastic_trim(ctx, n_keep)` gives the cells above `max(n_keep, in use) + step` back, and the cache takes them again at once. The server trims at Basalt's points (prompt truncation at request start, slot erase, the context-shift rebuild). Allocations after the target (a draft model and context, a vision projector) run between `llama_elastic_yield` (the cache down to its floor) and `llama_elastic_settle` (the rest again, the dropped experts uploaded); a draft context's caches that hold as many cells as the target's (an MTP head's KV and indexer) join the target's manager. Refused with a warning for several streams, a transposed V (no flash attention), SWA, turbo KV, a KV host tail, several buffer types or no VMM.
- Engagement: stderr `elastic KV:` lines at load (cells reserved and backed), on each grow and release, and the exit line (grows, releases, expert slots lent and returned); the MoE cache's `elastic` stats line. `LLAMA_ELASTIC_KV_FLOOR` and `LLAMA_ELASTIC_KV_STEP` set the floor and step for tests.
- Backends: CUDA (VMM). Tests: `test-elastic-arena` (the KV arena and the segmented cache arena on a fake driver: layouts, grows, shrinks, refusals and rollback; the LRU's retire, restore and put with loans).
- Doc: `docs/development/basalt-port.md` (Round B).

### card-reserve — the card is the device without its reserve (Basalt port round M)
- Hook table rows: 28 required (`ggml_cuda_card_take(` in `ggml_cuda_device_malloc` and the VMM pool's growth, `ggml_cuda_card_commit(`, `ggml_cuda_card_view(free, total)` in both memory queries, `ggml_cuda_nvml_memory(`, the gate `ggml_cuda_card_fits`, `GGML_CUDA_CARD_RESERVE_MIB` and the two procs in `ggml/src/ggml-cuda/ggml-cuda.cu`; `ggml_cuda_card_malloc(` in `ggml-cuda-card.h`, `common.cuh` (the cuBLAS workspace), `basalt-hc.cu`, `fusion.cu`, `mmq-hopper-q1.cu` and three of Basalt's files; `ggml_cuda_card_fits(bytes, "elastic mapping")` in `basalt-elastic.cu`; `llama_vram_reserve_set(` in `include/llama.h`, `common/arg.cpp` and `src/llama-context.cpp`; `llama_vram_reserve_apply();` in `src/llama.cpp`; the manager's margins in `src/llama-elastic.h` and its guard cadence in `src/llama-elastic.cpp`). Orphan row: `ggml-cuda-card.h`.
- With `--vram-reserve-mib N` the CUDA backend works on a card of (device - N) MiB: `llama_vram_reserve_set(N)` (called by the argument's handler, so the load is already on it; set again at a model's load and by an elastic context; `GGML_CUDA_CARD_RESERVE_MIB` for a program that calls neither) hands the reserve to the backend, which reads the card from NVML (every process on it) and reports total and free less the reserve from both memory queries. Every device allocation the backend makes itself (`ggml_cuda_device_malloc`, the VMM pool's growth, the elastic arenas' mappings, the cuBLAS workspace, the kernels' own buffers) first calls the room hook (`alloc-room`) and then the gate; what does not fit the card is that allocation's out of memory, as on a card of that size. The elastic manager no longer holds the reserve: it keeps a margin free on the card (128 MiB, `LLAMA_ELASTIC_MARGIN_MIB`; 256 MiB more while a prompt batch runs, `LLAMA_ELASTIC_PROMPT_MARGIN_MIB`), raised by what graphs were granted inside them, and reads the card before every prompt batch, after every prompt ubatch and every 8 decode calls.
- Engagement: stderr at load `... is a N MiB card with ...` and `free memory from NVML`; a refused allocation prints `out of memory: ... does not fit the card`. Not covered: memory the driver or a library allocates on its own (contexts, cuBLAS/cuDNN internals), and another process growing while a graph runs, which the manager answers at its next reading.
- Backends: CUDA. Tests: none on the CPU (the gate reads the card); the card rows are in the port doc.
- Doc: `docs/development/basalt-port.md` (Round M: the fit).

### alloc-room — the cache yields before a device allocation (Basalt port round M)
- Hook table rows: 10 required (`ggml_cuda_alloc_room(device, bytes);` called by `ggml_cuda_card_take`, the pool's reserve and peak, `struct graph_depth_scope`, the procs in `ggml/src/ggml-cuda/ggml-cuda.cu` and `common.cuh`; `alloc_room_init();`, the unset at exit, `alloc_room_pool(` in `process_ubatch` and `struct llama_alloc_room` in `src/llama-context.cpp` / `.h`).
- On by default with the elastic manager since round M's 512k job (`LLAMA_ELASTIC_ALLOC_ROOM=0` turns it off; without it a prompt's compute buffers, reserved right after the guard gave the cache its room back, found the card short and two requests failed): outside a graph, a device allocation or a pool growth first asks the manager for its room (the MoE cache gives slots), the cache's first settle waits for the final one, and a prompt ubatch's pool growth is mapped before its graph. A scheduler reserve the card still refuses (`graph_reserve`) makes the cache give every granule above its floor (`llama_elastic_kv::give_all`, owed back to the guard) and runs once more; only a reserve that does not fit then fails. Inside a graph the hook is a no-op.
- Hook rows added in the 512k job's fix: the default (`alloc_room_init`), `give_all(` in `graph_reserve`, `llama_elastic_kv::give_all` in `src/llama-elastic.cpp`; the bounded in-graph let-through (`GGML_CUDA_CARD_GRAPH_DEBT_MIB`, 256) in `ggml_cuda_card_take`, and the guard's readings after the final settle and after every prompt batch.
- Inside a graph an allocation the card refuses asks the card's check hook first (set with every elastic manager; see `graph-guard`), then goes through up to 256 MiB, given back by the cache at the manager's next reading after the graph.
- Engagement: stderr at load `the fit's order (LLAMA_ELASTIC_ALLOC_ROOM): ON`; its counters at exit.
- Backends: CUDA. Tests: none on the CPU. Doc: `docs/development/basalt-port.md` (Round M: the fit).

### graph-guard — the card read inside a graph (Basalt port round M)
- Hook table rows: 12 required (`ggml_cuda_card_check_between(cuda_ctx->device)` in the node loop, `ggml_cuda_card_check_need(device, bytes)` in `ggml_cuda_card_take`, `GGML_CUDA_CARD_CHECK_MS`, `ggml_cuda_card_test_steal()` in the card's reader and the procs in `ggml/src/ggml-cuda/ggml-cuda.cu`; the switch, the unset at exit and the steal clock in `src/llama-context.cpp`; `llama_elastic_kv::graph_guard` in `src/llama-elastic.cpp`; `elastic_graph_safe_cut` and `stream_min_slot` in `src/llama-moe-cache.cpp`).
- An in-graph device allocation the card refuses (a pool growth) calls the hook with the bytes it needs and asks the card once more before the abort (`ggml_cuda_card_check_need`).
- Opt-in `LLAMA_ELASTIC_GRAPH_GUARD=1` with the elastic manager: between two nodes of a graph evaluated node by node, at most every `GGML_CUDA_CARD_CHECK_MS` ms (100), the manager reads the card and, under its margin, the expert cache gives back its first slots below every slot the rest of the graph reads. Not under a CUDA graph, not in a concurrent region, not in a layer-major batch, a hosted graph or with an admission uploading. `GGML_CUDA_CARD_TEST_STEAL=MIB@MS` (a test's switch) reports MIB less free from MS ms after the first prompt batch of 8,192 tokens or more.
- Engagement: stderr at load `llama_elastic: graph guard: ON (every N ms)`; at exit `llama_elastic: graph guard: N checks, M gave back, X MiB`.
- Round M's 512k job, same branch (hook rows under `prompt-lend`): a prompt chunk the cache could not lend: the chunks decoded before it stay, its own apply is undone (`llama_memory_recurrent::meta_restore`, then `seq_rm` of its positions) and only the batch's tokens after the first part run again, their rows after the first part's (`llama_graph_batch_idx_off` on the device).
- Backends: CUDA. Tests: none on the CPU (the check runs in the CUDA backend's graph loop; the loan needs the CUDA expert cache). Doc: `docs/development/basalt-port.md` (Round M: the card read inside a graph).

### decode-guard — the guard off the decode step (Basalt port round M, decode speed)

On unless `LLAMA_ELASTIC_DECODE_SLICES=0`. A decode call (16 tokens or fewer) runs `llama_elastic_kv::decode_guard` instead of the full guard. The prompt's regrow is no longer done whole on the first decode call after a prompt: the cache takes its room back in slices of at most `LLAMA_ELASTIC_REGROW_SLICE_MIB` (32), one slice a decode call. Each slice is at most 3/4 of the room above the margin, as `map_room`'s passes are, and the next call reads the card again. Below the margin, a decode call makes one cut by the shortfall plus `LLAMA_ELASTIC_DECODE_SLACK_MIB` (32), without `give_to_reserve`'s 5 ms re-reads; the next call reads again. When the card is above the margin and nothing is owed, a call does only the read, every 8 calls. Prompt batches keep the full guard. Lines:

- the switch: `decode-call guard (LLAMA_ELASTIC_DECODE_SLICES): ON`;
- the end of a slice series: `regrow: after the prompt the expert cache takes A -> B slots back (in N slices ...)`;
- a cut: `... on a decode call, N MiB more than the shortfall`;
- the totals: `llama_elastic_kv: decode calls (LLAMA_ELASTIC_DECODE_SLICES): N slices taken back ..., M one-cut yields`.

### ple-decode-timing — a decode PLE input's parts (round M, decode speed)

With `LLAMA_HOST_TIMING`, every 256 decode or verify PLE inputs print a line: `qwen4exp: PLE decode input (LLAMA_HOST_TIMING): ...`. It counts how many inputs went to the deferred gather's worker and how many rows were read in `set_input`, and gives each part's time: predecessors, rows, unread list, hand-off, table read and row upload. It exists to tell whether the 0.95 ms a verify ubatch spent in this input in the 512k job's stack arm (0.015 ms in its default arm) is the lazy table's rows being paged in here.

### idle-guard — the card read while the server is idle (round M)

On unless `LLAMA_ELASTIC_IDLE_GUARD=0`. The server's queue loop already wakes every second while it waits for a task. It now calls `llama_elastic_idle` on the target context at each wake, on the decoding thread and outside the queue's lock; nothing runs while the server sleeps. The call runs the guard a prompt batch runs: below the margin the cache gives slots back, and after such a yield, once past the hysteresis, it takes them again. It also finishes a prompt's regrow that is still in slices, or that never started because the request ended at its prompt. Lines: `llama_elastic: idle guard: ON`, and at exit `llama_elastic: idle guard: N readings, M gave back, K took back`.

### decode-step — a decode step's KV lengths on a coarser grid (Basalt port round M)
- Hook table rows: 13 required (`llama-decode-step.cpp` in `src/CMakeLists.txt`; the include, `llama_decode_kv_grid(ubatches[i_cur].n_tokens)` and `llama_decode_kv_grid_pad(n_kv, 256, g, cap)` in `src/llama-kv-cache.cpp`; the include, the budget condition in `kpool_build_state` and `get_n_kpool`'s grid count in `src/llama-memory-hybrid-idx.cpp`, `get_kpool_top()` in its header; the include, `llama_decode_step_announce();`, `llama_decode_step_report(true);` and host timing's decode-step line in `src/llama-context.cpp`, its fields in `src/llama-context.h`).
- Fork-owned files: `src/llama-decode-step.h` / `.cpp`.
- Opt-in `LLAMA_DECODE_KV_GRID=<cells>` (above 256, padded to 256): a ubatch of up to 16 tokens gets its KV lengths (`n_kv`, `n_kv_rows`) padded to a grid that follows the length instead of 256: the largest power-of-two multiple of 256 within 1/16 of the length, at most the switch's cells, within the backed (elastic) cells; a QSA model's pool count the same way in pools (64 up to cells/kpool) once the count reaches the top-k budget. So the masked cells a step reads stay within 1/16 of the length (a fixed 2,048-cell pad raised the verify's card time at a 1.2k context, the port doc's D3 row), and a kept verify or draft graph (`LLAMA_SHAPE_GRAPHS`) stays valid while the context grows by up to the grid (4,096 cells at 64k and past with N = 4,096), where the 256-cell pad rebuilt every kept graph each 256 cells (25-30 ms each on the card, round L's logs). Basalt's verifier keeps one captured graph per window size and its kernels read the lengths at run time; here the graph keeps its shape across a grid's worth of growth, and the cells past the used ones are masked as the 256-cell pad's are. Below the budget the pool count keeps the 256-cell pad: there the top-k keeps every pool, so a wider count would change k and with it the order the ids path (`LLAMA_QSA_IDS`) sums its picks in. A memory of several caches (the hybrid indexer's attention and indexer caches, which must have one length) pads a ubatch under the smallest cap of its caches (`grid_cap`, `grid_recap`): under the elastic KV the attention cache's backed cells differ from the indexer cache's, and each capped at its own gave two lengths, which the qwen4exp graph's assert stopped at the first decode past the backed cells (the 512k job one512_m9, every arm with the grid).
- Engagement: stderr at load `llama_decode_step: KV grid: ON (at most N cells: ...)` or `OFF (<why>)`; `llama_decode_step: KV grid: N uses, N wider than the base pad, N steps, N on a k-pool count` at powers of two of the steps and of the k-pool uses, and at exit.
- Backends: all (host logic). Tests: `m_decode_check.py` (the job harness, not in the repository) runs the pack on the CPU with and without the switch, on the mask path and the ids path, and compares the greedy tokens. Doc: `docs/development/basalt-port.md` (Round M: the decode step).

### keep-sampler — a slot keeps its backend sampler across requests (Basalt port round M)
- Hook table rows: 7 required (`it->second == sampler` in `llama_context::set_sampler`, `src/llama-context.cpp`; the include, `keep_sampler.init(`, `.keep(`, `.drop(ctx_tgt, slot.id)` twice, `.done(` and `if (!server_keep_sampler_on())` in `tools/server/server-context.cpp`).
- Fork-owned file: `tools/server/server-keep-sampler.h`.
- Opt-in `LLAMA_SERVER_KEEP_SAMPLER=1`: a request whose sampling equals the slot's last (every field) and that can be reset (no grammar, no triggers, no reasoning budget, a default seed or greedy) keeps the slot's sampler, reset, and the context's backend sampler stays attached across requests. Without it the server attaches a new sampler per request and detaches it at the slot's reset, and each change reserves the scheduler, which drops the kept graphs. `set_sampler` with the sampler already attached returns at once.
- Engagement: stderr at load `server: keep sampler: ON (...)` or `OFF (LLAMA_SERVER_KEEP_SAMPLER unset)`; a line per request `server: keep sampler: slot N kept|made (N kept, N made)`.
- Backends: all. Tests: `m_decode_check.py` (greedy tokens equal with and without). Doc: `docs/development/basalt-port.md` (Round M: the decode step).

### ple-ahead-map — the PLE rows read ahead, looked up by row (round M)
- Hook table rows: 2 required (`pf_rows` as an `std::unordered_map<int32_t, uint64_t>` in `src/models/models.h`; `pf_rows.try_emplace(` in `src/models/qwen4exp.cpp`).
- Always on with `LLAMA_PLE_AHEAD`: `prefetch_next` keeps each row's first ticket in a map, `take_unread` looks a ubatch's rows up in it, so a verify no longer walks the tens of thousands of rows a prompt's read-ahead leaves. The rows returned are the same as before by construction.
- Engagement: the PLE input class in `LLAMA_HOST_TIMING`'s decode-step line. Doc: `docs/development/basalt-port.md` (Round M: the decode step).

### qsadec — the cell-ids QSA attention of a decode window on Basalt's verify attention, q8_0 read in place (round M, decode step)
- Hook table rows: 9 required; orphan table: 2 rows (`basalt-qsa-dec.cu`, `glue/qsa_dec_q80.cu`).
- Fork-owned files: `ggml/src/ggml-cuda/basalt-qsa-dec.cu` (the node match and its refusal reasons, `basalt_qsa_dec_lists`: each query's live cells compacted in list order, Basalt's `steps` with the count as the width and -1 as the KV length); `ggml/src/ggml-cuda/basalt/glue/qsa_dec_q80.cu` (Basalt's `verify_attn` and `verify_attn_merge` with the K and V rows staged from the q8_0 cache: 272-byte rows copied whole, expanded to FP16 in shared memory with Basalt's exact-code step) as target `ggml-basalt-qsa-dec`, linked into ggml-cuda. Switch entry `GGML_CUDA_BASALT_SW_QSADEC` in `basalt-wgemm.cuh` and `"qsadec"` in `k_basalt_sw`; the dispatch in `ggml_cuda_compute_forward` after `qsarows`.
- Opt-in `GGML_CUDA_BASALT_ON=qsadec`: a `ggml_flash_attn_ext_rows` node (the cell-ids path, `LLAMA_QSA_IDS=1`) of 1 to 16 queries, head size 256, 8 query heads a KV head, Q F32 in the graph's layout, K and V q8_0 rows (row 272 bytes, 16-byte aligned), scale 1/16, no ALiBi, softcap, sinks, bias or tail, a binary mask (`CAST(LOG(CLAMP(x, 0, 1)))`) beside the cell ids, runs on Basalt's verify attention; anything else keeps FlashAttention and prints `ggml_cuda_basalt: qsadec: not taken for <node>: <reason>` once a reason. Scratch from the pool: the lists, steps and partials of at most 16 queries (about 4.8 MiB for lists of 2,304 entries).
- Engagement: stderr at load `ggml_cuda_basalt: qsadec ON on device N`; `ggml_cuda_basalt: qsadec: N uses (...)` at powers of two; with `GGML_CUDA_BASALT_LOG=1` once `qsa decode attention runs <node>: ...`.
- Test: `test-backend-ops` `test_qsa_rows(65536, 2304, n_q_dec)` at 1, 3, 8 and 16 queries (CUDA against the CPU, with the switch set; needs the card).

### seldec — a decode window's QSA selection as the merged op on the kernels Basalt's verifier runs (round M, decode step)
- Hook table rows: 14 required; no new files.
- Fork lines: `src/llama-context.cpp` (the one reader of `LLAMA_QSA_SELECT_DEC`, the probe `llm_fused_op_qsa_select_dec_probe` of one token a sequence, the ON/OFF line, the counter), `src/llama-context.h`, `src/llama-cparams.h` (`qsa_select_dec`), `src/llama-graph.h` and `.cpp` (`qsa_select_dec_layers`), `src/models/qwen4exp.cpp` (`build_qsa_ids`: a window of 16 tokens or fewer, under 17 a sequence, builds `ggml_qsa_select` when the switch is on, past the top-k budget as the prompt form does; a window of several sequences with more tokens keeps the chain, so the card's choice of kernels by the call's 16 queries matches the graph's), `ggml/src/ggml-cuda/basalt-qsa-select.cu` (the prompt branch's glue: a call of 16 queries or fewer runs `qsa_block_scores` with no active-block bound and the identity skip, then `qsa_block_topk`, as Basalt's verifier calls them; its own counter).
- Opt-in `LLAMA_QSA_SELECT_DEC=1` with `LLAMA_QSA_IDS=1`, independent of `LLAMA_QSA_SELECT` (the prompt form). Basalt's rule, not the chain's cells: the worst kept block may give only its first cells, so a list holds up to 3 cells more than the chain's 512 whole blocks; its check is a KLD row, not a bit comparison. A cache under the top-k budget keeps the chain.
- Engagement: stderr at load `llama_context: QSA decode selection op ON (...)` or `OFF (<why>)`; `llama_context: QSA decode selection op: N ubatches, N layer passes, N tokens` at powers of two and at exit; on CUDA the op's `ggml_cuda_basalt: qsaselect ON on device D: ...` and `ggml_cuda_basalt: qsaseldec: N uses (M queries) ...` at powers of two, `... uses in all ...` at exit.
- Tests: `test-qsa-select` (CPU: against a brute force of Basalt's rule and the chain's cells) at 1 token, a 16-token window, two sequences' tokens and an 8-token window of a short sequence; `test-backend-ops` `test_qsa_select(9001, 0, 1)`, `(70001, 0, 16)`, `(3001, 8193, 1)`, `(150001, 0, 4)` (CUDA against the CPU; needs the card).

### pstore — Basalt's pooled-only indexer store in place of the q8_0 pooled-key gather (round M, decode step)
- Hook table rows: 15 required; no new files.
- Fork lines: `src/llama-memory-hybrid-idx.h` and `.cpp` (`pstore_enable`: per QSA layer an F32 tensor of
  kpool_pad(cells / kpool) pool rows plus n_ubatch / kpool + 2 scratch rows of idx_dim, on the layer's indexer
  buffer type, zeroed, every pool staled so the next ubatch writes them all; `set_input_kpool` fills each new
  pool's store row, its index in the one sequence, and the padded entries' scratch rows), `src/models/qwen4exp.cpp`
  (`build_inp_kpool`: the I64 input `new_pool_store`; `build_qsa_sel`: the fresh pooled keys `ggml_set_rows` into
  the store, mode 1 after a round trip through the rep rows' type, and the layer's `pooled` a view of the store's
  first n_pool rows instead of `gather_pooled`), `src/llama-context.cpp` and `.h` (the one reader of
  `LLAMA_QSA_POOLED_STORE`, the allocation after the memory, the ON/OFF line, the counter), `src/llama-graph.h`
  and `.cpp` (`qsa_pstore_layers`).
- Opt-in `LLAMA_QSA_POOLED_STORE=1` (the q8_0 values the gather reads: the same bits as the gather) or `=2` (or
  `f32`: Basalt's unrounded FP32, another rule, a KLD row decides). qwen4exp only, one sequence only
  (`n_seq_max` 1, the server's `-np 1`); the q8_0 rep rows stay (the key | gate rows re-pool after an edit).
  Size: at -c 524288 and -ub 4096 about 64.5 MiB a QSA layer, allocated at load.
- Engagement: stderr at load `llama_context: QSA pooled-key store ON (...)` or `OFF (<why>)`; `llama_context: QSA
  pooled-key store: N ubatches, N layer passes` at powers of two and at exit.
- Tests: the pack on the CPU backend (`m_decode_check.py` arms `pstore`, `grid_pstore` against `ref`, equal
  tokens required; `pstore_f32` reported); no unit test.

### profile-range — a profiler's capture range over chosen steps
- Hook table rows: 2 required (`LLAMA_PROFILE_STEPS` in `tools/server/server-context.cpp`, `"ggml_backend_cuda_profiler_range"` in `ggml/src/ggml-cuda/ggml-cuda.cu`).
- Opt-in `LLAMA_PROFILE_STEPS=a-b` (server): `cudaProfilerStart` and `cudaProfilerStop` around the chosen verify steps, for an external profiler started with its capture range on the profiler API. Backends: CUDA. Tests: none.

### prompt-warmup — the prompt path warmed at load (Basalt port, prefill row 5)
- Hook table rows: 10 required (`warm_prompt_path(`, `llama_moe_usage_save/restore(ctx_tgt)` and `llama_elastic_room_wanted(ctx_tgt, n)` in `tools/server/server-context.cpp`; `--prompt-warmup` in `common/arg.cpp`; `prompt_warmup` in `common/common.h`; the three declarations in `include/llama.h`; the member functions and the C API in `src/llama-context.cpp`; `usage_save` and `usage_restore` in `src/llama-moe-cache.cpp`).
- Opt-in `--prompt-warmup` (server only, env `LLAMA_ARG_PROMPT_WARMUP`): at the end of the server's `init`, two internal prompts of `n_batch + 1` and `n_batch / 2 + 257` positions (Basalt's LCG token ids) run through slot 0 with one token to predict and no prompt cache; with the elastic KV a pass shrinks by 256 (down to 1,024) until its cells fit beside the cache as it is, and is skipped if they still do not (`llama_elastic_room_wanted`, Basalt's `slot_room_wanted`); then the slot's prompt is cleared, the elastic KV trimmed to its floor, the MoE cache's usage counts restored and the metrics reset.
- Engagement: the server's `prompt path warmed by two internal prompts of N and M tokens (ok) in T s` line at load.
- Backends: any. Tests: none on the CPU (the server path needs a model); the card row is owed.
- Doc: `docs/development/basalt-port.md` (prefill row 5).

### ubatch-fit — compute buffers for a full ubatch at N cells (Basalt port, the single configuration)
- Hook table rows: 16 required (`ubatch_fit_cells` in `include/llama.h` and `src/llama-cparams.h`, the context's copy, `--ubatch-fit-cells` in `common/arg.cpp`, the cparams in `common/common.cpp`; `n_kv_bound(` and `set_reserve_cells(` in `src/llama-memory.h`; `used_max_p1()` in `llama_kv_cache::n_kv_bound` and `get_reserve_cells()` in `src/llama-kv-cache.cpp`; the hybrid's and hybrid-idx's forwarding and the indexer's pools of the reserve cells; the ON/OFF line, `set_reserve_cells(0)` in `sched_reserve`, `init_batch(*balloc, ub_run` in `decode`, the layer-major boundary at `ub_run` in `lm_prefix`; `llama_ubatch_fit_batches` in `src/llama-ext.h`; `test-ubatch-fit` in `tests/CMakeLists.txt`).
- Opt-in `--ubatch-fit-cells N` (env `LLAMA_ARG_UBATCH_FIT_CELLS`), decided once at load by the context: a memory that bounds a graph's cells (`n_kv_bound`: the attention KV, the hybrids) with more than N cells and causal attention. The compute buffers are reserved for a full ubatch (`-ub`) at N cells (`set_reserve_cells`: the full context's n_kv, and the indexer's pools) and for the ubatch of a batch over all the cells at all of them; a batch whose graphs would span more than N cells runs in ubatches of `n_ubatch x N / cells` tokens (on a 256-token grid, 32 below), so cells x tokens never pass the reserve's. An MTP chain and a batch of spans keep one ubatch. A draft context made from the same parameters takes it too.
- Engagement: stderr at load `llama_context: ubatch fit ON: the compute buffers hold a U-token ubatch at N cells and a u-token one at all C; ...` or `ubatch fit OFF (--ubatch-fit-cells N): <reason>`; per batch that runs smaller `llama_context: ubatch fit: a batch of T tokens over up to K cells runs in ubatches of u tokens ...`; the exit line (batches, the smallest ubatch); `llama_ubatch_fit_batches(ctx)`.
- Backends: any. Tests: `test-ubatch-fit` (`test-llama-archs --ubatch-fit`, the CPU backend: llama, qwen35moe, qwen4exp; the fit's ubatches against a context of that ubatch, every logit equal, both prompt batches counted; smaller compute buffers at 4,096 cells).
- Doc: `docs/development/basalt-port.md` (Round B: the single configuration).

### moe-profile — expert profiles (record and replay)
- Hook table rows: 6 required.
- Surface: `--moe-cache-profile`, `--moe-cache-profile-save`.
- Hook sites: `src/llama-moe-cache.cpp` (`llama_moe_profile_parse`, `llama_moe_profile_kind`) · `common/arg.cpp`, `common/common.cpp`, `common/speculative.cpp`, `include/llama.h`, `src/llama-context.cpp`.
- Tests: `tests/test-moe-profile.cpp`, `tests/test-expert-profile.cpp`. Notices GPU fallback? n/a (CPU logic). Doc: `docs/moe-cache.md`.

### moe-weighted-reduce — fused MoE weighted reduction (and expert-parallel fusion)
- Hook table rows: 5 required.
- Surface: env `GGML_CUDA_MOE_REDUCE_DISABLE`, `GGML_CUDA_MOE_REDUCE_DEBUG`, `GGML_CUDA_MOE_EP_FUSION`, `GGML_CUDA_MOE_EP_VERIFY`.
- Fork-owned files: `ggml/src/ggml-cuda/moe-reduce.cu` / `.cuh`.
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_fuse`, `ggml_cuda_should_fuse_moe_weighted_reduce`, `ggml_cuda_match_moe_weighted_reduction`, `ggml_cuda_moe_ep_verify_mode`).
- Backends: CUDA. Tests: `tests/test-moe-weighted-reduce.cpp` (runs on a device when present). Notices GPU fallback? Only on a GPU.
- Doc: `docs/development/upstream-convergence-2026-12.md` ("fusions re-applied in `fusion.cu`").

### mul-gathered — gathered mul fusion
- Hook table rows: 4 required.
- Surface: env `GGML_CUDA_MUL_GATHERED`; proc-address stats `ggml_backend_cuda_mul_gathered_stats` / `_reset`.
- Fork-owned files: `ggml/src/ggml-cuda/mul-gathered.cu` / `.cuh`.
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_fuse_mul_gathered`) · `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_backend_cuda_reg_get_proc_address`, `ggml_backend_cuda_graph_compute`, `ggml_cuda_mul_gathered_graph_begin`).
- Backends: CUDA. Tests: none found by name. Doc: none *(not documented)*.

### expert-prefetch — scheduler expert upload prefetch
- Hook table rows: 4 required.
- Surface: env `GGML_SCHED_PREFETCH_EXPERTS`.
- Hook sites: `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_prefetch_init`, `ggml_backend_sched_prefetch_disable`, `ggml_backend_sched_new`).
- Backends: any backend scheduled through `ggml_backend_sched`. Tests: `tests/test-backend-sched.cpp` exists for the scheduler in general; none names this env *(not determined)*. Doc: `AGENTS.md`, `README.md`, `docs/development/launcher-config-ui.md`.

### host-register — pinned registration of host model memory
- Hook table rows: 6 required (the sixth, added with `feat/basalt-port`, is the load log line `pinned %.2f MiB of mapped model memory`, now a warning so that it shows by default; Windows' Task Manager counts this page-locked host memory as "Shared GPU memory", and a benchmark harness reads the size from that line).
- Surface: env `GGML_CUDA_REGISTER_HOST`.
- Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_register_host_enabled`, `ggml_backend_cuda_register_host_buffer`, `..._unregister_host_buffer`, proc addresses in `ggml_backend_cuda_reg_get_proc_address`) · `src/llama-model-loader.cpp` (`llama_model_loader::load_all_data`, calls `ggml_backend_register_host_buffer`).
- Backends: CUDA (the SYCL source only lists the two names in a comment). Tests: none found. Doc: `AGENTS.md`, `README.md`.

### lazy-stream — lazy weight streaming (`--lazy-mode` is upstream; `--lazy-cache-mib`, `--lazy-stats` and the stream layer are fork additions)
- Hook table rows: 10 required.
- Surface: `--lazy-cache-mib`, `--lazy-stats` (fork), `--lazy-mode` / `lazy_mode` (upstream, 28 → 32 mentions); env `LLAMA_ARG_LAZY_CACHE_MIB`, `LLAMA_ARG_LAZY_STATS`, `LLAMA_LAZY_STREAM_PREFETCH`, `LLAMA_LAZY_STREAM_THREADS`; `llama-bench` takes a lazy-mode column.
- Fork-owned files: `src/llama-tensor-stream.cpp` / `.h`.
- Hook sites: `src/llama-model.cpp` (`llama_model_base::load_tensors`, `llama_model::stream_of`) · `src/llama-model.h` (`llama_tensor_stream`, `prefetch_streamed`) · `src/llama-model-loader.cpp` (`lazy_read::add_streamed`) · `src/llama-context.cpp` (`llama_context::process_ubatch`: `prefetch_streamed`, `get_ubatch_next`) · `src/llama-memory.h`, `src/llama-memory-hybrid.cpp` / `.h`, `src/llama-kv-cache.cpp` / `.h` (`get_ubatch_next`) · `src/llama.cpp` (`llama_model_load`) · `src/models/models.h`, `src/models/qwen4exp.cpp` (`prefetch_streamed`) · `common/arg.cpp`, `common/common.cpp`, `include/llama.h` · `tools/llama-bench/llama-bench.cpp`.
- Backends: backend-independent *(inferred)*. Tests: `tests/test-lazy-stream.cpp`, `tests/test-tensor-stream.cpp`. Notices GPU fallback? n/a.
- Engagement: log `tensor … lazy read enabled`, `lazy mode stream: the other weights are loaded into memory, not mapped`.
- Doc: `docs/development/lazy-stream.md`.

---

## C. KV extras and recurrent (GDN) kernels

### kv-tail — exact tail (full-precision newest and first positions) for quantized KV
- Hook table rows: 14 required.
- Surface: `--kv-tail`, `--kv-tail-reserve`; env `LLAMA_ARG_KV_TAIL`, `LLAMA_ARG_KV_TAIL_RESERVE`, `GGML_CUDA_TAIL_FUSION`, `GGML_CUDA_TAIL_VERIFY`; ggml API `ggml_flash_attn_ext_add_tail` (tail stored in `src[8]`, `src[9]`).
- Hook sites: `ggml/include/ggml.h` (`ggml_flash_attn_ext_add_tail`, `n_tail`) · `ggml/src/ggml.c` · `ggml/src/ggml-backend.cpp` (`ggml_backend_dev_supports_op`: `ggml_flash_attn_ext_has_tail` refuses the op on every backend that does not claim it) · `ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`) · `ggml/src/ggml-cuda/fattn.cu` (`ggml_cuda_flash_attn_ext_tail_supported`, `ggml_cuda_fattn_tail_body_op`) · `fusion.cu`, `fusion.cuh` (`ggml_cuda_tail_verify_pending`, `ggml_cuda_tail_verify_entry`) · `norm.cu` (`ggml_cuda_op_tail_verify_cmp`) · `ggml-cuda.cu` (`ggml_cuda_graph_evaluate_and_capture`: `ggml_cuda_tail_verify_*`) · `src/llama-graph.cpp` (`build_attn_mha`) · `src/llama-kv-cache.cpp` / `.h` (`llama_kv_cache::tail_enable`, `llama_kv_tail_row_exact`) · `src/llama-memory-hybrid-idx.cpp` · `src/llama-context.cpp` / `llama-cparams.h` / `include/llama.h` · `common/arg.cpp`.
- Backends: CPU and CUDA *(Metal/Vulkan: `supports_op` for FLASH_ATTN_EXT with a tail is not determined)*.
- Tests: `tests/test-kv-tail.cpp` (`--gpu` for the device path), `tests/test-fa-tail.cpp` (CTest label `main backend`). Notices GPU fallback? Only with `--gpu`, which CI never passes.
- Engagement: log lines `exact tail: newest N and first M positions … reserve …`, `KV tail buffer size`, `kv tail misses = …`.
- Doc: `docs/development/kv-exact-tail.md`.

### kv-mean-center — mean-centred KV quantization
- Hook table rows: 3 required.
- Surface: `--kv-mean-center`, `LLAMA_ARG_KV_MEAN_CENTER`; tool `tools/kv-mean-center`.
- Fork-owned files: `common/kv-mean-center.cpp` / `.h`, `tools/kv-mean-center/*`.
- Hook sites: `src/llama-kv-cache.cpp` (`llama_kv_cache::load_kv_mean_center`) · `common/arg.cpp`, `common/common.cpp`, `common/common.h`, `common/speculative.cpp`.
- Tests: `tests/test-kv-mean-center.cpp`. Doc: `docs/kv-mean-center.md`.

### gdn-rollback-replay — GDN state rollback by replay (`GGML_OP_GATED_DELTA_NET_REPLAY`)
- Hook table rows: 13 required.
- Surface: op `GGML_OP_GATED_DELTA_NET_REPLAY`, APIs `ggml_gated_delta_net_replay`, `ggml_gated_delta_net_rows`, `ggml_gated_delta_net_set_raw_gates`; env `GGML_GDN_RAW_GATES_DISABLE`.
- Hook sites: `ggml/include/ggml.h` · `ggml/src/ggml.c` (`ggml_gated_delta_net_impl`) · `ggml/src/ggml-impl.h` (`ggml_gated_delta_net_is_rows`, `ggml_gated_delta_net_has_replay`) · `ggml/src/ggml-cpu/ggml-cpu.c` (`case GGML_OP_GATED_DELTA_NET_REPLAY` in `ggml_compute_forward`, `ggml_get_n_tasks`) · `ggml/src/ggml-cpu/ops.cpp` · `ggml/src/ggml-cuda/gated_delta_net.cu` (`gdn_activate_raw_gates`) · `ggml/src/ggml-cuda/ggml-cuda.cu` `supports_op` (`GGML_OP_GATED_DELTA_NET`: refuses rows variants it cannot run) · `ggml/src/ggml-metal/ggml-metal-device.m` (refuses rows) · `ggml/src/ggml-sycl/ggml-sycl.cpp` (`ggml_sycl_try_gdn_replay_fusion`) · `ggml/src/ggml-vulkan/ggml-vulkan.cpp` · `src/models/delta-net-base.cpp` (`ggml_gated_delta_net_set_raw_gates`, `rep_n`) · `src/models/qwen35.cpp` (`GGML_GDN_RAW_GATES_DISABLE`) · `src/llama-graph.h`.
- Backends: CPU, CUDA, SYCL (SYCL runs the replay ops through a fused path or on the CPU, per the 2026-12 doc). Metal and Vulkan refuse the rows variants and fall back; the Metal raw-gate/rows variants were dropped on purpose.
- Tests: `tests/test-recurrent-state-rollback.cpp`, `tests/test-gdn-conv-fusion.cpp` (skips without CUDA). Notices GPU fallback? No.
- Doc: `docs/development/cuda-gdn-verify.md`, `docs/development/upstream-convergence-2026-12.md`.

### gdn-l8-kernels — CUDA GDN verify/replay kernels (L8 family)
- Hook table rows: 3 required.
- Surface: env `GGML_CUDA_GDN_L8`, `GGML_CUDA_GDN_L8P`, `GGML_CUDA_GDN_L8P_SAB`, `GGML_CUDA_GDN_MMA`, `GGML_CUDA_GDN_REPLAY_SPLIT`, `GGML_CUDA_GDN_XCHECK`.
- Fork-owned files: `ggml/src/ggml-cuda/gated_delta_net_l8.cuh`, `gated_delta_net_l8p.cuh`.
- Hook sites: `ggml/src/ggml-cuda/gated_delta_net.cu` (`launch_gdn_l8p`, `launch_gated_delta_net_rep`; 35 mentions). Note: the L8V verify variant is documented as unreachable after the 2026-12 merge.
- Backends: CUDA. Tests: `test-gdn-conv-fusion` (partially). Doc: `docs/development/cuda-gdn-verify.md`.

### gdn-conv-chain — conv + GDN fusion chain
- Hook table rows: 6 required.
- Surface: env `GGML_CUDA_GDN_FUSION`, `GGML_CUDA_GDN_GATHER_FUSION`; `GGML_SYCL_CONV_CHAIN` on SYCL.
- Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_try_gdn_conv_fused`, `ggml_cuda_try_gdn_conv_gather_skip`, `ggml_cuda_gdn_conv_match`) · `fusion.cuh` · `ssm-conv.cu` / `.cuh` (`ggml_cuda_ssm_conv_gdn_fused`) · `ggml-cuda.cu` (`ggml_cuda_graph_evaluate_and_capture` calls both).
- Backends: CUDA, SYCL. Tests: `tests/test-gdn-conv-fusion.cpp` (prints "no CUDA device: skipped" and passes without one). Notices GPU fallback? Only on a GPU. Doc: `docs/development/upstream-convergence-2026-12.md`.

---

## D. Speculative decoding, draft heads, models

Several of these are upstream features that the fork extends. Where the base is upstream, only the fork's additions are
listed. The exact boundary is *(inferred)* from identifier counts at the merge base and on `main`.

### spec-auto — adaptive speculative draft length ("spec-draft-auto")
- Hook table rows: 5 required.
- Surface: `--spec-draft-auto`, `--no-spec-draft-auto`, `--spec-draft-auto-max`, `--spec-draft-depth-max`, `--spec-draft-window`; env `LLAMA_ARG_SPEC_DRAFT_AUTO`, `..._AUTO_MAX`, `..._DEPTH_MAX`, `..._WINDOW`, `LLAMA_SPEC_DRAFT_WINDOW_REBUILD`.
- Fork-owned files: `common/speculative-auto.cpp` / `.h`.
- Hook sites: `tools/server/server-context.cpp` (`spec_auto*` state, `server_sample_and_accept_synth`) · `common/arg.cpp`; the controller itself is the fork-owned `common/speculative-auto.cpp` (`common/speculative.cpp` has no hook for it).
- Backends: backend-independent. Tests: `tests/test-spec-auto.cpp`. Doc: `docs/development/spec-auto-and-stream-prefetch.md`.

### dspark — DSpark draft head (Markov head, log-SNR conditioning)
- Hook table rows: 7 required.
- Base is upstream (`src/models/dspark.cpp`, `dflash.cpp`). Fork additions: `LLM_ARCH_DSPARK`, `LLAMA_DSPARK_MARKOV_BLAS` / `_CUDA` / `_METAL` CMake options, `dspark_head_source`, DSpark env `LLAMA_DSPARK_*` (`RUNTIME`, `SHARED_HEAD`, `GREEDY_IDS`, `REUSE_MASK`, `CORRECTION_PREFIX`, `BALANCED_OUTPUT`, `SNR_TWO_ROWS`), `DSPARK_*` evaluation envs.
- Fork-owned files: `common/dspark-markov.cu` / `.h`, `dspark-markov-metal.h` / `.mm`, `src/models/dspark-prism.cpp`, `conversion/dspark.py`, `gguf-py/gguf/scripts/gguf_dspark_to_dflash.py`.
- Hook sites: `CMakeLists.txt`, `common/CMakeLists.txt` · `common/arg.cpp`, `common/common.h`, `common/speculative.cpp` (`common_speculative_model_is_dspark`) · `include/llama.h` · `src/llama-arch.cpp` / `.h` (`LLM_TENSOR_DSPARK_*`, `LLM_KV_DSPARK_*`) · `src/llama-context.cpp` (`set_dspark_ctx`) · `src/llama-graph.cpp` / `.h` · `src/llama-hparams.h` · `src/llama-model.cpp` / `.h` (`llama_model_dspark_get_meta`) · `src/models/dflash.cpp`, `dspark.cpp` · `conversion/*.py`.
- Backends: CPU, CUDA, Metal for the Markov head (`dspark-markov`).
- Tests: `tests/test-dspark-forward.cpp`, `-legacy`, `-logsnr-meta`, `-loop`, `-draft-cap`, `-real-eval`, `tests/gen-tiny-dspark.py`. Doc: `docs/development/bonsai-dspark-turboquant.md`.

### dflash2-dfly — DFlash2 / DFly draft heads
- Hook table rows: 3 required.
- Base is upstream (`src/models/dflash2.cpp`, `dflash.cpp`). Fork additions: `LLM_TENSOR_DFLY_*`, env `LLAMA_DFLASH2_BEAM_WIDTH`, `LLAMA_DFLASH2_LOOKUP`, `LLAMA_DFLY_NO_CHAIN`, `LLAMA_DFLASH_LOOKUP`; converters.
- Fork-owned files: `gguf-py/gguf/scripts/gguf_dflash2_pack.py`.
- Hook sites: `src/llama-arch.cpp` / `.h` (`LLM_TENSOR_DFLY_LAYER_FUSION`) · `common/speculative.cpp` (`dflash2_rng`, `spec_retune`) · `ggml/src/ggml-cuda/top-k.cu` (`ggml_cuda_op_top_k`) · `src/models/dflash.cpp`, `dflash2.cpp` · `conversion/qwen.py`.
- Tests: `tests/test-dfly-fusion.cpp`, `tests/gen-tiny-dfly.py`, `tests/test_dflash2_pack.py`.

### mtp-nextn — MTP / NextN draft heads and the MTP chain
- Hook table rows: 19 required, 1 orphan row (`common/speculative-mtp-rule.h`).
- The chain (`LLAMA_MTP_CHAIN=1`, `qwen35` heads only) aborted on every decode after the merge that moved the head's
  hidden rows into the batch's state embedding, with no test failing; fixed 2026-12-13 together with the Q/K/V biases
  and K/V scales it had dropped against the single-step graph. `tests/test-mtp-chain.cpp` (CTest, CPU) now runs it
  against one decode per draft. With `--spec-draft-p-min` above 0 or `--spec-draft-cumulative` the chain returns each step's
  top 10 logits (`llama_set_mtp_chain_top_k`) and the driver cuts it on the host with the loop's stop rule
  (`draft_stops`; Basalt port design e). Refused (logged as not supported): a fused `wqkv`, a `d2t` map, an exact KV
  tail, `qwen35moe` and `qwen4exp` heads.
- Base is upstream (`LLAMA_CONTEXT_TYPE_MTP`, `LLM_TENSOR_NEXTN_*`, per-model `graph_mtp`). Fork additions: `LLAMA_MTP_*` env (`CHAIN`, `CHAIN_GPU_EMBD`, `CHAIN_TIGHT`, `DRAFT_HEAD_OFF`, `DRAFT_LOG`, `DRAFT_TIMING`, `EAGER_CATCHUP`, `KV_ONLY`, `PREFILL_LEAN`), `tools/mtp-export`, `MTP.md`, `NEXTN.md`; the draft-vocab trim (`d2t`) for Qwen MTP.
- Hook sites: `src/llama-context.cpp` (`llama_context::decode`, `mtp_chain_support`, `h_nextn_dev_alloc`, `get_embeddings_nextn_gen_data`) · `src/llama-batch.cpp` / `.h` · `src/llama-graph.h` · `src/models/qwen35.cpp` (`graph_mtp::build_chain`) · `common/speculative.cpp` (`common_mtp_draft_log`, `op_offload = false` for the draft context) · `tools/imatrix/imatrix.cpp` (`nextn_collector_init`) · `tools/server/server-context.cpp`.
- Log lines: `MTP chain graph (N steps …)`, `MTP chain: N draft-vocab token_embd rows …`, `QWEN MTP using d2t draft-vocab trim`.
- Tests: `tests/test-speculative-mtp.cpp`, `tests/test-mtp-nextn-rows.cpp`, `tests/test-mtp-catchup-batch.cpp`, `tests/test-draft-target-positions.cpp`, `tests/test-mtp-chain.cpp`. Doc: `MTP.md`, `NEXTN.md`, `docs/development/mtp-cpumoe-vision-fixes.md`, `docs/development/mtp-mmproj-textonly-fix.md`.

### gemma4-assistant — Gemma 4 assistant draft architecture
- Hook table rows: 4 required.
- Surface: `LLM_ARCH_GEMMA4_ASSISTANT`, `LLM_KV_GEMMA4_ASSISTANT_*` (centroid keys), `LLM_TENSOR_MTP_*`.
- Hook sites: `src/llama-arch.cpp` / `.h` · `src/llama-context.cpp` (`llama_draft_owns_target_positions`) · `src/llama-model.cpp` · `src/llama-model-loader.cpp` · `common/speculative.cpp` (`common_speculative_types_from_gguf`) · `src/models/gemma4-assistant.cpp`.
- Doc: `docs/development/gemma4-assistant-tensor-inventory.md`. Tests: none named for it *(not determined)*.

### media-aware-spec — speculative decoding with image/audio chunks
- Hook table rows: 5 required.
- Hook sites: `common/speculative.cpp` (`common_speculative_begin_request`, `has_media`, `media_request`) · `common/speculative.h` · `tools/server/server-context.cpp` · `tools/server/server-common.h` · `tools/server/server-decision.cpp` / `.h` · `common/chat.cpp` (`media_marker`).
- Fork-owned file: `tools/server/server-spec-state.h`. Tests: `tests/test-server-spec-state.cpp`. Doc: `docs/development/media-aware-speculative-decoding.md`.

### vision-ctx-shift — context shift with vision tokens
- Hook table rows: 3 required.
- Hook sites: `src/llama-kv-cache.cpp` and the sibling `get_can_shift` overrides (`llama-kv-cache-iswa/-dsa/-dsa-iswa/-dsv4/-msa.cpp`, `llama-memory-hybrid*.cpp`, `llama-memory-recurrent.cpp`) · `src/llama-memory.h` · `tools/server/server-context.cpp` (reprefill) · `tools/mtmd/mtmd.cpp` / `.h`.
- Tests: `tools/server/tests/unit/test_ctx_shift_vision.py`. Doc: `docs/development/context-shift-with-vision.md`.

### qwen4exp — Qwen4 expert architecture (upstream arch, fork extensions)
- Hook table rows: 4 required (the fourth: `LLM_TENSOR_NEXTN_DRAFT_HEAD_IDS`, the MTP head's draft vocabulary).
- Base arch is upstream (`LLM_ARCH_QWEN4EXP`, 22 mentions at the merge base). Fork adds: `src/models/qwen4exp.cpp` extensions (`prefetch_streamed`, MTP graph), `conversion/qwen4exp.py`, `docs/development/qwen4-35b-a3b.md`, MoE-cache hooks for the arch (`src/llama-moe-cache.cpp`).
- Tests: `tests/test-qwen35-merged-qkv-gate.cpp` (Qwen35 family). Doc: `docs/development/qwen4-35b-a3b.md`.

### loop-adapters — looped layers (n_loops)
- Hook table rows: none (see "What the check does not catch").
- On `main` there is **no fork-specific loop-adapter code**: `n_loops` / loop identifiers occur the same number of times at the merge base and on `main` (`src/models/nanbeige.cpp`, `conversion/nanbeige.py`), so the loop support seen there is upstream. A fork plan for adapters read from GGUF metadata is *(not found in the repository)*.

---

## E. Server and CLI features

### reasoning-effort — reasoning effort allow-list, fallback and token floor
- Hook table rows: 3 required.
- Surface: `--reasoning-effort-allow`, `--reasoning-effort-fallback`, `--reasoning-max-tokens-floor`, env `LLAMA_ARG_REASONING_EFFORT_ALLOW`, `..._FALLBACK`, `LLAMA_ARG_REASONING_MAX_TOKENS_FLOOR`.
- Hook sites: `common/arg.cpp`, `common/common.h`, `tools/server/server-common.cpp` / `.h`, `tools/server/server-context.cpp`. Tests: none found. Doc: not documented *(help text only)*.

### cvec — per-sequence control vectors
- Hook table rows: 5 required.
- Surface: `--cvec-dir`, `--cvec-mode`, env `LLAMA_ARG_CVEC_DIR`, `LLAMA_ARG_CVEC_MODE`; API `llama_set_adapter_cvec_seq`.
- Hook sites: `common/common.cpp`, `common/common.h`, `include/llama.h`, `src/llama-adapter.cpp` / `.h` (`llama_adapter_cvec`), `src/llama-context.cpp` / `.h`, `src/llama-graph.cpp` (`build_cvec`).
- Tests: `tests/test-cvec.cpp`. Doc: `docs/development/qwen4-35b-a3b.md`.

### checkpoint-every-nt — periodic checkpoints during prompt processing
- Hook table rows: 2 required.
- Surface: `--checkpoint-every-nt` (short form `-cent`), `LLAMA_ARG_CHECKPOINT_EVERY_NT`.
- Hook sites: `common/arg.cpp`, `common/common.h`, `tools/server/server-context.cpp`. Tests: none found. Doc: not documented.

### kv-head — `--kv-head`
- Hook table rows: 2 required.
- Surface: `--kv-head`, `LLAMA_ARG_KV_HEAD`. Hook sites: `common/arg.cpp`, `common/common.cpp`, `include/llama.h`, `src/llama-context.cpp`, `src/llama-cparams.h`, `src/llama-graph.cpp`, `src/llama-hparams.cpp` / `.h`. Help text and exact semantics were not read for this draft; purpose and tests: *(not determined here)*.

### fork-tools — standalone tools
- Hook table rows: none (see "What the check does not catch").
- `tools/kld-compare`, `tools/logits-dump`, `tools/mtp-export`, `tools/kv-mean-center`, `tools/llama-config-ui`, `tools/server` additions. Built through their `CMakeLists.txt`; no CI step runs them.

---

## F. CUDA-only knobs (no separate feature, but env-gated behaviour)

### cuda-l2-hint — L2 persistence hints
- Hook table rows: 3 required.
- Fork-owned file: `ggml/src/ggml-cuda/l2-hint.cuh`. Hook sites: `ggml/src/ggml-cuda/fusion.cu` (`ggml_cuda_l2_hint_for_node`), `ggml-cuda.cu` (`g_ggml_cuda_l2_hint`), `mmvq.cu`. Tests: none. Doc: none.

### cuda-batch-invariant — batch-invariant kernels
- Hook table rows: 3 required.
- Surface: env `GGML_CUDA_BATCH_INVARIANT`. Hook sites: `ggml/src/ggml-cuda/common.cuh` (`ggml_cuda_batch_invariant`), `fattn.cu`, `fattn-common.cuh`, `mmq-few.cu`, `mmvf.cu`, `ggml-cuda.cu` (`ggml_cuda_mul_mat`). Doc: `docs/development/kv-exact-tail.md`.

### cuda-topk-select — top-k selection kernel
- Hook table rows: 1 required.
- Surface: env `GGML_CUDA_TOPK_SELECT`. Fork-owned file: `ggml/src/ggml-cuda/top-k-select.cuh`. Hook site: `ggml/src/ggml-cuda/top-k.cu` (`ggml_cuda_op_top_k`). Doc: none.

### cuda-op-timing — per-op timing report
- Hook table rows: 2 required.
- Surface: env `GGML_CUDA_OP_TIMING`. Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_op_timing`, `ggml_cuda_graph_evaluate_and_capture`, `ggml_cuda_graph_launch_chunk`). Doc: `docs/development/flash-next-runtime-2612.md`, `docs/development/upstream-convergence-2026-12.md`.

### cuda-misc-knobs — other fork env knobs found in CUDA sources
- Hook table rows: none (see "What the check does not catch").
- `GGML_CUDA_ARN_PRE`, `GGML_CUDA_BATCHED_CPY`, `GGML_CUDA_FA_PAD72`, `GGML_CUDA_FA_PREFILL_F16`, `GGML_CUDA_GB10_*`, `GGML_CUDA_MMVQ_TALL_EXT`, `GGML_CUDA_PREFILL_COMPACT`, `GGML_CUDA_PREFILL_OPT`, `GGML_CUDA_Q1_BITSERIAL`, `GGML_CUDA_RMS_NORM_VECTOR`. Locations in `ggml/src/ggml-cuda/*`; none of these has a test or a doc on `main` *(not documented)*.

### cuda-sysmem-warning — shared system memory warning
- Hook table rows: 2 required.
- Hook site: `ggml/src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_op_offload_min_batch`; messages about shared system memory). Tests: none.

---

## G. CPU

### cpu-quant-kernels — fork CPU kernels for Prism / S1_32 types
- Hook table rows: 5 required.
- Surface: env `PQ2_SGEMM`, `GGML_S1_32_DOT`.
- Hook sites: `ggml/src/ggml-cpu/ggml-cpu.c` (type traits for each fork type) · `ggml/src/ggml-cpu/quants.c` / `quants.h` (`ggml_vec_dot_*_generic`) · `ggml/src/ggml-cpu/arch/x86/quants.c`, `arch/x86/repack.cpp`, `arch/arm/quants.c`, `arch/arm/repack.cpp` · `ggml/src/ggml-cpu/arch-fallback.h` (the fallback aliases for every arch; 67 mentions) · `ggml/src/ggml-cpu/repack.cpp` / `.h` (`repack_pq2_0_to_pq2_0_4_bl`) · `ggml/src/ggml-cpu/llamafile/sgemm.cpp` (`pq2k_sg_dpbusd`).
- Tests: `test-quantize-fns`, `test-backend-ops` (CPU vs CPU only). Doc: `docs/development/ternary-performance-tuning.md`.

---

## H. Other backends (type and op support is source-read; backends were not run)

### vulkan-fork
- Hook table rows: 4 required.
- Present: `GGML_OP_TURBO_WHT` (`turbo_wht.comp`, `pipeline_turbo_wht`), PQ2_0, PQ2_0M, PTQ1_0, PQ1_0, S1_32 `supports_op`.
- **Not wired although the shader files exist**: `dequant_tq4_1s.comp`, `mul_mat_vec_tq4_1s.comp`, `dequant_turbo3_0.comp` (they are not in the shader generator's type list in `vulkan-shaders-gen.cpp`).
- Doc: `docs/development/upstream-prism-convergence.md`.

### metal-fork
- Hook table rows: 2 required.
- Present: `kernel_turbo_wht`, PQ2_0 / PTQ1_0 / PQ1_0 / PQ2_0M kernels and `GGML_METAL_*` knobs (`ggml-metal-device.cpp/.m`, `ggml-metal-ops.cpp`, `kernels/mul_mv.metal`, `mul_mm.metal`, `quantize.metal`).
- Absent: TQ3_1S / TQ4_1S, turbo KV types, GDN raw-gate / rows variants (the last on purpose, per the 2026-12 doc).

### sycl-fork
- Hook table rows: 2 required.
- Present: PQ2_0 and PTQ1_0 XMX/DPAS paths, `w8a8`, `ptq1-t2`, `ternsycl`, fused GDN (`gated_delta_net.cpp`, `ggml_sycl_op_gated_delta_net_fused_cache`), FA decode (`fattn-dec.cpp`), many `GGML_SYCL_*` env knobs (see `ggml/src/ggml-sycl/`). Tests: none run in CI.

---

## I. Loader

### basalt-loader — `.basalt` model file as a second load format (loader only, on `main`)
- Hook table rows: 9 required.
- Fork-owned files: `src/llama-basalt.cpp` / `.h`, `src/basalt/` (MIT-licensed code taken from the Basalt engine, headers carry provenance; list in `src/basalt/PORTED.md`), `licenses/` entries.
- Hook sites: `src/llama-model-loader.cpp` (`llama_basalt_view`, `llama_model_loader::llama_model_loader`, `init_mappings`) · `src/llama-model-loader.h` (`BASALT_IDX_PACK`, `BASALT_IDX_DERIVED`) · `src/llama-moe-cache.cpp` (`basalt::` calls) · `src/llama-mmap.h` / `.cpp` (`llama_file::in_memory_t`, the region of the tensors derived at load) · `src/llama-context.cpp` (`llama_context::sched_copy_experts` copies experts from strided blobs: `src_stride`).
- Tests: `tests/test-basalt-view.cpp`. Doc: `docs/development/basalt-port.md`, `src/basalt/PORTED.md`, `NOTICE.md`.

---

## J. Branch-only features (`feat/basalt-port`; read from that branch)

The branch adds Basalt CUDA kernels behind the existing ggml ops (`MUL_MAT`, `MUL_MAT_ID`, `GET_ROWS`) and fusion entry points
in the CUDA graph loop. They are model-agnostic and engage on the type and the op pattern, not on the model name. Each
hook in an upstream-owned file has a row in the hook table (feature ids `basalt-*`, plus the branch's rows of
`moe-stream`, `moe-host-op`, `host-register` and `qwen4exp` noted in those entries); `src/basalt/PORTED.md` lists the same
hooks for the port. A new hook and its row go in the same commit.

### basalt-dense — row-scaled int8 dense mat-mul (round K1)
- Hook table rows: 8 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-dense.cu` / `.cuh`; vendored Basalt code under `ggml/src/ggml-cuda/basalt/`.
- Hook sites: `ggml/src/ggml-cuda/ggml-cuda.cu` — include of `basalt-dense.cuh`; `ggml_cuda_compute_forward`, `case GGML_OP_MUL_MAT` (`dst->src[0]->type == GGML_TYPE_I8` → `ggml_cuda_basalt_dense`); `ggml_backend_cuda_device_supports_op` (`case GGML_TYPE_I8` → `ggml_cuda_basalt_dense_supported`) · `ggml/src/ggml-cpu/ggml-cpu.c` (`[GGML_TYPE_I8]` in `type_traits_cpu`) · `ggml/src/ggml-cpu/quants.c` / `.h` (`ggml_vec_dot_i8_f32`) · `tests/CMakeLists.txt` (`test-basalt-dense`) · `tests/test-backend-ops.cpp` (`test_mul_mat_i8_rows`).
- Env: `LLAMA_BASALT_INT8_AS_Q8_0`, `BASALT_I8_RASTER`, `GGML_CUDA_BASALT_OFF`, `GGML_CUDA_BASALT_ON`, `GGML_CUDA_BASALT_LOG`.
- Tests: `tests/test-basalt-dense.cpp`; `test-backend-ops` `test_mul_mat_i8_rows`. Notices GPU fallback? Only on a GPU.
- Doc: `docs/development/basalt-port.md`, `src/basalt/PORTED.md`.

### basalt-wgemm — FP8 E4M3 weight mat-mul (decode and prompt)
- Hook table rows: 3 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-wgemm.cu` / `.cuh`.
- Hook sites: include of `basalt-wgemm.cuh`; `ggml_cuda_compute_forward`, `case GGML_OP_MUL_MAT` in `ggml-cuda.cu`: `ggml_cuda_basalt_wgemm_supported` / `ggml_cuda_basalt_wgemm`, `ggml_cuda_basalt_fp8_prompt_supported` / `ggml_cuda_basalt_fp8_prompt`, with the per-row scale `ggml_cuda_op_mul_mat_scale` after it.

### basalt-experts — grouped routed-expert FFN kernels
- Hook table rows: 5 required, 1 orphan row.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-experts.cu` / `.cuh`, `basalt-plan.cuh`, `basalt-mmq-prompt.h`.
- Opt-in `GGML_CUDA_BASALT_ON=mmqprompt` (design c, not yet measured): a chain of 17 tokens or more that the decode and FP4 prompt paths leave to ggml-cuda, of NVFP4 or MXFP4 SwiGLU experts whose products ggml-cuda's MMQ would run with 8-bit activations, runs Basalt's MMQ walk (moe_sort, q8_1 rows in expert order, Basalt's MMQ in place, the tail-scaled SwiGLU, the down product into ggml's rows); blobs, merged `gate_up` or a GGUF model's three tensors. Tests: `tests/test-basalt-mmq-prompt.cpp` (CPU) and `test_moe_blob`'s 8-bit prompt cases, `gguf_layout` among them (GPU).
- On by default, `a4x2prompt` (round K step 4): a prompt chunk of NVFP4 SwiGLU experts whose activations ggml-cuda's MMQ would round to 8 bits (a .basalt pack's experts ask for 8) runs on Basalt's FP4 prompt products with each activation row as two FP4 terms (about 8 bits, `fp4::Product::two`), a layer's experts in one launch per product, at the widths Basalt's two-term kernels take (n_ff 512, 1152 or 1536; n_embd 1536, 2048, 2304 or 2816). Engagement: `GGML_CUDA_BASALT_LOG=1` prints "a4x2prompt: moe_fp4 runs the NVFP4 experts with two FP4 terms ..." once; `GGML_CUDA_BASALT_OFF=a4x2prompt` keeps ggml-cuda's MMQ; `GGML_CUDA_BASALT_ON=a4prompt` takes one FP4 term.
- Hook sites: include of `basalt-experts.cuh`; `ggml_cuda_graph_evaluate_and_capture` in `ggml-cuda.cu`: at a `GGML_OP_MUL_MAT_ID` node, `ggml_cuda_basalt_try_experts(*cuda_ctx, cgraph, i)` consumes the gate, up, GLU, down chain · `test-backend-ops` `test_moe_blob`.

### basalt-factor — binary-factor (S1_32) routed experts of a decode window
- Hook table rows: 3 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-factor.cu` / `.cuh`.
- Hook sites: include of `basalt-factor.cuh`; `ggml_cuda_graph_evaluate_and_capture`: at a `GGML_OP_GET_ROWS` node, `ggml_cuda_basalt_try_factor(*cuda_ctx, cgraph, i)` (from the gate-up bank's pre-scale gather to the down bank's post-scale multiply) · `test-backend-ops` `test_factor_experts`.

### basalt-gdn — the gated DeltaNet prompt chain on Basalt's prompt kernels (round K2 step 4)
- Hook table rows: 7 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-gdn.cu` / `.cuh`.
- Hook sites: include of `basalt-gdn.cuh`; `ggml_cuda_graph_evaluate_and_capture` (`ggml_cuda_basalt_gdn_reset` before each graph; `ggml_cuda_basalt_gdn_take` and `ggml_cuda_basalt_gdn_begin`: the chain is recorded at its CONCAT, run at its last node, its other nodes skipped) · `ggml_backend_cuda_graph_optimize` (`ggml_cuda_basalt_gdn_add_alloc_deps` keeps the chain's inputs allocated to its last node) · `ggml/src/ggml-cuda/common.cuh` (`basalt_gdn` in `struct ggml_backend_cuda_context`) · `test-backend-ops` `test_gdn_prompt`.
- Engages on the ops and the geometry Basalt's kernels take (state 128, 16 key heads, 32 or 48 value heads, 4 conv taps, one sequence), above 32 tokens; at 32 and below ggml-cuda's own ops run. Only where the Basalt targets are built.
- Engagement: `GGML_CUDA_BASALT_LOG=1` prints a line when the chain runs; `GGML_CUDA_BASALT_OFF=gdnprompt` keeps ggml-cuda's ops.

### basalt-hcmix — the fused hyper-connection read (`GGML_OP_HC_MIX`, design f)
- Hook table rows: 20 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-hc.cu` / `.cuh`, `tests/test-hc-mix.cpp`.
- Hook sites: `ggml/include/ggml.h` and `ggml/src/ggml.c` (`GGML_OP_HC_MIX`, `ggml_hc_mix`) · `ggml/src/ggml-cpu` (`ggml_compute_forward_hc_mix` in `ops.cpp`/`ops.h`, the op's case and task count in `ggml-cpu.c`) · `ggml-cuda.cu` (include of `basalt-hc.cuh`; `ggml_cuda_compute_forward`: `ggml_cuda_basalt_hc_mix`; `ggml_backend_cuda_device_supports_op`: `ggml_cuda_basalt_hc_mix_supported`; `ggml_backend_cuda_buffer_free_buffer`: `ggml_cuda_basalt_hc_forget` drops the read's BF16 row-scale copies of a freed buffer) · `src/llama-graph.h` (`LLM_FUSED_OP_HC_MIX`), `src/llama-cparams.h` (`fused_hc_mix`, `auto_fhcm`), `src/llama-context.cpp` (the probe "fused hyper-connection read") · `src/models/models.h`, `src/models/qwen4exp.cpp` (`build_hc_mix_fused`, `hc_flush`) · `tests/CMakeLists.txt` (`test-hc-mix`).
- One op for a layer's hyper-connection read (the streams' mix, the RMS norm, the rank-256 down and up products, the inject), run on CUDA by Basalt's `hc_fp8_mix_read` in windows of 512 tokens; the CPU runs the reference. CUDA takes it at the compiled shape (width 2048, 4 streams, rank 256) with the matrices in device memory; elsewhere the probe turns the fused read off and the graph keeps the unfused ops. On by default where the Basalt targets are built.
- Engagement: `GGML_CUDA_BASALT_LOG=1` prints "hcmix: hc read runs ..." once; `GGML_CUDA_BASALT_OFF=hcmix` keeps the unfused ops.

### basalt-switches — round L's opt-in switches (the prefill ledger's rows)
- Hook table rows: 4 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-wgemm.cu` / `.cuh` (`ggml_cuda_basalt_sw_on`, `ggml_cuda_basalt_sw_use`, `ggml_cuda_basalt_sw_announce`, the table `k_basalt_sw`).
- Hook site: `ggml_backend_cuda_init` in `ggml-cuda.cu` (`ggml_cuda_basalt_sw_announce(device)`).
- A row's switch is a name in `GGML_CUDA_BASALT_ON`, decided only through `ggml_cuda_basalt_sw_on`. When a CUDA backend starts, each switch the variable names prints `ggml_cuda_basalt: NAME ON on device D: ...`, or `OFF` with the reason. Its uses print `ggml_cuda_basalt: NAME: N uses (M unit)` at the 1st, 2nd, 4th ... use, so a server killed without a clean exit still shows them, and `... uses in all` at exit. A job asserts the ON line and a use line.

### q8prompt — a prompt's I8 projections on Basalt's per-32 Q8 GEMM (round L, row 1)
- Hook table rows: 4 required.
- Fork-owned files: `ggml/src/ggml-cuda/basalt-dense.cu` (`basalt_q8_prompt_ok`, `basalt_q8_prompt`, the row-scale plane and the 2^-12 activation-scale kernels).
- Opt-in `GGML_CUDA_BASALT_ON=q8prompt`: an I8 MUL_MAT of 17 columns or more, K a multiple of 64, an even row count, runs on Basalt's `q8::gemm` (`ggml/src/ggml-cuda/basalt/src/prefill/q8_gemm.cu`), the activations rounded per 32 values as dense_sk's q8_1 rows; it takes the shapes before `i8prompt`. Numerics and speed only on the card; the CPU path does not change.

### qsaunion — QSA prompt attention on Basalt's block-union kernel (round L, row 2)
- Hook table rows: 6 required (round M: the q8_0 cache read in place through `ggml_basalt_glue::qsa_rows_q80`, qsarows' kernels, instead of a whole-cache FP16 copy; the other quantized types keep the copy).
- Fork-owned files: `ggml/src/ggml-cuda/basalt-qsa.cu` (the node match, `basalt_qsa_ids` for each query's cells in ascending order from `TOP_K_MASK`'s inputs, the identity page table, the FP16 pools); the ported `ggml/src/ggml-cuda/basalt/src/models/qwen4exp/kernels/qsa_prompt_union.cu` (unchanged) as target `ggml-basalt-prompt-union`, linked into ggml-cuda.
- Opt-in `GGML_CUDA_BASALT_ON=qsaunion`: a `FLASH_ATTN_EXT` of 17 queries or more whose mask is a `TOP_K_MASK` over a zero mask, head size 256, 8 query heads a KV head, Q F32, K and V of one type (F16 read in place; q8_0 read in place by qsarows' q8_0 kernels since round M; q4_0, q4_1, q5_0, q5_1 through ggml-cuda's FP16 converter, a whole-cache copy), scale 1/16, no ALiBi, softcap, sinks or exact tail, at most 393,216 cells and 2,052 cells a query, runs on Basalt's union kernel and its split-D fallback; anything else keeps FlashAttention. Numerics and speed only on the card; the CPU path does not change.

### hcprompt — a prompt's hyper-connection reads with a BF16 residual (round L, row 3)
- Hook table rows: 21 required.
- Fork-owned code: `ggml_hc_mix_bf16`, `ggml_hc_mix_res`, `ggml_hc_mix_mixed`, `ggml_hc_mix_inject` (`ggml/src/ggml.c`, the second form of `GGML_OP_HC_MIX`, op param 4 = 1; a read after a chain's first is a view of its result and runs in place); `ggml_compute_forward_hc_mix_bf16` (`ggml/src/ggml-cpu/ops.cpp`, the CPU reference); `hc_prompt_supported` and `hc_prompt_run` (`ggml/src/ggml-cuda/basalt-hc.cu`) and the shape glue `ggml/src/ggml-cuda/basalt/glue/qwen4exp_shape.cu` (Basalt's shape table is C++20, the glue file C++17); the probe `llm_fused_op_hc_mix_bf16_probe` and the cparam `fused_hc_mix_bf16` (`src/llama-context.cpp`, `src/llama-cparams.h`); the chain, the flush casts and the block tap's copy in `src/models/qwen4exp.cpp`; the ported prompt-chunk kernels `ggml/src/ggml-cuda/basalt/src/models/qwen4exp/prefill/kernels.cu` with the files their link needs (unchanged) as target `ggml-basalt-prefill-kernels`, linked into ggml-cuda.
- Opt-in `GGML_CUDA_BASALT_ON=hcprompt`: on a GPU layer, a fused read of more than 512 tokens with an inject matrix, n_embd 2048, hc 4 and a rank of a compiled pack shape (256 or 320), weights in device memory, runs on Basalt's `hc_read_f8`, `fp8_a8_gemm_f32` and `gr_up_mix_f8` with the residual in BF16 between reads; the context's probe (513 tokens a sequence, skipped when the ubatch holds 512 or fewer a sequence) turns the form off when the device refuses it, at INFO. The decode window and the head keep the F32 form (`hcmix`). Limits: a node reorder that ignores write-after-read (`GGML_CUDA_GRAPH_OPT=1`) is not safe with the in-place chain. CPU check: `test-hc-mix` (the form against the unfused ops, the in-place chain against separate reads); numerics against the CUDA kernels and speed only on the card.

### qsarows — the cell-ids QSA attention on Basalt's block-union kernel, q8_0 read in place (round M, prompt read)
- Hook table rows: 9 required; orphan table: 2 rows (`basalt-qsa-rows.cu`, `glue/qsa_rows_q80.cu`).
- Fork-owned files: `ggml/src/ggml-cuda/basalt-qsa-rows.cu` (the node match and its refusal reasons, `basalt_qsa_rows_lists`: each query's live cells compacted with its largest cell last, Basalt's `steps`); `ggml/src/ggml-cuda/basalt/glue/qsa_rows_q80.cu` (Basalt's `union_kernel` unchanged; its `union_attn_kernel` and `split_d_kernel` with the K and V rows staged from the q8_0 cache: 34-byte blocks copied whole and expanded to FP16 in shared memory with Basalt's exact-code trick) as target `ggml-basalt-qsa-rows`, linked into ggml-cuda. Switch entry `GGML_CUDA_BASALT_SW_QSAROWS` in `basalt-wgemm.cu` / `.cuh`.
- Opt-in `GGML_CUDA_BASALT_ON=qsarows`: a `ggml_flash_attn_ext_rows` node (the cell-ids path, `LLAMA_QSA_IDS=1`) of 17 queries or more, head size 256, 8 query heads a KV head, Q F32 in the graph's layout, K and V q8_0 rows (row 272 bytes, 16-byte aligned), scale 1/16, no ALiBi, softcap or sinks, a binary mask (`CAST(LOG(CLAMP(x, 0, 1)))`) beside the cell ids, runs on Basalt's union kernel and its split-D fallback; anything else keeps FlashAttention and prints `ggml_cuda_basalt: qsarows: not taken for <node>: <reason>` once a reason. Scratch from the pool: at most 4,096 queries a launch sequence, fixed size; nothing is converted or grows with the context. CPU check: `test-backend-ops -o FLASH_ATTN_EXT -p n_list=2304` (`test_qsa_rows`, 3 shapes: shared-block and scattered tiles, padding, masked entries, a query with no live cell); numerics against the CUDA kernels and speed only on the card.

### qsaselect — Basalt's prompt selection as one op, GGML_OP_QSA_SELECT (round M, prompt read)
- Hook table rows: 31 required (the two test files are held by their users' rows: the orphan table skips `tests/`); orphan table: 6 rows (the ported files, `basalt-qsa-select.cu`).
- Ported unchanged: `qsa_select.cu`, `qsa_topk_part.cu`, `qsa_select_wide.cu` and the headers `qsa_select.hpp`, `qsa_two_pass.hpp` under `ggml/src/ggml-cuda/basalt/` as target `ggml-basalt-qsa-select`, linked into ggml-cuda (Basalt's BF16 block scorer, its partitioned radix top-k and their fallbacks).
- Fork-owned code: `GGML_OP_QSA_SELECT` with `ggml_qsa_select` (the selection: I32 cell ids `[n_list, T]`, -1 for none) and `ggml_qsa_select_mask` (op param 0 = 1: the F16 mask, 0 or -inf) in `ggml/include/ggml.h` and `ggml/src/ggml.c`; the CPU reference `ggml_compute_forward_qsa_select` (`ggml/src/ggml-cpu/ops.cpp`: Basalt's step record, 64-bit keys, rule and cell order, the scores in FP32); the CUDA glue `ggml/src/ggml-cuda/basalt-qsa-select.cu` (the step record, the other sequences' blocks at -inf, Basalt's 24 MB score windows, the cell map, the ON/OFF line and the counter); `basalt_qsa_rows_mask_binary` (`basalt-qsa-rows.cu`) takes the op's mask; the cparam `qsa_select`, the probe `llm_fused_op_qsa_select_probe` and the counter `qsa_select_count` (`src/llama-cparams.h`, `src/llama-graph.h`, `src/llama-context.cpp/.h`); `build_qsa_ids` in `src/models/qwen4exp.cpp`.
- Graph switch `LLAMA_QSA_SELECT=1` (needs `LLAMA_QSA_IDS=1`): a prompt ubatch of 17 tokens a sequence or more takes the QSA layers' selection as one `ggml_qsa_select` instead of the cell-ids chain (the window loop of the indexer, `TOP_K`, `GET_ROWS` and the 512-wide nodes); decode and verify windows keep the chain. The context prints `llama_context: QSA selection op ON (...)` or `OFF (<reason>)` and `llama_context: QSA selection op: N ubatches, M layer passes, K tokens` at the 1st, 2nd, 4th ... ubatch and at exit; the CUDA backend prints `ggml_cuda_basalt: qsaselect ON on device D: ...` at its first support check and `ggml_cuda_basalt: qsaselect: N uses (M queries, W windows, B on the BF16 scorer)` at the 1st, 2nd, 4th ... use and `... uses in all` at exit. CUDA takes the op where Basalt's targets are built (`GGML_CUDA_BASALT_OFF=qsaselect` refuses it; the probe then turns the graph switch off). The kept cells differ from the chain's in one place: Basalt keeps the first `width - tail - 4(K - 1)` cells of the worst kept block where the chain keeps 512 whole blocks, so the op keeps at most 3 cells more, all of one block. Scratch from the pool: the step records (16 bytes a token), one window's scores (24 MB at most), the top-k's candidates (16 MiB at most); nothing grows with the context.
- CPU checks: `test-qsa-select` (the CPU op against a brute force of Basalt's rule in the token's own numbering, exact integer scores, 1 to 3 sequences, holes in the tail; the chain's cells all kept, at most 3 more of one block; the mask); `test-backend-ops -o QSA_SELECT` (6 cases: the card against the CPU reference, exact ids). Numerics against the card (BF16 operands) and speed only on the card.

### cuda-op-timing names — the op timing's rows by graph node (round M, prompt read)
- Hook table rows: 1 required (`GGML_CUDA_OP_TIMING_NAMES` in `ggml_cuda_op_timing`, `ggml-cuda.cu`).
- With `GGML_CUDA_OP_TIMING` and `GGML_CUDA_OP_TIMING_NAMES=1`, each row's key also carries the node's name without its `-<layer>` suffix (a fused group: its first node's), and the report lists 80 rows instead of 30; the header says `(by node name, GGML_CUDA_OP_TIMING_NAMES)`. For attributing rows that share an op, a type and a column count. Off by default; a measurement aid, not run on the card yet.
### pleprompt — a prompt's PLE block on Basalt's batch PLE kernels (round M, prompt read)
- Hook table rows: 15 required; orphan table: 3 rows (`basalt-ple.cu`, `glue/ple_batch.cu`, `glue/ple_batch_body.inc`).
- Ported: `ggml/src/ggml-cuda/basalt/glue/ple_batch_body.inc`, lines 5-10 and 60-160 of Basalt's `native_ple_postops_body.inc` unchanged (`gate_norm_kernel`, `rms_gated_kernel`, `conv_residual_batch_kernel` and their helpers), included once per hidden size (2048, 2560) by `glue/ple_batch.cu` (target `ggml-basalt-ple`, linked into ggml-cuda; fork code: the launches as Basalt's `native_ple_postops_batch` makes them, and one kernel that writes the state and the chunk's normalized rows for the conv-state store in place of Basalt's `history_batch_kernel`).
- Fork-owned code: the internal op `ggml_internal_ple_post` (a `GGML_OP_CUSTOM` node with that id, no new op number) with its CPU reference `ggml_compute_forward_internal_ple_post` (`ggml/src/ggml-cpu/ops.cpp`) and its card form `ggml/src/ggml-cuda/basalt-ple.cu` (entry in `internal-ops.cu`); `build_ple` in `src/models/qwen4exp.cpp` builds it for a prompt ubatch of one sequence and 17 tokens or more (4 streams, conv kernel 4, n-gram 3, hidden size 2048 or 2560, F32 streams) where the layer's GPU device takes it, and writes the conv state from its output; with `rs_replay` (a drafter loaded) the op's state is the window after the kept tokens (`rep_cols_p`, gathered channels first and transposed) and the replay store's columns come from the op's rows through a transposed view; the generic nodes otherwise.
- Opt-in `GGML_CUDA_BASALT_ON=pleprompt`: the ON line `ggml_cuda_basalt: pleprompt ON on device N` at load, uses counted in tokens (`ggml_cuda_basalt: pleprompt: N uses`). Without the switch the card refuses the op and the graph keeps the generic nodes.
- CPU checks: `test-ple-post` (the CPU op against `build_ple`'s nodes in double: the streams and the conv-state rows, 40, 5 and 21 tokens, both hidden sizes; the replay form's gather and store against the generic `[window | x]` columns, 40, 17 and 33 tokens, and bit for bit: the store's window columns are the cache's own bits, its x columns the op's rows copied without arithmetic); `test-backend-ops -o ggml_internal_ple_post` (3 cases: the card against the CPU reference).
### gdnreplay — the GDN chain of the replay graph a drafter forces, on Basalt's prompt kernels (round M, prompt read)
- Hook table rows: 9 required (the switch and its id, the opt-in checks, the use counter, the replay-state call and its definition and declaration, the matcher's CONT case, the test cases).
- With a DFlash2 drafter loaded (`n_rs_seq > 0`, `cparams.rs_replay`) qwen4exp builds a prompt chunk's GDN layer with `build_conv_state_replay` and `build_recurrent_attn_replay`: the conv row `[window | pending]` channels first, the window after the kept tokens gathered (`get_rows` with `rep_cols_r`/`rep_cols_p`), CONCAT along dim 1 with x, the conv input `cont(transpose(cols))`, and GATED_DELTA_NET with the pending k/v/g/b and `n_rep` (not keep for a chunk of more than `n_rs_seq + 1` tokens). `basalt-gdn`'s matcher (`match(..., replay_ok)` in `basalt-gdn.cu`) takes that form with the switch: the kept tokens are replayed into the state by ggml-cuda's own replay-only launch (`ggml_cuda_gated_delta_net_replay_state`, `gated_delta_net.cu`), the window is transposed into Basalt's history, and Basalt's `gdn_recurrence` runs the recurrence, the closing norm and the gate; the final state is stored as in `basalt-gdn`.
- The drafter's inputs stay on ggml-cuda's nodes: the CONCAT, the conv input, SSM_CONV, SILU, the q/k L2 norms, the conv-window store and the pending k/v/g/b stores run as without the switch (the matcher does not take them and `exclusive()` leaves their readers free), so the rows written for the replay are the generic nodes' rows. The GDN output and the final state are Basalt's arithmetic (rounding differs from ggml-cuda's, as in `basalt-gdn`).
- Opt-in `GGML_CUDA_BASALT_ON=gdnreplay` (needs `basalt-gdn` on, i.e. not `GGML_CUDA_BASALT_OFF=gdnprompt`): the ON line `ggml_cuda_basalt: gdnreplay ON on device N` at load, uses counted in tokens (`ggml_cuda_basalt: gdnreplay: N uses (M tokens)` at powers of two and `... uses in all (M tokens)` at exit); with `GGML_CUDA_BASALT_LOG=1` a line names the first chain. Without the switch the replay graph keeps the generic nodes.
- CPU checks: `test-backend-ops -o GDN_PROMPT` has 7 replay-form cases (`n_pend=8`, 2 tokens replayed; 32, 33 and 100 tokens with the sigmoid and GLU gates, 300 tokens with 48 value heads); the output holds the conv-window store, the state cell, the chain's output and the pending stores. On the CPU they check the graph and the CPU's replay; the card arm runs them against the CPU with the switch on.
### gdnreplaycut — gdnreplay's generic conv on the stored tokens only (round M, prompt read)
- Hook table rows: 5 required (the switch and its id, the opt-in check, the use counter, the reader check).
- With `gdnreplay`, Basalt's `gdn_recurrence` computes the conv itself, and the generic conv input (CONT), SSM_CONV + SILU and the q/k L2 norms of the replay graph remain only for the pending k/v stores, which read the first `min(T, n_pend)` tokens. With `GGML_CUDA_BASALT_ON=gdnreplay,gdnreplaycut` those nodes run ggml-cuda's own kernels and fusions (SSM_CONV + SILU, RMS_NORM + SCALE where the nodes are adjacent, as `ggml_cuda_try_fuse` fuses them) on the first `max(min(T, n_pend), 33)` tokens (33 keeps SSM_CONV on the same long-token kernel), and the q norm is not run (the GDN alone reads it). The rows the stores copy are the full run's rows bit for bit (per-token kernels). `prefix_readers_only` keeps the full run where any other node reads those rows.
- Opt-in, with `gdnreplay`: the ON line `ggml_cuda_basalt: gdnreplaycut ON on device N`, uses counted in tokens not computed (`ggml_cuda_basalt: gdnreplaycut: N uses (M tokens)`). Not run on the card in this round; no CPU test (the CUDA-only glue).
### shexpadd — the gated shared expert added to the routed sum in one launch (round M, prompt read)
- Hook table rows: 5 required (the switch and its id, the fusion and its call, the use counter, the rounding).
- Basalt's qwen4exp prompt `moe_combine` adds the shared expert and its sigmoid gate inside the experts' combine; the fork launches the routed weighted reduce, then MUL [ffn_shexp_gated] (shexp x the gate, `[n, T] x [1, T]`) and ADD [ffn_out]. With `GGML_CUDA_BASALT_ON=shexpadd`, `ggml_cuda_try_fuse` runs the MUL and the ADD that alone reads it as one kernel (`ggml_cuda_try_shexp_add`, `fusion.cu`): `dst = moe + shexp * gate` with the product and the sum each rounded (`__fmul_rn`, `__fadd_rn`) as ggml-cuda's MUL and ADD round them, so the rows are the unfused nodes' bit for bit; the gated rows are neither written nor read. F32, contiguous, at least 2 tokens; not where the output overlaps an input other than in place.
- Opt-in: the ON line `ggml_cuda_basalt: shexpadd ON on device N`, uses counted in tokens (`ggml_cuda_basalt: shexpadd: N uses (M tokens)`). Not run on the card in this round.


### basalt-build — the Basalt targets in the build
- Hook table rows: 11 required, 1 orphan row (design b: `ggml-basalt-prompt-attn` in `ggml/src/ggml-cuda/basalt/CMakeLists.txt`, Basalt's QSA prompt attention compiled and taken by the link check but not linked into ggml-cuda; the orphan row is its `qsa_prompt_attn.cu`).
- Hook sites: `ggml/src/ggml-cuda/CMakeLists.txt` (`dense_sk.cu` compiled with ggml-cuda; `add_subdirectory(basalt)`; `GGML_CUDA_BASALT_TARGETS` linked and `GGML_CUDA_BASALT` defined where the toolkit and the architectures allow them) · `src/CMakeLists.txt` (`llama-basalt.cpp`, `add_subdirectory(basalt)`, `llama-basalt-port`, `LLAMA_BASALT_CPU_POOL` for the hosted MoE's CPU expert pool, `llama-moe-tier.cpp` for the adaptive tier's ranking) · `tests/CMakeLists.txt` (`test-basalt-view`).
- CI builds the fork with the Basalt targets off; the local CUDA 13 build compiles them (see `docs/development/basalt-port.md`).

### Round K mechanisms in other features
- Prefill streaming (`moe-stream`): the ring's weight and input scales on the cache device in expert order (`get_stream_scales`), the stream-all size from Basalt's prefill (`kStreamAllMinDefault`, 2,048 tokens).
- Pinned model memory (`host-register`): the load log line is a warning and states that Windows counts the pinned host memory as shared GPU memory.
- Host timing (`host-timing`, 11 required rows): with `LLAMA_HOST_TIMING=1` the context prints on stderr, after each batch of 64 tokens or more and when it is freed (with `LLAMA_HOST_TIMING=N`, N > 1, also every N decodes), the main thread's time per ubatch in six parts (the batch's preparation in `decode` with the scheduler's reserve, graph build, the scheduler's reset and allocation, the inputs, the compute call, the outputs); a second line gives the same parts for the decodes of one token (a draft's), the device waits in `synchronize`, and both lines say why a graph was not reused and whether the context is the target or the draft; a third line splits the batched graphs' compute call into the MoE cache's begin and the scheduler's call (with its splits) and gives the inputs of the ubatches of more than one token by input class (round K3, D3). Hooks in `llama_context::process_ubatch`, `decode`, `graph_compute`, `synchronize`, the constructor and destructor, `struct host_timing` in `src/llama-context.h`. Off by default; measured in round K3 (ledger rows P9 and D3 of the Basalt port, design a). Engagement: stderr line `llama_context: host timing (LLAMA_HOST_TIMING): ...`.
- Server step timing (`step-timing`, 7 required rows): with `LLAMA_SERVER_STEP_TIMING=N` the server prints on stderr, every N decode-loop steps that verify a draft, the step's host time in parts that add up to the time from the previous step's end: loop gap, draft, checkpoint, batch build, render, target decode call, target wait, draft-context process, decode rest, verify sampling, post rest, and the queue yield (`yield_to_queue`'s hand-off to its worker thread, outside the work it runs), with the drafted and accepted tokens a step. Hooks in `tools/server/server-context.cpp` (`update_slots`, `pre_decode`, `decode`, `post_decode`). Off by default; measured in round K3 (ledger row D3 of the Basalt port). Engagement: stderr line `server step timing (LLAMA_SERVER_STEP_TIMING): ...`.
- CUDA graph padding (`cuda-graph-pad`, 1 required row): `ggml_cuda_graph_update_required` compares each node's `ggml_tensor` bytes with the last capture's. The 4 bytes after `type` are padding, and `ggml_new_tensor_impl` assigns a compound literal that MSVC builds on the stack, so they hold stack leftovers; a rebuilt but identical graph then compared as changed and its CUDA graph was captured again. The fork zeroes them in the copy before the compare. Measured in round K3 (ledger row D3): on a build where the MTP draft graph's `ffn_moe_logits-40` node drew changing leftovers, the graph was re-captured about every other step (336 warmup resets in 1,200 tokens against 24) and the draft took 3.2 to 3.9 ms a step instead of 2.1; with the fix both builds show 24 resets and a 2.1 ms draft. Always on; hook `ggml_cuda_graph_update_required`. Engagement: with `GGML_CUDA_GRAPH_DEBUG=1` and `-lv 5`, the count of `CUDA graph warmup reset` lines.
- Draft-time PLE prefetch (`spec-prefetch`, 15 required rows): Basalt's `prefetch_ple` (`decode/mtp/draft.cpp`). `llama_prefetch_tokens(ctx, seq, pos, tokens, n, i_first)` starts reading in the background what decoding those tokens will need from host memory (`llama_model::prefetch_next`, a no-op by default); qwen4exp hashes the tokens' n-gram rows (predecessors from the KV cells, then the tokens themselves) and hands an mmap'd table's rows to `llama_prefetch_async` (a background thread on Windows, where `PrefetchVirtualMemory` waits until the reads are under way; `madvise` elsewhere) or a streamed table's to its prefetch. The MTP draft calls it with the anchor once the first step is launched, with each draft once the next step is, and with the last draft when the draft ends; the verify's `set_input` then skips the rows whose reads are under way (`take_unread`, by the async call's ticket). Measured in round K3 (ledger row D3, tier64k conv, ABBA): the verify's PLE input 0.69 to 0.74 ms -> 0.11 to 0.14 ms, the target decode call 1.58 to 1.66 -> 1.05 to 1.37 ms (the gather now waits on the last draft's reads instead, +0.2 ms in the scheduler call). On by default; `LLAMA_SPEC_PREFETCH=0` turns it off. Engagement: with `LLAMA_HOST_TIMING`, the `llm_graph_input_qwen4exp_ple` input time of the target context.
- Batched host-input upload (`host-upload`, 18 required rows): Basalt's mapped segment copy (`copy_i32_segs_from_mapped`, `src/kernels/cuda/elementwise.cu`) for the scheduler. The small inputs of a split (up to 64 KiB each) that live in the host buffer type of the split backend's device are queued (`ggml_backend_sched_queue_host_upload`) and copied by one launch of the backend's `ggml_backend_host_upload_batch` (ggml-cuda: `host-upload.cu`, a thread per word or byte reading pinned memory through unified addressing), not by one `set_tensor_async` call each. A client that calls `ggml_backend_sched_set_deferred_host_uploads` (llama's scheduler) promises to call `ggml_backend_sched_wait_host_uploads` before it writes the inputs again (llama does, before `set_inputs`); the scheduler then records an event after the launch instead of waiting, and waits for it before another backend's split, a reset, an allocation or on free. Measured in round K3 (ledger row D3, tier64k conv): the input copies of the verify graph (22 inputs) 0.127 -> 0.021 ms and of each MTP draft graph (14 inputs) 0.094 -> 0.037 ms; the target decode call -0.35 ms and the draft -0.20 ms a step; plain ABBA 13.13 -> 12.54 ms a step. KLD against one copy call each (2 x 4,096 tokens in ubatches of 512): 0.000000, the same as the floor. On by default; `GGML_SCHED_HOST_UPLOAD_BATCH=0` turns it off, `=1` keeps the wait after the launch. `=3` (opt-in, prefill row 5, ledger row P14; `defer_all` in `ggml_backend_sched_compute_splits`) defers every async host read of a split the same way, the large inputs too (a prompt piece's masks), and does not drain the split backend before the uploads: they queue on its stream behind its earlier work. Engagement: with the pre-commit scheduler probe only (the input copies' time); a backend without the entry point copies as before.
- Deferred PLE gather (`ple-defer`, 13 required rows): for ubatches of up to 16 tokens, qwen4exp's n-gram rows are read and dequantized by a worker thread (`src/llama-host-rows.cpp`) while the scheduler launches the graph, and the graph waits for them after layer 0 with `ggml_host_input_copy` (a mode of `GGML_OP_MOE_HOST`: a flag in mapped memory, a run counter in device memory, two slots and an acknowledgement), instead of a read in `set_input` and a CPU get_rows split before the launch (Basalt's deferred gather in `run_slot_segs`). A failed compute withdraws what the device did not take (`llm_graph_input_i::compute_failed`). Measured in round K3 (ledger row D3, tier64k conv, greedy): the PLE input 0.40 -> 0.01 ms a verify, the target decode call 0.995 -> 0.553 ms a step; KLD with the experts on the CPU (CPU splits after the wait) identical to the base (same top 100 %, the spread is the base file's rounding), with the hosted MoE 0.01607 against the 0.01542 floor. On by default; `LLAMA_PLE_DEFER=0` reads the rows before the launch, `LLAMA_PLE_DEFER_TMP=N` prints the worker's parts and the device's wait. Engagement: the PLE input's time in `LLAMA_HOST_TIMING`.
- Lean greedy backend chain (`greedy-lean`, 6 required rows): with backend sampling (`-bs` or the request's `backend_sampling`), a sampler chain that ends in greedy and whose other samplers all keep the largest logit (top-k, top-p, min-p, temperature, temp-ext, or an empty one), and whose owner reads only the token (`llama_sampler_chain_set_token_only`, `src/llama-ext.h`; `common_sampler_init` marks its chain when the request has no `n_probs`), is built as the argmax of the logits only (`llama_sampler_chain_greedy_lean` in `llama_sampler_chain_backend_apply`): no top-k pass over the vocabulary on the device, and neither filtered logits nor candidates come back, only the token; `common_sampler_sample` returns a backend token that came without logits or probabilities before it sets any logits. An unmarked chain gives upstream's outputs (the first version made every such chain lean and broke upstream's `test_greedy_filtered` in `test-backend-sampler`, which reads a top-k chain's k filtered logits; CI skips that test, it needs a model: run it on the CPU with any small GGUF, all 21 tests pass). Ties follow the backend's argmax: the CPU's and CUDA's cluster argmax (`argmax.cu`) take the lowest token id, ggml-cuda's one-block kernel does not promise an order (upstream's test avoids ties). Measured in round K3 (ledger row D3, tier64k conv, greedy, -bs): the verify's sampling 0.19-0.20 ms on the CPU, 0.021-0.023 with the whole chain on the device, 0.016 lean; the outputs step 0.072 -> 0.036 ms a ubatch against the whole chain; the 4 x 248k raw logits are not copied back. The texts are sane: the conv fixture's first token is a near tie ("#" against "Storage", about 0.1 nats apart, and the logits move by that much with the hosted MoE's placement from one request to the next), and over 18 fresh servers "#" came first 12 times and "Storage" 6, host sampling among the 6 and the kernel making no difference (CUDA graphs on and off, both argmax kernels agreeing with a host argmax on every row of 64 calls). On with `-bs`; `LLAMA_SAMPLER_GREEDY_LEAN=0` runs the whole chain. Engagement: none logged.
- Cluster argmax (`argmax-cluster`, 3 required rows): ggml-cuda's argmax takes rows of 32,768 values or more (a vocabulary) on Basalt's greedy sampler kernel (`sample_greedy_cluster`, ported into `argmax.cu`): 8 blocks of 1,024 threads share a row in a thread-block cluster, four loads in flight a thread, the blocks' results merged in the first block's shared memory, the lowest index on a tie, 0 when no value is above -inf. It needs compute capability 9.0 or newer and code built for it; `argmax_cluster_launch` checks once per device and otherwise leaves the row to ggml's one-block kernel. Measured in round K3 (ledger row D3, greedy node traces, tier64k conv, -bs): ggml's kernel took 39 µs a 248,320-wide row, 157 µs a verify of 4 rows; the cluster kernel 6.5 µs for the 4 rows in one launch (with the batched greedy rows, `greedy-batch`). `test-backend-ops -o ARGMAX` adds 32,768 x 1, 131,077 x 3 and 248,320 x 4 (CUDA against the CPU, 10/10 pass on the card). On by default; `GGML_CUDA_ARGMAX_CLUSTER=0` keeps ggml's kernel. Engagement: the kernel's name in a node trace (`argmax_cluster_f32`).
- Batched greedy rows (`greedy-batch`, 6 required rows): when every output row of a ubatch has a lean greedy chain (`llama_sampler_backend_greedy_lean`: a token-only chain, see `greedy-lean`), `llm_graph_context::build_sampling` takes one `ggml_argmax` over the logits of all the rows (`sampled_greedy_rows`, `llm_graph_result::t_sampled_rows`) instead of a padded copy of the logits and a chain, an argmax and a token copy a row, and `llama_context::decode` copies the rows' tokens in one copy, as Basalt's verify launches its sampler once for the window. `test-backend-sampler`'s `test_multi_output_greedy_token_only` checks 4 rows in ubatches of 2 against a context without samplers (CPU, any small GGUF; also with the switch off). Measured in round K3 (ledger row D3, tier64k conv, greedy, -bs): a step's sampling on the card 165 µs of kernels and 4 token copies -> one 6.5 µs launch and one copy; the verify's sampling on the server's timer 0.21 ms with host sampling, 0.013 with `-bs`; the conv row, ABBA, 12.99 ms a step without `-bs` and 12.41 with it. On with `-bs` (`LLAMA_SAMPLER_GREEDY_BATCH=0` builds a chain a row). Engagement: one `argmax_cluster_f32` (or `argmax_f32`) launch a step in a node trace.
- Per-shape draft graphs (`mtp-shape-graphs`, 6 required rows): an MTP draft context's plain decodes of up to 16 rows run on one scheduler and graph per row count (`llama_context::mtp_chain_entry_for(n, true)`: the entries the chained drafts keep, here with the context's copy and realloc callbacks and deferred uploads; swapped in until the ubatch's outputs are read), as Basalt's drafter keeps one captured graph per row count. Before, the catch-up batch (accepted + 1 rows) and the one-row drafts replaced each other's graph every step. `test-mtp-chain` repeats the loop's decodes on a context with them off: the logits and h_nextn rows equal bit for bit, and the loop builds 5 graphs over 52 decodes of 6 row counts (25 without them) (CPU, the random Qwen3.5 MTP model). Measured in round K3 (ledger row D3, tier64k conv, greedy, `-bs`, ABBA, two requests a server): the draft context reused 186 of 201 catch-up graphs and 395 of 399 one-row graphs (0 of 200 and 199 of 399 before); a step 11.68 -> 11.14 ms on warm requests, 12.60 -> 12.30 ms on the first request after load; card peak +20 MiB. On by default; `LLAMA_MTP_SHAPE_GRAPHS=0` keeps one graph. Engagement: the draft context's reuse counts on `LLAMA_HOST_TIMING`'s lines.
- CUDA graph recapture (`cuda-graph-recapture`, 5 required rows; the fifth, `GGML_CUDA_GRAPH_WHY=1`, logs the first node whose properties changed, for the first 24 changes): when a captured CUDA graph's properties change (a verify whose KV view grew by its 256-cell pad, or whose K pool grew), `ggml_backend_cuda_graph_compute` captures it again at once and updates its instances in place, instead of resetting the warmup and running the graph eagerly until two calls agree; a graph that changed on 3 calls in a row without a stable launch falls back to the warmup (`ggml_cuda_graph::n_changed`). Measured in round K3 (ledger row D3, tier64k conv, greedy, `-bs`): graph-level traces, the eager verify steps after a growth (17-31 ms more each, one or two a growth) are gone; a growth's steps cost about 0.39 -> 0.28 ms a step on average; the target decode call on the step timer 0.70 -> 0.43 ms a step; ABBA rows (two requests a server) -0.69 and -0.01 ms a warm step in two runs. On by default; `GGML_CUDA_GRAPH_RECAPTURE=0` keeps the warmup after every change. Engagement: `cudaGraphExecUpdate` calls and no run of eager `cudaLaunchKernel` calls on the step after a growth in a graph-level trace. No CPU test: the path exists only with CUDA graphs on the card.
- Hosted MoE graph start (`moe-host-op`, 8 required rows): the start of a hosted graph (`hosted_begin`) keeps a reused graph's hosted layers from its last start (`llama_context::process_ubatch` calls `hosted_reuse` in its reuse branch; up to four graphs are kept by address), rebuilds and uploads only the residency rows of the layers whose slot map changed (`moe_cache_lru::touch` marks a layer at every slot-map write; `tier_place` too) or whose held slots landed, and the adaptive tier's next round is ranked in `llama_context::synchronize` (`hosted_wait`) once the host thread has served the last graph's layers, while the device finishes that graph (Basalt's `rank_ahead`); the round takes the ranking only if `g.lru.gen` is unchanged. Measured in round K3 (ledger row D3, tier64k conv, probe build): the start 0.19 -> 0.036 ms a hosted graph (scan 0.06-0.08 -> 0.000, residency 0.034-0.037 -> 0.013-0.015 with 13-19 of 40 layers rebuilt, its upload 0.019-0.024 -> 0.011-0.013, ranking 0.03-0.05 -> 0 at the start, 0.04 ms a graph during the device wait); 0 of 130 rounds differed when ranked again at the round (`LLAMA_MOE_AHEAD_CHECK` probe); KLD (hosted MoE, ubatches of 4, 2 x 4,096 tokens) 0.0147 against a floor of 0.0154 between two runs of the old start. On by default; `LLAMA_MOE_HOSTED_FAST` turns the parts off by bit (1 scan, 2 residency, 4 ranking; 0 is the old start). Engagement: the adaptive tier's stats line (`LLAMA_MOE_CACHE_STATS`) counts the rounds ranked while the host waited on the device.
- Full-speed scheduling of the hosted MoE's pool (`moe-host-op`, 1 required row): with `LLAMA_MOE_HOST_FULL_SPEED=1`, the host thread's constructor calls Basalt's `keep_full_speed` (Windows: `SetProcessInformation` with `ProcessPowerThrottling` off, so the CPU expert workers keep their speed and performance cores while the window is in the background). Measured in round K3 (ledger row D3, tier64k conv, ABBA): 13.65 and 13.77 ms a step on, 13.55 and 13.21 off, no gain; Basalt's own serve mode returns before the call. Opt-in. Engagement: a refusal is logged as `full-speed scheduling refused`.
- Staged batched copies (`staged-copy`, 1 required row and 1 orphan row): with `GGML_CUDA_STAGED_COPY_MIB=N`, the batched tensor copies that `batch-copy.cu`'s mapped-memory kernel does not take (the server's context checkpoints of a hybrid model) go through a page-locked staging buffer of at most N MiB per device, allocated once, instead of registering the host span on every call. Fork-owned files `ggml/src/ggml-cuda/pinned-staging.cu/.cuh`; hook `ggml_cuda_copy_tensor_n` in `batch-copy.cu`. CUDA only (HIP and MUSA build a stub that declines). Off by default; not yet measured. Engagement: none logged *(a trace shows no `cudaHostRegister` inside the checkpoint copies)*.
- Multi-stream plan (`stream-plan`, 2 required rows and 1 orphan row), first step: with `GGML_CUDA_STREAM_PLAN=1` the CUDA backend builds a plan for each distinct graph (fork/join regions of 2 to 4 branches, any node name, small side branches; upstream's `concurrent_events` take only the QKV fan-out of `attn_norm`), checks it against the allocator's placement before launch (two unordered nodes on different streams must not touch overlapping bytes; a conflict gets an event edge in graph order) and logs one line per graph ("stream plan: graph of N nodes: ..."). Nothing is launched differently yet. Fork-owned files `ggml/src/ggml-cuda/stream-plan.hpp` (CUDA-free) and `stream-plan.cu`; hook `ggml_backend_cuda_graph_compute`; test `tests/test-stream-plan.cpp` (CPU: regions, edges, the reuse and side-side conflicts and their fix).
- Shared expert on a second stream (`shexp-stream`, 16 required rows): Basalt's `sh_fork` (`decode/verify/record_layer.cpp`). In `ggml_backend_cuda_graph_optimize`, before upstream's plan, `ggml_cuda_shexp_stream_plan` (`ggml/src/ggml-cuda/shexp-stream.cu`) finds in each graph of up to 32 tokens with CUDA graphs on the MoE layers' regions: the join is the ADD `ffn_out-N` of the routed output and `ffn_shexp_gated-N`, the fork the last node both branches need (the walk stops at the previous join), the side branch every node only the shared expert needs; it adds allocation dependencies that keep both branches' tensors and every input from outside the region (the scheduler's split-input copies included) until the join. The regions are upstream's `ggml_cuda_concurrent_event` in a contiguous mode (`contiguous`, `side_last`): graph order kept, no fusion into the side branch or across the join, the validity check extended to the main stream's branch, the range that starts before, and a view made before the fork that both branches read; `ggml_cuda_shexp_stream_check` drops invalid regions one by one before a capture (upstream's check drops all). The second stream is created at the device's highest priority and every CUDA graph is instantiated with `cudaGraphInstantiateFlagUseNodePriority` (`ggml_cuda_graph_instantiate`). Measured in round K3 (ledger row V2, tier64k conv, `-bs`, ABBA against off): first request 11.25 -> 10.90 ms a step, warm 10.74 -> 10.38, card peak +6 MiB, KLD at -ub 8 within the floor. On by default; `GGML_CUDA_SHEXP_STREAM=0` turns it off, `GGML_CUDA_SHEXP_STREAM_PRIO=0` keeps the default priority; `GGML_CUDA_SHEXP_STREAM_ONLY=k` keeps the k-th region of a graph and `GGML_CUDA_SHEXP_STREAM_DUMP=k` logs its nodes (debugging). Engagement: kernels of the shared expert (`ffn_*_shexp`) on a second stream in a node trace; a dropped region logs a warning with its reason. No CPU test: the path exists only with CUDA graphs on the card.
- Basalt's GDN window and lazy commit (`gdn-basalt-window`, 25 required rows): Basalt's `gdn_window.cu` and `gdn_commit.cu` (ported unchanged in K0) as two ggml ops, `ggml_gdn_commit` (the previous window's accepted tokens folded into the state and the conv history, in place) and `ggml_gdn_window` (conv, q/k L2 norms, the gates from the hidden state, the recurrence and the gated norm; up to 16 tokens on `dec_gdn_rec` with the tokens kept pending until the next commit, more on `dec_gdn_gates` + `gdn_recurrence` in pieces of 256), with CPU references in `ggml-cpu/ops.cpp` and the CUDA glue in `ggml/src/ggml-cuda/basalt-gdn-window.cu`. With it the GDN layers' recurrent memory takes Basalt's rows (the state, then the conv history; the pending tokens instead of the replay rows); `llama_model::gdn_basalt_supported` (qwen4exp) decides before the memory is made (replay rows of up to 16 tokens, the GDN geometry and types, each GDN layer's device taking both ops). Measured in round K3 (ledger row V1, tier64k conv, `-bs`, ABBA against off): first request 11.16 -> 10.49 ms a step, warm 10.44 -> 10.25, step timer 10.84 -> 10.38 ms, card peak +63 MiB on average; KLD at -ub 8 above the floor (0.0246 against 0.0175 on the conv placement, 72 x 512; 0.0215 against 0 on a deterministic placement). Opt-in: `LLAMA_GDN_BASALT=1`; `GGML_CUDA_BASALT_OFF=gdnwindow` declines the ops (the support check then turns it off). Engagement: "gdn_basalt = true" at context creation, and with `GGML_CUDA_BASALT_LOG=1` the lines `gdncommit`, `gdnwindow` and `gdnwindowprompt`. Test: `test-backend-ops -o GDN_WINDOW` (9 cases against the CPU).
- Cumulative draft rule (`draft-cumulative`, 5 required rows and 1 orphan row): with `--spec-draft-cumulative` (env `LLAMA_ARG_SPEC_DRAFT_CUMULATIVE`), an MTP draft stops at the first draft j where the product of the bin table's acceptance rates of drafts 0..j falls below the request's threshold, instead of at `--spec-draft-p-min`; each verified window moves the threshold between 0.35 and 0.25 by the accepted drafts against the table's expectation. Ported file: Basalt's draft-rule header (header-only, kept byte-identical, named through `common/draft-cumulative.h`, MTP table as in Basalt; its cost-aware `DraftRule` has no caller yet; the CPU-bytes scale stays 1, since the fork does not set `draft_cumulative_cpu_mb`); hooks in `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), `common/common.h`, `common/arg.cpp`; test `tests/test-draft-cumulative.cpp` (CPU, values computed by hand). Off by default; not yet measured.
- DFlash2 context rows (`draft-ctx-rows`, 17 required rows): with `--spec-draft-ctx-rows` (env `LLAMA_ARG_SPEC_DRAFT_CTX_ROWS`), a DFlash2 head that scores a reduced vocabulary (a d2t map) also scores up to 1,024 tokens the conversations used that the vocabulary lacks: a request's prompt adds its latest 768 such tokens, each draft its anchor, the oldest replaced first (Basalt's `Dflash2CtxRows`, ported unchanged as `src/basalt/include/basalt/models/qwen4exp/decode/dflash2_vocab.hpp` with Basalt's test `tests/test-dflash2-vocab.cpp`). The draft context holds the ring (`llama_draft_ctx_rows_*` in `src/llama-ext.h`); the drafter's graph (`build_logits` in `src/models/dflash.cpp`) reads the target's head row of each slot's token (`ggml_get_rows`, which reads I8 rows on the CPU and CUDA), scales it by the row scale and sets the logit into the full-vocabulary logits beside the listed rows; an unused slot writes -inf to a token no row holds. The context refuses, with a warning, a drafter without d2t or a target head of another width or with an input scale. Engagement: "draft-dflash2: Basalt's context rows ON|OFF" at load, "draft context rows ON: ..." from the context (a llama INFO line, which llama-server's log drops; a refusal is a warning and shows), and "draft-dflash2 context rows: N tokens noted, D drafts, X drafted tokens from context rows, A of them accepted" at each request's start and every 256 drafts. Off by default; not yet measured on the card.
- DFlash2 drafter from the pack (`dflash2-pack-load`, 1 required row): `-md PACK#dflash2` loads a `.basalt` pack's DFlash 2 block drafter as the dflash model of its converted GGUF, with no GGUF on disk: `src/llama-basalt.cpp` (`split_part`, `plan_dflash2`, `add_draft_head`, `write_kv_dflash2`) places the `dflash2` section's tensors in place (BF16 norms and conv bases widened to F32 at load), derives `output.weight` / `output.scale` from the output head's int8 rows of `mtp/draft_vocab` and `d2t` from the vocabulary's ids, and writes the dflash keys from `meta.dflash2` (target layers + 1) with the target's tokenizer keys and the mask token; the loader opens the pack's file for a part's path. Check: `test-basalt-view PACK#dflash2 DRAFTER_GGUF` (every tensor and key against the converted drafter). Engagement: common's "loading draft model 'PACK#dflash2'" and "speculative decoding enabled: draft-dflash2".
- DFlash2 tap rows (`draft-tap-rows`, 15 required rows): `--spec-draft-tap-rows` (off by default) feeds the DFlash drafter only a text prompt's last 2,048 rows (Basalt's `kTapRows`): the server gives the prompt's last position before filling its batch (`common_speculative_prompt_end`), the drafter sets the target's per-sequence floor (`llama_set_embeddings_layer_inp_pos_min`; `extract_layer_inputs` copies only the rows at or past it) and skips the rows below it; a cached prefix that ends before the drafter's window is reused and the window restarts there instead of a full re-read. On only when every drafter layer attends at most 2,048 positions; no floor beside EAGLE3; media prompts give every row. Load line (common): "draft-dflash: Basalt's tap rows ON|OFF"; counters at each request's begin: "draft-dflash tap rows: N prompts, N prompt rows not fed to the drafter, N not copied by the target, N drafter windows restarted". The by-row copy runs only on a contiguous tensor in its backend's default buffer type (else the whole copy, the drafter still skips).
- Basalt's QSA form (`qsa-ids`, 18 required rows): `LLAMA_QSA_IDS=1` (off by default) makes qwen4exp's QSA layers attend each token's selected cells by id: the cache gives each token its visible pools as a range (`pool_range`, centre and count) instead of a mask row of n_pool entries; `build_qsa_ids` scores the pooled keys in windows of queries (256, doubled up to 4,096 while a window's scores and mask fit 64 KiB a token of the ubatch; `LLAMA_QSA_IDS_WINDOW` for a test; `LLAMA_QSA_IDS_SORT=1`, a test, lists each token's cells ascending, the mask path's sum order), takes each window's top blocks, and turns the picks' cells and the tail into a list of cell ids per token (padded to 256 with -1, masked -inf); `build_attn_qsa` attends each list (`build_attn_mha` with kv_rows). No QSA tensor has cells times tokens entries (the pool mask, the full score matrix and TOP_K_MASK are gone). Off with a K/V stream per sequence, without flash attention, with the exact KV tail, or where a device does not run the FlashAttention over K/V rows (the probe in `resolve_fused_ops`). Load line (stderr): "llama_context: QSA selected-cell attention ON|OFF (reason)"; counter: "llama_context: QSA selected-cell attention: N ubatches, N layer passes, N tokens" at powers of two and at exit.
- Shape graphs (`shape-graphs`, 5 required rows): `LLAMA_SHAPE_GRAPHS=draft,verify` (env, default neither). `verify`: a context's decode calls of at most 8 tokens (a verify window) run on one scheduler and graph per row count (`mtp_chain_entry_for(n, true, 8)`), as Basalt's verifier keeps one captured graph per window size; `draft`: a DFlash drafter context's decodes of up to 16 rows run on one per row count and kind (feature rows or tokens, outputs or not), so the verification rows it takes and the block it drafts stop rebuilding each other's graph every step. Not in MTP contexts (they have `mtp-shape-graphs`). Each entry has its own compute buffer. Lines on stderr: "llama_context: shape graphs: draft|verify ON|OFF (...)" at load; "llama_context: shape graphs: draft|verify: N uses, M on the entry's graph as it was, K entries" at the 1st, 2nd, 4th ... use and at exit.
- VRAM budget (`vram-budget`, 7 required rows): the server's final settle after its warm-ups (`llama_vram_settle_final(ctx_tgt, ctx_dft)`: every pending reserve of both contexts, then the elastic settle) prints "N MiB of VRAM free with everything loaded on DEV" (an error line below the reserve); the runtime guard before a decode (`LLAMA_ELASTIC_GUARD`, on with an elastic KV) reads free VRAM before each prompt batch and every 64 decode steps, the expert cache yields below the reserve and takes back 256 MiB above it; `GGML_CUDA_VRAM_TRACE=1` logs every pool growth and every graph's drop of free VRAM by node (diagnostic).
- Planned in round K, each with its rows when it lands: staging only the routed experts for prompt pieces below the stream-all size, page-locked input uploads without a blocking wait, and the plan's launch on several streams (change plans and designs in `docs/development/basalt-port.md`).

### Other branch changes
- `src/llama-basalt.cpp`, `src/llama-moe-cache.cpp` / `.h`, `src/llama-graph.cpp`, `GGML_CUDA_OP_TIMING` (a value above 1 sets the report interval), `LLAMA_MOE_CACHE_BLOBS` (env, branch only).
- Engagement: `GGML_CUDA_BASALT_LOG`, the "Basalt mechanism log" (printed through `basalt::log`), `GGML_SCHED_DEBUG=2`.
- Tests on the branch: `tests/test-basalt-dense.cpp`, `tests/test-basalt-view.cpp`, the `test-backend-ops` cases above; none would fail if a Basalt kernel fell back to the generic path, because the generic path is also correct (`GGML_CUDA_BASALT_OFF` selects it) *(inferred)*.
- `llama-fit-params --n-outputs-max N` (`common/arg.cpp`, hook row `fit-params-outputs`): the estimate reserves N output rows a batch, as a server does (`n_parallel x (draft tokens + 1)`), instead of `n_batch`; without it the estimate at a large `-ub` counts a logit row per prompt token (3.9 GiB at `-ub 4096` on a 248k vocabulary).
- `llama-fit-params --fit-print on --spec-type draft-mtp` (`tools/fit-params/fit-params.cpp`, `common/arg.cpp`, hook rows `fit-params-mtp`): after the target's line, a second line for the MTP draft context a server makes from the same parameters (`common_base_params_to_speculative`: its ubatch, `--spec-draft-n-ubatch`, one output a sequence, an inherited `--ubatch-fit-cells`); its model column repeats the weights it shares with the target.
- Doc: `docs/development/basalt-port.md`.

---

## K. Build

### windows-build — MSVC `ASM_MASM` project guard
- Hook table rows: 0 required, 2 known-loss.
- Surface: `ggml/CMakeLists.txt` `project("ggml" ...)`; policy `CMP0194`.
- Hook sites: `ggml/CMakeLists.txt`. `AGENTS.md` (non-regression item 12) says MSVC uses `ASM_MASM`; `main` has `project("ggml" C CXX ASM)` and no `CMP0194` block (known loss).
- Backends: n/a. Tests: none. Notices GPU fallback? n/a.
