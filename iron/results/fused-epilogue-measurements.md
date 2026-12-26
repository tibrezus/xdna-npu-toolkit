# Fused activation epilogue on bf16 GEMM — measurement and decision (#176)

Date: 2026-12-22 (container `xdna-npu-stack:46`, device `/dev/accel/accel0`).
Machine: Ryzen 7 7840HS, Phoenix NPU1 (4 AIE columns used), firmware 1.5.5.391.
Scripts: `iron/designs/build_fused_epilogue.py` (codegen + build) and
`iron/designs/measure_fused_epilogue.py` (device harness).

## What was measured

The BERT FFN1 shape the engine runs: **M=4096, K=384, N=1536**, bf16 in/out,
whole_array `64x64x32` tile, 4 AIE columns (the published xclbin geometry).
Three kernels, same tile, same session, same weight matrix:

| variant | source | epilogue position |
|---|---|---|
| `unfused` | stock `aie_kernels/aie2/mm.cc` | none (current engine path) |
| `silu` | mm.cc + `fused_epilogue` (LUT `getTanhBf16`, the `silu.cc` formula) | wrapped around the accumulator vector at the `store_v` of the **last** k tile |
| `gelu` | mm.cc + `fused_epilogue` (LUT `getTanhBf16`, the `gelu.cc` formula) | same |

The kernel-side patch is `maybe_epi<EPI>(Cxx.to_vector<T_out>())` at all 32
`store_v` sites of the 4x4 bf16 template; `lut_based_ops.cpp` (the tanh LUT
tables) is compiled into the same translation unit. The emitter is patched at
build time to unroll `K // k` and call `matmul_epi` only on the last k tile.

**Trap found by the correctness check, not by timing:** the first version left
the stock `matmul` loop intact, so the epilogue ran on *every* k tile (6
partial accumulations activated in sequence) — wrong result (cos 0.72/0.77)
and 140–190 % slower. The fix is the last-k-tile-only call; the correctness
check below is what rejected the first version.

## Discipline (#156)

Conversions (bf16 inputs, reference outputs, host activations) and BO
allocations happen **outside** the timed region; 60 samples per variant,
**round-robin interleaved** (order reversed on odd rounds) in **one session**;
host `perf_counter` per call with the kernel's own sync; the spread is reported
(min / p25 / median / mean / p75 / max), not averaged away. No cross-session
ms comparison.

## Results (one session, 60 samples each)

Kernel only:

| variant | min | p25 | median | mean | p75 | max |
|---|---|---|---|---|---|---|
| unfused | 4.512 | 4.751 | **6.814** | 6.099 | 7.217 | 7.622 |
| silu | 7.826 | 8.177 | **8.436** | 8.416 | 8.593 | 9.209 |
| gelu | 8.725 | 9.139 | **9.347** | 9.499 | 9.707 | 13.274 |

Current engine path for the same layer = unfused GEMM + host
`torch.nn.functional.{silu,gelu}` on the returned 4096x1536 output, both timed:

| path | min | p25 | median | mean | p75 | max |
|---|---|---|---|---|---|---|
| unfused + host silu (`silu_path`) | 9.087 | 9.539 | **10.781** | 10.815 | 11.957 | 14.198 |
| unfused + host gelu (`gelu_path`) | 8.529 | 8.929 | **9.281** | 9.320 | 9.599 | 10.377 |

Accuracy (bf16, vs CPU fp32 reference and vs the torch host activation):

| variant | cos vs CPU fp32 | cos vs torch host act | max abs diff vs act(unfused) |
|---|---|---|---|
| unfused | 0.999890 | — | 0.0 |
| silu | 0.999860 | 0.999932 | 0.015625 (1 bf16 step) |
| gelu | 0.999905 | 0.999963 | 0.015625 (1 bf16 step) |

## Decision: NOT adopted

- **GELU fusion does not win.** The shipped BERT path applies GELU
  (`engine/npu_bert.py`: `torch.nn.functional.gelu` on the ffn1 output). Fused
  GELU median 9.347 ms vs current path 9.281 ms = **+0.7 % slower**, with the
  two spreads overlapping (fused max 13.274 vs path max 10.377). The LUT tanh
  epilogue costs +37 % on the kernel itself over the unfused GEMM.
- **SiLU fusion wins against the host path** (8.436 vs 10.781 ms median,
  **-21.7 %**), but **Correction (2026-12-26): the earlier claim "no shipped
  model uses SiLU" was false** — the frozen Qwen3-Embedding-0.6B path
  (`serve/qwen_forward.py`) uses SiLU/SwiGLU. That path is frozen provenance
  (ADR-0001) with a different GEMM shape, so this BERT-shape kernel cannot be
  substituted there; the BERT family uses GELU. Turning a win on a model that
  cannot use it into runtime complexity is not justified; the `silu` variant
  stays reproducible from the scripts above if a SiLU encoder family is added.
- `engine/compile.py` keeps the stock `mm.cc` kernel (no `EPILOGUE_` macro,
  no `matmul_epi` symbol).

## Dtype / batch schedule evaluation (#176 second bullet)

- **dtype: bfloat16 stays.** Interleaved one-session measurements in
  `iron/results/accelerator-dtypes.md` at the engine's tiles: `bf16 -> bf16`
  586.3 GOP/s vs `i16 -> i16` 590.7 GOP/s (within 1 %), while bf16 keeps ~8
  bits of mantissa; `i16 -> i32` / `i8 -> i32` sit at 323.9 / 340.3 GOP/s and
  hit a lowering boundary at N=6144 with 64x64x32 tiles. Wide-shape bf16 at
  M=4096 reaches 922 GOPS (`iron/results/npu-dispatch-optimization.md`, find-
  ings). No dtype change is proposed.
- **batch: 64 is the compiled shape, not a tunable.** `engine/npu_geometry.py`:
  `NPU_COMPILED_M = 4096`, `NPU_MAX_SEQ = 64`, `NPU_BATCH = 64`; a different
  seq/batch requires its own compiled xclbin and the adapters refuse otherwise
  (`validate_model_spec`). The fused epilogue does not change that geometry.
