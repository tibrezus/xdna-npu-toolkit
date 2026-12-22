# Model compiler device gate — `xdna-embed compile` on XDNA 1 (#175)

The device-bound half of #175's acceptance: the compiler's unit tests are
device-free (CI), and this is the recorded run that shows the produced kernels
run on the NPU and match the CPU reference (`cos > 0.99`).

**Device:** XDNA 1 (Phoenix, 5 AIE cols), firmware 1.5.5.391, inside
`containers/npu-stack` (image `xdna-npu-stack:46`, venv
`/venv/lib/python3.14/site-packages`). Everything ran in the container because
the host's XRT pair is ABI-mismatched (#46); `$XDNA_HOME` (`/xdna`) is mounted
read-only, so the compiled families went to a scratch `XDNA_GEMM_ROOT`.

Toolchain env (the contract `engine/compile.py#find_toolchain` checks):
`PEANO_INSTALL_DIR=$SP/llvm-aie`, `MLIR_AIE=/xdna/iron/mlir-aie/v132`,
`MLIR_AIE_DIR=$SP/mlir_aie`, `aiecc` on `PATH` (venv bin).

## Gate 1 — 384-dim BERT (the known shape family, local weights)

```
python -m engine.cli compile /xdna/weights/minilm --alias minilm-compiled --pooling mean
```

15.5 s wall for the four kernels (`whole_array` emit + Peano `mm.cc` + aiecc):

| kernel | K | N | xclbin |
|---|---|---|---|
| qkvfused | 384 | 1152 | 79215 B |
| o | 384 | 384 | 79215 B |
| ffn1 | 384 | 1536 | 79215 B |
| ffn2 | 1536 | 384 | 73839 B |

`xdna-embed list` shows `minilm-compiled ... 384 mean bert-384-1536`.
NPU (`bert-384-1536` family, 4 texts, batch padded to 64) vs CPU bf16,
pooling mean: **cos = [0.999307, 0.999362, 0.999328, 0.999582], min 0.999307**.

## Gate 2 — 768-dim BERT (a shape family that did not exist before)

`BAAI/bge-base-en-v1.5` (hidden 768, intermediate 3072, 12 layers, cls
pooling) — proves the generic forward and the compiler carry no 384 literal:

```
python -m engine.cli compile BAAI/bge-base-en-v1.5 --alias bge-base-npu --pooling cls
```

Family `bert-768-3072`; all four kernels 73839 B. Weights downloaded from the
HF hub by the existing `_resolve_weights` fallback (25 s of the 28.8 s total
first-call NPU embed; the kernels' device time is the remainder).
NPU vs CPU bf16, pooling cls: **cos = [0.998255, 0.998010, 0.998844, 0.998419],
min 0.998010**.

CLI smoke: `python -m engine.cli embed -m bge-base-npu -b npu --format json "a dog runs in the park"`
→ dim 768, eval 986.2 ms (one batch-64 padded forward, includes first-call
kernel/context load).

## What is NOT in CI

Both gates need `/dev/accel/accel0` and the IRON toolchain, so they stay
device-bound like the existing kernel builds (`iron/designs/build_*.sh`); CI
pins the compiler's device-free half (shape extraction, manifest validation,
the exact build argv, timeout taxonomy, the generic forward vs frozen algebra)
in `tests/test_compile.py`. No precision claim is made beyond the per-text
cosines recorded here.
