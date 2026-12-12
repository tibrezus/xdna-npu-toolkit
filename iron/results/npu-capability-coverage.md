# NPU capability surface — what this hardware can actually do

Measured on **this** Phoenix box (XDNA1, fw 1.5.5.391, 5 AIE columns) inside
`xdna-npu-stack:46` (mlir-aie 1.3.2, llvm-aie 22.0.0.20261209), against the
vendored upstream tree `~/source/NPU/iron/mlir-aie/v132`.

The point of this file: the repo ships GEMM-only kernels, but the toolchain's
capability surface is wider than that. Where a fusion would pay off, the
primitive already exists. Where it does not exist, we know we have to write
software. Both facts need to be checked, not assumed — and both were wrong in
this repo before this measurement.

## 1. Vector ops (not just GEMM) run on XDNA1

The vendored tree's `aie_kernels/aie2/` and `programming_examples/ml/` contain
kernels whose declared target is `NPU1()`, i.e. this device. We compiled and
**ran** the example design for each on the real NPU:

| op | source | on XDNA1 |
|---|---|---|
| rmsnorm | `ml/rmsnorm/` (`NPU1()`) | compiles and runs |
| layernorm | `ml/layernorm/` (`NPU1()`) | compiles and runs |
| rope | `ml/rope/` (`NPU1()`) | compiles and runs |
| swiglu | `ml/swiglu/` + `aie2/swiglu.cc` | compiles and runs |
| gelu | `ml/gelu/` + `aie2/gelu.cc` | compiles and runs |
| silu | `ml/silu/` + `aie2/silu.cc` | compiles and runs |
| softmax | `ml/softmax/` + `aie2/bf16_softmax.cc` | compiles and runs |

**This corrects an earlier belief recorded here**: that only `mm/conv2d/eltwise`
exist on XDNA1 and that transformer norms and activations needed AMD's licensed
Early Access tooling to obtain. They do not. `rmsnorm`, `layernorm`, `rope`
kernels and example designs are in the open tree, declare `NPU1()`, and execute
on this hardware.

**Important scope limit on that result.** Those upstream examples compile their
design and run the kernel; they do not numerically validate the output. `rmsnorm.py`
/ `rope.py` / `swiglu.py` contain no comparison against a reference — the
`print()` returns runtime/trace info, not a cosine. So what is established is
availability (the lowering succeeds, the kernel executes on the device), **not**
that their numerical result matches a torch reference. Any use of one of these
in our forward path needs its own numerical verification, at our shapes, before
it can replace the software implementation.

## 2. GEMM dtype matrix — what actually lowers, and where the boundary is

`aie_kernels/aie2/mm.cc` guards its body with `#ifdef`s that advertise seven
input/output combinations. **Five of them lower and run** at the shape the engine
uses; `i16 → bf16` does not lower at the tiles tested at any N. (`i16 → i16`
at wide N was never measured here — `accelerator-dtypes.md` records it as
"wide: not measured".) Measured at one shape in one run
(`whole_array`, `use_iron=1`, **M=4096 K=1024 N=4096**, tiles **64x64x32**,
`n_aie_cols=4`, `make clean` before each dtype so no stale object relinks):

| dtype_in → dtype_out | build | time | GOP/s |
|---|---|---|---|
| bf16 → bf16 | yes | **59.6 ms** | **576.2** |
| i8 → i16 | yes | 66.6 ms | 516.0 |
| bf16 → f32 | yes | 89.8 ms | 382.6 |
| i8 → i32 | yes | 95.6 ms | 359.5 |
| i16 → i32 | yes | 97.9 ms | 351.1 |

**bf16 remains the right dtype for this workload** — it is the fastest of the
five, by 10 % over i8→i16 and more over the rest. Quantising to the integer
engines does not buy throughput here; that matches the earlier AIE2 MMUL
hypothesis test, which also came back negative.

**This corrects an earlier claim in this repo**, which stated `i16→i32` and
`i8→i32` "do not lower at all" for wide N. They do lower: at N=4096, tiles
64x64x32, they compile and run at full speed. The boundary is **joint** in
(N, tile, dtype_in, dtype_out) — it is neither a dtype limit nor an N limit
on its own. Holding `dtype_in=i16` and tiles 64x64x32 fixed and sweeping N
and `dtype_out` (M=4096 K=1024):

| dtype_in | dtype_out | N=2048 | N=3072 | N=4096 | N=6144 | N=8192 |
|---|---|---|---|---|---|---|
| i16 | i32 | OK | OK | **OK** | fail | fail |
| i16 | bf16 | fail | fail | fail | fail | fail |

and at N=6144 with 64x64x32, `i16→i32` fails while `bf16→bf16` (measured
separately in the earlier sweep, 139.5 ms) succeeds — so dtype does matter at
that point too. Two corollaries: `i16 → bf16`, which `mm.cc` advertises, does
not lower at these tiles at **any** N; and a probe that changes dtype and
geometry together will blame the wrong variable. `iron/results/accelerator-dtypes.md`
is corrected to state the boundary rather than the dtype.

## 3. What is NOT available (as tested)

The same toolchain rejects fusions expressed on top of vector ops:

| attempt | outcome |
|---|---|
| `aie.broadcast` over a 16-elem vector | compiles |
| `aie.max` / `aie.min` (incl. reduce forms) | compiles |
| `aie.clamp` | compiles |
| `aie.exp` / `aie.tanh` | compiles |
| `aie.exp(x) * scale` | compiles |
| `aie.mm` fused with `aie.add` (bias, with `set_options(bias_add=True)`) | **4203** |
| `aie.mm` fused with `aie.max` (ReLU) | **4203** |

`4203` is the "no available kernel" code. Read this as: **the lowering gate
does not accept a GEMM fused with an eltwise op**, while it does accept the
eltwise ops alone and the GEMM alone. It is not evidence that GEMM+eltwise
fusion is impossible on hardware, and the probe used an untested hand-written
harness — if anyone needs this answer for design work, the follow-up should be
run against upstream `Kernel`/`ObjectFifo` idioms, where a working fused GEMM
would be an existence proof.

## 4. Consequences for our forward path

* **Software `rmsnorm` / RoPE are software for a reason we did not know.**
  Native kernels exist and run; they are unverified against our weights. If
  attention to the non-GEMM cost ever matters, the path is to verify and adopt
  those kernels, not to wait for AMD tooling.
* **The `+ffn1` fused FFN design is not the only fusion on the table**, and
  `swiglu`/`silu`/`gelu` fused kernels are available to express the activation
  inside a design rather than in torch.
* **GEMM + eltwise remains the real open question** — that is where the
  attention masking and final norm fusion would live, and it is where the
  toolchain says no.

## Reproduction

Vector ops (in the container, tree staged writable):

```bash
cd programming_examples/ml
python rmsnorm/rmsnorm.py  -d npu -s 64 -e 1024   # NPU1(), bf16
python layernorm/layernorm.py -d npu -r 64 -c 1024
python rope/rope.py -d npu -s 64 -e 128
python swiglu/swiglu.py -d npu -l 4096 -co 4
python gelu/gelu.py -d npu -l 4096 -co 4 -ch 1    # -ch must be 1 or 2
```

Dtype matrix: `make use_iron=1 dtype_in=<bf16|i16|i8> dtype_out=<bf16|i32|f32>
M=4096 K=1024 N=4096 m=64 k=64 n=32 n_aie_cols=4 build/final_4096x1024x4096_64x64x32_4c.xclbin`
— preceded by `make clean`, because the kernel object is named only
`mm_<m>x<k>x<n>.o` with no dtype in it, so a stale object relinks silently
under a new dtype.

## 5. hw_context capacity — the "4" in this repo's docs is wrong

Several places in this repo state that the amdxdna driver caps at **4
simultaneous `hw_context`s** (and that the 28-layer forward therefore cannot
have one context per layer). Measured: `pyxrt.device.register_xclbin` +
`hw_context` succeeds for **24 distinct xclbins held simultaneously** (that is
all the xclbins on this disk) and for **96 context objects** (reusing xclbin
UUIDs). Nothing failed at either count, so the 4 is not a registration limit.

What is real: **execution is serialised**. Enqueueing the four Qwen GEMMs and
waiting on all four together takes 102.6 ms; running the same four one at a
time takes 103.8 ms — no overlap. So the constraint on our design is not
context count, it is that kernels do not run concurrently on the columns.
The forward-path reason to share one context is overhead and memory, not a
capacity ceiling. Correct the wording wherever it appears.
