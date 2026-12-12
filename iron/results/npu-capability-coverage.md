# NPU capability surface — what this hardware can actually do

Measured on **this** Phoenix box (XDNA1, fw 1.5.5.391, 5 AIE columns) inside
`xdna-npu-stack:46` (mlir-aie 1.3.2, llvm-aie 22.0.0.20261209), against the
vendored upstream tree `~/source/NPU/iron/mlir-aie/v132`.

The point of this file: the repo ships GEMM-only kernels, but the toolchain's
capability surface is wider than that. Where a fusion would pay off, the
primitive already exists. Where it does not exist, we know we have to write
software. Both facts need to be checked, not assumed.

This file has corrected itself more than once; the corrections are left visible
rather than silently rewritten, because each one is a measurement trap worth
remembering. Read the "corrected" paragraphs as part of the result.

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

## 2. GEMM dtype matrix — all seven combos lower; the cost is int32 *output*

`aie_kernels/aie2/mm.cc` guards its body with `#ifdef`s naming exactly seven
input/output combinations — `i8→i8`, `i8→i16`, `i8→i32`, `i16→i16`, `i16→i32`,
`bf16→bf16`, `bf16→f32`. (There is **no** `i16→bf16`; the build system emits
`-D${dtype_in}_${dtype_out}_ONLY`, and the iron wrapper rejects that pair with an
`AssertionError` before the compiler is even reached.) **All seven compile** at
M=4096 K=1024 N=4096, tiles 64x64x32, `n_aie_cols=4`.

Throughput, measured **interleaved inside one run** (15 rounds, all six kernels
warmed up first, minimum per combo — so drift cannot favour one dtype over
another):

| dtype_in → dtype_out | ms | GOP/s |
|---|---|---|
| i16 → i16 | **58.2** | **590.7** |
| bf16 → bf16 | 58.6 | 586.3 |
| i8 → i16 | 58.7 | 585.3 |
| bf16 → f32 | 94.9 | 362.2 |
| i8 → i32 | 101.0 | 340.3 |
| i16 → i32 | 106.1 | 323.9 |

`i8 → i8` is **not in the table**: in that run its xclbin compiled but the 7th
concurrent hw-context failed to create (`DRM_IOCTL_AMDXDNA_CREATE_HWCTX`). A
later single-context run reported 34.3 ms / 1003 GOP/s, which is **not comparable**
to the rows above (separate run) and is treated as suspect: an i8×i8 tile that
overflows 32-bit accumulation computes fewer real multiplications, and that combo
was never checked numerically.

Readings:

- **The three narrow-output combos are within 1 % of each other** — i16→i16, bf16→bf16 and i8→i16 are indistinguishable at this shape.
- **int32 output costs ~1.8×.** That is the dtype effect that actually matters here, and it is about the *output* type, not the input being quantised.
- **bf16 stays the dtype of choice** for a different reason than previously
  recorded: it ties the integer combos on speed (58.6 vs 58.2 ms, i16→i16 nominally
  fastest but inside noise) while carrying ~8 bits of mantissa instead of 15
  integer bits with no headroom — and i32 output, the usual way to recover
  accumulation headroom, is the expensive path.

**Two claims in this file were wrong and are corrected here.** (a) "bf16 is
the fastest of the five, by 10 % over i8→i16" — that came from **separate runs
per dtype**, and NPU timings drift by tens of percent between runs. Interleaved,
bf16 and i8→i16 are equal. (b) "`i16 → bf16` does not lower at the tiles tested
at any N" — that sweep requested a combination `mm.cc` never advertised, so the
failures were an unsupported-macro artifact, not a hardware finding. Same
methodology trap as before, one step worse: the probe asked a question the
harness could not answer.

The N-sweep below (tiles 64x64x32, `dtype_in=i16`, M=4096 K=1024) still shows
where the boundary is:

| dtype_in | dtype_out | N=2048 | N=3072 | N=4096 | N=6144 | N=8192 |
|---|---|---|---|---|---|---|
| i16 | i32 | OK | OK | **OK** | fail | fail |

`i16→i32` lowers up to N=4096 and fails at N≥6144, while `bf16→bf16` at N=6144
lowers (measured in the earlier sweep: 139.5 ms). So the boundary is **joint**
in (N, tile, dtype_in, dtype_out) — neither a dtype limit nor an N limit on its
own, and a probe that changes dtype and geometry together blames the wrong
variable. `iron/results/accelerator-dtypes.md` is corrected to state the
boundary rather than the dtype.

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

Dtype matrix: `make use_iron=1 dtype_in=<bf16|i16|i8> dtype_out=<bf16|i32|f32|i8>
M=4096 K=1024 N=4096 m=64 k=64 n=32 n_aie_cols=4 build/final_4096x1024x4096_64x64x32_4c.xclbin`
— preceded by `make clean`, because the kernel object is named only
`mm_<m>x<k>x<n>.o` with no dtype in it, so a stale object relinks silently
under a new dtype. Only the seven combos `mm.cc` declares are valid; an
unsupported pair fails with an iron `AssertionError`, not a lowering error.

The tree must be staged so the Makefile's relative kernel path resolves: it
looks up **four** levels from the design dir
(`programming_examples/basic/matrix_multiplication/whole_array` → `../../../../aie_kernels`),
so a working layout is `<root>/aie_kernels` next to `<root>/programming_examples`. A
tree copied to the wrong depth fails with `No rule to make target '.../mm.cc'`, which
looks like a capability failure but is not.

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

One limit that *did* show up, in case it matters: a bench run holding **seven**
compiled xclbins loaded at once failed at the 7th with
`DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed` — while 24 distinct xclbins
registered fine in the capacity probe. The difference is unexplored (device
memory for the loaded kernels vs. context count). If a design needs many
kernels resident at once, treat "it registered in a probe" as weaker evidence
than "it ran".

## 6. Cost split of the real Qwen forward — what the missing vector ops would buy

#76 asks whether adopting native rmsnorm/rope kernels is worth it. Measured first,
because the answer might be no: a 28-layer Qwen3 forward at batch 64 / seq 64
(5084 ms wall, 79.4 ms/text), with device calls timed at the single runner every
GEMM goes through, and host glue timed by wrapping the module-level functions the
forward actually calls:

| component | ms | share |
|---|---|---|
| device (112 GEMM calls, 29.6 ms each) | 3314 | 65.2 % |
| `rmsnorm` (113 calls = 28×{in_ln, q_norm, k_norm, post_ln} + 1 final_ln) | 750 | 14.8 % |
| `apply_rope` (56 calls = 28×{q,k}) | 456 | 9.0 % |
| host attention matmul + permute/repeat_interleave + elementwise mask | 474 | 9.3 % |
| `silu` | 53 | 1.0 % |
| `softmax` | 25 | 0.5 % |
| bf16 tensor↔numpy crossings (`_t2n`/`_n2t`) + `split` | ~12 | 0.2 % |

Readings:

- **The glue is a third of the forward**, not rounding error. rmsnorm + rope =
  1.21 s of 5.08 s. So the #76 premise ("if the glue is small, stop") does not
  fire: there is ~24 % of wall time in exactly the two ops for which native
  `NPU1()` kernels exist.
- **The host attention matmul is the other target, and the bigger single item
  after the GEMMs**: 15.0 GMAC per forward in fp32 on 8 CPU cores, while the same
  box sustains ~590 GOP/s bf16 on the NPU. A fused attention is where GEMM+eltwise
  lowering (item 3 above) would actually pay off — and that is the piece the
  toolchain currently says no to.
- These shares are a *single* measured run, so the ratios are trustworthy and
  the absolute ms are not comparable to any other run's numbers.

Adoption still requires the numerical check in #76 — availability (item 1) and
cost (this item) together only justify attempting it.
