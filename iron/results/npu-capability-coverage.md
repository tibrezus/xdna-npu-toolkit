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

**This section was wrong and is corrected below.** The original claim came from
running each example's `.py`, which only *resolves MLIR* — it never compiles the
kernel object, never produces an xclbin and never touches the device. Compiling
the kernels for AIE2 (`make devicename=npu build/<kernel>.o`) gives a different
answer.

The vendored tree's `programming_examples/ml/` ships these, all declaring `NPU1()`
or building with AIE2 flags:

| op | source | AIE2 kernel object | end-to-end xclbin | numerical check |
|---|---|---|---|---|
| rope | `ml/rope/` (`aie2p/rope.cc`) | compiles | **built, ran on device** | **cos = 0.99999022** ✓ |
| silu | `ml/silu/` (`aie2/lut_based_ops`) | compiles | **built, ran on device** | **cos = 0.99999666** ✓ |
| gelu | `ml/gelu/` (`aie2/lut_based_ops`) | compiles | not run | — |
| softmax | `ml/softmax/` (`aie2/softmax.cc`) | compiles | not run | — |
| swiglu | `ml/swiglu/` (`aie2/lut_based_ops`) | compiles | not run | — |
| layernorm | `ml/layernorm/` (`aie2p/layer_norm.cc`) | object compiles | **link fails**: `ld.lld: error: undefined symbol: sqrtf` | — |
| rmsnorm | `ml/rmsnorm/` (`aie2p/rms_norm.cc`) | **does not compile for AIE2**: `aie::accum<__acc32,16>::operator=` has no matching overload | — | — |

So on XDNA1: **rope and silu are genuinely available, correct, and verified
end-to-end**; gelu/softmax/swiglu have AIE2 kernel objects that compile but were
not driven end-to-end here; **layernorm and rmsnorm are not available as-shipped
for AIE2** — and rmsnorm is the one Qwen actually needs most (113 calls/forward).

**Why upstream's own tests cannot answer the Qwen question.** Each example ships
a `test.cpp` with a real per-element verifier (`verify_rmsnorm_kernel`, errors
counted), which is stronger than anything written here — but those verifiers
*hardcode their constants*: `constexpr float gamma = 1.0f`, `beta = 0.0f`,
`theta = 10000.0f`, and the kernel signatures take no weight tensor
(`rms_norm(input, output, cols)`, `layer_norm(input, output, cols)`). Qwen's
norm weights are affine (measured: `layers.0.post_attention_layernorm.weight`
spans −1.49…1.07, 56 norm tensors total), so a gamma=1 kernel is not the
operation Qwen performs, regardless of whether it compiles.

**Layout mismatch for rope — measured, not assumed.** `aie2p/rope.cc` rotates
**even/odd interleaved pairs** from a cos/sin LUT. `serve/qwen_forward.py:apply_rope`
rotates **half-split** (`x1=x[..., :hd/2]`, `x2=x[..., hd/2:]`). Running the
kernel against each reference at `dim=128`:

| reference | cos |
|---|---|
| kernel's own interleaved formula (θ=1e6) | 0.99999022 |
| Qwen's half-split layout | **0.579** |

**This paragraph's "a real cost" claim is measured FALSE (corrected, #76).** The
0.579 / 0.615 figures are what you get with NO permutation applied — an artifact. Permuting
BOTH q and k by the same head-dim permutation leaves `q @ kᵀ` INVARIANT (measured on CPU:
rope-in-permuted-space == permutation of the software rope to max|d| = 0.0; scores to 1.1e-13),
so the permutation is folded into the qkv GEMM **weight rows** at build time — a runtime-cost-free
rewrite, not "a real cost". With the permutation the on-device cos at Qwen's head_dim=128 is
**0.99998972** (12288 rows), i.e. exact to bf16. The permutation is free; the kernel is NOT
adopted for a DIFFERENT reason — it is 1.32x SLOWER than the host `apply_rope` it would
replace (measured, one interleaved run). See `iron/results/native-vector-kernel-adoption.md`.

Adoption therefore requires the permutation (folded into the qkv GEMM weight rows — free) AND
a kernel faster than the host op — and rope is not.

## 1b. The C++ verifiers are also unbuildable in this container

*Unbuildable via **CMake** only.* `make run` fails because it drives CMake. The pip wheels
already carry Peano `clang++` + `aiecc`, so the **designs** are buildable by emit-MLIR ->
Peano clang++ `--target=aie2-*` `.o` -> `aiecc` xclbin+insts — no CMake, no gcc-13, no
libxilinxopencl. That path is scripted at `iron/designs/build_vector_kernels.sh` and
reproduces the availability table above exactly (rope builds; layernorm stops at link on
`sqrtf`; rmsnorm stops at compile on `accum::operator=`). "Blocked on a container rebuild"
is therefore FALSE for the vector designs — see `iron/results/native-vector-kernel-adoption.md`.

`make run` (the CMake path) for these examples fails here:

* `programming_examples/mlir_aie_init.cmake` pins `CMAKE_C_COMPILER gcc-13` /
  `g++-13`; the image ships gcc 16.2.1 with no `gcc-13` on PATH.
* After symlinking `gcc-13`→gcc, CMake then aborts because XRT's exported target
  references `/usr/lib/libxilinxopencl.a`, which the image does not ship.

Workaround used: generate MLIR directly and call `aiecc` for the xclbin, then
drive it from pyxrt with the group-id convention from `runtime_lib/test_lib/xrt_test_wrapper.h`
(`group 1` = instructions, `3` = in1, `4` = in2, `7` = output; 5/6 scratch). Sizes must be
computed from the design's element counts — `pyxrt.bo.size` returns the requested
size, not the design's, so it cannot be used to discover buffers.

Two Makefile traps hit while doing this:

* `programming_examples/ml/*/Makefile` writes `-t ${trace_size}>$@` with no space,
  so with the default `trace_size=65536` the shell parses `65536>build/aie.mlir`
  as a file-descriptor redirect: `Bad file descriptor`. Pass `-t 0` or generate
  MLIR directly.
* rmsnorm/layernorm/rope hardcode `VPATH := aie_kernels/aie2p` (no per-device
  switch), while gelu/silu/swiglu/softmax switch VPATH on `devicename` and pick
  the AIE2 runtime. That is why the first group fails for AIE2 and the second does
  not.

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
does not accept a GEMM fused with an eltwise op expressed in the dialect**, while
it does accept the eltwise ops alone and the GEMM alone.

**That open question is now answered, and the answer is "yes, by a different
route"** — `programming_examples/ml/conv2d_fused_relu` is an existence proof.
It ships `VPATH := aie_kernels/aie2` (the AIE2 path, our device), its kernel object
`build/conv2dk1.o` compiles with `PEANOWRAP2_FLAGS`, and `build/final.xclbin`
(11145 bytes) builds for AIE2 here. Inside `aie_kernels/aie2/conv2dk1.cc` the
convolution and ReLU live in **one kernel body** — `acc.mac(in_a, in_b)`
accumulation with vector ops around it — written in C++, not requested as
`aie.mm()` + `aie.max()` in the IRON dialect. So the supported fusion route is
hand-written kernel source; the dialect-level fusion is what the toolchain
refuses. Caveat kept honest: this round confirmed that design *builds* for AIE2;
its numerical `test.py` run failed in this container on an API detail
(`'NoneType' object has no attribute 'load'`), so fusion-correctness is argued
from the kernel source plus the upstream example's own test intent, not re-measured
here.

**Scope of this section, corrected by #154.** The table answers one question: can the
DIALECT fuse a GEMM with an eltwise op (no, 4203). It does NOT follow that the attention
span is unavailable. As COMPOSED kernels its pieces build and run here:
`aie_kernels/aie2/softmax.cc` reaches a runnable xclbin (24505 B, symbol `softmax_bf16`,
which needs `aie_runtime_lib/AIE2/lut_based_ops.cpp` in the same archive for the bf16
exp LUTs), and `aie_kernels/aie2/mm.cc` builds a `bf16_bf16_ONLY` instantiation. See
`iron/designs/build_attention_gemms.sh`. What closes fused attention is the COST bound
in `iron/results/fused-attention-bound-measurements.md`, not this gate.

## 4. Consequences for our forward path

* **RoPE can come off the host; RMSNorm cannot (as shipped).** Rope is verified
   correct on this device and costs 456 ms/forward in torch — but it needs a
   half-split→interleaved permutation first (cos=0.579 without one), and the
   permutation has to be paid on the 28×2 q/k tensors, which is the same order
   as the win. RMSNorm — the bigger item at 750 ms — has **no AIE2-buildable
   kernel at all**, and the `gamma=1` design is not Qwen's affine operation
   anyway. Adopting it means *writing* an AIE2 kernel (or folding the weight
   into the GEMM), not adopting an upstream one.
* **Activations are already off the critical path.** `silu` measures cos=0.99999666
   and is verified, but it is only 53 ms of 5084 ms (1.0 %) — a native version
   cannot win more than that. Same for `gelu`/`softmax` (softmax 25 ms). Do not
   chase these for perf; the cost split in section 6 is the arbiter.
* **GEMM + eltwise as a *lowering* still fails** (4203), but the fusion question
   was framed too narrowly. `programming_examples/ml/conv2d_fused_relu` is an
   open, AIE2 (`VPATH := aie_kernels/aie2`) example that gets ReLU in the same
   kernel body as the convolution — done in the kernel's **C++ source** with
   `acc.mac(...)` accumulation and `aie::max`/vector ops around it, *not* as
   `aie.mm()` fused with `aie.max()` in the dialect. So the toolchain refuses
   the *dialect-level* fusion while the *hand-written kernel* route is the
   supported one. That is the path a fused attention (mask + softmax + V-mix)
   would have to take, and it is a bigger engineering commitment than picking a
   kernel off a shelf.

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

**Two claims in the readings above are corrected by #154** (`fused-attention-bound-measurements.md`).
(a) "15.0 GMAC per forward" counts `q @ k^T` ALONE. The attention span is TWO matmuls of the
same shape class (scores + `attn @ v`), i.e. **30.1 MMUL per forward** at Qwen's real
`NQ,NKV,HD,S,B = 16,8,128,64,64`. (b) "the piece the toolchain currently says no to" is NOT
a gate: composed kernels (aie2 `softmax_bf16`, `mm.cc` `bf16_bf16_ONLY`) BUILD and RUN on
this device -- `iron/designs/build_attention_gemms.sh` produces their xclbins. What closes
fused attention is COST: route A's amortized dispatch floor is ~100 us/job against a 13.7
us/job host break-even (7.3x over), and route B's flatten shapes sit at 46.5 MMUL/byte
(38 GOP/s) while paying an 8x (`NKV`) block-diagonal waste. Adopted: nothing.

Adoption still requires the numerical check in #76 — availability (item 1) and
cost (this item) together only justify attempting it.
