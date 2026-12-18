# Native vector-kernel adoption — #76 answered (rope verifies, rmsnorm cannot be adopted; NO kernel adopted)

Date: 2026-12-18. Phoenix NPU1 (fw 1.5.5.391, 5 AIE cols), run inside
`containers/npu-stack/` (`xdna-npu-stack:46`, mlir_aie 1.3.2, llvm-aie 22.0.0.20261209),
against the vendored tree `$XDNA_HOME/iron/mlir-aie/v132`. Built by
`iron/designs/build_vector_kernels.sh` (the direct Peano+aiecc path, NOT CMake).

## 0. The premise "blocked on a container rebuild" is FALSE (measured)

Issue #76's rebuild blocker is real for **CMake** (`mlir_aie_init.cmake` pins
`gcc-13`, then aborts on `/usr/lib/libxilinxopencl.a` — §1b of
`npu-capability-coverage.md` is accurate about that) but it was never the only path.
The pip wheels already carry Peano `clang++` and `aiecc`. `build_vector_kernels.sh`
emits MLIR from each example's `.py`, compiles the `aie2p` kernel `.cc` with
Peano clang++ at `--target=aie2-none-unknown-elf`, then `aiecc` -> xclbin + insts.
Reproduction, one line, inside the existing container:

    XDNA_HOME=/xdna OUT=/tmp/bvk iron/designs/build_vector_kernels.sh rope layernorm rmsnorm

Observed (this run):

| kernel | stage reached by the harness |
|---|---|
| rope | **xclbin + insts produced** (18649 B at the default `ROWS=1536`; 18585 B at the `ROWS=12288` Qwen-shape build in §1 — the size tracks the compiled row count) |
| layernorm | object compiles, **link fails** `ld.lld: error: undefined symbol: sqrtf` |
| rmsnorm | **does not compile** for AIE2 (`accum<acc32,16>::operator=` has no matching overload) |

So layernorm/rmsnorm stop exactly where `npu-capability-coverage.md` said (that file
was RIGHT about rmsnorm's compile and layernorm's LINK — only its *rope cost*
claim was wrong, corrected below). No container change is needed for vector kernels.

## 1. rope: verifies at Qwen shapes, but is SLOWER — not adopted

The kernel rotates **even/odd interleaved pairs** from a cos/sin LUT
(`aie2p/rope.cc`: `out_even = x_even*cos - x_odd*sin`, `out_odd = x_even*sin + x_odd*cos`);
`serve/qwen_forward.py:apply_rope` rotates **half-split** (`x1=x[...,:64]`, `x2=x[...,64:]`).

**The layout gap is FREE, not a cost** (this CORRECTS §1 of `npu-capability-coverage.md`,
which said the permutation was "a real cost, not a drop-in"). Permuting BOTH q and k by
the same head-dim permutation leaves `q @ kᵀ` **invariant** — measured on CPU:

    rope in permuted space == permutation of the software rope:  max|d| q = 0.000e+00  k = 0.000e+00
    attention scores (the consumer of q,k):                      max|d| = 1.137e-13

so the permutation is folded into the qkv GEMM **weight rows** (per head) at build time
— no runtime tensor permutation, no extra pass. The naive doubled-LUT figure (cos 0.615 here,
0.579 in the older record) is an artifact of applying NO permutation; with one, it is exact.

Numerical check, on-device, at Qwen's real head_dim (S=512 tokens x 24 heads = 12288 rows,
head_dim=128), the pair-permuted q/k fed in, un-permuted on the way out:

    cos(device rope kernel, Qwen half-split reference) = 0.99998972
    max abs diff = 9.19e-02   mean = 6.07e-03   (bf16; cos at tokens 0/128/256/384 >= 0.99998956)

IDENTITY-LUT sanity probe (cos=1,sin=0 -> out==in) at the SAME compiled row count:
max|out-in| = **0.0** (a first attempt reported garbage because the output uint16 was
`astype(bfloat16)`-converted instead of `.view(bfloat16)`-reinterpreted — a probe bug,
recorded here; the corrected figure is 0.0).

Timing, ONE interleaved run, best-of-6, never cross-run (the repo's own rule), at the
forward's real shape (B=64,S=64 x 24 heads = 98304 rows, head_dim=128):

    NPU rope kernel            :   16.3 ms
    torch bf16 apply_rope (the real baseline) :   12.3 ms
    ratio kernel/baseline      :   1.32x   (the kernel is SLOWER)

An earlier 0.71x "win" was measured against a **numpy float64** baseline — a strawman:
`apply_rope` runs torch **bf16**, not fp64. Against the faithful baseline the NPU kernel
loses. Verdict: **do not adopt rope** (a slower op to shave a third of a third of the forward
is not a win; and `#76` task-1's own rule "do not adopt a kernel for a win that does not
exist" fires).

## 2. rmsnorm: 113/forward, but CANNOT be adopted as-shipped — TWO reasons

(a) **It does not compile for AIE2** (table above) and there is NO aie1 copy
(`aie_kernels/aie1/` is empty).
(b) **It is the WRONG OPERATION even if fixed.** `rms_norm(input, output, cols)` takes
NO weight tensor and hardcodes `constexpr float gamma = 1.0f`, `epsilon = 1e-5f`. Qwen's
norms are AFFINE (measured `post_attention_layernorm.weight` spans -1.49..1.07; 56
norm tensors). A `gamma=1` kernel is not what Qwen does.

**The affine weight folds for free** — this is the durable finding, and it needs NO
rmsnorm kernel (CPU check, bf16 activations at H=1024):

    rmsnorm_affine(x,w) @ W   vs   x @ (w[:,None] * W).T   (then a gamma=1 rmsnorm)
    cos = 0.99999584   max|d| = 1.04e-02 (bf16 ulp at |out|~0.6)

So the per-column scale `w` folds into the FOLLOWING GEMM's weight rows; only the per-ROW
`inv_rms` scalar must be applied. eps mismatch is immaterial: `eps=1e-5` (kernel) vs
`1e-6` (Qwen) -> cos = **1.0000000000**, max|d| = 4.10e-07 (bf16 ulp). A gamma=1 rmsnorm
is scale-invariant per row (max|d| under row rescale 6.9e-06), which is why the fold is
safe. **No NPU vector op buys this**: the inv_rms is a per-row scalar the glue already
computes cheaply; moving the *multiply* to the NPU cannot beat the 12 ms rope-style
baseline above. Verdict: **rmsnorm not adopted**; fold is an option the forward already
has via `_FusedLinear`.

## 3. layernorm: link fails on `sqrtf` even via the open path

Object compiles; `aiecc` link aborts `ld.lld: error: undefined symbol: sqrtf`. Not adopted.
Qwen uses rmsnorm, not layernorm, in the hot path anyway.

## Decision

**No kernel adopted.** rope verifies but is 1.32x slower than the host op it would replace;
rmsnorm (the op that matters, 113 calls/forward) is the wrong operation and does not
compile for AIE2; layernorm does not link. `npu-capability-coverage.md`'s *availability*
table was correct; its *rope adoption cost* claim is measured false (the permutation is
free via weight-row folding) and is corrected in place there.
Cost split stays as §6 of that file (glue ~1/3 of forward); the piece that would actually
pay off is a fused attention, which §3 says the toolchain does not offer.
