# Fused attention at Qwen shapes: the routes, and the bound that closes them

Issue #154, continuing #76 (which closed rmsnorm/rope/layernorm and named this as the
remaining item in the cost split). Predecessors **#21 (O4: attention fusion on-device,
QKV->scores->softmax->ctx->O, using `ml/softmax`)** and **#20 (O3: FFN fusion)** were both
closed with **zero comments** — closed without a recorded conclusion. This document is
the measurement those tickets asked for. Verdict: **no route adopted**, and the reason is
not the one `npu-capability-coverage.md` Sec.3 suggests.

Provenance: every device number below is from ONE container session
(`containers/npu-stack/run.sh`, image `xdna-npu-stack:46`, XRT 2.21.75, Phoenix
NPU1/AIE2), best-of-N interleaved, `iron/designs/npu_kernel.py` as the runner. Device
wall times are NEVER compared across runs here; where two runs are cited, the
comparable quantity is the label (ms/job, MMUL/byte), not the ms.

## 0. Availability: softmax is reachable; Sec.3's "not available" is about FUSION only

Sec.3 of `npu-capability-coverage.md` lists what is NOT available and records `aie.mm`
fused with an eltwise op as error **4203**. That is scoped to **dialect-level fusion**.
It never enumerated the hand-written kernels, and the attention span is reachable as
**composed** kernels. Measured with `iron/designs/build_attention_gemms.sh` (same 3-step
emit-MLIR -> Peano clang++ -> `aiecc` path as `build_vector_kernels.sh`):

| artifact | stage reached |
|---|---|
| `ml/softmax` (NPU, 262144-elem) | **xclbin 24505 B + insts 300 B** — `Kernel("softmax_bf16", "kernels.a", ...)` |
| unit scores GEMM `128x128 @ 128x64` | xclbin 24393 B + insts 420 B |
| route-B flatten scores `1024x128 @ 128x512` | xclbin 75119 B + insts 5168 B |
| route-B flatten ctx `1024x512 @ 512x128` | xclbin 119919 B + insts 5168 B |

The softmax artifact also RUNS (`0.83 ms/call`, `cos=0.999858` vs a numpy reference),
but its design is `n=1024`-wide rows while our scores rows are `S=64` wide — the op
exists and lowers; adapting the TILE width for our span is design work, not a
availability question.

Two build facts a naive port misses, both recorded in the script:

* `aie_kernels/aie2/softmax.cc` includes `<lut_based_ops.h>` (lives in
  `aie_runtime_lib/AIE2/`, not `include/`), and that header declares the bf16 exp LUTs
  (`exp_ilut_ab`, `exp_flut_ab`, `..._cd`) as `extern` — **`aie_runtime_lib/AIE2/lut_based_ops.cpp`
  must be compiled and put in the same archive** or the link fails on four undefined
  symbols. `ar rcs kernels.a softmax.o lut_based_ops.o`.
* `aiecc` reuses a stale `mm_<m>x<k>x<n>.o` sitting next to the `.mlir`, and that object
  is named after the **tile** dims, not the GEMM dims — two different GEMMs sharing tiles
  produce byte-identical xclbins. The script therefore reads the tile dims out of the
  emitted design's own `link_with` name.

So availability is **not** the blocker for attention. Sec.3 remains true as written
(mm + eltwise = 4203); what it does not say is that the pieces exist separately.

## 1. The arithmetic: how many GEMMs, and their break-even

Qwen3-0.6B (`serve/qwen_forward.py`: `B,S,NQ,NKV,HD,NL,rep = 64,64,16,8,128,28,2`).
GQA means the zero-waste GEMM unit is per `(b, kv-head)`, with the `rep=2` query heads
concatenated along M: `[rep*S, HD] @ [HD, S]` = `128x128 @ 128x64`.

* one scores unit = 1.05 MMUL; `B*NKV = 512` units per matmul per layer;
  both matmuls (scores + `attn@v`) = **1074 MMUL/layer = 30.1 MMUL per forward**.
* Sec.6 of `npu-capability-coverage.md` states "**15.0 GMAC per forward**" for the
  attention matmul. That counts `q @ k^T` **alone** — corrected in place there.
* Route A (one device exec per unit): **28672 jobs/forward**.
* Route B (flatten per sequence: `[1024,128] @ [128,512]`, `[1024,512] @ [512,128]`,
  GQA merged inside one batch): `128` calls/layer = **3584 calls/forward**, and the
  block-diagonal B wastes a factor **`NKV = 8`** — pays **241 MMUL/forward** where 30.1
  is useful. (Earlier drafts of this work wrote the waste as 64× or 16×; both wrong:
  the waste is `NKV`, the number of diagonal blocks.)

## 2. Route A is closed by the dispatch floor

Measured at the exact unit shape (`unit.xclbin`, `run_many`, best-of-3 one run):

```
run_many n=512  : 0.0978 ms/job      run_many n=2048: 0.1005 ms/job
run() single-shot at the same shape: 0.38 ms/call
```

`0.0978 -> 0.1005` is flat from n=512 to n=2048, so ~**100 us/job is the amortized
floor**, not a per-batch artifact. The host attention span is 394 ms (Sec.5's named in-situ terms) to 474 ms (Sec.6's
single run) per forward, spread over **28672** unit jobs — a break-even of **13.7 to
16.5 us/job**. The device floor is **6.1–7.3× over that**, before any arithmetic, DMA
or softmax is paid: 28672 × 0.1005 ms = **2.88 s/forward vs ~0.4 s host.** Route A
cannot be closed by better kernels — the instruction-stream round trip IS the cost.

## 3. Route B is closed by throughput at the flatten shapes

Single-call, best-of-5, one consolidated run:

```
rb_s  1024x128 @ 128x512: 1.75 ms/call   67.1 MMUL   38.3 GOP/s   cos=0.999990
rb_v  1024x512 @ 512x128: 4.67 ms/call   67.1 MMUL   14.4 GOP/s   cos=0.999882
```

`1792` GEMM pairs (3584 calls) `x 6.42 ms/pair = 11.5 s/forward` — **~24× the host span**. Two structural
reasons, both measurable:

* **Arithmetic intensity.** MMUL per DMA byte: unit 16, both flatten shapes
  **46.5**, production `qkv` GEMM (`4096x3072x1024`) **323**. At 46.5 MMUL/byte this
  device sustains **38 GOP/s** in the same run it built these artifacts; the `qkv`
  shape (323 MMUL/byte) is the ~590 GOP/s anchor in Sec.6's run. Comparable quantity is
  intensity, not the cross-run ms: attention spans are **DMA-bandwidth-limited**, not
  compute-limited, and fusion cannot fix that — only bigger tiles per instruction can.
* **Shape asymmetry, independent of DMA.** `rb_s` and `rb_v` have identical MMUL (67.1)
  and identical DMA bytes (1.44 MB) but differ **2.7×** (1.75 vs 4.67 ms). The narrow-N
  GEMM (`N=128`, 4 n-tiles) is far worse than the wide-N one (`N=512`, 16 n-tiles).
  So even the DMA story understates the bound.

## 4. The host-side dtype levers: the obvious one is a NO-OP, the real ones LOSE

The record's framing ("9.3 % in fp32 on 8 CPU cores") invites a dtype fix. Measured
against the frozen forward, all three candidates fail:

| lever | forward ratio | cos vs frozen |
|---|---|---|
| `(q.float() @ k.float().T)` -> `(q @ k.T)` | 0.998 (noise) | **1.00000000, max\|d\| = 0.0** |
| cast q,k to bf16 **at the matmul site** | **1.011 (slower)** | 0.99911, max\|d\| = 4.4e-3 |
| cast q,k to bf16 **after rope** (`apply_rope` returns bf16) | **1.042 (slower)** | 0.99874, max\|d\| = 5.6e-3 |

The first is a **no-op**: `apply_rope` (`serve/qwen_forward.py:98`) computes
`x * cos_full + rot * sin_full` where `cos`/`sin` come from
`_rope_cos_sin`'s float32 `torch.arange(...).float()`, so q and k are **already float32**
when they reach the matmul. The `.float()` on the matmul line is redundant; removing it
changes nothing (bit-identical output — which is why a "does the output change?" test
would also have passed and told you nothing).

Both levers that DO change the arithmetic are **slower** and degrade cos to
0.9987-0.9991. The upcast is not the cost; the cost is the `scores` tensor's
**size** (fp32 doubles the element count of every downstream op: mask add, softmax,
cast, and `attn@v`'s A-operand), and the host fp32 matmul on those shapes is only ~5-6
ms/layer, not the ~12 ms an isolated micro-bench reports (Sec.5).

## 5. Authoritative in-situ component split

Instrumented by recompiling a copy of the frozen `forward` (no edits to `serve/`),
one run, total 5048 ms:

| component | ms/forward | share |
|---|---|---|
| `rep_permute` (repeat_interleave k,v after permute) | 69 | 1.4 % |
| `scores_mm` (`q.float() @ k.float().T / sqrt_hd`) | 163 | 3.2 % |
| `mask_add` | 48 | 1.0 % |
| `softmax` | 49 | 1.0 % |
| `ctx_mm` (`attn @ v`) | 39 | 0.8 % |
| `ctx_permute` | 25 | 0.5 % |
| **named attention span** | **394** | **7.8 %** |

`npu-capability-coverage.md` Sec.6's "474 ms = 9.3 %" for
"host attention matmul + permute/repeat_interleave + elementwise mask" is the same
order (that run also carried the mask/permute terms); the split above is finer and
attributes it. An earlier isolated micro-bench of the scores matmul alone reported
11.2-13.1 ms/layer — **it does not reproduce in situ** (5.8 ms/layer here): the same
expression measured outside its context overstates it ~2x. That is why this table is
in-situ and why the dtype conclusion in Sec.4 is not "fp32 matmul is expensive".

## 6. Verdict and the generalizable bound

**No fused-attention route adopted.** Not because the toolchain refuses it (Sec.0: the
pieces build, softmax included) but because the attention span at Qwen's shapes is the
wrong shape for this device:

* **Dispatch:** ~100 us/job amortized. A span whose host budget per job is <~100 us
  cannot be moved to the device as separate jobs. Qwen attention's break-even is
  13.7-16.5 us/job — 6 to 7× below the floor.
* **DMA:** at 46.5 MMUL/byte the device delivers 38 GOP/s, so the span's own arithmetic
  floor (30.1 MMUL/forward useful, 241 MMUL flattened) costs 0.8-6.3 s — against a 0.4
  s host baseline, with no fusion required to reach it.
* **The production GEMMs are unaffected** and stay on-device: 112 calls/forward at
  323 MMUL/byte, the shape that amortizes. `q @ k^T` at `S=64` is 8000x smaller in K
  than `qkv`.

The lever that generalizes is **tile/instance count, not fusion**: attention becomes
worth moving to this device only at shapes with high MMUL/byte AND >=~100 us of
work per instruction — i.e. longer `S` (bigger tiles, fewer calls) or batching the
span into ONE hand-written AIE2 kernel body over the whole `S x S` strip, which is
the `conv2dk1.cc` precedent (accumulation + eltwise in one C++ body). That second
option is unmeasured here: it is a multi-hour kernel authoring task, and its compute
floor (30.1 MMUL/forward at 38-590 GOP/s depending on how its tiles amortize) is
**break-even at best** against the host span, so it was not attempted on the evidence
available. Stated as an open option, not a rejection.

`build_attention_gemms.sh` is device-bound and gets no CI job, matching
`build_qwen_gemms.sh` / `build_vector_kernels.sh` / `fusion/build.sh` (no NPU runner).
The decision facts are pinned device-free in `tests/test_attention_adoption.py`.
