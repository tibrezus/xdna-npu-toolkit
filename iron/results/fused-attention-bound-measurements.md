# Fused attention at Qwen shapes: the routes, and the bound that closes them

Issue #154, continuing #76 (which closed rmsnorm/rope/layernorm and named this as the
remaining item in the cost split). Predecessors **#21 (O4: attention fusion on-device,
QKV->scores->softmax->ctx->O, using `ml/softmax`)** and **#20 (O3: FFN fusion)** were both
closed with **zero comments** — closed without a recorded conclusion. This document is
the measurement those tickets asked for. Verdict: **no route adopted**, and the reason is
not the one `npu-capability-coverage.md` Sec.3 suggests.

**#156 supersedes this verdict.** Every device number below is contaminated by a
host-side `np.ascontiguousarray(..., dtype=bfloat16)` inside the timed region, and the
throughput figures came from the no-local-memory (`use_iron=1`) path. Re-measured
clean (Sec.7 below), route B loses by **2.3×, not 24×**, and the fused route's floor
lands **under** the host span. Secs.3 and 6 remain in place because ADR-0001 keeps
measurements as records; read them with Sec.7's corrections.

Provenance: every device number below is from ONE container session
(`containers/npu-stack/run.sh`, image `xdna-npu-stack:46`, XRT 2.21.75, Phoenix
NPU1/AIE2), best-of-N interleaved, `iron/designs/npu_kernel.py` as the runner. Device
wall times are NEVER compared across runs here; where two runs are cited, the
comparable quantity is the label (ms/job, MMUL/byte), not the ms.

**This provenance statement was itself wrong** (#156): the N in "best-of-N" was
best-of-5, and within-session spread at these shapes measures **1.8–1.9×** (Sec.7.1). Sec.
3's 1.75 / 4.67 ms pair is a best-of-5 tail, not a device property.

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

> **Retracted by Sec.7 (#156).** This section's `1.75 / 4.67 ms` pair and its `38 / 14.4
> GOP/s` derived from a timed region that included a host-side bf16 conversion, and from
> best-of-5. Clean device-side numbers put route B at **923 ms/forward vs 394-474 ms host
> = 2.3x, not 24x**, and `rb_s`/`rb_v` at **1.005x** apart, not 2.7x. The MMUL/byte
> intensity table is unaffected; its conclusions are not.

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

> **The verdict below stands (no route adopted) but the bound does not.** Sec.7
> measures the fused route's floor at **114 ms/forward against a 394-474 ms host
> span** — a **3.5-4.1x headroom**, the opposite direction from "break-even at best".
> The rejection now has to rest on unimplemented kernel work, not on a cost model.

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

## 7. #156: the two defects in Secs.3-6, and what the clean numbers say

Secs.3-6 were written from a single session, but that session had two measurement
defects that both point the same way, and one modeling error. All of it is redone here
in one new session, so the constants below are mutually comparable.

### 7.1 Defect 1: host-side conversion inside the timed region

The Sec.3 probes converted inputs with `np.ascontiguousarray(A, dtype=bfloat16)`
**inside** the timed lambda. That conversion costs, on the host alone,
**0.325 ms** for a `1024x512` f32→bf16 array — i.e. it is *comparable to the whole
GEMM*, and it explains why `rb_v` looked **2.7x** worse than `rb_s` in Sec.3 while the
two have identical MMUL and identical device traffic. Retimed with inputs converted
before the loop:

```
rb_s  1024x128 @ 128x512  placed 0.255 ms  iron 0.257 ms   263 / 262 GOP/s
rb_v  1024x512 @ 512x128  placed 0.260 ms  iron 0.254 ms   258 / 264 GOP/s
```

The `rb_s`/`rb_v` asymmetry in Sec.3's second bullet is a **conversion-shape artifact**
(`1024x512` f32 is twice the element count of `1024x128`), not a narrow-`N` penalty. And
the placed design (L2 scratchpad / MemTile hierarchy) beats iron by only **1.005x**
at these shapes — because a `64x64` scores tile is 8 KB, far below L1 capacity, so
local memory has nothing to hide. It matters at production shapes (Sec.7.3).

### 7.2 Defect 2: best-of-5 vs a 1.8-1.9x within-session spread

Same shape, same session, 60 interleaved samples:

```
rb_s  min 0.324  p50 0.339  max 0.583 ms   spread 1.8x
rb_v  min 0.318  p50 0.333  max 0.593 ms   spread 1.9x
```

A best-of-5 sample drawn from that distribution lands anywhere in a ~1.4x band. Sec.3's
`4.67 ms` for `rb_v` is such a tail. **Device medians at these shapes are ~0.32-0.34
ms, and no conclusion in this document may rest on a single-ms comparison** unless
N >= ~40 and the two arms are interleaved.

### 7.3 The two missing constants, measured

`build_attention_gemms.sh` now builds both, so both are reproducible:

```
dma      memcpy 8388608 int16 (16.8 MB in + 16.8 MB out)  2.644 ms  ->  12.7 GB/s
qkv      4096x3072 @ 3072x1024  device-side               22.9 ms   ->  562 GOP/s
                                                     traffic 39.8 MB -> 1.74 GB/s
```

* **DMA asymptote 12.7 GB/s**, measured with memcpy (no compute). The old
  "arithmetic intensity" bound used throughput *as if* it were bandwidth; the
  real bandwidth limit is 12.7 GB/s and production GEMMs sit at 1.74 GB/s, i.e.
  **they are compute-bound at 562 GOP/s, not bandwidth-bound.**
* **Attention shapes sustain 263 GOP/s** clean (not 38), and are **compute-bound too**
  (1.44 MB in 0.256 ms = 5.6 GB/s, under the 12.7 GB/s ceiling).

So Sec.3/Sec.6's central claim — "attention spans are DMA-bandwidth-limited, not
compute-limited" — is **the wrong axis**: at both scales the device is compute-limited,
and attention's problem is that it has *little arithmetic to do*, not that DMA is
expensive relative to it.

### 7.4 Route C's bound: which defect actually drove it, decomposed

Sec.6 bounded the hand-written fused kernel by "30.1 MMUL/forward at 38-590 GOP/s
depending on how its tiles amortize — break-even at best". Two independent things are
wrong there, and decomposing them matters, because they contribute very differently:

```
traffic  1.409 GB/forward (one pass: q,k,v read, ctx written) / 12.7 GB/s = 111 ms
compute  30.1 MMUL/forward / 263 GOP/s (clean)                = 114 ms
compute  30.1 MMUL/forward /  38 GOP/s (Sec.3's contaminated) = 791 ms   <- LOSES by 2x
materialise the 64x64 scores strip and cross DMA twice more for it: +0.470 GB = +37 ms
```

**The rejection is reproduced by the RATE alone, not the traffic model.** A fused
kernel with perfectly valid one-pass traffic measured at Sec.3's 38 GOP/s still
loses (791 ms vs 394-474). Conversely the invalid traffic model measured at the
clean 263 GOP/s still wins (its traffic floor is 148 ms). So the cost-model
objection is the *smaller* effect -- +33% of one-pass traffic, because the strip
crosses DMA twice -- and the measurement contamination is the load-bearing one.
Stating it the other way round would be another half-true claim.

The traffic point is still worth recording on its own merits: a fused kernel is
exactly the design where the intermediate never leaves the tile — FlashAttention's
whole point, and the shape the field converged on (TensorRT's fused attention,
tenstorrent/tt-metal's FlashAttention on Wormhole, ONNX Runtime's attention
subgraph fusion, LiteRT's `MultiHeadAttention` + QNN NPU delegate, oneDNN/ZenDNN
SDPA, MNN's fused RoPE/Attention) — and route B's `2.7x` rb_s/rb_v gap, which
Sec.3 read as a DMA asymmetry, is a conversion artifact (Sec.7.1).

At Qwen shapes (`B=64, S=64, NQ=16, NKV=8, HD=128, L=28`), clean:

```
traffic  50.3 MB/layer   1.409 GB/forward   / 12.7 GB/s   = 111 ms/forward
compute  1073.7 MMUL/layer  30.06 MMUL/forward / 263 GOP/s = 114 ms/forward
floor    max(DMA, compute)  =              114 ms/forward
host     named span           =              394 ms/forward (Sec.5, in-situ)
```

**Headroom 3.5x (4.14x against the 474 ms variant).** The DMA and compute floors are
within 3% of each other, so a fused design would be balanced rather than
bandwidth-starved — the profile of a design that actually runs near its floor. The
earlier rejection was an artifact of the contaminated throughput figure, not of a
fused design being expensive.

### 7.5 Route B, clean: 2.3x, not 24x

3584 clean calls `x 0.257 ms = 923 ms/forward` vs 394-474 ms host. Route B still
loses, and the flatten's `NKV=8` hole waste is real, but it is **within one order of
magnitude** of breakeven, and the BD-DMA stride-0 broadcast (`whole_array.py`'s
`A_strides = [0, k, K, 1]` precedent) is the mechanism that would remove the holes
altogether by enumerating `(b, kvh)` units inside one instruction stream — the
"flatten or replicate" dichotomy in Sec.3 is a false choice on this hardware. **Not
measured**: the unit-looping build emits but was not yet run at `--n-aie-cols 1` for
the placed design (`tensor does not divide evenly into tile groups in dimension 0`).

### 7.6 Route A stands; unit-looping is break-even, not a win

`28672 x 0.0984 ms/job` amortized in one instruction stream = **2.82 s/forward**
against a 0.4 s host span. Dispatch is closed at ~100 us and unchanged by cleanup.
Doing the same work with the unit tiles' own DMA and compute:
`5.2 us` traffic + `4.0 us` arithmetic per unit against a `13.7-16.5 us/host-unit`
budget — i.e. **a perfectly-fused, zero-overhead unit kernel is at best break-even
on the flattening route**. Only the fused (Sec.7.4) arithmetic reaches a win.

### 7.7 What #156 concludes

The fused route is **open, with a measured 3.5x headroom, and unbuilt**. Authoring
it is a multi-hour AIE2 kernel task (the `conv2dk1.cc` precedent for
accumulation + eltwise in one C++ body; the `lut_based_ops.cpp` requirement from Sec.0
for bf16 transcendents applies). It is no longer "break-even at best", so the prior
reason for not attempting it is gone; and it is no longer closed, so **it is the
open item going forward**. `tests/test_attention_adoption.py` pins the corrected
constants and the two retracted claims device-free; no adoption has been made.

## 8. #158: the HOST side of the span -- fused torch SDPA -- also bound, and REJECTED

Sec.0-7 bounded the device routes against a host baseline; nobody had measured
whether the host baseline itself can be beaten by fusing its own 6 eager ops (the
shape every comparable toolchain converges on: TensorRT fused attention, ONNX
Runtime's attention subgraph fusion, LiteRT `MultiHeadAttention`, oneDNN/ZenDNN
SDPA, MNN). Prose claimed twice it was "the likely larger lever" -- on a
mask-free micro-bench that reported 1.60x. That claim was wrong, and wrong twice
over: wrong in size, and wrong about what the fusion costs.

### 8.1 The measurement: in-situ, device-GEMM-backed, one session per arm

`iron/designs/bench_attention_lever.py` (the reproducible home; Sec.5's split had
no committed artifact, which is why this table is NEW, not a re-quote). Same
frozen-forward body, same `QwenBf16Backend` GEMMs, best-of-3 interleaved, inputs
prepared outside the timing:

Three INDEPENDENT sessions of the committed artifact (the ratio itself is spread-
sensitive, so ONE session cannot stand as THE measurement — the exact hazard #156
fixed for the GEMM tables; caught the same day in my OWN new section):

```
session A: eager 5462 fwd  spans rep_permute=88 scores_mm=215 mask_add=53 softmax=49 ctx_mm=48 ctx_permute=30
           sdpa  5298 fwd  sdpa_fused=394    span eager 482  sdpa 394  ratio 1.22x
session B: eager 5520 fwd  rep_permute=92 scores_mm=199 mask_add=54 softmax=48 ctx_mm=44 ctx_permute=26
           sdpa  5456 fwd  sdpa_fused=436    span eager 463  sdpa 436  ratio 1.06x
session C: eager 5388 fwd  rep_permute=88 scores_mm=202 mask_add=55 softmax=46 ctx_mm=42 ctx_permute=26
           sdpa  5245 fwd  sdpa_fused=381    span eager 459  sdpa 381  ratio 1.21x
cos(eager,sdpa) 0.99918 x4 in EVERY session   max|emb| 4.51e-03 in EVERY session
```

The SPREAD on the RATIO: 1.22 / 1.06 = **1.15x within-session spread across
sessions** (best/worst of the three same-run ratios). The span SHARE is
stable (463-482 / 5388-5520 = 8.4-8.9%) because both arms share the same
GEMM total; the ratio swings because the SDPA span itself does (381-436
ms). cos is EXACTLY reproducible (0.99918, 4.51e-03 three times over) so
the equivalence finding is solid; the SPEED finding is a RANGE, and the
verdict below rests on the range's best end.

WHY ONLY THE BEST END DECIDES: a rejection that quoted the WORST ratio
(1.06x) would be beaten by a future run showing 1.27x; rejecting on the
MOST FAVORABLE measured ratio (1.27x, the `is_causal` variant) is the only
framing that is ROBUST to the spread. Every ratio in the 1.06-1.27x range
saves <=2% of the forward (Sec.8.4's sizing law), so the spread CANNOT
change the verdict — and the test re-derives exactly that.

The four variants, RUN FROM THE ARTIFACT (`--cast {bf16,fp32} --mask {attn,causal}`)
so this table is reproducible instead of a prose quote of a scratch probe:

```
cast=bf16 mask=attn    eager 417  sdpa 338  ratio 1.23x   cos 0.99918  max|emb| 4.51e-03
cast=bf16 mask=causal  eager 434  sdpa 332  ratio 1.31x   cos 0.99918  max|emb| 4.51e-03
cast=fp32 mask=attn    eager 440  sdpa 399  ratio 1.10x   cos 0.99916  max|emb| 4.76e-03
cast=fp32 mask=causal  eager 429  sdpa 393  ratio 1.09x   cos 0.99916  max|emb| 4.76e-03
```

THE fp32 cos FIGURE IS CORRECTED IN PLACE: an earlier line here wrote fp32 cos
0.99667 and ratios 1.12x/1.15x, taken from an isolated numpy probe that ran the
WHOLE body fp32, downstream GEMMs included. In-situ on the frozen bf16 contract,
fp32 measures 0.99916 (max|emb| 4.76e-3 against bf16's 4.51e-3) -- only MARGINALLY
worse than bf16. The fp32 arm's cost is therefore SPEED (1.09-1.10x against bf16's
1.23-1.31x) plus materialising the [B,NQ,S,S] attn_mask at 2x bytes, NOT a large
accuracy loss. The 0.99667 number is named here as the PROVENANCE of what the
earlier probe measured, never as an in-situ result.

`cos(eager,eager)=1.00000000` -- eager is bit-deterministic run-to-run, so the
0.99916-0.99918 deltas are attributable to the fusion, not to noise.

### 8.2 Why the micro-bench overclaimed a third time

The 1.60x figure came from an isolated 6-op-vs-SDPA lambda at [64,16,64,128]
tensors. In-situ: 1.22x. Same failure direction as Sec.5's scores_mm (2x) and
#156's 24x-vs-2.3x: **the same expression measured outside its context overstates
the win**; here the extra inflation is that the micro-bench used `is_causal` with
all-ones ext, while the real path carries a padding `attn_mask` that forces an
extra materialised [B,NQ,S,S] broadcast tensor per layer. Mechanism checked by
profiler: BOTH `attn_mask=` and `is_causal=` resolve to
`aten::_scaled_dot_product_flash_attention_for_cpu` -- the padding mask does NOT
knock SDPA off its fused path; the cost difference is the mask tensor, not a
backend switch.

### 8.3 Arithmetic, not precision, is what the fusion costs

The frozen span runs q,k at float32 (apply_rope's LUT promotes them -- Sec.4's
dtype finding) and casts scores to bf16 only for `ctx_mm`. SDPA demands ONE dtype
for q/k/v, so either q,k DROP to bf16 (in-situ cos 0.99918) or v WIDENS to fp32
(in-situ cos 0.99916 -- Sec.8.1 corrects the 0.99667 that an isolated whole-fp32
probe produced). BOTH directions CHANGE the arithmetic slightly and NEITHER
preserves eager's, but the difference between them is SPEED and MASK BYTES (the
fp32 arm also materialises the [B,NQ,S,S] attn_mask at 2x bytes), NOT a large
accuracy loss -- which is why the verdict below rests on cost, not on cos.

### 8.4 Verdict: REJECTED, with the sizing that closes the whole lever

The host span is 8.4-8.9% of a device-GEMM-backed forward (482/5462, 463/5520,
459/5388 -- the three Sec.8.1 sessions, each a SAME-RUN pair). Sec.5's separate
earlier split gave 394/5048-474/5650 = 7.8-8.4%, the same order, cited as a
different measurement, never averaged with these. Best measured span win
1.31x (Sec.8.1's artifact matrix: `cast=bf16 mask=causal`) on that share =>
**<=2% whole-forward**. The three primary-shape sessions' own ratios span
1.06-1.22x (spread 1.15x), and EVERY ratio measured anywhere in this section --
1.06x through the 1.31x best variant -- saves <=2% of the forward, so the
spread cannot flip the verdict. The rejection is stated on the FAVORABLE end
for that reason (a rejection resting on the WORST ratio would be beaten by a
future run showing a better one). Equivalence does NOT decide
this one: the published bf16-NPU path was itself ADOPTED at cos 0.9992-0.9995
(`serve/BENCHMARK.md` Sec.1), so 0.99918 (bf16 arm) is at this repo's own
precedent, and a rejection claimed on the cos bar would be a half-true claim
(the fp32 arm's in-situ cos 0.99916 is no worse than the adopted precedent's
floor either -- Sec.8.1 corrects the 0.99667 to its isolated-probe provenance --
so NEITHER arm can carry a cost-verdict on accuracy grounds). The rejection rests
solely on cost: <=2% forward, against machinery the change would have to ADD --
an engine-level forward copy whose only permitted difference is the block, plus
an AST drift guard, because ADR-0001 freezes `serve/` (ADR-0002 is the import
seam, not the freeze; named precisely because conflating them was the shape of
an earlier half-true claim). Not
adopted; #21's on-device fused kernel (3.5-4.1x on the same span, unbuilt) remains
the larger prize, and its sizing is now bounded by this section: even it lands at
~10% whole-forward on these shapes because the span share, not its speed, caps
the payoff.

The forward TOTALS (5462 vs 5298) are within the session's own spread and are NOT
cited as evidence; the SAME-RUN span ratio decides, and the cos column is
documented, not the decision criterion (Sec.8.4 puts the precedent: 0.9992-0.9995 was
accepted for the NPU path).

`build_attention_gemms.sh` / `bench_attention_lever.py` are device-bound, no CI
job (matching their siblings). Decision facts pinned device-free in
`tests/test_attention_adoption.py`.


## 9. #21: the zero-hole M-stack -- and why hole removal is NOT the lever

#21 item 2 asked whether the `NKV=8` hole waste (Sec.3) can be removed by a
different DMA layout than route B's block-diagonal B -- i.e. enumerate the GQA
units with a SHARED operand instead of holes. The design point exists in the
`whole_array` family with NO new C++ and NO custom emitter: stack the units that
SHARE one kv head along **M** (rows), keeping B the single dense k-strip.

    flat    [1024,128] @ [128,64]  = the 16 batch q-heads x S=64 rows for ONE kv
                                    head, scores; k-strip SHARED, ZERO holes
    flat_v  [1024,64]  @ [64,128]  = attn@v of the same 8 units, v SHARED

Both BUILD (`build_attention_gemms.sh` -> `flat` 24649 B / `flat_v` 23049 B, kernel
`mm_64x64x32`, 1304 B insts) and RUN (`run_attention_gemms.py`, 64 interleaved
samples per shape in one session, conversions outside the timed region).

```
rb_s   1024x128 @ 128x512  median 0.272 ms  67.1 MMUL  247 GOP/s  (8x holes)
flat   1024x128 @ 128x64   median 0.303 ms   8.4 MMUL   28 GOP/s  (ZERO holes)
flat_v 1024x64  @ 64x128   median 0.305 ms   8.4 MMUL   28 GOP/s  (ZERO holes)
```

**The structural finding: 8x hole removal costs NOTHING.** `flat` carries 8x less
arithmetic than `rb_s` and takes the SAME wall time (0.303 vs 0.272 ms). So the
flatten's `NKV=8` waste was never costing device seconds -- time is a **per-call
floor** that the GEMM's arithmetic does not fill at these row counts, and the
`247 GOP/s` Sec.7.4 attributes to the device is what `rb_s` happens to reach ONLY
because its holes are dense MACs; strip the holes and the rate collapses to
`28 GOP/s` at the same cost.

The floor is not constant in M: Sec.7.6's route-A unit costs `0.098 ms/call` at
`M=128` while `rb_s`/`flat` cost `0.27-0.30 ms/call` at `M=1024`. Per-call wall
grows sub-linearly with M (`1024/128 = 8x` rows, `0.27/0.098 = 2.8x` time), so
bigger row-counts DO amortize -- just not enough to cross the host at these
shapes; that is the quantity a fused design would have to beat, not a flat
cost. That RETRACTS the Sec.7.5 framing -- "route B
still loses, and the flatten's NKV=8 hole waste is real" -- the waste is real in
MAC terms and irrelevant in time terms; what binds is `~0.27-0.30 ms/call` at
`M=1024`, exactly as Sec.7.6's unit-loop number showed from the other end
(`0.098 ms/call` at `M=128`).

Consequence for #21 item 2: the custom MLIR emitter for stride-0 GQA enumeration
would be solving a problem the device does not have. Zero-hole stacking measured
**worse** (0.303 vs 0.272 ms) because it pays 8 units' rows while carrying 1/8th
the useful work per column-tile -- it buys nothing to lose nothing.

The call-count arithmetic then closes the M-stack too. One `flat` call covers
16 batch heads (1024 rows), so B=64 needs 4 per (layer,kv-head):

```
zero-hole M-stack  28L x 8 kv x 4 row-calls x (0.303 + 0.305) ms = 545 ms/forward
host named span    = 394-474 ms/forward  -> LOSES
```

**Every composition of EXISTING ops loses; only the fused body can win.** Route
A 2.82 s (Sec.7.6), route B 923 ms (Sec.7.5), M-stack 545 ms, and Sec.7.4's floor
114 ms -- the spread between them is CALL COUNT x per-call floor, and the only
route that lowers BOTH is one instruction stream that does scores, softmax and
`attn@v` without a host-visible intermediate. The fused prize is unchanged; what
is now measured is that the cheap (no-new-C++) half of it was tried and does not
get closer. The per-call floor at `M=1024` (~0.27 ms) also bounds the fused body
on the high side: the fused design's win must come from FUSION (never leaving
the tile, FlashAttention's point), not from a smarter operand layout.

Sampling note: the quoted figure is a MEDIAN and the tail is NOT averaged in --
`rb_v`'s min 268 us, median 276 us and a 10.7x max coexist; and in the 44-sample
pass `rb_s` printed `0.3x39 0.4x3 0.5x1 1.0x1`, so 39 of 44 samples share the
0.3 ms bucket its median falls in -- the median is inside a tight band, not an
average hiding a second mode. `flat`/`rb_s` sit at 0.30/0.27 across two independent
sessions, which is what makes the ~1.11x equality reportable. `run_attention_gemms.py`
prints the per-sample HISTOGRAM alongside min/median/max for exactly this reason.

## 10. #21: the fused body's primitive inventory -- MEASURED, not assumed

Sec.7.7 named the hand-written fused body as "a multi-hour AIE2 kernel task".
That was an estimate. Two facts about the XDNA1 toolchain bound what that task
actually faces, and both are MEASURED here (compile, not inference) rather than
carried as assumptions -- because every prior "not available" in this record that
was asserted without compiling (#76's toolchain blocker, Sec.3's softmax
"unavailability") later turned out to be the wrong reason.

**(1) The softmax PRIMITIVES lower on this tile.** Two DISTINCT facts, kept apart
because merging them would manufacture a claim the probe does not support: Sec.0
already showed softmax LOWERS and RUNS (a real `softmax.xclbin`, cos 0.999858),
and the new probe here shows `aie_kernels/aie2/softmax.cc` additionally COMPILES
standalone at `--target=aie2-none-unknown-elf` (clang exit 0, a `.o`, NOT an
xclbin -- lowering also needs `aiecc`). Both are true; the compile probe adds
nothing to the lowering fact and is recorded only to show the headers resolve
at this target with the GEMMs' include set. So the fused
body's hardest-looking ingredient -- LUT-based bf16 exp plus the `shift_bytes`
row reduction -- is NOT the unknown; Sec.0's softmax xclbin already ran
(the cos 0.999858 Sec.0 records for that xclbin), and this is the same op family. What has NEVER been shown is a
body that does a GEMM accumulation AND a softmax in ONE lowering.

**(2) The fused body cannot use a single tile the way the arithmetic sketch
assumed.** The wheel's `aie2/mmul_bf16_bf16.hpp` DEFINES exactly these bf16
`mmul` tiles -- `<4,8,4>`, `<4,8,8>`, `<8,8,4>`, `<8,8,8>`, `<8,1,8>`,
`<4,16,4>`, `<4,16,8>` -- and NO `<16,16,16>` (that instantiation is undefined
and clang rejects it). The LARGEST, `mmul<8,8,8>`, has `size_C = 64` --
exactly one S=64 query row's scores strip -- so one row of scores IS one
`mmul` block, and bigger tiles are reached the way `mm.cc` does it: by COMPOSING
`mac()` calls in a loop (its 2x2 / 4x2 expansions), not by asking for one. So
the fused body's shape is: `mmul<8,8,8>.mac()` accumulated over K, softmax
the 64-element strip with the Sec.0 softmax recipe, then the same composition
for `attn@v`. That is now a CONCRETE tiling recipe rather than an open
question -- which is what "multi-hour" should mean: authoring, not discovery.

What is STILL open, and NOT measured: whether that recipe SUSTAINS the ~263
GOP/s Sec.7.4's 114 ms floor rests on. The tile's softmax path and the LUT
`lut_based_ops.cpp` archive both exist and both lower; interleaving GEMM
accumulation with them in one body has never been timed. No fused artifact
exists, so the 114 ms figure remains a cost-model floor, not a measurement of
any built kernel.

## 11. #21: the fused attention body -- FIRST one to COMPILE, LINK and RUN on XDNA1

Sec.7.7 named the fused body "a multi-hour AIE2 kernel task"; Sec.10 turned it
into a concrete recipe and left ONE open question: can GEMM + LUT softmax + GEMM
COEXIST in one lowered body that runs on 5 AIE cols? The answer is now MEASURED
YES. `iron/designs/attn_fused.cc` is that body; `iron/designs/fused_gate.py` is
the minimal Iron design that calls it; `run_fused_gate.py` executes and checks it.

All three artifacts are reproduced by `build_attention_gemms.sh`'s `build_fused`
step (harness exit 0), so these sizes are attributable, not one-off:

**The three gates, in order, all pass:**

```
COMPILE  clang++ --target=aie2-none-unknown-elf  ->  attn_fused.o  2648 B   exit 0
LINK     aiecc --aie-generate-xclbin             ->  fused.xclbin 15241 B + 420 B insts
RUN      pyxrt, kernel completes                 ->  cos 0.999994 vs numpy
```

The RUN gate is a real fused-attention correctness signal, not a non-crash check:
the body is `scores = q @ kt` (8x8 mmul) -> `probs = softmax(scores)` over the 64
strip (softmax.cc's `getExpBf16` LUT + `inv`) -> `ctx = probs @ q` (a SECOND mmul
consuming the softmax result). `run_fused_gate.py` builds the same three steps in
numpy and asserts `cos > 0.99`; the device returns **0.999994**.

**Three toolchain facts FELL OUT of getting it to lower** -- each would have been
wrong if asserted from plausibility, which is why each was compiled, not reasoned:

1. **The mmul accumulator is `[[chess::keep_in_registers]]`** (aie_api/detail/
   config.hpp:20). An eltwise pass that re-reads the mmul result via `store_v` then
   `begin_vector` FAILS the backend: `unable to legalize instruction:
   G_BITCAST s256 -> <16xs16>`. This is NOT the LUT's fault -- a GEMM followed by a
   trivial `+0.5` eltwise fails identically, and a GEMM followed by a SECOND GEMM
   succeeds. The fix is conv2dk1.cc's own pattern: apply the eltwise to
   `acc.to_vector<T>()` IN-REGISTER and store ONCE. `v_p1` (GEMM) OK, `v_p2`
   (softmax alone) OK, `v_p1p2` (GEMM->softmax via memory) FAILS, `v_p1p3`
   (GEMM->GEMM) OK -- the bisection is what localizes it, and is why the body keeps
   the softmax entirely on the register scores vector.
2. **The fused tile wants 3-in/1-out DMA, and Iron's placer rejects it**:
   `tile (0,3) requires 3 input/1 output DMA channels, but only 2 input/2 output
   available`. That is the SAME multi-operand-DMA constraint #156's recon found in
   `whole_array`, reproduced on a hand-written design. The gate works around it by
   folding the second operand into the output buffer (2-in/1-out), which is a
   WIRING fact, not a barrier to the fused arithmetic (that legalized).
3. **The kernel symbol must be `extern "C"`** or the link fails
   `undefined symbol: attn_fused_bf16` (C++ mangling) -- softmax.cc wraps its
   export the same way.

**The measurement, and what it does NOT say:** the gate processes ONE 8x8 tile
(2 GEMMs = 1024 MAC). Measured with #156's discipline (60 interleaved samples, one
session, conversions outside the timed region):

```
fused gate 8x8 tile   min 122  med 148  max 228 us   spread 1.86x   0.01 GOP/s
```

At 1024 MAC a per-call cost is DISPATCH-bound (Sec.7.6's ~98 us floor), not
compute-bound -- the 1.86x spread sits inside Sec.7.1's 1.8-1.9x. So this
**bounds expressibility and correctness, NOT the sustained 263 GOP/s** Sec.7.4's
114 ms floor assumes. That number still requires the fused op tiled across MxN in
ONE instruction stream (the `whole_array` tb/pingpong loop over the attention grid),
which is NOT built. 114 ms therefore remains a cost-model floor; what changed is
that it is now a floor for a kernel family that has been SHOWN to exist on this tile
-- the recipe compiles, links, runs and is numerically right -- rather than a
floor for arithmetic nobody had ever lowered.

## 12. #21: the TILED fused body -- sustained rate MEASURED; the floor holds, its binding term FLIPS to traffic

Sec.11 ended: "114 ms remains a cost-model floor; it is now a floor for a kernel
family SHOWN to exist on this tile". The step left open was tiling the body across
M x N and driving it from ONE instruction stream so the SUSTAINED rate could be
measured instead of modelled. That is done here. `iron/designs/attn_fused_tile.cc`
is the tiled body, `fused_tiled_gate.py` the Iron design, `fused_tiled_layout.py`
the blocked layout + numpy reference (one home), `run_fused_tiled.py` the
correctness gate and `measure_fused_tiled.py` the two scans. All artifacts
reproduce from `build_attention_gemms.sh`'s `build_fused_tiled` step (harness
exit 0): attn_fused_tile.o 4672 B, attn_tiled.a 11452 B, and one xclbin per arm:
u2 17145 B / u4 18985 B / u8..u128 16297 B, all 420 B of instructions; c1..c4
16297 / 25881 / 35609 / 45465 B with 420 / 824 / 1228 / 1632 B of instructions
(~404 B per core). The instruction stream does NOT grow with the tile count --
the loops are real loops, not unrolled tiles, so whole_array's program-memory
failure mode does not apply.

**The tiled body, in one instruction stream.** One tile is 8 query rows x S=64
keys x HD=128 in blocked 8x8 layout:

```
phase 1  scores = q @ kt     8 key-blocks x 16 k-steps = 128 mmul.mac
phase 2  softmax PER ROW     64 exps per row over the 8 key-blocks; the ROW SUM
                             is one extra <8,8,8> mmul against an all-ones B
                             (element (r,c) = row r's sum) -> inv -> scale IN PLACE
phase 3  ctx = probs @ v     16 hd-blocks x 8 k-steps   = 128 mmul.mac
= 256 mmul.mac = 131072 MAC per m-tile, + 1 row-sum mmul (+0.39% of MACs).
unit = 16 m-tiles = 2.097152 MMUL (Sec.7.4's unit), DMA = 96 KB/unit
(Q 32 KB, KV 32 KB, C 32 KB) = 0.046875 B/MAC = 1.409 GB/forward.
```

The tiling is what keeps the arithmetic intensity right: the unit's KV stays
RESIDENT in L1 (32 KB, depth-1 ObjectFifo) across its 16 m-tiles, while q and ctx
stream per m-tile (2 KB, depth-2 ping-pong). Re-DMA'ing KV per m-tile would pay
0.275 B/MAC and be DMA-bound; resident it pays 0.046875 B/MAC -- exactly the
record's traffic model. The runtime sequence is 3 DMA tasks per core whose taps
carry the repeat counts in the dims (whole_array's compact-sequence shape), so
the whole design is 420 B of instructions at 1 core for ANY unit count.

**The RUN gate** (`run_fused_tiled.py`): cos **0.999975** against the numpy
reference of the same three steps (per-RUN softmax, no row max -- softmax.cc does
none either), units 2..256 across every arm (worst 0.999969). Two measurements
fell out of getting it right: (1) a first run produced NaN because the default
worker stack (3328 B) is smaller than the 8 live 64-vector blocks + spills; with
`stack_size=0x4000` (16 KB) and the exp blocks scaled IN PLACE (no second 8-block
live set) the output is finite and cos 0.999975. L1 budget then 32 + 4 + 4 KB +
16 KB stack = 56 KB (measured separately: 30 KB x 2 buffers allocates, 32 KB x 2
does not -> ~60 KB usable per core). (2) The shim tile has 2 input + 1 output DMA
channels and this design uses all three (KV in, Q in, C out), so a second core in
the SAME column is rejected (`no ShimNOCTile has sufficient DMA capacity for 0
input/1 output channels`); the multi-core arm therefore places one core per
COLUMN (4 columns = NPU1's 4).

**Session A -- units scan on 1 core** (60 samples/arm, interleaved, one session,
inputs packed + synced outside the timed region):

```
units  min_us  med_us  max_us  spread  med_GOP/s
    2     504     832    3531   7.01x     5.04
    4     678     892    3708   5.47x     9.41
    8     895    1046    3969   4.44x    16.03
   16    1610    1807    4562   2.83x    18.57
   64    6081    6383    9057   1.49x    21.03
  128   11888   12392   13888   1.17x    21.66
FIT  t(ms) = 448.6 us + 93.07 us/unit   (R^2 0.9992 over 6 arms)
sustained (slope) rate = 22.5 GOP/s on ONE core
dispatch intercept      = 448.6 us/launch
```

The fit is the point: a single-size measurement folds the launch intercept into
the rate (the Sec.7.6 trap). The slope -- 93.07 us/unit = 22.5 GOP/s -- is the
sustained cost; the raw median rate at units=128 is 21.66 GOP/s. The 448.6 us
intercept is the single-shot launch cost (Sec.2 measured 0.38 ms/call
single-shot against 0.0984 ms amortized run_many), not the amortized floor. An
earlier 40-sample session of the same scan gave 22.9 GOP/s (slope) and 433.8 us
intercept -- 2 % apart on the RATE (this is a stability check on a rate, not an
ms comparison across sessions).

**Session B -- core-count scan** (64 units per core, 60 samples/arm, interleaved):

```
cores  units   MMUL   med_us  spread  agg_GOP/s  per_core  efficiency
    1     64  134.22     6521   1.38x      20.58     20.58      1.00
    2    128  268.44     6612   1.38x      40.60     20.30      0.99
    3    192  402.65     6772   1.36x      59.46     19.82      0.96
    4    256  536.87     6921   1.41x      77.57     19.39      0.94
```

Per-core rates here are RAW (they carry the ~0.45 ms launch intercept), so the
efficiency column -- 0.99 / 0.96 / 0.94 -- is the linear-scaling evidence across
columns, not the rate to quote.

### What the numbers say

1. **The fused body sustains 22.5 GOP/s per core.** The 263 GOP/s the 114 ms
   floor rests on is a 16-CORE aggregate: rb_s was built `--n-aie-cols 4` and
   rb_s.mlir has 16 `aie.core` (a fact Sec.7.4 never stated -- recorded here
   because the per-core comparison is undefined without it) = **16.44 GOP/s per
   core**. The fused body's per-core rate is therefore **1.37x the floor's
   per-core rate**.
2. **At 4 cores (measured):** 77.6 GOP/s -> **388 ms/forward** against the
   394-474 ms host span = 1.02-1.22x faster, and 3.4x above the 114 ms floor.
3. **At 16 cores (projected):** 16 x 22.5 = 361 GOP/s -> compute **83 ms/forward**
   (97 ms if the 4-core arm's 0.94 efficiency is applied, 310 GOP/s). Either way
   the compute term is BELOW the **traffic floor 111 ms** (1.409 GB / 12.7 GB/s,
   and this design's traffic IS 1.409 GB/forward by construction). The binding
   term FLIPS: at 361 GOP/s the design would need 16.9 GB/s against the measured
   12.7 GB/s asymptote, so a fused kernel cannot go below ~111 ms without moving
   fewer bytes. Forward price of the fused route ~111 ms = 3.5-4.3x faster than
   the host span, and the 114 ms floor STANDS with its compute term now the
   smaller of the two.

**What is NOT built: 16 cores.** Four cores is the whole measured design; the
other three core rows per column need the mem-tile (L2) funnel whole_array uses
(ObjectFifo split/forward/join) to get around the shim's 2-in/1-out DMA channel
limit. So per-core linear scaling across COLUMNS is measured (0.94-0.99 to 4
columns), across ROWS within a column it is not, and the 16-core 111 ms price is
a projection -- the measured facts stop at 4 cores / 388 ms. Closing the gap is
one more build (the mem-tile funnel), not another measurement of this one.

**Update (Sec.13):** the mem-tile (L2) funnel WAS built after this section and
the 16-core arm IS measured there: 216.0 GOP/s, 139 ms/forward. The paragraph
above records what Sec.12 had built at the time.

## 13. #21: the 16-core mem-tile (L2) funnel -- BUILT and MEASURED (216.0 GOP/s, 139 ms/forward)

Sec.12's measured design put ONE core per column because the shim tile's DMA
budget is 2 inputs + 1 output and the tiled body already uses all three (KV in,
Q in, C out). Sec.13 builds the mem-tile (L2) funnel that fans the column's
streams out to the other three core rows, so all 16 cores (4 columns x 4 rows)
run the same tiled fused attention body (`attn_fused_tile_bf16`, unchanged
kernel object `attn_tiled.a`).

**The funnel (`fused_tiled_funnel` in `iron/designs/fused_tiled_gate.py`).**
- SHIM keeps ONE stream per direction: KV in, Q in, C out (2-in/1-out budget).
- MEM TILE (`Tile(col, 1)`) of each column does the fan-out/fan-in:
  - KV: shim -> mem (`kv_l3l2`, depth 1) -> `forward(tile=mem)` to ONE
    `kv_l2l1` FIFO with 4 consumer handles (4 core rows) -- the other three
    rows **share the column's KV block** (broadcast, no 4x KV traffic).
  - Q: shim -> mem parent `q_l3l2` (4*Q_TILE per fill, depth 2) ->
    `split([r*Q_TILE], tile=mem)` into 4 L1 FIFOs, one per core row.
  - C: four core rows produce `c_l1l2` -> `join([r*Q_TILE], tile=mem)` into
    `c_l2l3` (4*Q_TILE, depth 2) -> shim drain.
- Work assignment: a column owns `ucol` attention units; its 4 core rows each
  take 4 of the 16 m-tiles of every unit (m = r*4 + g), so a core holds KV
  resident for 4 m-tiles per unit (L1 budget unchanged: 32 + 2*2 + 2*2 KB =
  40 KB + 16 KB stack). Workers are placed explicitly at `Tile(col, 2+r)`.
- Host layout per column: `KV [ucol][KV_TILE]` (one KV per unit, broadcast),
  `Q/C [ucol][g=0..3][r=0..3][Q_TILE]` (parent fills/drains are contiguous
  4*Q_TILE). Total traffic is unchanged at 96 KB/unit (1.409 GB/forward).
- All arms are emitted on `NPU1()` (5 arms in one session, one geometry --
  err -19 otherwise); metadata files (`layout`, `cores`, `ncols`, `ucol`,
  `units`) drive both the runner and the measurement harness.

**Gate (`run_fused_tiled.py` on `w16`, all 1024 units):** worst cos **0.999969**
against the same numpy fused reference (finite, all 16384 outputs nonzero per
unit); measurement-seed worst over all units **0.999965** (seed 4321).

**ONE-SESSION core scan** (`measure_fused_tiled.py . --mode cores --samples 60`,
interleaved; inputs converted + packed + synced OUTSIDE the timed region;
`flat4` = Sec.12 1 core/column layout, `w*` = Sec.13 funnel):

| arm | layout | cores | units | MMUL | med_us | spread | agg_GOP/s | per_core | fwd_ms | DMA_GB/s |
|---|---|---|---|---|---|---|---|---|---|---|
| flat4 | flat | 4 | 256 | 536.87 | 6694 | 1.23 | 80.20 | 20.05 | 375 | 3.76 |
| w4 | funnel | 4 | 256 | 536.87 | 8303 | 1.10 | 64.66 | 16.17 | 465 | 3.03 |
| w8 | funnel | 8 | 512 | 1073.74 | 8851 | 1.08 | 121.32 | 15.16 | 248 | 5.69 |
| w12 | funnel | 12 | 768 | 1610.61 | 9394 | 1.12 | 171.46 | 14.29 | 175 | 8.04 |
| w16 | funnel | 16 | 1024 | 2147.48 | 9942 | 1.08 | 216.00 | 13.50 | 139 | 10.13 |

Arms built by the committed harness (`build_fused_tiled_wide ||
build_attention_gemms.sh`): flat4 45465 B, w4 46313 B (+420 B insts), w8 85791
B (+824 B), w12 125263 B (+1228 B), w16 164735 B (+1632 B).

### What the numbers say

1. **The 16-core funnel works and is the measured 16-core design.** All 16
   cores ran 1024 units with gate cos 0.999969 (> 0.99), one instruction
   stream per core, KV shared across the 4 rows of each column.
2. **Same session, the funnel costs 1.24x at 4 cores.** w4 (one column x 4
   rows) med 8303 us / 64.66 GOP/s vs flat4 (4 columns x 1 core) 6694 us /
   80.20 GOP/s: per-core 16.17 vs 20.05 GOP/s (0.81x). The mem-tile hop and
   one shim serving 4 rows are not free; the 4-column flat design remains the
   faster 4-core shape.
3. **Scaling across rows: 3.34x aggregate for 4x cores.** w4 64.66 -> w16
   216.00 GOP/s; per-core 16.17 -> 13.50 GOP/s (efficiency 0.94 at 8, 0.88 at
   12, 0.84 at 16). The **Sec.12 projection (22.5 GOP/s x 16 = 361 GOP/s) is
   NOT reached: measured 16 cores = 216.0 GOP/s = 0.60x of the projection.**
4. **At the measured rate, compute still binds -- the projected binding-term
   flip did not survive the build.** 16-core compute = 139 ms/forward
   (30.06 / 216.0), ABOVE the traffic floor 111 ms (1.409 GB / 12.7 GB/s);
   effective bandwidth is 10.13 GB/s = 80 % of the 12.7 GB/s asymptote. The
   scaling loss is bandwidth/NoC contention as the columns ramp (fixed
   per-unit traffic, per-core rate falling 16.17 -> 13.50), not MAC
   throughput: the isolated core still has 22.5 GOP/s of MAC capacity.
5. **Measured 16-core forward = 139 ms.** vs the 114 ms floor: LOSES 1.22x;
   vs the host span 394-474 ms: WINS 2.83-3.41x. Compared with the 4-core
   measured 388 ms (Sec.12), the funnel cuts the forward price 2.79x (same
   session flat4 375 ms vs w16 139 ms = 2.70x).
6. **Manifest update (`xdna_npu/kernels.py`):** `attn-fused-tile` now carries
   the measured 16-core 216.0 GOP/s / 139 ms/forward alongside the Sec.12
   22.5 GOP/s/core slope; no projection remains as the headline 16-core fact.
   #21's two halves (kernel library + 16-core funnel measurement) are complete.

## 14. Correction: kernel-compute vs end-to-end wall time (and Linux wall split)

**Correction to Sec.13.** `139 ms/forward` is a **kernel-compute projection**
(9.942 ms resident `submit/wait` x 14 calls), not an end-to-end forward
measurement: input packing, upload, readback and decode were outside the timed
region. The comparison `139 ms ... vs host span 394-474 ms: WINS 2.83-3.41x`
compared kernel-only compute against a full host span and is **withdrawn as an
end-to-end claim**. The resident kernel rate (216.0 GOP/s at 16 cores) and the
relative design conclusions (funnel cost, row scaling) stand; the kernel design
is unchanged.

**Independent Windows replication (issue #21, comment 2026-12-25).** Porting
the same Sec.13 design gave a 24.7% funnel latency penalty at 4 cores (Linux
24.0%) and 3.23x row scaling w4->w16 (Linux 3.34x), with a uniform ~1.7x
absolute-kernel baseline difference (platform/toolchain, not an OS claim). Its
full host path measured 174.341 ms -> 35.925 ms per 1024 units (pack 22.682,
upload 0.307, kernel 4.655, read 1.494, decode 6.303), so the kernel was ~13%
of optimized wall time; outputs were byte-identical to its original path.

**Linux wall split (`measure_fused_tiled.py <w16> --mode wall --samples 30`,
one session, worst cos 0.999969):** pack 95.814 ms, upload 4.213 ms, kernel
8.575 ms, read 10.579 ms, decode 25.120 ms, **wall 144.607 ms per 1024 units**
(spread 1.17x). Pack+decode = 120.934 ms = 83.6% of wall; kernel = 5.9%.
Scaled to 14 calls = 2024.5 ms/forward for this Python/NumPy host path; it is
not a full-forward measurement either.

**Compile-flag check (`FUSED_TILED_OPT=-O3` vs default `-O2`):** kernel object
and `attn_tiled.insts.bin` are byte-identical; same-session resident w16
medians 10517 us / 204.18 GOP/s (-O2) vs 10476 us / 204.98 GOP/s (-O3),
within spread. `-O3` is not the platform gap.

**Environment:** power_mode=Default (mutating to Performance failed with
EACCES inside the container; needs host root), mlir-aie=1.3.2,
llvm-aie=22.0.0.2026120901+13962795, numpy=2.5.5, ml-dtypes=0.7.0, kernel
compile default -O2.

**Consequence:** end-to-end cost is host-layout dominated on both platforms;
kernel-only wins do not establish an end-to-end win. `--mode wall` is the
reproducible measurement; `--mode cores` remains the resident-kernel scan.
