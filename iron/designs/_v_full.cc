//===- attn_fused.cc ----------------------------------------------------*- C++ -*-===//
//
// Issue #21 item 2 -- the FUSED-ATTENTION COEXISTENCE GATE (NOT a shipping kernel).
//
// Sec.10 made the fused body a CONCRETE recipe. This file is that recipe, cut to
// the smallest body that forces every load-bearing family through ONE lowering on
// XDNA1/Phoenix and can be CHECKED, so it answers exactly one question --
// can GEMM + LUT softmax + GEMM COEXIST in one xclbin that RUNS on 5 AIE cols? --
// and nothing else (no per-head batching, masking or RoPE; those are later work).
//
// All three idioms are COPIED, not invented, from working precedents:
//   phase 1/3  aie::mmul  -- mm.cc's `MMUL acc(init); acc.mac(a,b) loop; .to_vector`
//   phase 2    softmax.cc  -- getExpBf16 (LUT; XDNA1 has NO native exp) summed,
//                            aie::inv, then scale. softmax.cc does NOT subtract a
//                            row max, so NEITHER does this -- no shift_bytes needed.
//
// ONE tile <8,8,8> for everything: size_A=size_B=size_C=64 (Sec.10: it is the
// LARGEST defined bf16 mmul tile; <16,16,16> is UNDEFINED and clang rejects it).
// Shapes line up with 64-elem tiles:
//   q   [8,8]     scores = q @ kt -> [8,8] = 64 = ONE softmax row (8 q-rows folded
//   kt  [8,8]     into the strip by construction -- a GATE, not full attention)
//   p   [8,8]     softmax(scores) in place
//   v   [8,8]     ctx = p @ v -> [8,8] = 64
// Correctness signal for the RUN gate: the softmax row sums to 1 (softmax.cc's
// own property). If RUN sees that, the fused arithmetic is real, not decorative.
//===----------------------------------------------------------------------===//

#define NOCPP
#define REL_WRITE 0
#define REL_READ 1

#include "../aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <lut_based_ops.h>

void attn_fused_bf16(bfloat16 *restrict q, bfloat16 *restrict kt,
                     bfloat16 *restrict v, bfloat16 *restrict ctx_out) {
  event0();
  using MM = aie::mmul<8, 8, 8, bfloat16, bfloat16, accauto>;

  // ---- phase 1: scores = q @ kt, one <8,8,8> mac over the (s=8) K dim ----
  // mm.cc idiom: seed the accumulator with the OUTPUT initial, then .mac().
  MM c1(aie::zeros<bfloat16, MM::size_C>());
  c1.mac(aie::load_v<MM::size_A>(q), aie::load_v<MM::size_B>(kt));
  aie::vector<bfloat16, MM::size_C> scores = c1.template to_vector<bfloat16>(0);
  aie::store_v(q, scores);   // scores -> memory, for softmax.cc's begin_vector path

  : LUT softmax over the 64-elem strip (softmax.cc verbatim shape) ----
  // 64 elems = four 16-groups: exp via getExpBf16, accumulate, inv, scale.
  {
    auto it_in  = aie::cbegin_vector<16>((bfloat16 *)q);
    auto it_exp = aie::begin_vector<16>((bfloat16 *)q);
    aie::accum<accfloat, 16> sum = aie::zeros<accfloat, 16>();
    for (int i = 0; i < 4; i++) {           // num_elems(64) / 16 == 4
      aie::vector<bfloat16, 16> g = *it_in++;
      aie::vector<bfloat16, 16> e = to_v16bfloat16(getExpBf16(g));
      *it_exp++ = e;
      sum = aie::add(sum, e);
    }
    bfloat16 inv = (bfloat16)aie::inv(aie::reduce_add(sum.to_vector<float>()));
    auto it_scale = aie::cbegin_restrict_vector<16>((bfloat16 *)q);
    auto it_soft  = aie::begin_restrict_vector<16>((bfloat16 *)q);
    for (int c = 0; c < 4; c++) {
      aie::vector<bfloat16, 16> in_e = *it_scale++;
      aie::accum<accfloat, 16> scaled = aie::mul(in_e, inv);
      *it_soft++ = scaled.to_vector<bfloat16>();
    }
  }

  : ctx = softmax @ v -- GEMM AFTER the softmax in the SAME body ----
  MM c2(aie::zeros<bfloat16, MM::size_C>());
  c2.mac(aie::load_v<MM::size_A>(q), aie::load_v<MM::size_B>(v));
  aie::store_v(ctx_out, c2.template to_vector<bfloat16>(0));
    event1();
}
