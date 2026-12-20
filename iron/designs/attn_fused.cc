//===- attn_fused.cc ----------------------------------------------------*- C++ -*-===//
//
// Issue #21 item 2 -- the FUSED-ATTENTION BODY GATE (NOT a shipping kernel).
//
// Sec.10 made the fused body a CONCRETE recipe; this file is that recipe and it
// now COMPILES, LINKS and (in the run gate) RUNS on XDNA1/Phoenix. It answers
// the one question Sec.10 left open: can GEMM + LUT softmax + GEMM COEXIST in
// one lowered body that runs on 5 AIE cols? It does not do full attention (no
// per-head batching, masking or RoPE) -- those are later, larger work.
//
// THE LOAD-BEARING MECHANISM (measured, not guessed): applying an eltwise pass
// over a mmul result by store_v then re-reading via begin_vector FAILS the
// backend ("unable to legalize ... G_BITCAST s256 -> <16xs16>") -- the mmul
// accumulator is [[chess::keep_in_registers]] (config.hpp:20) and the round-trip
// to memory is exactly what the legalization pass cannot bridge. conv2dk1.cc
// fuses GEMM+eltwise the SAME body by applying the eltwise to acc.to_vector()
// output IN-REGISTER and storing ONCE -- this body follows that pattern for the
// softmax phase: exp / inv / scale all operate on the register scores vector,
// no intermediate store to memory.
//
// Idiomes COPIED from working precedents (Sec.10's tiling: the wheel defines
// bf16 mmul tiles max <8,8,8>, NO <16,16,16>):
//   GEMM -- mm.cc `MMUL acc(zero); acc.mac(a,b); acc.to_vector<T>()`
//   softmax -- softmax.cc getExpBf16 LUT (no native exp on XDNA1), reduce_add,
//              aie::inv. softmax.cc does NOT subtract a row max; neither does this.
//
// ONE tile <8,8,8> (size_A=size_B=size_C=64). Shapes line up with 64-elem tiles:
//   scores = q[8x8] @ kt[8x8] -> 64 = ONE softmax row (8 q-rows folded into the
//   strip by construction -- a GATE, not real attention).
//   probs  = softmax(scores)   in register.
//   ctx    = probs @ q -> [8x8] = 64  (q is re-read as the 2nd GEMM operand so the
//            tile needs only 2 DMA inputs + 1 output -- the 3-in/1-out shape Iron
//            rejects; ctx is the drain-only output, undefined at kernel time).
// Correctness signal for the RUN gate: the device output matches a numpy
// scores->softmax->@q reference (cos ~ 1).
//===----------------------------------------------------------------------===//

#define NOCPP
#define REL_WRITE 0
#define REL_READ 1

#include <aie_api/aie.hpp>
#include <lut_based_ops.h>

extern "C" void attn_fused_bf16(bfloat16 *restrict q, bfloat16 *restrict kt,
                     bfloat16 *restrict ctx) {
  event0();
  using MM = aie::mmul<8, 8, 8, bfloat16, bfloat16, accauto>;

  // ---- phase 1: scores = q @ kt (one <8,8,8> accumulate over s=8) ----
  MM c1(aie::zeros<bfloat16, MM::size_C>());
  c1.mac(aie::load_v<MM::size_A>(q), aie::load_v<MM::size_B>(kt));
  aie::vector<bfloat16, MM::size_C> scores = c1.template to_vector<bfloat16>(0);

  // ---- phase 2: LUT softmax OVER THE REGISTER scores vector (no memory round-
  // trip -- that is what breaks legalization; conv2dk1 applies eltwise on-acc). ----
  // scores is 64 elems = four 16-groups; extract each via extract<16>(k).
  aie::accum<accfloat, 16> expsum = aie::zeros<accfloat, 16>();
  aie::vector<bfloat16, 16> g0, g1, g2, g3, e0, e1, e2, e3;
  g0 = scores.extract<16>(0); g1 = scores.extract<16>(1);
  g2 = scores.extract<16>(2); g3 = scores.extract<16>(3);
  e0 = to_v16bfloat16(getExpBf16(g0));
  e1 = to_v16bfloat16(getExpBf16(g1));
  e2 = to_v16bfloat16(getExpBf16(g2));
  e3 = to_v16bfloat16(getExpBf16(g3));
  expsum = aie::add(expsum, e0);
  expsum = aie::add(expsum, e1);
  expsum = aie::add(expsum, e2);
  expsum = aie::add(expsum, e3);
  bfloat16 inv = (bfloat16)aie::inv(aie::reduce_add(expsum.to_vector<float>()));
  // scale each exp group in-register, then grow back to the 64-wide probs vector.
  aie::accum<accfloat, 16> p0a = aie::mul(e0, inv);
  aie::accum<accfloat, 16> p1a = aie::mul(e1, inv);
  aie::accum<accfloat, 16> p2a = aie::mul(e2, inv);
  aie::accum<accfloat, 16> p3a = aie::mul(e3, inv);
  aie::vector<bfloat16, 16> p0 = p0a.to_vector<bfloat16>();
  aie::vector<bfloat16, 16> p1 = p1a.to_vector<bfloat16>();
  aie::vector<bfloat16, 16> p2 = p2a.to_vector<bfloat16>();
  aie::vector<bfloat16, 16> p3 = p3a.to_vector<bfloat16>();
  aie::vector<bfloat16, MM::size_C> probs = aie::concat(p0, p1, p2, p3);

  // ---- phase 3: ctx = probs @ q -- a GEMM consuming a REGISTER operand AFTER
  // the softmax, the part Sec.10 said has NEVER been shown. ----
  MM c2(aie::zeros<bfloat16, MM::size_C>());
  // phase 3 reads the INPUT q as the second GEMM operand (ctx is a drain-only
  // output buffer, undefined at kernel time), so the fused chain is:
  // scores=q@kt ; probs=softmax(scores) ; ctx=probs@q  -- softmax between two GEMMs.
  c2.mac(probs, aie::load_v<MM::size_B>(q));
  aie::store_v(ctx, c2.template to_vector<bfloat16>(0));
  event1();
}
