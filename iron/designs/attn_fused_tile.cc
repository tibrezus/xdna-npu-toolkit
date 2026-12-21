//===- attn_fused_tile.cc ----------------------------------------------*- C++ -*-===//
//
// Issue #21 -- the TILED fused attention body: ONE <8,8,8> mmul tile over
// rows x 64 keys x HD=128, tiled across MxN and driven from one instruction
// stream (the tiled Iron design in fused_tiled_gate.py).
//
// It is the Sec.11 gate body (attn_fused.cc: scores q@kt -> LUT softmax ->
// ctx probs@q) generalised from ONE 8x8x8 tile to a REAL attention tile:
//
//   tile = 8 query rows x S=64 keys x HD=128
//     q       : 16 blocks of 64 bf16 (kb = 0..15)  -> 1024 bf16  (2 KB)
//     kv      : kt 128 blocks | v 128 blocks       -> 16384 bf16 (32 KB)
//               kt[(kb*8 + b)*64] = K^T[hd 8kb..][keys 8b..]  (8x8, row-major)
//               v [(b*16 + nb)*64] = V[keys 8b..][hd 8nb..]   (8x8, row-major)
//     ctx     : 16 blocks of 64 bf16 (nb = 0..15)  -> 1024 bf16  (2 KB)
//
// All operands are in BLOCKED layout (8x8 blocks of 64 contiguous bf16) --
// the layout the <8,8,8> mmul consumes, assembled by the DMA/host outside the
// kernel (the measurement harness builds it in numpy).
//
// Per tile the body does EXACTLY the attention arithmetic:
//   phase 1  scores = q @ kt      : 8 key-blocks x 16 k-steps = 128 mmul.mac
//   phase 2  softmax per ROW      : 64 exps per row over the 8 key-blocks
//   phase 3  ctx = probs @ v      : 16 n-blocks x 8 k-steps   = 128 mmul.mac
//   = 256 mmul.mac = 131072 MAC per tile (+ 1 row-sum mmul, see below).
//
// THE TWO NEW MECHANISMS (neither is in the Sec.11 gate):
//  1. PER-ROW softmax -- the gate softmaxed a flat 64-vector, which for a real
//     attention row is the 64 KEYS of ONE query row. Here the Q=8 rows sit in
//     the same 8x8 block, so the row sum is taken with ONE extra <8,8,8> mmul
//     by an all-ones B matrix: s (8 rows x 8 partial sums) @ ones -> every
//     element (r,c) = sum of row r. That keeps the whole softmax in registers
//     (no memory round-trip, which Sec.11 showed fails legalization --
//     the mmul accumulator is [[chess::keep_in_registers]]).
//  2. The 8 exp blocks eblk[0..7] (8 rows x 8 keys each) stay live across the
//     phase-1 loop so phase 2 can scale each by its row's 1/sum, then feed
//     phase 3 as the A operand per key-block.
//===----------------------------------------------------------------------===//

#define NOCPP
#include <aie_api/aie.hpp>
#include <lut_based_ops.h>

namespace {
using MM = aie::mmul<8, 8, 8, bfloat16, bfloat16, accauto>;
using Vec64 = aie::vector<bfloat16, 64>;
using Vec16 = aie::vector<bfloat16, 16>;

// exp of a 64-elem bf16 vector (4 x 16-wide chunks of the bf16 LUT).
__aie_inline Vec64 exp64(const Vec64 &scores) {
  Vec16 g0 = scores.extract<16>(0);
  Vec16 g1 = scores.extract<16>(1);
  Vec16 g2 = scores.extract<16>(2);
  Vec16 g3 = scores.extract<16>(3);
  Vec16 e0 = to_v16bfloat16(getExpBf16(g0));
  Vec16 e1 = to_v16bfloat16(getExpBf16(g1));
  Vec16 e2 = to_v16bfloat16(getExpBf16(g2));
  Vec16 e3 = to_v16bfloat16(getExpBf16(g3));
  return aie::concat(e0, e1, e2, e3);
}
}  // namespace

extern "C" void attn_fused_tile_bf16(bfloat16 *restrict q,
                                     bfloat16 *restrict kv,
                                     bfloat16 *restrict ctx) {
  event0();
  bfloat16 *kt = kv;              // 16 x 8 blocks
  bfloat16 *vv = kv + 128 * 64;   //  8 x 16 blocks

  // ---- phase 1: 8 key-blocks of scores = q @ kt (16 k-steps each) ----
  Vec64 eblk[8];
  aie::accum<accfloat, 64> esum = aie::zeros<accfloat, 64>();
  for (int b = 0; b < 8; b++) {
    MM c(aie::zeros<bfloat16, MM::size_C>());
    for (int kb = 0; kb < 16; kb++) {
      c.mac(aie::load_v<64>(q + kb * 64),
            aie::load_v<64>(kt + (kb * 8 + b) * 64));
    }
    Vec64 sc = c.template to_vector<bfloat16>(0);
    Vec64 e = exp64(sc);
    eblk[b] = e;
    esum = aie::add(esum, e);
  }

  // ---- phase 2: per-row softmax, in registers ----
  // row sums: s (8 rows x 8 cols) @ ones -> element (r,c) = sum over row r.
  Vec64 svec = esum.to_vector<bfloat16>();
  Vec64 ones = aie::broadcast<bfloat16, 64>((bfloat16)1.0f);
  MM cs(aie::zeros<bfloat16, MM::size_C>());
  cs.mac(svec, ones);
  Vec64 rowsum = cs.template to_vector<bfloat16>(0);
  // 1/sum, elementwise (all 8 cols of a row hold the same sum). bf16 inv is
  // legal on this tile (the aie::inv overload takes any vector type).
  Vec64 invb = aie::inv(rowsum);
  for (int b = 0; b < 8; b++) {
    // scale IN PLACE: the 8 blocks are the phase-3 A operands, so reuse them
    // rather than carrying a second 8-vector live set (stack/register budget).
    eblk[b] = aie::mul(eblk[b], invb).template to_vector<bfloat16>();
  }

  // ---- phase 3: ctx = probs @ v (16 hd-blocks x 8 key-blocks) ----
  for (int nb = 0; nb < 16; nb++) {
    MM c(aie::zeros<bfloat16, MM::size_C>());
    for (int b = 0; b < 8; b++) {
      c.mac(eblk[b], aie::load_v<64>(vv + (b * 16 + nb) * 64));
    }
    aie::store_v(ctx + nb * 64, c.template to_vector<bfloat16>(0));
  }
  event1();
}
