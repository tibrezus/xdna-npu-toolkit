"""Blocked 8x8 layouts + numpy reference for the TILED fused attention design
(issue #21). The <8,8,8> mmul consumes an 8x8 block of 64 contiguous bf16, and
`attn_fused_tile_bf16` feeds it one block per pointer advance, so the tensors are
packed in BLOCKED layout by the host (outside any timed region) and unpacked on
the way back. This module is the ONE home for that layout + its reference.

Shapes (Qwen3-0.6B attention unit: 128 rows = rep=2 x S=64, S=64 keys, HD=128):
    Q  [128, 128]  -> [16 m-tiles, 16 kb, 8 rows, 8 hd]   (1024 bf16 per m-tile)
    K  [ 64, 128]  -> kt [16 kb, 8 key-blocks, 8 k, 8 key] (K^T blocks)
    V  [ 64, 128]  -> v  [ 8 key-blocks, 16 hd-blocks, 8 key, 8 hd]
    KV = concat(kt_blocks[128], v_blocks[128]) = 16384 bf16 (32 KB per unit)
    C  [128, 128]  -> [16 m-tiles, 16 hd-blocks, 8 rows, 8 hd]
"""
import numpy as np

HD = 128
S = 64
R = 8
MTILES = 16          # 128 query rows / 8
KD = HD // 8         # 16 k-blocks
NB = S // 8          # 8 key-blocks
NBD = HD // 8        # 16 hd-blocks
Q_TILE = KD * 64     # 1024 elements per m-tile
KV_TILE = (KD * NB + NB * NBD) * 64   # 128 + 128 blocks = 16384
UNIT_ELEMS = MTILES * Q_TILE          # 16384 per tensor per unit


def pack_q(qf: np.ndarray) -> np.ndarray:
    """[128, 128] -> [16 m-tiles, 1024] blocked q (16 kb x 8 rows x 8 hd)."""
    return (qf.reshape(MTILES, R, KD, 8)
              .transpose(0, 2, 1, 3)
              .reshape(MTILES, Q_TILE))


def pack_kv(kf: np.ndarray, vf: np.ndarray) -> np.ndarray:
    """K [64,128], V [64,128] -> [16384]: kt blocks then v blocks."""
    kt = (kf.reshape(NB, 8, KD, 8)
            .transpose(2, 0, 3, 1)      # [kb][keyblk][k][key]
            .reshape(KD * NB, 64))
    v = (vf.reshape(NB, 8, NBD, 8)
           .transpose(0, 2, 1, 3)       # [keyblk][hdblk][key][hd]
           .reshape(NB * NBD, 64))
    return np.concatenate([kt, v], axis=0).reshape(KV_TILE)


def unpack_ctx(ct: np.ndarray) -> np.ndarray:
    """[16 m-tiles, 1024] -> [128, 128] row-major ctx."""
    return (ct.reshape(MTILES, NBD, R, 8)
              .transpose(0, 2, 1, 3)
              .reshape(128, HD))


FUNNEL_ROWS = 4


def pack_funnel_q(qf: np.ndarray) -> np.ndarray:
    """[128,128] -> [g=0..3][r=0..3][Q_TILE]: core row r takes m-tile r*4+g."""
    q = pack_q(qf).reshape(MTILES, Q_TILE)
    return q.reshape(FUNNEL_ROWS, MTILES // FUNNEL_ROWS, Q_TILE).transpose(1, 0, 2)


def unpack_funnel_ctx(c_unit: np.ndarray) -> np.ndarray:
    """[g=0..3][r=0..3][Q_TILE] -> [MTILES, Q_TILE] (inverse of the Q order)."""
    c = np.asarray(c_unit).reshape(FUNNEL_ROWS, MTILES // FUNNEL_ROWS, Q_TILE)
    return c.transpose(1, 0, 2).reshape(MTILES, Q_TILE)


def reference(qf: np.ndarray, kf: np.ndarray, vf: np.ndarray) -> np.ndarray:
    """scores = Q @ K^T ; row-softmax over the 64 keys ; ctx = probs @ V.

    The kernel (like softmax.cc, and unlike a numerically careful softmax) does
    NOT subtract the row max -- the inputs here are ~N(0, 0.3) so exp() is safe
    and the reference matches the device's arithmetic exactly in that respect.
    """
    scores = qf.astype(np.float32) @ kf.astype(np.float32).T      # [128, 64]
    ex = np.exp(scores)
    probs = ex / ex.sum(axis=1, keepdims=True)
    return probs.astype(np.float32) @ vf.astype(np.float32)       # [128, 128]
