"""#76: the durable facts behind "no native vector kernel is adopted".

The on-device measurements live in iron/results/native-vector-kernel-adoption.md
(NPU wall-time is CI-only by policy — GPU/device timing never runs in CI). What
CAN and MUST be pinned here are the DECISION FACTS that carry the verdict and that
hold with no hardware at all: WHY the rope permutation is free, and WHY an affine
rmsnorm folds into the following GEMM. These are the two facts a future "adopt it
after all" would have to re-litigate. Written device-free and deterministic.

Each test is the algebraic claim; the results doc cites the same numbers. A test
that cannot tell a correct fold from a broken one is itself the defect, so every
one also asserts the NEGATIVE control (the same code with the fix removed fails).
"""
from __future__ import annotations
import re
import numpy as np

HD = 128
H = HD // 2


def _interleaved_rope(v, cos, sin):
    # aie2p/rope.cc: even/odd interleaved pairs. v reshaped to [...,H,2].
    ev, od = v[..., 0], v[..., 1]
    return np.stack([ev * cos - od * sin, ev * sin + od * cos], -1)


def _halfsplit_rope(v, cos, sin):
    # serve/qwen_forward.py:apply_rope -- half-split, the layout Qwen needs.
    x1, x2 = v[..., :H], v[..., H:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)


# the pair permutation that maps half-split order <-> interleaved order
PERM = np.empty(HD, dtype=np.int64)
PERM[0::2] = np.arange(H)
PERM[1::2] = np.arange(H) + H
INVP = np.argsort(PERM)


def _qk_scores(q, k, nq, nkv):
    # [B,S,heads,HD] -> [B,heads,S,S] after GQA repeat; q @ k^T is what attention uses.
    q = q.transpose(0, 2, 1, 3)
    k = np.repeat(k.transpose(0, 2, 1, 3), nq // nkv, 1)
    return (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(HD)


def _rng(*shape, seed=5):
    return np.random.default_rng(seed).standard_normal(shape)


def test_pair_permutation_leaves_qk_invariant():
    """The permutation that reconciles the two rope layouts costs NOTHING at the
    consumer (q @ k^T), because BOTH q and k carry the SAME head-dim permutation,
    which cancels in the inner product. This is WHY the results doc calls the layout
    gap 'free' (fold into the qkv GEMM weight rows) and not 'a real cost' -- the
    claim #76 measured FALSE in the older record."""
    B, S, NQ, NKV = 2, 16, 4, 2
    pos = np.arange(S, dtype=float)
    inv = 1.0 / (1e6 ** (np.arange(H).astype(float) / HD))
    cos, sin = np.cos(np.outer(pos, inv))[:, None, :], np.sin(np.outer(pos, inv))[:, None, :]
    x = _rng(B, S, HD)
    Wq = _rng(NQ, HD, HD)
    Wk = _rng(NKV, HD, HD)
    # baseline: unpermuted GEMM -> software (half-split) rope
    q = np.einsum("bsk,hok->bsho", x, Wq)
    k = np.einsum("bsk,hok->bsho", x, Wk)
    qb, kb = _halfsplit_rope(q, cos, sin), _halfsplit_rope(k, cos, sin)
    # adopted: fold the permutation into the GEMM WEIGHT ROWS (per head) -> output
    # arrives in the kernel's pair layout; the kernel rope's it in place.
    qp = np.einsum("bsk,hok->bsho", x, Wq[:, PERM, :])
    kp = np.einsum("bsk,hok->bsho", x, Wk[:, PERM, :])
    qr = _interleaved_rope(qp.reshape(B, S, NQ, H, 2), cos, sin).reshape(B, S, NQ, HD)
    kr = _interleaved_rope(kp.reshape(B, S, NKV, H, 2), cos, sin).reshape(B, S, NKV, HD)
    # (1) rope in perm space == permutation of the software rope
    assert np.abs(qr - qb[:, :, :, PERM]).max() < 1e-9
    assert np.abs(kr - kb[:, :, :, PERM]).max() < 1e-9
    # (2) the CONSUMER is invariant -- this is the load-bearing assertion
    sa, sb = _qk_scores(qb, kb, NQ, NKV), _qk_scores(qr, kr, NQ, NKV)
    assert np.abs(sa - sb).max() < 1e-9, np.abs(sa - sb).max()
    # NEGATIVE control: permute ONLY q (the naive/doubling-LUT mistake) and it BREAKS.
    broken = _qk_scores(qr, kb, NQ, NKV)
    assert np.abs(sa - broken).max() > 1e-2, "control is vacuous: q-only perm also invariant"


def test_affine_rmsnorm_folds_into_the_next_gemm():
    """rms_norm(input, output, cols) has NO weight tensor (gamma=1, eps=1e-5), so
    Qwen's AFFINE norm is not that op. But the per-column weight folds into the
    FOLLOWING GEMM's weight rows, leaving only the per-ROW inv_rms scalar -- so
    adopting a gamma=1 rmsnorm kernel buys nothing the glue cannot already do.
    The negative control: folding into the WRONG axis (rows vs cols) breaks it."""
    N, F = 8, 4
    x = _rng(N, HD, seed=3)
    w = np.random.default_rng(4).uniform(-1.5, 1.1, HD)          # affine norm weight
    W = _rng(HD, F, seed=6)                                          # next GEMM (in,out)
    eps = 1e-6
    inv_rms = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    affine_then_gemm = (x * inv_rms * w) @ W                       # what Qwen does today
    # fold w into the GEMM weight (per INPUT column), keep a gamma=1 rmsnorm on x
    folded = ((x * inv_rms) @ (w[:, None] * W))
    assert np.abs(affine_then_gemm - folded).max() < 1e-6
    # NEGATIVE control: a gamma=1 rmsnorm with NO fold drops the affine weight
    # entirely -- proving w is load-bearing and the fold is not a no-op.
    no_fold = (x * inv_rms) @ W
    assert np.abs(affine_then_gemm - no_fold).max() > 1e-2, "control vacuous: w had no effect"
    # eps immateriality: 1e-5 (the kernel's constant) vs 1e-6 (Qwen's) is below bf16
    # resolution -- it is NOT a reason to reject a gamma=1 kernel, so record it honestly.
    inv2 = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    assert np.abs((x * inv_rms * w) - (x * inv2 * w)).max() < 1e-4


def test_gamma_one_rmsnorm_is_row_scale_invariant():
    """WHY the fold is safe: a gamma=1 rmsnorm is invariant to per-ROW rescaling, so
    moving the per-column weight across the GEMM boundary (a per-COLUMN op) never
    collides with it (a per-ROW op). Control: a per-COLUMN rescale is NOT invariant."""
    x = _rng(6, HD, seed=9) + 0.5
    def rms1(v):
        return v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-5)
    s = np.random.default_rng(2).uniform(0.2, 5.0, (x.shape[0], 1))
    # row scale is invariant UP TO the eps term (eps is added AFTER mean(v^2), so
    # scaling a row by s scales the mean by s^2 but not eps). Measured diff ~1.3e-5
    # at s<=5 -- far below the bf16 resolution the forward runs at, so "invariant"
    # for our purposes, and the honest bound is a fraction of eps, not zero.
    assert np.abs(rms1(x) - rms1(x * s)).max() < 1e-3, "row scale should only move eps"
    col = np.random.default_rng(11).uniform(0.2, 5.0, (1, HD))
    # a per-COLUMN rescale is NOT absorbed at all (max diff ~1.9 here): this is the
    # asymmetry that makes moving the per-COLUMN weight `w` across the GEMM safe
    # while the per-ROW rmsnorm stays put -- they act on orthogonal axes.
    assert np.abs(rms1(x) - rms1(x * col)).max() > 0.5, "col scale control vacuous"


# --- anti-drift on the toolchain harness that reproduces the availability table ---

def test_the_vector_build_harness_avoids_the_cmake_path():
    """build_vector_kernels.sh exists precisely because the CMAKE path is unbuildable
    in the container (gcc-13 pin + missing libxilinxopencl.a). If it ever regressed to
    `make`/cmake it would fail on the box it was written for. Static contract: no cmake,
    the AIE2 target, -t 0 (the redirect trap), and the three #76 kernels' aie2p sources."""
    import pathlib
    sh = pathlib.Path(__file__).parent.parent / "iron/designs/build_vector_kernels.sh"
    src = sh.read_text(encoding="utf-8")
    assert sh.exists() and "aie2-none-unknown-elf" in src
    assert "-t 0" in src and "aiecc" in src
    for name in ("rope.cc", "layer_norm.cc", "rms_norm.cc"):
        assert name in src, f"harness no longer covers {name} (the #76 set)"
    # The prose EXPLAINS the cmake blocker (the word appears in comments); only
    # EXECUTED lines may not USE it. A blanket "no cmake substring" guard would
    # fail on correct code -- a guard that cries wolf gets ignored.
    code = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    offenders = [ln for ln in code if "cmake" in ln.lower() or re.search(r"\bmake\b", ln)]
    assert not offenders, "harness reintroduced the cmake/make path: %r" % offenders


def test_the_record_keeps_the_correction_visible():
    """ADR-0001: corrections stay visible, never silently rewritten. The adoption doc
    exists and names the corrected claim; the capability doc keeps BOTH the old figure
    and the retraction."""
    import pathlib
    root = pathlib.Path(__file__).parent.parent
    doc = (root / "iron/results/native-vector-kernel-adoption.md").read_text(encoding="utf-8")
    cap = (root / "iron/results/npu-capability-coverage.md").read_text(encoding="utf-8")
    assert "0.99998972" in doc and "1.32x" in doc           # rope verified, but slower
    assert "measured FALSE" in cap and "0.579" in cap       # correction kept next to the original
