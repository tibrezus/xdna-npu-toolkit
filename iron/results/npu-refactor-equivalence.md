# Refactor equivalence: the batching driver (#83)

Measured 2026-12 on AMD Ryzen 7 7840HS, Phoenix XDNA 1 (fw 1.5.5.391),
5 AIE cols, container `xdna-npu-stack:46` (mlir-aie 1.3.2),
`--device /dev/accel/accel0 --ulimit memlock=-1:-1`.

## Claim being tested

Replacing the two near-identical adapter loops with one `embed_in_batches`
driver must not change a single number the device produces.

## Method: same code path, two trees, one device, one session

`origin/main` (pre-refactor) checked out into a **separate worktree** and mounted
at `/repo` in the same container, with identical env
(`XDNA_HOME=/xdna`, `QWEN_WEIGHTS`, `HF_HOME`) and the same frozen xclbins
under `/xdna/iron/gemms`. Both trees run the same probe script. The two runs
are separate processes but the same device and the same kernels, and no timing
is involved — only values — so the cross-run caveat that applies to wall
times does not apply here.

## Result

130 texts (3 chunks: 64 + 64 + 2, so both internal chunk boundaries and the
padded tail are exercised), `minilm` on the NPU:

| row | checksum | first 3 values |
|---|---|---|
| 0 | 0.025472551584243774 | 0.04416 0.07643 0.07303 |
| 63 | 0.001818835735321045 | 0.03659 0.08768 0.0718 |
| 64 | -0.04943026602268219 | 0.05198 0.09648 0.08833 |
| 127 | 0.09717021882534027 | 0.02425 0.07632 0.06852 |
| 128 | 0.02452106773853302 | 0.02564 0.07345 0.079 |
| 129 | 0.026348471641540527 | 0.01926 0.07463 0.0801 |

Both trees print **identical** values, to the last digit printed, and
`shape (130, 384) finite True` in both. A 3-text probe was likewise identical
(`45.57514190673828`, row0 `[-0.0303 0.0335 0.0085 0.0262 -0.0342]`).

Conclusion: the refactor is behaviour-preserving on the device, at the
chunk boundaries specifically.

## Also measured here (kept, because it is a device fact)

Loading **both** NPU backends in one process (`minilm` then `qwen3-0.6b`,
i.e. `Bf16Backend` and `QwenBf16Backend` resident together) failed at kernel
context creation:

    RuntimeError: DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed (err=-28): No space left on device

This is the *unexplored* boundary noted in
`iron/results/npu-capability-coverage.md`: it is not the 24-xclbin/96-context
registration capacity (that probe succeeded), and it is not "4 contexts". It
looks like a driver-side resource exhaustion (err=-28 ENOSPC, likely pinned/
locked memory for DMA buffers) once two backends' worth of xclbin-backed
contexts are live in one process. **Not caused by #83 — measured on both trees, not predicted.** The identical
probe (`NpuBackend` for `minilm`, then `qwen3-0.6b`, one process) ran against
the refactor branch AND against `origin/main` (`17b5cf7`, pre-refactor) through
a second worktree mounted at `/repo`. Both printed `ok minilm (1, 384)` and
then the **same** `RuntimeError: DRM_IOCTL_AMDXDNA_CREATE_HWCTX IOCTL failed
(err=-28): No space left on device`. The failure predates this change.
Consequence for users: one NPU model family per process is the safe pattern
today; `AutoBackend` calibration already builds and releases candidates one at
a time for exactly this reason.

## Not measured

The `qwen3-0.6b` NPU path was not exercised end-to-end in this session because
the both-backends run above hit the HWCTX failure. The qwen adapter change is
the same mechanical substitution as the bert one (the two loops were 88 %
identical by difflib), and the driver itself is proven against the old loop
by `test_driver_matches_the_pre_refactor_loop_exactly`. Flagged, not glossed.
