"""The published bf16 NPU kernels' geometry -- one home (#81, #166).

`NPU_COMPILED_M` / `NPU_MAX_SEQ` / `NPU_BATCH` describe the *published xclbins*
(not a knob), and `check_npu_geometry` asserts the registry against them
device-free. They lived in `engine/backends.py` next to the torch/NPU data
plane and the auto calibrator; this module is the interface for "what shape are
the compiled kernels", imported by the backends, the server and the CLI.
"""
from __future__ import annotations

from .models import ModelSpec

# THE SINGLE SOURCE for "how many texts go into one NPU forward". Everything
# else reads this: both adapters' padding loop, the server's batching default
# (engine/server.py) and the CLI's --max-batch default (engine/cli.py).
#
# It is a *fact about the published xclbins*, not a knob: the kernels under
# XDNA_HOME/iron/gemms were compiled at M=4096 rows (frozen provenance:
# serve/qwen_backend.py:8 "M=4096 (batch 64 x seq 64)", and bf16_backend.py:26
# ROOTS offers one directory per compiled M). Changing this number changes no
# kernel; it only changes how often the frozen backend's own guard fires --
# serve/qwen_backend.py:50 (`assert M == self.M`) and serve/bf16_backend.py:42-44
# (KeyError for an M with no compiled directory).
#
# What was wrong before: the value existed FOUR times (both adapters, the server
# default, the CLI default) with nothing relating them, so the CLI could coalesce
# a different batch than the adapters padded to; and nothing checked it against
# the registry, so a spec with max_seq != 64 would make every NPU call for it
# assert deep inside frozen device code, far from the cause.
NPU_COMPILED_M = 4096   # rows in every published bf16 xclbin, both families
NPU_MAX_SEQ = 64        # tokens padded per text; == ModelSpec.max_seq for all specs
NPU_BATCH = NPU_COMPILED_M // NPU_MAX_SEQ   # texts per forward


def check_npu_geometry(spec: ModelSpec) -> None:
    """Raise if `spec` cannot run on the compiled NPU kernels.

    Device-free by design: it compares the registry against the compiled geometry,
    so it runs in CI with no /dev/accel and no XRT stack -- which is exactly where
    the mismatch would otherwise go unnoticed until a device call asserted inside
    frozen backend code with no pointer back to the cause.

    (#227) The kernels are strict in M only; the (batch, seq) split is a host-side
    padding decision, so a spec may declare any seq that divides the compiled M
    (`batch = M // seq`). NPU_MAX_SEQ remains the default geometry every compile
    gets when no explicit seq is requested.
    """
    if spec.max_seq < 1 or NPU_COMPILED_M % spec.max_seq:
        # Plain RuntimeError, deliberately NOT in the taxonomy (#101): a spec
        # that cannot run on the compiled kernels is a design/registry error
        # to fix (asserted device-free in CI), not a machine diagnosis -- a
        # degrade path must never classify it as "environment".
        raise RuntimeError(
            f"model '{spec.alias}' has max_seq={spec.max_seq}, which does not "
            f"divide the published NPU geometry M={NPU_COMPILED_M}; a forward "
            f"pads batch x seq to M and M={NPU_COMPILED_M} % {spec.max_seq} != 0. "
            f"A seq that divides M (e.g. {NPU_MAX_SEQ}, the compile default) is "
            f"host-side only -- no new kernels are needed.")


# ─── kernel target vs NPU generation (#179) ─────────────────────────────────
# The shipped families' xclbins were built for AIE-ML (AIE2) = XDNA 1 (Phoenix).
# XDNA 2 (Strix/Kraken/Strix Halo) is AIE2P and needs `--target=aie2p-none-unknown-elf`
# kernels; a family manifest records which target its kernels were built for.
# `NpuModelAdapter` refuses a mismatch BEFORE loading weights/kernels, as
# StackNotReadyError, rather than letting aiecc/xrt fail deep in the device path.
HOST_KERNEL_TARGET = "aie2"
KERNEL_TARGETS = ("aie2", "aie2p")
KERNEL_TARGET_BY_GENERATION = {"XDNA 1": "aie2", "XDNA 2": "aie2p"}
_TARGET_LABEL = {"aie2": "AIE-ML/AIE2, XDNA 1", "aie2p": "AIE2P, XDNA 2"}


def kernel_target_for_generation(xdna_gen: str | None) -> str | None:
    """The kernel target a device generation needs; None if unknown."""
    return KERNEL_TARGET_BY_GENERATION.get(xdna_gen or "")


def kernel_target_problem(target: str, xdna_gen: str | None) -> str | None:
    """None when kernels built for `target` may run on this device generation
    (or when the generation is unknown -- absence of evidence is not a
    mismatch), else the refusal text naming both targets and generations."""
    if target not in KERNEL_TARGETS:
        return f"unknown kernel target {target!r} (expected one of {KERNEL_TARGETS})"
    want = kernel_target_for_generation(xdna_gen)
    if want is None:
        # Generation unknown (no device / ioctl refused): no mismatch is
        # established, so there is nothing to refuse here -- the device path
        # reports its own "no NPU" error, and a genuine mismatch can only be
        # named once the generation is known.
        return None
    if want != target:
        return (f"compiled kernels target {target} ({_TARGET_LABEL[target]}), but this "
                f"machine's NPU is {xdna_gen}, which needs {want} "
                f"({_TARGET_LABEL[want]}); recompile on this machine with "
                f"`xdna-embed compile <model> --target {want}`")
    return None


def machine_generation() -> str | None:
    """This machine's NPU generation ("XDNA 1" / "XDNA 2") or None (#179)."""
    from xdna_npu.detect import detect
    return detect().xdna_gen


def kernel_target_status(xdna_gen: str | None) -> str:
    """One-line report of the shipped kernels' target vs this device (#179)."""
    base = f"{HOST_KERNEL_TARGET} ({_TARGET_LABEL[HOST_KERNEL_TARGET]})"
    if xdna_gen is None:
        return f"{base}; device generation not detected"
    problem = kernel_target_problem(HOST_KERNEL_TARGET, xdna_gen)
    if problem is None:
        return f"{base}; runs on this {xdna_gen} device"
    want = kernel_target_for_generation(xdna_gen)
    return f"{base}; MISMATCH on this {xdna_gen} device (needs {want})"
