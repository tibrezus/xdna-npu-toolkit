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
    """
    if spec.max_seq != NPU_MAX_SEQ:
        # Plain RuntimeError, deliberately NOT in the taxonomy (#101): a spec
        # that cannot run on the compiled kernels is a design/registry error
        # to fix (asserted device-free in CI), not a machine diagnosis -- a
        # degrade path must never classify it as "environment".
        raise RuntimeError(
            f"model '{spec.alias}' has max_seq={spec.max_seq} but the published "
            f"NPU kernels are compiled at M={NPU_COMPILED_M} with seq={NPU_MAX_SEQ} "
            f"(batch {NPU_BATCH}); a different seq length needs its own compiled "
            f"design. See iron/designs/ for the geometry, or `xdna-embed compile "
            f"{spec.alias}` for an ONNX export path.")
    if NPU_COMPILED_M % spec.max_seq:
        raise RuntimeError(
            f"compiled M={NPU_COMPILED_M} is not a multiple of {spec.alias} "
            f"max_seq={spec.max_seq}; a batch could not be padded to M.")
