# Issue #21: MINIMAL design that CALLS attn_fused_bf16 once, on ONE core -- the
# LINK+RUN gate for the fused body (compile gate already passed).
#
# The kernel is 3-pointer: attn_fused_bf16(q, kt, ctx). ctx is BOTH the second GEMM
# operand (read in phase 3) and the output (written last), so the fused TILE needs
# 2 DMA inputs + 1 output. The 4-pointer version was rejected by Iron's tile placer
# ("tile (0,3) requires 3 input/1 output DMA channels, but only 2 input/2 output
# available") -- that is the SAME multi-operand-DMA constraint #156's recon found
# in whole_array, reproduced here on a hand-written design and worked around by
# folding the read-only v into the output buffer. Not a toolchain barrier to the
# FUSED ARITHMETIC (that legalized); a wiring fact about DMA channel roles.
from ml_dtypes import bfloat16
import numpy as np
from aie.iron import Kernel, ObjectFifo, Program, Runtime, Worker
from aie.iron.device import NPU1Col1
from aie.iron.controlflow import range_

def fused_gate(dev, trace_size, T=8):
    tensor_ty = np.ndarray[(T * T,), np.dtype[bfloat16]]

    attn = Kernel("attn_fused_bf16", "kernels.a",
                  [tensor_ty, tensor_ty, tensor_ty])

    inQ  = ObjectFifo(tensor_ty, name="inQ")
    inKT = ObjectFifo(tensor_ty, name="inKT")
    outC = ObjectFifo(tensor_ty, name="outC")

    def core_fn(of_q, of_kt, of_c, attn_kernel):
        for _ in range_(1):
            e_q  = of_q.acquire(1)
            e_kt = of_kt.acquire(1)
            e_c  = of_c.acquire(1)
            attn_kernel(e_q, e_kt, e_c)   # ctx doubles as v: read then written
            of_q.release(1); of_kt.release(1); of_c.release(1)

    worker = Worker(core_fn,
                    fn_args=[inQ.cons(), inKT.cons(), outC.prod(), attn])

    rt = Runtime()
    with rt.sequence(tensor_ty, tensor_ty, tensor_ty) as (Q, KT, C):
        rt.start(worker)
        rt.fill(inQ.prod(), Q)
        rt.fill(inKT.prod(), KT)
        rt.drain(outC.cons(), C, wait=True)

    return Program(dev, rt).resolve_program()


if __name__ == "__main__":
    dev = NPU1Col1()
    print(fused_gate(dev, 0))
