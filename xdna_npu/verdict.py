"""Feasibility verdict: what can actually run on *this* NPU.

The key insight (see the FastFlowLM feasibility analysis) is that an LLM
runtime needs precompiled ``.xclbin`` overlays sized for the chip's tile
geometry. There is no open AIE overlay compiler and no redistributable
Phoenix overlay, so the column count is the practical gate:

    cols >= 8  -> XDNA 2 (Strix/Kraken/Strix Halo): LLM-capable today
    cols <  8  -> XDNA 1 (Phoenix/Hawk Point):     LLMs NOT feasible on Linux

For XDNA 1 the realistic local-LLM path is the integrated GPU (Radeon 780M
on a 7840HS) via ROCm/HIP, not the NPU.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

from .detect import NpuDevice
from .timeouts import PROBE_TIMEOUT

MIN_COLS_FOR_LLM = 8

# The pinned ROCm install, probed FIRST: the old bare `rocminfo` probe handed
# the ISA answer to whatever won the $PATH race (S607, #96), and this string
# ends up in commands an operator copies. One home so tests can stage it.
_ROCM_ROCMINFO = "/opt/rocm/bin/rocminfo"


@dataclass
class Verdict:
    can_run_llm: bool
    summary: str
    detail: str
    recommendation: str


def _igpu() -> tuple[str | None, str | None, set[str]]:
    """Detect the AMD integrated GPU (model, gfx arch string) for the fallback path.

    Returns (name, gfx, hung). `hung` names the probes that TIMED OUT -- a
    different fact from "tool absent": a hang is not evidence about the
    hardware, so assess() must say the tool and the bound instead of the old
    silent `except Exception: pass` (#99)."""
    hung: set[str] = set()
    name = None
    # S607 (#96): resolve lspci ONCE via shutil.which and invoke the absolute
    # path. The bare name re-raced $PATH on every call -- a decoy `lspci`
    # earlier on PATH could feed the verdict a controller line of its own
    # choosing. which() -> None skips the probe: the same "lspci absent ->
    # name=None" degrade the OSError arm below documents (#101).
    lspci = shutil.which("lspci")
    if lspci:
        try:
            out = subprocess.run(  # noqa: S603 -- argv[0]=shutil.which('lspci') absolute (S607 decoy guard) + fixed `-nn`
                [lspci, "-nn"], capture_output=True, text=True, check=False,
                timeout=PROBE_TIMEOUT).stdout
            for line in out.splitlines():
                if "VGA compatible controller" in line and "AMD" in line:
                    # 'c8:00.0 VGA compatible controller [0300]: <NAME> [1002:15bf] (rev c2)'
                    desc = line.split("]:", 1)[-1].strip() if "]:" in line else line
                    desc = re.sub(r"\[[0-9a-fA-F]{4}:[0-9a-fA-F]{4}\]", "", desc)  # drop ids
                    desc = re.sub(r"\(rev[^)]*\)", "", desc).strip(" []")
                    name = desc or None
        except subprocess.TimeoutExpired:
            hung.add("lspci")
        except OSError:
            # lspci resolved but refused to exec (permission, vanished under
            # us): the iGPU line is best-effort decoration on the verdict --
            # degrade to name=None, never fail the verdict for it (#101).
            # TimeoutExpired is the arm above (surfaced as a diagnosable
            # hung probe, #99); other SubprocessErrors are unreachable --
            # run() without check=True never raises CalledProcessError.
            pass
    # gfx arch: ask ROCm, which compiles for the REAL ISA. A marketing-name
    # lookup is a guess that goes wrong across product lines: this 780M box is
    # gfx1103, while a name table would say gfx1100 -- and a hint that exports
    # PYTORCH_ROCM_ARCH=gfx1100 then fails to compile anything on it.
    gfx = None
    # S607 (#96): the pinned ROCm install is authoritative -- probing the bare
    # `rocminfo` first let the $PATH race decide the ISA. which() resolves the
    # PATH candidate ONCE to an absolute path for the fallback arm, and the
    # dedup keeps a machine whose PATH rocminfo IS the pinned install at a
    # single probe. Multi-candidate probing (a broken install falls through to
    # the next) is preserved.
    candidates = list(dict.fromkeys(
        c for c in (_ROCM_ROCMINFO, shutil.which("rocminfo")) if c))
    # The handler is INSIDE the loop: a candidate that is absent or unexecutable
    # must fall through to the NEXT one, not abort the search. With it outside
    # (as on main, and as this PR's first draft), whichever candidate came
    # first masked the other -- a machine whose rocminfo lives only on $PATH,
    # or only in /opt/rocm, lost its ISA and fell through to the name guess.
    for cand in candidates:
        try:
            out = subprocess.run(  # noqa: S603 -- argv[0]=candidates = the pinned _ROCM_ROCMINFO install path first, then shutil.which('rocminfo') -- absolute, deduped
                [cand], capture_output=True, text=True, check=False,
                timeout=PROBE_TIMEOUT).stdout
        except subprocess.TimeoutExpired:
            # The diagnosable outcome: a hung rocminfo (GPU reset, driver wedge)
            # is NOT evidence about the ISA. Distinct from "rocminfo absent",
            # which may fall through to the marketing-name guess -- a silent
            # ROCm must not yield a guessed arch whose override then fails to
            # compile. Stop probing (a second candidate would most likely hang
            # too) and let assess() name the tool and the bound (#99).
            hung.add("rocminfo")
            break
        except OSError:
            # This candidate is absent or refused to exec; the NEXT one is
            # still worth trying (#101: "binary absent" stays its own fact).
            # Other SubprocessErrors are unreachable -- run() without check=True
            # never raises CalledProcessError.
            continue
        archs = re.findall(r"amdgcn-amd-amdhsa--(gfx[0-9a-z]+)", out)
        if archs:
            gfx = archs[0]
            break

    if gfx is None and "rocminfo" not in hung and name and any(
            k in name for k in ("780M", "760M", "Phoenix", "Radeon 700M")):
        gfx = "gfx1100"        # last-resort guess, clearly second-best
    return name, gfx, hung


def assess(dev: NpuDevice) -> Verdict:
    cols = dev.aie_info.cols if dev.aie_info else None

    if cols is None:
        return Verdict(
            can_run_llm=False,
            summary="UNDETERMINED",
            detail="Could not read the AIE tile-array geometry from the driver, "
                   "so the feasibility verdict cannot be computed.",
            recommendation="Resolve the ioctl / device-node errors above first.",
        )

    if cols >= MIN_COLS_FOR_LLM:
        return Verdict(
            can_run_llm=True,
            summary="LLM-CAPABLE (XDNA 2)",
            detail=(f"This NPU has {cols} AIE columns ({dev.aie_family}, {dev.xdna_gen}). "
                    "XDNA 2 (Strix/Kraken/Strix Halo, AIE2P) is the generation LLM "
                    "runtimes target: the precompiled .xclbin overlays shipped by "
                    "FastFlowLM and Lemonade are built for this 8-column geometry. "
                    "Caveat: that works through their overlay runtime, not through "
                    "self-compiled kernels -- the overlay compiler is not open, and "
                    "this toolkit's shipped kernels target AIE2 (XDNA 1), not AIE2P."),
            recommendation=("Install `flm` / Lemonade (the overlay path) and run e.g. "
                            "`flm run llama3.2:1b`. The NPU diagnostics in this toolkit "
                            "work on XDNA 2; `xdna-embed` uses aie2p only for families "
                            "compiled on this machine with `--target aie2p`."),
        )

    igpu, gfx, hung = _igpu()
    igpu_line = ""
    # The export lines must match the DETECTED arch: an override aimed at a
    # different tile (gfx1100 on a gfx1103 box) makes the compile fail outright.
    # An arch override aimed at the wrong tile (gfx1100 on a gfx1103 box) breaks
    # the compile outright. `rocminfo` listing the ISA means ROCm supports that
    # tile natively -- which is exactly when NO override should be set.
    if gfx:
        arch_note = (f"ROCm already lists ISA {gfx} on this host, so set NO "
                     "HSA_OVERRIDE_GFX_VERSION / PYTORCH_ROCM_ARCH: an override "
                     "aimed at another tile breaks the compile.")
    elif "rocminfo" in hung:
        arch_note = (f"rocminfo did not answer within {PROBE_TIMEOUT}s (wedged GPU "
                     "or ROCm runtime? `dmesg | grep amdgpu`): no arch was "
                     "established -- leave the ROCm defaults alone rather than "
                     "guessing one.")
    else:
        arch_note = ("arch not read from rocminfo: leave the ROCm defaults alone "
                     "rather than guessing an arch.")
    rec = (
        "For local LLMs on this machine, use the integrated GPU (Radeon) via ROCm/HIP, "
        "not the NPU. Example:\n"
        "    # llama.cpp: -DLLAMA_HIPBLAS=ON -DLLAMA_HIP_UMA=ON  (UMA shares system RAM)\n"
        f"    {arch_note}\n"
        "The NPU stays usable for classic ONNX vision/NLP once a redistributable "
        "Phoenix overlay exists; it is not usable for FastFlowLM-style LLMs today."
    )
    if "lspci" in hung:
        # The old code swallowed this with `except Exception: pass`: the user
        # saw no iGPU line and no explanation. Name the tool + bound, like the
        # other probe diagnoses (#99).
        igpu_line = (f"lspci did not answer within {PROBE_TIMEOUT}s -- the iGPU "
                     "fallback hardware could not be identified. ")
    elif igpu:
        igpu_line = f"Detected iGPU: {igpu}" + (f" ({gfx})" if gfx else "") + ". "
    return Verdict(
        can_run_llm=False,
        summary=f"LLMs NOT FEASIBLE on this NPU (XDNA 1, {cols} cols)",
        detail=(
            f"This NPU has only {cols} AIE columns ({dev.aie_family}, {dev.xdna_gen}, "
            f"~{'10' if dev.device_id == 0x1502 else '?'} TOPS). Every public LLM runtime "
            "(FastFlowLM, Lemonade 10) ships overlays compiled for XDNA 2 (8 columns, "
            "AIE2P) and hard-requires them; there is no open AIE overlay compiler and no "
            "redistributable Phoenix overlay. Removing their column guard does not help -- "
            "the XDNA2 overlay cannot load on this tile geometry. " + igpu_line
        ),
        recommendation=rec,
    )
