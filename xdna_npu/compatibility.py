"""Compatibility matrix with verifiable evidence (#211).

Every row names the files and exact text fragments that back its claim; tests
and `scripts/gen_compatibility_matrix.py --check` re-verify both the evidence
and the committed `docs/compatibility.md` render, so the matrix cannot drift
into hand-waved claims.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CompatibilityRow:
    field: str
    status: str
    detail: str
    evidence: tuple


COMPATIBILITY = (
    CompatibilityRow(
        field="Distro",
        status="Arch Linux container; Linux CI / release runners",
        detail=("The pinned NPU-stack image is Arch Linux; diagnostics run on "
                "Linux hosts (CI runners are Linux). Other distros are not "
                "claimed or tested by this repo."),
        evidence=(
            ("containers/npu-stack/Dockerfile", "FROM archlinux:latest AS base"),
            ("pyproject.toml", "Operating System :: POSIX :: Linux"),
        ),
    ),
    CompatibilityRow(
        field="Kernel",
        status="`amdxdna` driver, mainline >= 6.11 (best on 7.x)",
        detail=("The driver check requires the `amdxdna` kernel driver; the "
                "validate hint names the supported mainline floor. The live "
                "kernel version is reported by the diagnostics bundle."),
        evidence=(
            ("xdna_npu/validate.py", "kernel driver 'amdxdna' bound"),
            ("xdna_npu/validate.py",
             "Install/boot a kernel with the amdxdna driver (>=6.11, best on 7.x)."),
        ),
    ),
    CompatibilityRow(
        field="XRT / plugin",
        status="pinned matched pair `xrt 2.21.75-2` + `xrt-plugin-amdxdna 2.21.75-2`",
        detail=("The container pins the ABI-matched pair by package release "
                "(same Arch build session, boost-libs 1.89.0); hosts with a "
                "mismatched pair are routed to `containers/npu-stack/run.sh`."),
        evidence=(
            ("containers/npu-stack/Dockerfile", "ARG XRT_VER='1%3A2.21.75-2'"),
            ("containers/npu-stack/Dockerfile", "ARG PLUG_VER='1%3A2.21.75-2'"),
            ("containers/npu-stack/Dockerfile", "builddate 1772200973"),
            ("containers/npu-stack/Dockerfile", "builddate 1772201627"),
        ),
    ),
    CompatibilityRow(
        field="Python",
        status="`>=3.9` declared floor (CI floor-band runs 3.9)",
        detail=("The diagnostics package and shipped modules parse at 3.9; the "
                "engine `[serve]` extra resolves the newest wheels each "
                "interpreter allows. The declared floor is pinned in "
                "`pyproject.toml` and verified by the packaging tests."),
        evidence=(
            ("pyproject.toml", 'requires-python = ">=3.9"'),
            ("tests/test_packaging.py",
             "test_the_declared_floor_holds_for_the_dev_tree_too"),
        ),
    ),
    CompatibilityRow(
        field="mlir-aie / llvm-aie",
        status="measured: mlir-aie 1.3.2 + llvm-aie 22.0.0.2026120901+13962795",
        detail=("The recorded kernel measurements used these toolchain "
                "versions; the compiler accepts `MLIR_AIE` and "
                "`PEANO_INSTALL_DIR` overrides for other checkouts."),
        evidence=(
            ("iron/results/fused-attention-bound-measurements.md",
             "mlir-aie=1.3.2,"),
            ("iron/results/fused-attention-bound-measurements.md",
             "llvm-aie=22.0.0.2026120901+13962795"),
            ("engine/compile.py", "MLIR_AIE"),
        ),
    ),
    CompatibilityRow(
        field="Firmware",
        status="measured on XDNA 1: `1.5.5.391`",
        detail=("Firmware is reported live by the amdxdna ioctl and checked in "
                "the stack validation; 1.5.5.391 is the value frozen in the "
                "measured test corpus."),
        evidence=(
            ("tests/test_ioctl.py", 'assert str(fw) == "1.5.5.391"'),
            ("xdna_npu/validate.py", "NPU firmware loaded"),
        ),
    ),
    CompatibilityRow(
        field="XDNA generation",
        status="XDNA 1 (AIE2) measured; XDNA 2 (AIE2P) detection/compile verified, not device-verified",
        detail=("XDNA 1 (Phoenix / Hawk Point, 5 AIE columns, aie2) is the "
                "measured device. XDNA 2 (Strix, 8 columns, aie2p) has "
                "device-free detection, verdict, kernel-target and compile "
                "coverage; no XDNA 2 device was available for verification."),
        evidence=(
            ("xdna_npu/detect.py",
             '0x17F0: ("Strix Point", "XDNA 2", "AIE2P", 8, 50)'),
            ("engine/npu_geometry.py",
             'KERNEL_TARGET_BY_GENERATION = {"XDNA 1": "aie2", "XDNA 2": "aie2p"}'),
            ("tests/test_xdna2.py",
             "test_npu_adapter_refuses_aie2_kernels_on_an_xdna2_device"),
        ),
    ),
)


def check_evidence(root: Path) -> list:
    """Return missing-file/missing-needle problems for every matrix row."""
    problems = []
    for row in COMPATIBILITY:
        for rel, needle in row.evidence:
            path = root / rel
            if not path.is_file():
                problems.append(f"{row.field}: evidence file missing: {rel}")
                continue
            if needle not in path.read_text(encoding="utf-8"):
                problems.append(
                    f"{row.field}: {rel} no longer contains {needle!r}")
    return problems


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_matrix() -> str:
    lines = [
        "# Compatibility matrix",
        "",
        "Generated from `xdna_npu/compatibility.py` by",
        "`scripts/gen_compatibility_matrix.py`; every claim carries an evidence",
        "needle re-checked by `tests/test_compatibility.py`. Do not hand-edit.",
        "",
        "| field | supported / measured | notes |",
        "|---|---|---|",
    ]
    for row in COMPATIBILITY:
        lines.append(
            f"| {_cell(row.field)} | {_cell(row.status)} | {_cell(row.detail)} |")
    lines.extend(["", "## Evidence", ""])
    for row in COMPATIBILITY:
        lines.append(f"### {row.field}")
        for rel, needle in row.evidence:
            lines.append(f"- `{rel}`: `{needle}`")
        lines.append("")
    return "\n".join(lines)
