"""The measured kernel library — one manifest for every kernel the records pin.

Issue #21's "package the kernels as a library" half: each kernel entry carries
the shape, dtype, measured rate, correctness cosine and the EXACT evidence
substring its frozen record must still contain (`iron/results/*.md`). Same
discipline as `xdna_npu/capabilities.py` (#177): the facts live in ONE place,
the docs are generated from it, and a test fails if a record contradicts the
manifest.

Scope honesty: the entries are the kernels measured so far. The tiled fused
attention body's 16-core mem-tile funnel was subsequently BUILT and MEASURED
(#190): the resident kernel reaches 216.0 GOP/s, while 139 ms/forward is a
kernel-compute projection with host pack/decode excluded (Sec.14 measures the
Linux wall at 144.6 ms/1024 units, 83.6 % pack+decode). The published HF
kernels repo named in #21 (`mrtib/phoenix-npu1-iron-kernels`) is reachable
(HTTP 200 on 2026-12-26) but currently has a different layout
(`kernels/minilm-gemms-bf16/M*`, not the pinned `bert-384-1536` paths), so
artifact hashes still pin a build from the committed harness
(`engine/compile.py`); `verify_artifacts` checks any supplied build dir.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA = "xdna-kernel-library/1"
STATUSES = ("adopted", "measured", "measured-not-adopted")
PUBLISHED = {
    "repo": "mrtib/phoenix-npu1-iron-kernels",
    "status": ("reachable (HTTP 200 on 2026-12-26; layout differs from the "
               "pinned bert-384-1536 artifacts)"),
    "meaning": (
        "the repo currently hosts kernels/minilm-gemms-bf16/M* and other "
        "artifacts, not the pinned bert-384-1536 paths; artifact sha256/size "
        "therefore pin a build from the committed harness (engine/compile.py "
        "in the xdna-npu-stack:46 toolchain), and verify_artifacts(directory) "
        "checks any published or locally rebuilt copy"),
}


@dataclass(frozen=True)
class KernelRecord:
    id: str
    kind: str
    shape: str
    dtype: str
    rate: str
    cos: str
    status: str
    record: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class ArtifactRecord:
    path: str          # relative path in an XDNA_GEMM_ROOT build tree
    family: str
    builder: str
    size_bytes: int
    sha256: str


KERNELS: tuple[KernelRecord, ...] = (
    KernelRecord(
        id="gemm-bf16-ffn1",
        kind="gemm",
        shape="M=4096, K=384, N=1536, tile 64x64x32, 4 AIE cols",
        dtype="bf16 -> bf16",
        rate="6.814 ms median per call (unfused kernel, one session, 60 samples)",
        cos="0.999890 vs CPU fp32",
        status="adopted",
        record="iron/results/fused-epilogue-measurements.md",
        evidence=(
            "| unfused | 4.512 | 4.751 | **6.814**",
            "| unfused | 0.999890 | — | 0.0 |",
        ),
    ),
    KernelRecord(
        id="gemm-dtype-rates",
        kind="gemm-dtype",
        shape="N=4096, tile 64x64x32 (interleaved one-session arm)",
        dtype="bf16 vs i16",
        rate="bf16 586.3 GOP/s vs i16 590.7 GOP/s (within 1%)",
        cos="not applicable (rate comparison)",
        status="adopted",
        record="iron/results/accelerator-dtypes.md",
        evidence=(
            "`bf16 -> bf16` 58.6 / 586.3",
            "`i16 -> i16` 58.2 / 590.7",
        ),
    ),
    KernelRecord(
        id="silu-bf16",
        kind="vector",
        shape="vector LUT bf16 (aie2/lut_based_ops)",
        dtype="bf16 -> bf16",
        rate="not measured here (record: on-device correctness gate)",
        cos="0.99999666",
        status="measured",
        record="iron/results/npu-capability-coverage.md",
        evidence=(
            "| silu | `ml/silu/` (`aie2/lut_based_ops`) | compiles | "
            "**built, ran on device** | **cos = 0.99999666** ✓ |",
        ),
    ),
    KernelRecord(
        id="rope-bf16",
        kind="vector",
        shape="Qwen half-split reference, 12288 rows",
        dtype="bf16 -> bf16",
        rate="1.32x SLOWER than host apply_rope (not adopted)",
        cos="0.99998972",
        status="measured-not-adopted",
        record="iron/results/native-vector-kernel-adoption.md",
        evidence=(
            "cos(device rope kernel, Qwen half-split reference) = 0.99998972",
        ),
    ),
    KernelRecord(
        id="softmax-bf16",
        kind="vector",
        shape="softmax.xclbin (LUT-based, aie2)",
        dtype="bf16 -> bf16",
        rate="lowers + runs on device (rate not pinned in this record)",
        cos="0.999858",
        status="measured",
        record="iron/results/fused-attention-bound-measurements.md",
        evidence=(
            "already showed softmax LOWERS and RUNS (a real `softmax.xclbin`, "
            "cos 0.999858)",
        ),
    ),
    KernelRecord(
        id="attn-fused-tile",
        kind="fused-attention",
        shape="tiled fused body, 16 cores via mem-tile (L2) funnel (4 cols x 4 rows)",
        dtype="bf16 -> bf16",
        rate=("22.5 GOP/s per core sustained slope (R² 0.9992); 16 cores "
              "MEASURED 216.0 GOP/s resident kernel (139 ms/forward is a "
              "kernel-compute projection, host pack/decode excluded; 0.60x "
              "of the 361 projection); flat 4-core 80.2 GOP/s, funnel 4-core "
              "64.7 GOP/s; Sec.14 Linux wall 144.6 ms/1024 units "
              "(pack+decode 83.6%)"),
        cos="0.999975 (Sec.12 gate); 0.999969 16-core gate worst over 1024 units",
        status="measured",
        record="iron/results/fused-attention-bound-measurements.md",
        evidence=(
            "sustained (slope) rate = 22.5 GOP/s on ONE core",
            "cos 0.999975",
            "| w16 | funnel | 16 | 1024 | 2147.48 | 9942 | 1.08 | 216.00 | 13.50 | 139 | 10.13 |",
            "worst cos **0.999969**",
            "kernel-compute projection",
            "wall 144.607 ms per 1024 units",
        ),
    ),
    KernelRecord(
        id="epilogue-gelu-bf16",
        kind="gemm-epilogue",
        shape="M=4096, K=384, N=1536, last k tile only",
        dtype="bf16 -> bf16",
        rate="9.347 ms median (+0.7% vs unfused+host gelu, within spread)",
        cos="0.999905 vs CPU fp32; 0.999963 vs torch host gelu",
        status="measured-not-adopted",
        record="iron/results/fused-epilogue-measurements.md",
        evidence=(
            "| gelu | 0.999905 | 0.999963 | 0.015625 (1 bf16 step) |",
            "## Decision: NOT adopted",
        ),
    ),
    KernelRecord(
        id="epilogue-silu-bf16",
        kind="gemm-epilogue",
        shape="M=4096, K=384, N=1536, last k tile only",
        dtype="bf16 -> bf16",
        rate="8.436 ms median (-21.7% vs unfused+host silu)",
        cos="0.999860 vs CPU fp32; 0.999932 vs torch host silu",
        status="measured-not-adopted",
        record="iron/results/fused-epilogue-measurements.md",
        evidence=(
            "| silu | 0.999860 | 0.999932 | 0.015625 (1 bf16 step) |",
            "## Decision: NOT adopted",
        ),
    ),
)

ARTIFACTS: tuple[ArtifactRecord, ...] = (
    ArtifactRecord(
        path="bert-384-1536/qkvfused.xclbin", family="bert-384-1536",
        builder="engine/compile.py (XDNA_GEMM_ROOT, xdna-npu-stack:46)",
        size_bytes=79215,
        sha256="9262d5145567920da5bc0da5f1ae458b2d3182fb4586f7d51f2c849206d97556",
    ),
    ArtifactRecord(
        path="bert-384-1536/o.xclbin", family="bert-384-1536",
        builder="engine/compile.py (XDNA_GEMM_ROOT, xdna-npu-stack:46)",
        size_bytes=79215,
        sha256="d2e67f92c34922e418d9ac115baa430a6edf545e62a753d37fd68641fcfd4f61",
    ),
    ArtifactRecord(
        path="bert-384-1536/ffn1.xclbin", family="bert-384-1536",
        builder="engine/compile.py (XDNA_GEMM_ROOT, xdna-npu-stack:46)",
        size_bytes=79215,
        sha256="29ceb14e21055720637cc81c79d07dfddfd30627fc71c562a482b6d462b6b79f",
    ),
    ArtifactRecord(
        path="bert-384-1536/ffn2.xclbin", family="bert-384-1536",
        builder="engine/compile.py (XDNA_GEMM_ROOT, xdna-npu-stack:46)",
        size_bytes=73839,
        sha256="6e75dd0649a767679816d6e5c797d226a039f93ab68ede2b253d8d77c77deeae",
    ),
)


def manifest() -> dict:
    """The machine-readable kernel-library document (schema 1)."""
    return {
        "schema": SCHEMA,
        "kernels": [asdict(k) | {"evidence": list(k.evidence)} for k in KERNELS],
        "artifacts": [asdict(a) for a in ARTIFACTS],
        "published": dict(PUBLISHED),
    }


def manifest_json() -> str:
    return json.dumps(manifest(), indent=2) + "\n"


def render_library() -> str:
    """The one generated kernel-library page."""
    lines = [
        "# Kernel library manifest",
        "",
        "Generated by `scripts/gen_kernel_manifest.py` from `xdna_npu/kernels.py`.",
        "Every row is a measured kernel; the evidence column's substring is",
        "asserted against the frozen record by `tests/test_kernels.py`.",
        "",
        "| kernel | kind | shape | dtype | measured rate | cos | status | record |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in KERNELS:
        lines.append(
            f"| `{k.id}` | {k.kind} | {k.shape} | {k.dtype} | {k.rate} | "
            f"{k.cos} | {k.status} | `{k.record}` |")
    lines += [
        "",
        "## Artifacts (sha256 pinned from the committed harness build)",
        "",
        "| path | family | size (bytes) | sha256 | builder |",
        "|---|---|---|---|---|",
    ]
    for a in ARTIFACTS:
        lines.append(
            f"| `{a.path}` | {a.family} | {a.size_bytes} | `{a.sha256}` | "
            f"{a.builder} |")
    p = PUBLISHED
    lines += [
        "",
        "## Published kernels repo",
        "",
        f"- `{p['repo']}`: **{p['status']}** — {p['meaning']}.",
        "",
        "Check a build directory with "
        "`python scripts/gen_kernel_manifest.py --verify-dir <XDNA_GEMM_ROOT>`.",
        "",
    ]
    return "\n".join(lines)


def check_evidence(root: Path) -> list[str]:
    """Problems with KERNELS against the records under `root` (empty = OK)."""
    problems: list[str] = []
    seen: set[str] = set()
    for k in KERNELS:
        if k.id in seen:
            problems.append(f"duplicate kernel id {k.id}")
        seen.add(k.id)
        if k.status not in STATUSES:
            problems.append(f"{k.id}: status {k.status!r} not in {STATUSES}")
        for field in (k.kind, k.shape, k.dtype, k.rate, k.cos, k.record):
            if not field.strip():
                problems.append(f"{k.id}: empty {field!r}")
        if not k.evidence:
            problems.append(f"{k.id}: no evidence substring")
        path = root / k.record
        if not path.is_file():
            problems.append(f"{k.id}: record missing: {k.record}")
            continue
        text = path.read_text(encoding="utf-8")
        for ev in k.evidence:
            if ev not in text:
                problems.append(
                    f"{k.id}: evidence {ev!r} not found in {k.record}")
    return problems


def verify_artifacts(directory: Path, artifacts: tuple[ArtifactRecord, ...] = ARTIFACTS) -> list[str]:
    """Compare a build tree (`XDNA_GEMM_ROOT`) against the pinned artifacts."""
    directory = Path(directory)
    problems: list[str] = []
    for a in artifacts:
        f = directory / a.path
        if not f.is_file():
            problems.append(f"missing artifact: {a.path}")
            continue
        data = f.read_bytes()
        if len(data) != a.size_bytes:
            problems.append(
                f"{a.path}: size {len(data)} != pinned {a.size_bytes}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != a.sha256:
            problems.append(f"{a.path}: sha256 {digest} != pinned {a.sha256}")
    return problems
