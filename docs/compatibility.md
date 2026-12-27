# Compatibility matrix

Generated from `xdna_npu/compatibility.py` by
`scripts/gen_compatibility_matrix.py`; every claim carries an evidence
needle re-checked by `tests/test_compatibility.py`. Do not hand-edit.

| field | supported / measured | notes |
|---|---|---|
| Distro | Arch Linux container; Linux CI / release runners | The pinned NPU-stack image is Arch Linux; diagnostics run on Linux hosts (CI runners are Linux). Other distros are not claimed or tested by this repo. |
| Kernel | `amdxdna` driver, mainline >= 6.11 (best on 7.x) | The driver check requires the `amdxdna` kernel driver; the validate hint names the supported mainline floor. The live kernel version is reported by the diagnostics bundle. |
| XRT / plugin | pinned matched pair `xrt 2.21.75-2` + `xrt-plugin-amdxdna 2.21.75-2` | The container pins the ABI-matched pair by package release (same Arch build session, boost-libs 1.89.0); hosts with a mismatched pair are routed to `containers/npu-stack/run.sh`. |
| Python | `>=3.9` declared floor (CI floor-band runs 3.9) | The diagnostics package and shipped modules parse at 3.9; the engine `[serve]` extra resolves the newest wheels each interpreter allows. The declared floor is pinned in `pyproject.toml` and verified by the packaging tests. |
| mlir-aie / llvm-aie | measured: mlir-aie 1.3.2 + llvm-aie 22.0.0.2026120901+13962795 | The recorded kernel measurements used these toolchain versions; the compiler accepts `MLIR_AIE` and `PEANO_INSTALL_DIR` overrides for other checkouts. |
| Firmware | measured on XDNA 1: `1.5.5.391` | Firmware is reported live by the amdxdna ioctl and checked in the stack validation; 1.5.5.391 is the value frozen in the measured test corpus. |
| XDNA generation | XDNA 1 (AIE2) measured; XDNA 2 (AIE2P) detection/compile verified, not device-verified | XDNA 1 (Phoenix / Hawk Point, 5 AIE columns, aie2) is the measured device. XDNA 2 (Strix, 8 columns, aie2p) has device-free detection, verdict, kernel-target and compile coverage; no XDNA 2 device was available for verification. |

## Evidence

### Distro
- `containers/npu-stack/Dockerfile`: `FROM archlinux:latest AS base`
- `pyproject.toml`: `Operating System :: POSIX :: Linux`

### Kernel
- `xdna_npu/validate.py`: `kernel driver 'amdxdna' bound`
- `xdna_npu/validate.py`: `Install/boot a kernel with the amdxdna driver (>=6.11, best on 7.x).`

### XRT / plugin
- `containers/npu-stack/Dockerfile`: `ARG XRT_VER='1%3A2.21.75-2'`
- `containers/npu-stack/Dockerfile`: `ARG PLUG_VER='1%3A2.21.75-2'`
- `containers/npu-stack/Dockerfile`: `builddate 1772200973`
- `containers/npu-stack/Dockerfile`: `builddate 1772201627`

### Python
- `pyproject.toml`: `requires-python = ">=3.9"`
- `tests/test_packaging.py`: `test_the_declared_floor_holds_for_the_dev_tree_too`

### mlir-aie / llvm-aie
- `iron/results/fused-attention-bound-measurements.md`: `mlir-aie=1.3.2,`
- `iron/results/fused-attention-bound-measurements.md`: `llvm-aie=22.0.0.2026120901+13962795`
- `engine/compile.py`: `MLIR_AIE`

### Firmware
- `tests/test_ioctl.py`: `assert str(fw) == "1.5.5.391"`
- `xdna_npu/validate.py`: `NPU firmware loaded`

### XDNA generation
- `xdna_npu/detect.py`: `0x17F0: ("Strix Point", "XDNA 2", "AIE2P", 8, 50)`
- `engine/npu_geometry.py`: `KERNEL_TARGET_BY_GENERATION = {"XDNA 1": "aie2", "XDNA 2": "aie2p"}`
- `tests/test_xdna2.py`: `test_npu_adapter_refuses_aie2_kernels_on_an_xdna2_device`
