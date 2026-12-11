#!/usr/bin/env bash
# Rebuild the Qwen3-Embedding-0.6B bf16 GEMM kernels from source.
#
#   iron/designs/build_qwen_gemms.sh
#
# Requires the AIE toolchain (aiecc / llvm-aie + mlir_aie + make) and the
# mlir-aie checkout that lives under XDNA_HOME. Device-bound work goes through
# containers/npu-stack/run.sh on a host whose installed XRT triple is ABI-mismatched
# (#46) -- the compile itself only needs the toolchain, but the verification pass
# below runs on hardware.
#
# WHY THESE PARAMETERS (issue #28 -- this was unrecoverable from the tree):
#   The published artifacts in iron/gemms/qwen-gemms-bf16/ had no build script,
#   .mlir, .prj or log. Recovered from the surviving whole_array build directory
#   whose final_4096x3072x1024_64x64x32_4c.{xclbin,insts.txt} are BYTE-IDENTICAL
#   (sha256) to gemms/qwen-gemms-bf16/down.{xclbin,insts.txt}. That pins:
#     design     whole_array        (single_core / whole_array_placed do NOT lower)
#     use_iron   1                  (IRON/Peano; the placed design cannot combine)
#     n_aie_cols 4                 <-- the parameter every failed sweep omitted
#     m/k/n      128x64x32 for qkv/o, 64x64x32 for gate_up/down
#   n_aie_cols is what makes lowering succeed: the dma_bd gate is on the COLUMN tile
#   count PER AIE COLUMN, so it requires N/n/n_aie_cols <= 64. At n=32 the wide gate_up
#   (N=6144) gives 6144/32 = 192 tiles on one column -> 'Size 3 exceeds the [1:64]
#   range'; split over 4 columns -> 48, which passes. The kernels README's older
#   "m=128 fails NPU lowering on wide N" wording is wrong about which parameter
#   decides -- see iron/results/qwen-kernel-rebuild-attempt.md.
#
# m=128 vs m=64 halves the instruction stream (10320 B vs 20624 B), i.e. half as
# many M tiles; qkv/o in the published set use the 10320 B size.
set -euo pipefail

XDNA_HOME=${XDNA_HOME:?XDNA_HOME must point at the NPU tree (weights/ + iron/)}
MLIR_AIE=${MLIR_AIE:-"$XDNA_HOME/iron/mlir-aie/v132"}
M=${M:-4096}

[ -d "$MLIR_AIE" ] || { echo "no mlir-aie checkout at $MLIR_AIE"; exit 1; }
command -v make  >/dev/null || { echo "make not on PATH"; exit 1; }
command -v aiecc >/dev/null || { echo "aiecc not on PATH -- source the AIE env"; exit 1; }

SRC="$MLIR_AIE/programming_examples/basic/matrix_multiplication/whole_array"
[ -d "$SRC" ] || { echo "no whole_array design at $SRC"; exit 1; }

OUT=${OUT:-"$MLIR_AIE/programming_examples/basic/matrix_multiplication/whole_array/build"}
mkdir -p "$OUT"

# name K N m
SHAPES=(
  "qkv     1024 4096 128"
  "o       2048 1024 128"
  "gate_up 1024 6144  64"
  "down    3072 1024  64"
)

for spec in "${SHAPES[@]}"; do
  read -r name K N mm <<<"$spec"
  tag="${M}x${K}x${N}_${mm}x64x32_4c"
  printf '%-8s K=%-5s N=%-5s m=%-4s ' "$name" "$K" "$N" "$mm"
  # fresh build per shape: the design's Makefile keys artifacts by tag, so a stale
  # tree cannot silently yield the wrong dimensions.
  if [ -f "$OUT/final_${tag}.xclbin" ]; then
    echo "cached"
  elif timeout "${BUILD_TIMEOUT:-900}" make -C "$SRC" use_iron=1 dtype_in=bf16 dtype_out=bf16 \
       M="$M" K="$K" N="$N" m="$mm" k=64 n=32 n_aie_cols=4 \
       "build/final_${tag}.xclbin" >"$OUT/build_${tag}.log" 2>&1; then
    echo "built"
  else
    echo "FAIL -- see $OUT/build_${tag}.log"
    tail -5 "$OUT/build_${tag}.log" >&2
    exit 1
  fi
  # Makefile names the artifacts final_<tag>.xclbin but insts_<tag>.txt -- the
  # prefix is NOT shared, hence the explicit pair here.
  cp -f "$OUT/final_${tag}.xclbin" "$OUT/${name}.xclbin"
  cp -f "$OUT/insts_${tag}.txt"    "$OUT/${name}.insts.txt"
done

echo
echo "artifacts in $OUT:"
for spec in "${SHAPES[@]}"; do
  read -r name _ _ _ <<<"$spec"
  ls -la "$OUT/${name}.xclbin" "$OUT/${name}.insts.txt" 2>/dev/null | awk '{printf "  %8s %s\n", $5, $9}'
  sha256sum "$OUT/${name}.xclbin" 2>/dev/null | cut -c1-64 | sed 's/^/  /'
done
