#!/usr/bin/env bash
# Build the ml/ VECTOR kernels (rope, layernorm, rmsnorm) for Phoenix NPU1 (AIE2)
# WITHOUT the upstream CMake path.
#
#   XDNA_HOME=/xdna OUT=/tmp/bvk iron/designs/build_vector_kernels.sh [kernel ...]
#
# WHY this script exists (issue #76): the upstream build for these examples is
# `make run`, which drives CMake, and CMake is UNBUILDABLE in containers/npu-stack
# (iron/results/npu-capability-coverage.md Sec.1b): mlir_aie_init.cmake pins
# CMAKE_{C,CXX}_COMPILER to gcc-13/g++-13 (the image ships gcc 16.2.1, no gcc-13
# on PATH), and after symlinking gcc-13->gcc CMake aborts on XRT's exported target
# that references /usr/lib/libxilinxopencl.a, which the image does not ship.
# Neither is a container-REBUILD problem: the pip wheels (llvm-aie + mlir_aie)
# already carry Peano clang++ and aiecc, so a design is built by (1) emitting MLIR
# from the example's .py, (2) compiling the .cc kernel object with Peano clang++
# (the Makefile's own PEANOWRAP2 flags, --target=aie2-*), then (3) aiecc -> xclbin
# + insts. Same 3-step shape as fusion/build.sh, applied to the vector examples.
#
# The two Makefile traps the record documents are avoided: always -t 0 (the
# `-t 65536>` shell-redirect trap); and rmsnorm/layernorm/rope hardcode VPATH to
# aie_kernels/aie2p (no per-device switch) while gelu/silu/softmax switch on
# devicename -- we take the aie2p .cc for the first group.
#
# NOT a workaround that hides failure: every stage reports the exact stop (emit /
# compile / link-lower), and rms_norm.cc and layer_norm.cc do NOT reach a runnable
# xclbin -- the script says so. Results in iron/results/native-vector-kernel-
# adoption.md.
set -euo pipefail

XDNA_HOME=${XDNA_HOME:?XDNA_HOME must point at the NPU tree (weights/ + iron/)}
MLIR_AIE=${MLIR_AIE:-"$XDNA_HOME/iron/mlir-aie/v132"}
[ -d "$MLIR_AIE" ] || { echo "no mlir-aie checkout at $MLIR_AIE"; exit 1; }
command -v aiecc >/dev/null || { echo "aiecc not on PATH -- source the AIE env"; exit 1; }
: "${PEANO_INSTALL_DIR:?PEANO_INSTALL_DIR must point at llvm-aie (Peano)}"
CLANG="$PEANO_INSTALL_DIR/bin/clang++"
[ -x "$CLANG" ] || { echo "no Peano clang++ at $CLANG"; exit 1; }
MLIR_AIE_DIR=${MLIR_AIE_DIR:-"$MLIR_AIE"}
export MLIR_AIE_DIR

ML="$MLIR_AIE/programming_examples/ml"
[ -d "$ML" ] || { echo "no programming_examples/ml at $ML"; exit 1; }
OUT=${OUT:?OUT must be a WRITABLE dir (never under the read-only /repo mount)}
mkdir -p "$OUT"

build() {
  local name=$1 py=$2 flags=$3 cc=$4; local d="$OUT/$name"; mkdir -p "$d"
  echo "=== $name ==="
  if ! ( cd "$ML" && python3 "$py" $flags -t 0 ) > "$d/aie.mlir" 2>"$d/emitter.err"; then
    echo "  MLIR EMITTER failed:"; sed -n '1,3p' "$d/emitter.err"; return 1
  fi
  if ! "$CLANG" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG \
        -I"$MLIR_AIE_DIR/include" -I"$MLIR_AIE/include" -c "$cc" -o "$d/$(basename "$cc" .cc).o" 2>"$d/compile.err"; then
    echo "  kernel .cc does NOT COMPILE for AIE2:"; grep -m2 'error:' "$d/compile.err"; return 1
  fi
  if ! ( cd "$d" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name=final.xclbin --npu-insts-name=insts.bin aie.mlir \
      ) >"$d/aiecc.log" 2>&1; then
    echo "  kernel .o compiles but LINK/LOWER fails:"; grep -m2 -iE 'undefined symbol|error' "$d/aiecc.log"; return 1
  fi
  echo "  built: $(ls -1 "$d/final.xclbin" "$d/insts.bin" 2>/dev/null | tr '\n' ' ')"
}
rc=0
for k in "${@:-rope layernorm rmsnorm}"; do
  case $k in
    rope)      build rope       "rope/rope.py"      "-d npu -s ${ROWS:-1536} -e ${HEAD_DIM:-128}" "$MLIR_AIE/aie_kernels/aie2p/rope.cc" || rc=1;;
    layernorm) build layernorm  "layernorm/layernorm.py" "-d npu -r ${ROWS:-256} -c ${COLS:-128}" "$MLIR_AIE/aie_kernels/aie2p/layer_norm.cc" || rc=1;;
    rmsnorm)   build rmsnorm    "rmsnorm/rmsnorm.py"  "-d npu -s ${ROWS:-64} -e ${COLS:-128}" "$MLIR_AIE/aie_kernels/aie2p/rms_norm.cc" || rc=1;;
    *) echo "unknown kernel '$k' (this harness covers the #76 set: rope layernorm rmsnorm)"; rc=1;;
  esac
done
exit $rc
