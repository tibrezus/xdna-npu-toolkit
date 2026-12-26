#!/usr/bin/env bash
# Build the whole_array bf16 GEMM designs at the ATTENTION shapes for Phoenix NPU1
# (AIE2) WITHOUT the upstream CMake path, and report the stage each reaches.
#
#   XDNA_HOME=/xdna OUT=/venv/_scratch/attn iron/designs/build_attention_gemms.sh
#
# WHY this script exists (issue #154): #76 closed rmsnorm/rope/layernorm and named
# the remaining cost-split target as a fused attention, which
# iron/results/npu-capability-coverage.md Sec.3 records as "not available". Sec.3 is
# about DIALECT-level fusion (`aie.mm()` + an eltwise op in one circuit -> error
# 4203). It never enumerated the hand-written AIE2 kernels, and the attention span
# is reachable as COMPOSED kernels instead: `aie_kernels/aie2/` ships
# `bf16_softmax.cc` (symbol `softmax_bf16`, reachable from the dialect via
# `Kernel("softmax_bf16", ...)` -- the `ml/softmax` example's own Makefile selects
# `aie_kernels/aie2` when `devicename=npu`), plus `bf16_exp.cc`, `cascade_mm.cc`
# and `mm.cc` with a `bf16_bf16_ONLY` instantiation. So availability is NOT the
# blocker; the bound is call count and throughput, measured in
# iron/results/fused-attention-bound-measurements.md.
#
# Same 3-step path as build_vector_kernels.sh (emit MLIR -> Peano clang++ kernel
# .o -> aiecc). Two traps carried over from that script and one found here:
#   * always `-t 0` / `--trace_size 0` (the ml/ Makefiles' `-t 65536>` shell-
#     redirect trap; whole_array.py spells it `--trace_size`, no `-t` flag at all);
#   * `MLIR_AIE_DIR` must be the WHEEL (`site-packages/mlir_aie`), not the
#     vendored tree -- `aie_api/aie.hpp` lives in the wheel, so pointing it at
#     the checkout compiles `mm.cc` as "fatal error: 'aie_api/aie.hpp' not found";
#   * aiecc silently REUSES a stale `mm_<m>x<k>x<n>.o` next to the .mlir, and
#     whole_array names that object after the TILE dims (m,k,n), not the GEMM
#     dims -- two different GEMMs with the same tiles produce BYTE-IDENTICAL
#     xclbins. The tile dims for the compile are therefore taken from the
#     `link_with` name in the emitted MLIR, never from the caller's variables.
set -euo pipefail

XDNA_HOME=${XDNA_HOME:?XDNA_HOME must point at the NPU tree (weights/ + iron/)}
MLIR_AIE=${MLIR_AIE:-"$XDNA_HOME/iron/mlir-aie/v132"}
[ -d "$MLIR_AIE" ] || { echo "no mlir-aie checkout at $MLIR_AIE"; exit 1; }
command -v aiecc >/dev/null || { echo "aiecc not on PATH -- source the AIE env"; exit 1; }
: "${PEANO_INSTALL_DIR:?PEANO_INSTALL_DIR must point at llvm-aie (Peano)}"
: "${MLIR_AIE_DIR:?MLIR_AIE_DIR must point at the mlir_aie WHEEL (has aie_api/aie.hpp)}"
CLANG="$PEANO_INSTALL_DIR/bin/clang++"
[ -x "$CLANG" ] || { echo "no Peano clang++ at $CLANG"; exit 1; }
OUT=${OUT:?OUT must be a WRITABLE dir (never under the read-only /repo or /xdna mounts)}
mkdir -p "$OUT"

SRC="$MLIR_AIE/programming_examples/basic/matrix_multiplication/whole_array"
[ -d "$SRC" ] || { echo "no whole_array design at $SRC"; exit 1; }

build() {
  local name=$1; shift
  echo "=== $name ==="
  if ! ( cd "$SRC" && python3 whole_array.py --dev npu --dtype_in bf16 --dtype_out bf16 \
         --trace_size 0 "$@" ) > "$OUT/$name.mlir" 2>"$OUT/$name.emit.err"; then
    echo "  MLIR EMITTER failed:"; sed -n '1,3p' "$OUT/$name.emit.err"; return 1
  fi
  # tile dims come from the emitted design's own link_with name -- see trap 3.
  local mk dims dm dk dn
  mk=$(grep -oE 'mm_[0-9]+x[0-9]+x[0-9]+' "$OUT/$name.mlir" | head -1)
  [ -n "$mk" ] || { echo "  no mm_<m>x<k>x<n> link_with in the emitted MLIR"; return 1; }
  dims=${mk#mm_}; dm=${dims%%x*}; local rest=${dims#*x}; dk=${rest%%x*}; dn=${rest##*x}
  if ! "$CLANG" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG \
        -Dbf16_bf16_ONLY -DDIM_M="$dm" -DDIM_K="$dk" -DDIM_N="$dn" \
        -I"$MLIR_AIE_DIR/include" -I"$MLIR_AIE/include" \
        -c "$MLIR_AIE/aie_kernels/aie2/mm.cc" -o "$OUT/$mk.o" 2>"$OUT/$name.cc.err"; then
    echo "  mm.cc does NOT COMPILE for AIE2 at these tiles:"; grep -m2 'error:' "$OUT/$name.cc.err"; return 1
  fi
  if ! ( cd "$OUT" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name="$name.xclbin" --npu-insts-name="$name.insts.bin" \
        "$name.mlir" ) >"$OUT/$name.aiecc.log" 2>&1; then
    echo "  kernel .o compiles but LINK/LOWER fails:"; grep -m2 -iE 'undefined symbol|error' "$OUT/$name.aiecc.log"; return 1
  fi
  echo "  built: $OUT/$name.xclbin ($(wc -c <"$OUT/$name.xclbin") B) $OUT/$name.insts.bin ($(wc -c <"$OUT/$name.insts.bin") B) kernel=$mk"
}

build_softmax() {
  local name=softmax
  echo "=== $name ==="
  if ! ( cd "$MLIR_AIE/programming_examples/ml/softmax" && python3 softmax.py npu 0 --size 262144 ) > "$OUT/$name.mlir" 2>"$OUT/$name.emit.err"; then
    echo "  MLIR EMITTER failed:"; sed -n '1,3p' "$OUT/$name.emit.err"; return 1
  fi
  if ! "$CLANG" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG \
        -I"$MLIR_AIE_DIR/include" -I"$MLIR_AIE/include" -I"$MLIR_AIE/aie_runtime_lib/AIE2" \
        -c "$MLIR_AIE/aie_kernels/aie2/softmax.cc" -o "$OUT/softmax.o" 2>"$OUT/$name.cc.err"; then
    echo "  aie2 softmax.cc does NOT COMPILE for AIE2:"; grep -m2 'error:' "$OUT/$name.cc.err"; return 1
  fi
  # The design declares Kernel("softmax_bf16", "kernels.a", ...) -- an ARCHIVE, not a
  # bare .o (unlike mm, whose link_with names mm_<m>x<k>x<n>.o). The Makefile builds
  # it with ar; without it aiecc fails with "could not copy .../kernels.a".
  # softmax.cc also pulls the bf16 exp LUTs (exp_ilut_ab / exp_flut_ab / *_cd),
  # which lut_based_ops.h declares `extern` and lut_based_ops.cpp DEFINES, so BOTH
  # objects go in the archive -- softmax.cc alone links with four undefined symbols.
  if ! "$CLANG" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG \
        -I"$MLIR_AIE_DIR/include" -I"$MLIR_AIE/aie_runtime_lib/AIE2" \
        -c "$MLIR_AIE/aie_runtime_lib/AIE2/lut_based_ops.cpp" -o "$OUT/lut_based_ops.o" 2>"$OUT/lut.cc.err"; then
    echo "  lut_based_ops.cpp does NOT COMPILE for AIE2:"; grep -m2 'error:' "$OUT/lut.cc.err"; return 1
  fi
  if ! ( cd "$OUT" && ar rcs kernels.a softmax.o lut_based_ops.o ); then
    echo "  ar FAILED"; return 1
  fi
  if ! ( cd "$OUT" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name=softmax.xclbin --npu-insts-name=softmax.insts.bin softmax.mlir ) >"$OUT/softmax.aiecc.log" 2>&1; then
    echo "  softmax .o compiles but LINK/LOWER fails:"; grep -m2 -iE 'undefined symbol|error' "$OUT/softmax.aiecc.log"; return 1
  fi
  echo "  built: softmax.xclbin ($(wc -c <"$OUT/softmax.xclbin") B) softmax.insts.bin ($(wc -c <"$OUT/softmax.insts.bin") B)"
}

build_placed() {
  # The PLACED design (whole_array_placed.py) is the ONLY one with an explicit
  # L2 scratchpad / MemTile DMA hierarchy (row 1 of an NPU column); the Makefile
  # makes it MUTUALLY EXCLUSIVE with use_iron ($(error Cannot specify both placed
  # design and IRON)), so every GEMM measured in #154 -- production AND attention
  # shapes -- was built on the NO-LOCAL-MEMORY path. #156 builds the same shapes
  # placed to test whether local memory hides the DMA cost.
  local name=$1; shift; local d="$OUT/placed"
  mkdir -p "$d"
  echo "=== placed-$name ==="
  if ! ( cd "$SRC" && python3 whole_array_placed.py --dev npu --dtype_in bf16 --dtype_out bf16 \
         --trace_size 0 "$@" ) > "$d/$name.mlir" 2>"$d/$name.emit.err"; then
    echo "  PLACED MLIR EMITTER failed:"; sed -n '1,3p' "$d/$name.emit.err"; return 1
  fi
  local mk dims dm dk dn
  mk=$(grep -oE 'mm_[0-9]+x[0-9]+x[0-9]+' "$d/$name.mlir" | head -1)
  [ -n "$mk" ] || { echo "  no mm_<m>x<k>x<n> link_with in the placed MLIR"; return 1; }
  dims=${mk#mm_}; dm=${dims%%x*}; local rest=${dims#*x}; dk=${rest%%x*}; dn=${rest##*x}
  if ! "$CLANG" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG \
        -Dbf16_bf16_ONLY -DDIM_M="$dm" -DDIM_K="$dk" -DDIM_N="$dn" \
        -I"$MLIR_AIE_DIR/include" -I"$MLIR_AIE/include" \
        -c "$MLIR_AIE/aie_kernels/aie2/mm.cc" -o "$d/$mk.o" 2>"$OUT/placed_$name.cc.err"; then
    echo "  mm.cc does NOT COMPILE for the placed design:"; grep -m2 'error:' "$d/$name.cc.err"; return 1
  fi
  if ! ( cd "$d" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name=$name.xclbin --npu-insts-name=$name.insts.bin "$name.mlir" ) >"$d/$name.aiecc.log" 2>&1; then
    echo "  placed kernel .o compiles but LINK/LOWER fails:"; grep -m2 -iE 'undefined symbol|error' "$d/$name.aiecc.log"; return 1
  fi
  echo "  built: $d/$name.xclbin ($(wc -c <"$d/$name.xclbin") B) $d/$name.insts.bin ($(wc -c <"$d/$name.insts.bin") B) kernel=$mk"
}

build_dma() {
  # The DMA asymptote: memcpy with no compute. #156's fused-attention floor model
  # is (traffic bytes)/(DMA rate); quoting that rate without a reproducible artifact
  # is the attributable-numbers failure ADR-0001 exists to prevent.
  # memcpy.py gives no default for -ch/--channels or -b/--bypass; -l 8388608 -co 4
  # moves 8388608 int16 elems = 16.8 MB in + 16.8 MB out.
  local d="$OUT/dma"; mkdir -p "$d"
  echo "=== dma (memcpy: the DMA rate the floor model uses) ==="
  if ! ( cd "$MLIR_AIE/programming_examples/basic/memcpy" && python3 memcpy.py -d npu -l 8388608 -co 4 -ch 1 -b 0 ) > "$d/dma.mlir" 2>"$d/dma.emit.err"; then
    echo "  memcpy EMITTER failed:"; sed -n '1,3p' "$d/dma.emit.err"; return 1
  fi
  if ! "$CLANG" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG \
        -I"$MLIR_AIE_DIR/include" -I"$MLIR_AIE/include" \
        -c "$MLIR_AIE/aie_kernels/generic/passThrough.cc" -o "$d/passThrough.cc.o" 2>"$d/dma.cc.err"; then
    echo "  passThrough.cc does NOT COMPILE for AIE2:"; grep -m2 'error:' "$d/dma.cc.err"; return 1
  fi
  if ! ( cd "$d" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name=dma.xclbin --npu-insts-name=dma.insts.bin dma.mlir ) >"$d/dma.aiecc.log" 2>&1; then
    echo "  memcpy .o compiles but LINK/LOWER fails:"; grep -m2 -iE 'error' "$d/dma.aiecc.log"; return 1
  fi
  echo "  built: $d/dma.xclbin ($(wc -c <"$d/dma.xclbin") B) -- 8388608 int16 elems"
}

build_fused() {
  # Sec.11: the fused attention body (mmul scores -> LUT softmax -> mmul ctx) is
  # the FIRST one to compile/link/run on XDNA1. Its three gate artifacts are
  # reproducible here so the record's Sec.11 sizes are attributable (ADR-0001):
  #   attn_fused.o  -> fused.xclbin + fused.insts.bin  (clang -> aiecc, same path
  #   as every other shape above). The kernel needs lut_based_ops.cpp in the SAME
  #   archive (getExpBf16 is extern in the header, DEFINED in the .cpp -- Sec.0).
  local d="$OUT/fused-gate"; mkdir -p "$d"
  echo "=== fused-gate (Sec.11: fused attention body) ==="
  if ! ( cd "$(dirname "${BASH_SOURCE[0]}")" && python3 fused_gate.py ) > "$d/fused.mlir" 2>"$d/fused.emit.err"; then
    echo "  fused_gate.py EMITTER failed:"; sed -n '1,3p' "$d/fused.emit.err"; return 1
  fi
  local cc="$PEANO_INSTALL_DIR/bin/clang++"
  local inc="-I$MLIR_AIE_DIR/include -I$MLIR_AIE/include -I$MLIR_AIE_DIR/aie_runtime_lib/AIE2"
  if ! "$cc" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG $inc \
        -c "$(dirname "${BASH_SOURCE[0]}")/attn_fused.cc" -o "$d/attn_fused.o" 2>"$d/fused.cc.err"; then
    echo "  attn_fused.cc does NOT COMPILE for AIE2:"; grep -m2 'error:' "$d/fused.cc.err"; return 1
  fi
  if ! "$cc" -O2 -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG $inc \
        -c "$MLIR_AIE_DIR/aie_runtime_lib/AIE2/lut_based_ops.cpp" -o "$d/lut.o" 2>"$d/lut.cc.err"; then
    echo "  lut_based_ops.cpp does NOT COMPILE for AIE2:"; grep -m2 'error:' "$d/lut.cc.err"; return 1
  fi
  ( cd "$d" && ar rcs kernels.a attn_fused.o lut.o ) || { echo "  ar failed"; return 1; }
  if ! ( cd "$d" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name=fused.xclbin --npu-insts-name=fused.insts.bin fused.mlir ) >"$d/fused.aiecc.log" 2>&1; then
    echo "  fused body compiles but LINK/LOWER fails:"; grep -m2 -iE 'undefined symbol|error' "$d/fused.aiecc.log"; return 1
  fi
  echo "  built: $d/fused.xclbin ($(wc -c <"$d/fused.xclbin") B) $d/fused.insts.bin ($(wc -c <"$d/fused.insts.bin") B) attn_fused.o ($(wc -c <"$d/attn_fused.o") B)"
}

build_fused_tiled() {
  # Sec.12: the TILED fused attention body. One design per `units` value (the
  # worker loop count and the DMA taps' repeat dims are compile-time), all from
  # the SAME kernel object: attn_fused_tile.o + lut.o -> attn_tiled.a, then
  # fused_tiled_gate.py <units> -> aiecc. The U scan is what measure_fused_tiled.py
  # fits (t = a + b*U) to separate dispatch from the sustained rate.
  local d="$OUT/fused-tiled"; mkdir -p "$d"
  echo "=== fused-tiled (Sec.12: tiled fused attention, units scan) ==="
  local cc="$PEANO_INSTALL_DIR/bin/clang++"
  local opt=${FUSED_TILED_OPT:--O2}   # controlled test lever; default stays -O2
  local inc="-I$MLIR_AIE_DIR/include -I$MLIR_AIE/include -I$MLIR_AIE_DIR/aie_runtime_lib/AIE2"
  if ! "$cc" $opt -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG $inc \
        -c "$(dirname "${BASH_SOURCE[0]}")/attn_fused_tile.cc" -o "$d/attn_fused_tile.o" 2>"$d/cc.err"; then
    echo "  attn_fused_tile.cc does NOT COMPILE for AIE2:"; grep -m2 'error:' "$d/cc.err"; return 1
  fi
  if ! "$cc" $opt -std=c++20 --target=aie2-none-unknown-elf -DNDEBUG $inc \
        -c "$MLIR_AIE_DIR/aie_runtime_lib/AIE2/lut_based_ops.cpp" -o "$d/lut.o" 2>"$d/lut.err"; then
    echo "  lut_based_ops.cpp does NOT COMPILE:"; grep -m2 'error:' "$d/lut.err"; return 1
  fi
  ( cd "$d" && ar rcs attn_tiled.a attn_fused_tile.o lut.o ) || { echo "  ar failed"; return 1; }
  local U
  for U in 2 4 8 16 64 128; do
    mkdir -p "$d/u$U"
    cp "$d/attn_tiled.a" "$d/u$U/"
    if ! ( cd "$(dirname "${BASH_SOURCE[0]}")" && python3 fused_tiled_gate.py "$U" ) > "$d/u$U/attn_tiled.mlir" 2>"$d/u$U/emit.err"; then
      echo "  u$U: emitter failed:"; sed -n '1,3p' "$d/u$U/emit.err"; return 1
    fi
    if ! ( cd "$d/u$U" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
          --no-xchesscc --no-xbridge --xclbin-name=attn_tiled.xclbin \
          --npu-insts-name=attn_tiled.insts.bin attn_tiled.mlir ) >"$d/u$U/aiecc.log" 2>&1; then
      echo "  u$U: LINK/LOWER fails:"; grep -m2 -iE 'error|Failed' "$d/u$U/aiecc.log"; return 1
    fi
    echo "  u$U: $(wc -c <"$d/u$U/attn_tiled.xclbin") B xclbin, $(wc -c <"$d/u$U/attn_tiled.insts.bin") B insts"
  done
  # core-count scan: one core per column (4 columns = NPU1), 64 units per core.
  local NC UPC=${FUSED_TILED_UPC:-64}
  for NC in 1 2 3 4; do
    mkdir -p "$d/c$NC"; cp "$d/attn_tiled.a" "$d/c$NC/"
    echo $((UPC * NC)) > "$d/c$NC/units"
    if ! ( cd "$(dirname "${BASH_SOURCE[0]}")" && python3 fused_tiled_gate.py $((UPC * NC)) --cores "$NC" ) > "$d/c$NC/attn_tiled.mlir" 2>"$d/c$NC/emit.err"; then
      echo "  c$NC: emitter failed:"; sed -n '1,3p' "$d/c$NC/emit.err"; return 1
    fi
    if ! ( cd "$d/c$NC" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
          --no-xchesscc --no-xbridge --xclbin-name=attn_tiled.xclbin \
          --npu-insts-name=attn_tiled.insts.bin attn_tiled.mlir ) >"$d/c$NC/aiecc.log" 2>&1; then
      echo "  c$NC: LINK/LOWER fails:"; grep -m2 -iE 'error|Failed' "$d/c$NC/aiecc.log"; return 1
    fi
    echo "  c$NC: $(wc -c <"$d/c$NC/attn_tiled.xclbin") B xclbin, $(wc -c <"$d/c$NC/attn_tiled.insts.bin") B insts, $((UPC * NC)) units"
  done
}

build_fused_tiled_wide() {
  # Sec.13: the 16-core mem-tile (L2) funnel. Same kernel archive as the tiled
  # body (attn_tiled.a, built by build_fused_tiled above), emitted with --funnel
  # on NPU1() for every arm (one geometry per session). Arms:
  #   flat4  the Sec.12 4-core design (1 core per column, 4 shims) for the
  #          SAME-SESSION comparison against the funnel at 4 cores
  #   w4/w8/w12/w16  funnel on 1/2/3/4 columns x 4 core rows; units =
  #          UPC*NC with UPC=64 equivalent units per core (ucol = 4*UPC units
  #          per column, each unit split as 4 m-tiles per core row)
  local d="$OUT/fused-tiled-wide"; mkdir -p "$d"
  echo "=== fused-tiled-wide (Sec.13: 16-core mem-tile funnel) ==="
  local a="$OUT/fused-tiled/attn_tiled.a"
  [ -f "$a" ] || { echo "  missing $a (build_fused_tiled must run first)"; return 1; }
  local UPC=${FUSED_TILED_UPC:-64}
  # flat 4-core baseline (metadata layout=flat; units=4*UPC, cores=4)
  mkdir -p "$d/flat4"; cp "$a" "$d/flat4/"
  echo $((UPC * 4)) > "$d/flat4/units"; echo 4 > "$d/flat4/cores"
  echo flat > "$d/flat4/layout"; echo 4 > "$d/flat4/ncols"
  echo $((UPC * 4)) > "$d/flat4/ucol"
  if ! ( cd "$(dirname "${BASH_SOURCE[0]}")" && python3 fused_tiled_gate.py $((UPC * 4)) --cores 4 ) > "$d/flat4/attn_tiled.mlir" 2>"$d/flat4/emit.err"; then
    echo "  flat4: emitter failed:"; sed -n '1,3p' "$d/flat4/emit.err"; return 1
  fi
  if ! ( cd "$d/flat4" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
        --no-xchesscc --no-xbridge --xclbin-name=attn_tiled.xclbin \
        --npu-insts-name=attn_tiled.insts.bin attn_tiled.mlir ) >"$d/flat4/aiecc.log" 2>&1; then
    echo "  flat4: LINK/LOWER fails:"; grep -m2 -iE 'error|Failed' "$d/flat4/aiecc.log"; return 1
  fi
  echo "  flat4: $(wc -c <"$d/flat4/attn_tiled.xclbin") B xclbin, $((UPC * 4)) units"
  local NC UCOL=$((UPC * 4))
  for NC in 4 8 12 16; do
    local arm="w$NC"
    mkdir -p "$d/$arm"; cp "$a" "$d/$arm/"
    echo $((UPC * NC)) > "$d/$arm/units"; echo "$NC" > "$d/$arm/cores"
    echo funnel > "$d/$arm/layout"; echo $((NC / 4)) > "$d/$arm/ncols"
    echo "$UCOL" > "$d/$arm/ucol"
    if ! ( cd "$(dirname "${BASH_SOURCE[0]}")" && python3 fused_tiled_gate.py $((UPC * NC)) --cores "$NC" --funnel ) > "$d/$arm/attn_tiled.mlir" 2>"$d/$arm/emit.err"; then
      echo "  $arm: emitter failed:"; sed -n '1,3p' "$d/$arm/emit.err"; return 1
    fi
    if ! ( cd "$d/$arm" && aiecc --aie-generate-xclbin --aie-generate-npu-insts --no-compile-host \
          --no-xchesscc --no-xbridge --xclbin-name=attn_tiled.xclbin \
          --npu-insts-name=attn_tiled.insts.bin attn_tiled.mlir ) >"$d/$arm/aiecc.log" 2>&1; then
      echo "  $arm: LINK/LOWER fails:"; grep -m2 -iE 'error|Failed' "$d/$arm/aiecc.log"; return 1
    fi
    echo "  $arm: $(wc -c <"$d/$arm/attn_tiled.xclbin") B xclbin, $(wc -c <"$d/$arm/attn_tiled.insts.bin") B insts, $((UPC * NC)) units"
  done
}

rc=0
# availability, MEASURED not inferred: the ml/softmax example selects aie_kernels/aie2
# for devicename=npu (its Makefile), and aie2/softmax.cc exports softmax_bf16. If this
# reaches an xclbin, the dialect-level softmax IS reachable on the device (Sec.3's
# "not available" is about mm+eltwise FUSION, not this op).
build_softmax || rc=1
# The three route shapes probed by the record (see fused-attention-bound-measurements.md):
#  unit   one attention unit's scores GEMM: [rep*S, HD] @ [HD, S] = 128x128 @ 128x64
#  rb_s   route-B flatten (GQA merge inside one batch):  [1024,128] @ [128,512]
#  rb_v   route-B flatten of attn@v:                     [1024,512] @ [512,128]
build_dma || rc=1
build_placed rb_s  -M 1024 -K 128  -N 512 -m 64 -k 64 -n 32 --n-aie-cols 4 || rc=1
build_placed rb_v  -M 1024 -K 512  -N 128 -m 64 -n 32 --n-aie-cols 4 || rc=1
build unit   -M 128  -K 128  -N 64   -m 32 -k 64 -n 32 --n-aie-cols 1 || rc=1
# ZERO-HOLE M-STACK (#21 item 2's design point, no new C++). route B flattens the
# kv-heads along N, which forces the NKV=8 hole waste. The 2 query heads that
# SHARE one kv head, and a BATCH of them, can instead stack along M: rows
# become (2 q-heads x S x batch) and B stays the SAME [K,N] k-strip, so no
# MAC is wasted -- what is paid instead is re-DMA of B per row-tile, a BANDWIDTH
# cost, not a hole cost. flat = 8 units' rows of ONE kv head in ONE call.
build flat    -M 1024 -K 128  -N 64   -m 64 -k 64 -n 32 --n-aie-cols 1 || rc=1
build flat_v  -M 1024 -K 64   -N 128  -m 64 -k 64 -n 32 --n-aie-cols 1 || rc=1
# Sec.11: the fused attention body -- the FIRST to compile/link/run on XDNA1.
build_fused || rc=1
build rb_s   -M 1024 -K 128  -N 512  -m 64 -k 64 -n 32 --n-aie-cols 4 || rc=1
build rb_v   -M 1024 -K 512  -N 128  -m 64 -k 64 -n 32 --n-aie-cols 4 || rc=1
# Sec.12: the tiled fused attention body -- the units scan the sustained-rate fit uses.
build_fused_tiled || rc=1
# Sec.13: the 16-core mem-tile (L2) funnel (reuses attn_tiled.a from above).
build_fused_tiled_wide || rc=1
exit $rc
