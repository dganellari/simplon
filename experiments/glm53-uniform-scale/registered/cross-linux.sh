#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
# Build the same driver for Grace on a Mac. Supply extracted inputs, never install into the host.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${TRITON_SOURCE:?}" "${LLVM_PREFIX:?arm64 Linux LLVM}" "${MLIR_TBLGEN:?host mlir-tblgen}"
: "${SYSROOT:?Debian arm64 cross sysroot}" "${BUILD:?}" "${LD_LLD:?path to ld.lld}"
bin=${CLANG_BIN:-/opt/homebrew/opt/llvm/bin}
gcc_dir="$SYSROOT/usr/lib/gcc-cross/aarch64-linux-gnu/12"
lib="$SYSROOT/usr/aarch64-linux-gnu/lib"
export PATH="$bin:$PATH"
unset CPATH LIBRARY_PATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH SDKROOT MACOSX_DEPLOYMENT_TARGET
args="--gcc-install-dir=$gcc_dir -B$lib"
cmake -S "$here" -B "$BUILD" -G Ninja \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER="$bin/clang" -DCMAKE_CXX_COMPILER="$bin/clang++" \
  -DCMAKE_C_COMPILER_TARGET=aarch64-linux-gnu -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
  -DCMAKE_C_FLAGS="$args" -DCMAKE_CXX_FLAGS="$args" \
  -DCMAKE_AR="$bin/llvm-ar" -DCMAKE_RANLIB="$bin/llvm-ranlib" \
  -DCMAKE_SYSROOT="$SYSROOT" -DCMAKE_FIND_ROOT_PATH="$SYSROOT;$LLVM_PREFIX" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
  -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
  -DCMAKE_EXE_LINKER_FLAGS="--ld-path=$LD_LLD -L$lib -static -Wl,--gc-sections" \
  -DHOST_MLIR_TBLGEN="$MLIR_TBLGEN" \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
  -DTRITON_SOURCE="$TRITON_SOURCE" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DTRITON_BUILD_UT=OFF \
  -DTRITON_BUILD_PROTON=OFF -DTRITON_BUILD_WITH_CCACHE=OFF
cmake --build "$BUILD" --target uniform-scale-opt -j"${JOBS:-4}"
"$bin/llvm-strip" -o "$BUILD/uniform-scale-opt-linux-arm64" "$BUILD/uniform-scale-opt"
file "$BUILD/uniform-scale-opt-linux-arm64"
