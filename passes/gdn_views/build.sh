#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
set -euo pipefail
prefix=${LLVM_PREFIX:-$(llvm-config --prefix)}
cxx=${CXX:-"$prefix/bin/clang++"}
out=${1:?Pass a new output file for the optimizer}
[[ ! -e "$out" && ! -L "$out" ]] || { echo "Output exists" >&2; exit 1; }
"$cxx" -std=c++17 -I"$prefix/include" -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" \
    "$(dirname "$0")/ForwardGdnViews.cpp" -lMLIR -lLLVM -o "$out"
