# Registered MLIR passes

C++ passes registered against the Triton 3.7.1 dialects. The compiler package
runs them on Triton IR during kernel warmup.

| Pass | File | What it does |
| --- | --- | --- |
| `--tt-specialize-tma-scale` | UniformScale.cpp | For one checked launch (grid, N, EM), proves that each tile reads a single FP8 weight scale and replaces the vector scale load in the TMA dot loop with one scalar load |
| `--tt-version-uniform-scale` | UniformScale.cpp | The same rewrite behind a runtime guard, keeping the original loop as the fallback; covers group size equal to tile width |
| `--ttg-share-branch-buffers` | ShareBuffers.cpp | Reuses matching shared-memory buffers across uniform Hopper dot pipelines |

`uniform-scale-opt` (driver.cpp) is an `mlir-opt`-style driver with these
passes. `tma-lower` (TmaLower.cpp) replays Triton's SM90 TTIR-to-TTGIR pass
order on the host so the result can be compared with GPU-recorded IR.

## Build

```sh
cmake -S . -B build -G Ninja \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
  -DTRITON_SOURCE=/path/to/triton-3.7.1 -DTRITON_CODEGEN_BACKENDS=nvidia
cmake --build build --target uniform-scale-opt tma-lower
```

Use the LLVM revision that Triton 3.7.1 pins. `cross-linux.sh` builds the same
driver for Linux ARM64 (Grace) from macOS. The native validation bundle
checks the exact binary hash. A fresh build may differ from the pinned
executable.

## Tests

Run the synthetic tests from this directory after building the tools.

```sh
export SCALE_OPT="$PWD/build/uniform-scale-opt"
export TMA_OPT="$SCALE_OPT"
export TMA_LOWER="$PWD/build/tma-lower"
"$TMA_OPT" --help | grep -E 'tt-specialize-tma-scale|tt-version-uniform-scale|ttg-share-branch-buffers'
python3 -B -m unittest discover -v
```

Check that all three passes appear in the help output. Older builds of
`uniform-scale-opt` may lack `--tt-specialize-tma-scale`.

Additional checks use optional recorded GPU IR. Set `SCALE_CAPTURE` to a
captured TTIR file, `SIMPLON_VECTOR` and `SIMPLON_SCALAR` to the corresponding
kernel capture directories, and `SIMPLON_PROBE` and `SIMPLON_REFERENCE` to the
two shared-buffer test directories. Tests skip when their inputs are absent.
The [compiler replay](../compiler/README.md#reproduce-locally) expects
the host optimizer under the name `tma-scale-opt`.
