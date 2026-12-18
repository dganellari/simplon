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
  -DTRITON_SOURCE=/path/to/triton-3.7.1
cmake --build build --target uniform-scale-opt tma-lower
```

Use the LLVM revision that Triton 3.7.1 pins. `cross-linux.sh` builds the same
driver for Linux ARM64 (Grace) from macOS. The compiler package expects the
tools in `.local/` (`tma-scale-opt`, `tma-lower`).

## Tests

`test_tma_scale.py`, `test_share_buffers.py` and `test_ttir.py` run the built
tools. Set `TMA_OPT`, `TMA_LOWER` or `SCALE_OPT` to the binaries; tests that
need recorded GPU IR skip without it.
