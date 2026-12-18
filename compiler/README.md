# Compiler package

This package lets a vLLM caller opt into a different implementation of an
individual GPU operation. The first operation is the pair of FP8 matrix
multiplies used for GLM-5.3-Flash experts on SM90. The earlier scale and store
kits remain reproducible on their own. No changes to installed vLLM are required.

```text
vLLM caller
  └─ wrap(original operation)                         vllm.py
     ├─ disabled or unsupported ───────────────────→ original operation
     └─ checked w13 or w2 launch
        ├─ first use ─→ Triton warmup                triton_backend.py
        │                ├─ TTIR  → scale pass       moe.py
        │                ├─ Triton SM90 lowering
        │                └─ TTGIR → store layout    moe.py
        └─ verified handle ────────────────────────→ launch or graph capture
```

[Architecture decision](docs/decisions/0001-compiler-boundary.md) ·
[Shared pipeline](simplon/pipeline.py) ·
[Adapter](simplon/vllm.py) ·
[GPU correctness check](benchmarks/check.py)

## Use the packaged operation

In an isolated worker with the packaged files on the Python path, bind the
callable at the call site and pass the same arguments used by the original.
The adapter is explicit. It does not install a global replacement in vLLM.

```python
from importlib import import_module
from simplon import wrap

moe = import_module("vllm.model_executor.layers.fused_moe.fused_moe")
stock = moe.invoke_fused_moe_triton_kernel
invoke = wrap(stock, scales="compiler", store="warp", strict=True)
# Use invoke(*args, **kwargs) in place of stock(*args, **kwargs).
# Inspect invoke.calls and invoke.evidence after warmup.
```

The default `wrap(stock)` returns stock unchanged. With a candidate enabled,
pre-launch failures fall back to stock and increment a counter. For experiments
use `strict=True` so a fallback cannot look like a successful measurement.
Errors after entering a GPU launch propagate. Retrying a partially executed
operation could overwrite live results.

| Scale selection | Input and transformation | Output layouts |
| --- | --- | --- |
| vector | Backported TMA weight loads, vector scales | original |
| manual | Same kernel with hand-written scalar scale indexing | original, warp, direct |
| compiler | Vector input plus the registered MLIR scale pass | original, warp, direct |

The warp variant keeps all 16 rows owned by a tensor-core warp in that warp.
The direct variant drops a BF16 layout conversion and one redundant index
load. Both are scoped TTGIR edits using verified module fingerprints. Only the
scale optimization is a registered C++ pass. The module owns pass selection,
checks and dispatch. Triton and CUDA supply the remaining code generation.

The adapter currently accepts one traced prefill size, 3264 tokens, eight
experts per token, 288 experts, 64 × 128 × 128 tiles and four warps on SM90.
It supports w13 (gate and up, N=1024, K=4096) and w2 (down, N=4096, K=512).
It checks tensor metadata, strides through contiguous shapes, alignment, scale
groups, launch extent and grid on every call, including cache hits. As with
vLLM, the caller must supply valid routed indices and live, non-conflicting
buffers. Device data is never copied back for dispatch decisions.

## Reproduce locally

From this directory, run the package tests with Python 3.10 or newer.

```bash
python3 -B -m unittest discover -s tests -v
```

For host replay, supply a GH200 IR archive and the
[pass tools](../passes/README.md). The archive is external to this repository.
The tools directory must contain `tma-scale-opt` and `tma-lower`.

```bash
export SIMPLON_ARCHIVE=/path/to/ir-archive
export SIMPLON_TOOLS=/path/to/host-tools
python3 -B replay.py --archive "$SIMPLON_ARCHIVE" --tools "$SIMPLON_TOOLS"
python3 -B -m unittest discover -s tests -v
```

Replay checks the input hashes, compares the two stages before store
rewriting with the recorded IR and verifies all 14 final combinations.
The tests can also check four manual-scale store variants against an external
reference. Set `SIMPLON_STORE_PATH` to the Python search path for
`store_pipeline` and its dependencies to enable that test. Tests that need
missing inputs skip. Host checks stop before PTX generation or GPU execution.

## Native validation

`python3 -B bundle.py /path/to/empty-stage` packages the Python module, a
checksum-pinned [kernel source](../kernels/tma_kernel.py),
the pinned static ARM64 optimizer and the correctness check. The default
optimizer path is `../passes/.local/tma-scale-opt-linux-arm64`. Use
`--optimizer /path/to/binary` to select another location. The binary must
match the recorded SHA-256 in [bundle.py](bundle.py). Preserve the
optimizer's executable bit when transferring the bundle. On a Slurm cluster with
GH200 nodes and the container engine, set `SIMPLON_IMAGE` to a container with
vLLM 0.31.0 and Triton 3.7.1, then submit `sbatch check.sbatch` from the staged
directory. It requests one GPU for up to 15 minutes.

The four independent processes check manual scales, compiler scales, compiler
scales with warp stores, and compiler scales with direct stores. Each compares
gate/up, activation, down and sum bitwise with the installed operation, first
eagerly and then in a CUDA graph, including replay with changed routes. The
job keeps four small JSON files and a manifest under
`$SIMPLON_RESULTS/simplon/compiler-check/<job>`. Set `SIMPLON_RESULTS` to a
scratch directory visible to the container. It defaults to `$SCRATCH`.
For compatibility, the launcher still accepts `LIMMAT_IMAGE` and
`LIMMAT_RESULTS` when their Simplon equivalents are unset or empty.
Caches stay in node-local temporary directories. A failure in one case leaves the other results usable.
This is a correctness test with synthetic data and no model download. The
earlier store job remains the timing comparison. A server integration and
a change in request latency have yet to be demonstrated.

## Extending the module

Keep shape and operation rules in the kernel-specific file. Build a Pipeline
from TTIR and TTGIR transforms, ending each stage with an independent Verifier.
Include every specialization parameter in the operation's cache identity.
The adapter rechecks both final modules on initial handle admission, even if
Triton's disk cache bypasses compilation. It reuses the compiled handle with
fresh operands only after matching the launch contract again.

Warm each operation in a dedicated, single-threaded compilation context
before graph capture. The Triton 3.7.1 [JIT hook](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/runtime/jit.py#L647-L697)
is process-wide during warmup. The module refuses a conflicting hook and
restores the previous state on success or failure. A prewarmed
[compiled handle](https://github.com/triton-lang/triton/blob/v3.7.1/python/triton/compiler/compiler.py#L442-L467)
runs without the hook. The adapter is version-pinned and requires a controlled
worker. Test any version change before enabling it.
