# limmat

An MLIR compiler that takes over selected computations inside
[vLLM](https://github.com/vllm-project/vllm) while vLLM keeps serving,
scheduling and KV-cache management. The first target is the block-FP8
mixture-of-experts layer of GLM-5.3-Flash on NVIDIA GH200 (SM90).

```text
vLLM  (server · scheduler · paged KV cache · model loading · attention)
  └─ fused-MoE layer call
       └─ checked wrapper ── unsupported ──▶ stock vLLM kernel
            └─ supported launch, compiled once per shape
                 └─ our compiler  ──▶  verified GPU code, eager or CUDA graph
```

The compiler grows in levels behind the same wrapper:

| Level | What our compiler does | Status |
| --- | --- | --- |
| 1 | Edits vLLM's Triton kernel: an MLIR pass replaces vector scale reads with one scalar read | Done. Expert matmuls 17.8–22.6% faster on GH200; outputs bit-identical to stock vLLM, eagerly and in CUDA graphs |
| 2 | Generates the whole expert-matmul kernel from our own MLIR pipeline | Next |
| 3 | Compiles the whole MoE layer (routing, w13, activation, w2, combine) as one fused region | Goal |

## Layout

| Path | Contents |
| --- | --- |
| [compiler/](compiler/README.md) | The Python package: pass pipeline, Triton stage hook, vLLM wrapper, tests and the GPU correctness check |
| [experiments/glm53-uniform-scale/registered/](experiments/glm53-uniform-scale/registered/) | The C++ MLIR passes registered against Triton 3.7.1, their driver, build and tests |
| [experiments/glm53-prefill-ir/tma_kernel.py](experiments/glm53-prefill-ir/tma_kernel.py) | The vLLM 0.31.0 expert kernel the passes start from (Apache-2.0, see NOTICE) |
| [demo/](demo/README.md) | A small CPU-only version of the scale pass, plus a grader for agent-written regression tests |

## Quick start

The demo needs only LLVM 19 with MLIR and Python 3; see [demo/README.md](demo/README.md).
The compiler package tests run without a GPU and skip the cases that need
recorded GPU IR or built tools:

```sh
cd compiler && python3 -B -m unittest discover -s tests -v
```

Building the registered passes needs a Triton 3.7.1 source tree and an MLIR
installation; see the CMake file in the passes directory.

## Status

Research code, pinned to vLLM 0.31.0, Triton 3.7.1 and the GLM-5.3-Flash
shapes. The wrapper refuses other versions and shapes and falls back to stock
vLLM. No serving-level speedup has been demonstrated yet.

## License

BSD 3-Clause. Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing
Centre, CSCS). One vLLM-derived file is Apache-2.0; see [NOTICE](NOTICE).
