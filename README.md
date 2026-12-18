# Simplon

An experimental MLIR compiler for selected GPU operations in
[vLLM](https://github.com/vllm-project/vllm) while vLLM keeps serving,
scheduling and KV-cache management. The first target is the block-FP8
mixture-of-experts layer of GLM-5.3-Flash on NVIDIA GH200 (SM90).

```text
vLLM  (server · scheduler · paged KV cache · model loading · attention)
  └─ expert matrix multiplication with the adapter enabled
       └─ checked wrapper ── unsupported ──▶ stock vLLM kernel
            └─ supported launch, compiled once per shape
                 └─ our compiler  ──▶  verified GPU code, eager or CUDA graph
```

The three levels share the same wrapper.

| Level | What our compiler does | Status |
| --- | --- | --- |
| 1 | Edits vLLM's Triton kernel: an MLIR pass replaces vector scale reads with one scalar read | Tested on two expert projections in isolation. See the benchmark scope below. |
| 2 | Generates the whole expert-matmul kernel from our own MLIR pipeline | Next |
| 3 | Compiles the whole MoE layer (routing, w13, activation, w2, combine) as one fused region | Goal |

## Layout

| Path | Contents |
| --- | --- |
| [compiler/](compiler/README.md) | The [simplon](compiler/simplon/) Python package, Triton hook, vLLM wrapper, tests and GPU correctness check |
| [passes/](passes/) | The C++ MLIR passes registered against Triton 3.7.1, their driver, build and tests |
| [kernels/tma_kernel.py](kernels/tma_kernel.py) | The vLLM 0.31.0 expert kernel the passes start from (Apache-2.0, see NOTICE) |
| [demo/](demo/README.md) | A small CPU-only version of the scale pass, plus a grader for agent-written regression tests |

Simplon contains the reusable compiler, its integration code and portable
examples. Site-specific deployment settings, service credentials, raw
profiling data and the coding-agent platform stay outside this repository.
The grader in `demo/agents` runs offline on synthetic data.

## Quick start

The demo needs only LLVM 19 with MLIR and Python 3.10 or later. See [demo/README.md](demo/README.md).
The compiler package tests run without a GPU and skip the cases that need
recorded GPU IR or built tools.

```sh
cd compiler && python3 -B -m unittest discover -s tests -v
```

Building the registered passes needs a Triton 3.7.1 source tree and an MLIR
installation. See the [build instructions](passes/README.md).

## Benchmark scope

On a single GH200, a synthetic 3,264-token prefill expert block took
17.8–22.6% less time with scalar weight scales than with vector scales.
Both paths used the same TMA weight loads. A separate correctness check
matched stock vLLM outputs bit for bit in eager execution and CUDA graph
replay. The adapter is opt-in. No end-to-end serving gain has been measured
for Simplon.

## Version support

The tested adapter checks vLLM 0.31.0, Triton 3.7.1, PyTorch 2.13.0+cu130,
kernel source hashes and recorded IR. Unsupported versions fall back to
stock vLLM by default. Strict mode raises an error before launch.

The next comparison target is [vLLM 0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0).
Its [Triton kernel](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/fused_moe.py#L530-L541)
already reads a scalar weight scale when a tile fits evenly into a scale
group, including our 128-column tile and 128-column group. Any new speedup
claim needs a fresh comparison against that implementation.

## License

BSD 3-Clause. Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing
Centre, CSCS). One vLLM-derived file is Apache-2.0. See [NOTICE](NOTICE).
