# vLLM Compiler Lab

Can an MLIR pass replace a vector of quantization scale reads with one scalar
read? This small experiment isolates the indexing pattern found in block-scaled
FP8 matrix multiplication. The example runs on a CPU with synthetic data.

A second experiment asks a coding agent to design regression cases for a GPU
test report. Its grader runs offline. Both examples address the same practical
question of when it is safe to accept a change to an inference kernel.

## Try the compiler

Use a C++17 compiler, LLVM with MLIR headers and shared libraries, and Python 3.
The build was tested on macOS arm64 with LLVM 19.1.7. Set LLVM_PREFIX if
llvm-config is outside PATH. There is no model download or GPU requirement.

```sh
export LLVM_PREFIX="$(llvm-config --prefix)"
bash build.sh
build/scale-opt examples/scale.mlir
python3 -B -m unittest discover -s tests -v
```

On Homebrew with LLVM 19 installed, use
`export LLVM_PREFIX="$(brew --prefix llvm@19)"` instead of the first line.

Inspect the last load of [the example](examples/scale.mlir). Its input is
a tensor of four pointers. The output program reads one float and broadcasts
it to the result tensor. Earlier vector address calculations may remain dead
in the printed module. The pass leaves cleanup to subsequent compiler stages.

## Where the proof matters

A scale is shared by a group of W columns. Tile t starts at t × W. For lane i
in that tile, the scale index is

```text
((t × W + i) mod N) div W
```

where N is the number of columns and div is integer division.

| N | W | Tile | Indices for the four lanes | Decision |
| ---: | ---: | ---: | --- | --- |
| 8 | 4 | 1 | 1, 1, 1, 1 | Read once and broadcast |
| 6 | 4 | 1 | 1, 1, 0, 0 | Preserve the vector load |

For the second case, wrapping the final two columns changes their scale.
Try editing the column count from 8 to 6 in the example and running the
optimizer again. The output should keep the original broadcast.

The [pass](compiler/uniform_scale.cpp) requires a positive column count
divisible by W, a zero-based lane range of width W and a matching divisor.
The caller supplies two facts through the example's proof attributes.

- `proof.nonnegative_upper` promises that 0 ≤ tile < upper. The optimizer
  requires upper ≤ N / W and N ≤ INT32_MAX, so the tile origin fits in i32.
- `proof.readonly` promises stable scale data throughout the operation.

The launcher must establish both facts. A false annotation can give an
incorrect result. The [tests](tests/test_scale.py) exercise the transformed
address chain, idempotence, wraparound and rejection of unsupported inputs.

## How this relates to vLLM

A vLLM kernel may contain such a scale lookup inside a matrix multiplication
loop. A real integration needs an exact launch contract, a checked compiler
hook and a stock path for unsupported cases. This standalone pass registers
the MLIR arithmetic and function dialects and represents Triton operations
using generic syntax. It assumes well-formed inputs of the demonstrated kind.
It does not run the Triton dialect verifier, modify vLLM or generate GPU code.

One scalar load in IR does not establish fewer memory transactions or faster
serving. Those questions need generated-code inspection, GPU comparisons with
a stock kernel and separate end-to-end measurements.

## Try the coding exercise

Give a worker only [the synthetic task](agents/spec.md). It must generate
JSON fixtures for a reader that checks two expert projections and CUDA graph
replay. Save the response as a local JSON file and run the independent
[grader](agents/grade.mjs) with Node.js 24 or later.

```sh
node --test agents/grade.test.mjs
node agents/check.mjs /path/to/fixtures.json
```

A zero exit code requires correct labels and independent tests of every
required failure mode. A suite where one case violates several conditions
can miss a broken check. The grader accepts data only. It never executes a
worker's code. A passing suite demonstrates coverage of this synthetic task
and says nothing about the correctness of a GPU launch.

## License

BSD 3-Clause. Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS). See [LICENSE](../LICENSE).
