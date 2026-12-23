# Direct-route FP8 decode for SM90

The generated operation covers exactly one or eight input tokens, ten
routes per token, 512 local experts and contiguous buffers. It has no
serving hook. [The generator](generate_decode.py) specializes
[the TTIR template](../kernels/decode.ttir.in) before the ordinary
Triton optimization stages. [The compiler](compile_decode.py) checks the
typed launch interface, descriptor expansion, target, intermediate GPU
operation and PTX. No Triton source patch is required.

| Projection | Input row | Expert weight | BF16 result | Router weight |
| --- | --- | --- | --- | --- |
| Gate and up (w13) | route divided by ten, rounded down | 320 × 2560 | 320 values per route | none |
| Down (w2) | route | 2560 × 160 | 2560 values per route | applied in FP32 before rounding |

## Specialization

In the small-batch [vLLM path](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/fused_moe/fused_moe.py#L1761-L1810)
one route owns one matrix tile along M. The ordinary 16-row tile has
one valid input row. The compiler can derive its address directly from
the program ID and load one vector of 32 FP8 elements per K iteration.
The generated dot puts weights on the left. It broadcasts that vector
to eight or sixteen columns for the matrix instruction and stores only
column zero. Each program writes 32 or 64 contiguous outputs. This
retains redundant arithmetic but eliminates the generic route gather,
dynamic padded-count read and per-row input mask.

The scale unit remains 32 by 32. For a 64-output band the compiler loads
two distinct scalar weight scales and selects one for each half.
The input scale is scalar. Each FP32 partial dot is multiplied first by
the input scale and then by the weight scale before accumulation. Reversing
the dot operands and changing the kind of tensor-core instruction can
change the result. A matching formula is insufficient evidence of equality.

## Lowering choices

| Logical dot result | Native warps | Intended instruction with Triton 3.8.0 |
| --- | ---: | --- |
| 32 × 8 | 1 | warp MMA with FP16 operands converted from FP8 |
| 64 × 8 | 4 | FP8 warp-group MMA |
| 64 × 16 | 4 | FP8 warp-group MMA, wider control |

Each shape supports pointer loads and a weight tensor descriptor (TMA).
The 3.7.1 host replay always uses four warps and three stages. On that
toolchain 64 × 8 falls back to warp MMA, while 64 × 16 lowers to warp-group
MMA. [Triton 3.8.0 eligibility](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Analysis/Utility.cpp#L1209-L1239)
allows an eight-column multiple. Check the actual emitted instruction
before recording native timings. This is an experiment in shape selection,
not proof of a faster operation or a general rewrite.

## Preconditions

The benchmark supplies nonoverlapping, aligned GPU buffers, int32 IDs in
[0,512), FP32 routing probabilities and FP32 scales with the last dimension
contiguous. Each input vector and weight row must have the declared full
width. No expert parallelism, sorted routes, clipping inside the matrix
multiplication, bias or graph padding outside the checked allocation.
The launcher checks shapes, device, alignment and types. The caller owns
ID validity and alias checks. Invalid IDs skip writes, so do not use this
code as a general fallback. Reject other cases before launch. Verify eager
and graph outputs against vLLM and compare the whole local expert chain
against a tuned baseline before considering integration.
