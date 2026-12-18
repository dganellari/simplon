# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Check one compiled expert operation against the installed path. No timing claims."""
import argparse
from importlib import import_module
import json
from pathlib import Path

from cscs_kernels import wrap
from cscs_kernels.vllm import CONFIG, VERSIONS


def check(scales, layout, report, save):
    import torch
    import triton.language as tl
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    moe = import_module("vllm.model_executor.layers.fused_moe.fused_moe")
    stock = moe.invoke_fused_moe_triton_kernel
    op = wrap(stock, scales=scales, store=layout, strict=True)
    report.update(calls=op.calls, evidence=op.evidence, versions=VERSIONS, gpu=torch.cuda.get_device_name(0))
    torch.manual_seed(4200496)
    torch.set_num_threads(1)
    device = torch.device("cuda", 0)
    moe.set_triton_allocator(device)
    bf16 = torch.bfloat16
    m, top, e = 3264, 8, 288
    cfg = moe.try_get_optimal_moe_config((e, 1024, 4096), (e, 4096, 512), top,
                                         "fp8_w8a8", m, [128, 128])
    if cfg != CONFIG:
        raise ValueError("Unexpected vLLM configuration")

    def weights(n, k):
        w = torch.empty((e, n, k), device=device, dtype=torch.float8_e4m3fn)
        for matrix in w.unbind():
            matrix.copy_(torch.randn((n, k), device=device, dtype=bf16))
        exp = torch.randint(-6, -3, (e, n // 128, k // 128), device=device)
        return w, torch.exp2(exp.float())

    def quantize(x):
        return per_token_group_quant_fp8(x, group_size=128, use_ue8m0=True)

    w13, s13 = weights(1024, 4096)
    w2, s2 = weights(4096, 512)
    x, sx = quantize(torch.randn((m, 4096), device=device, dtype=bf16))
    gate = torch.empty((m, top, 1024), device=device, dtype=bf16)
    act = torch.empty((m * top, 512), device=device, dtype=bf16)
    down = torch.empty((m, top, 4096), device=device, dtype=bf16)
    out = torch.empty((m, 4096), device=device, dtype=bf16)
    outputs = {"w13": gate, "activation": act, "w2": down, "sum": out}
    scores = torch.randn((m, e), device=device)
    values, indices = scores.topk(top)
    ids, weights8 = indices.int().contiguous(), values.softmax(1).contiguous()
    flags = (cfg, tl.bfloat16, True, False, False, False, False, [128, 128])

    def chain(invoke):
        aligned = moe._prepare_expert_assignment(ids, cfg, m, top, e, None, block_shape=[128, 128])
        invoke(x, w13, gate, sx, s13, None, *aligned, False, top, *flags)
        torch.ops._C.silu_and_mul_with_clamp(act, gate.view(-1, 1024), 10., 1., 0.)
        q, sq = quantize(act)
        invoke(q, w2, down, sq, s2, weights8, *aligned, True, 1, *flags)
        ops.moe_sum(down, out)

    def clear():
        for tensor in outputs.values():
            tensor.fill_(float("nan"))

    def compare(label):
        for key, tensor in outputs.items():
            if not torch.equal(tensor.view(torch.int16), expected[key].view(torch.int16)):
                raise ValueError(f"Different output in {label} for {key}")
        report["checked"].append(label)
        save()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        chain(stock)
        expected = {k: t.clone() for k, t in outputs.items()}
        if any(not t.isfinite().all().item() for t in expected.values()) or not out.abs().max().item():
            raise ValueError("Invalid stock result")
        report["stock_reference"] = True
        save()
        clear()
        chain(op)
        compare("eager")
        chain(op)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            chain(op)
        clear()
        graph.replay()
        compare("graph")
        # A different routing pattern must survive reuse of the same graph and launch grid.
        scores[:, :32] += 1.5
        values, indices = scores.topk(top)
        ids.copy_(indices)
        weights8.copy_(values.softmax(1))
        chain(stock)
        expected = {k: t.clone() for k, t in outputs.items()}
        clear()
        graph.replay()
        compare("graph_changed_routes")
        if op.calls != {"w13": 3, "w2": 3} or len(op.evidence) != 2:
            raise ValueError("Missing or duplicate compiled dispatch")
        stream.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["manual", "compiler", "warp", "direct"])
    args = parser.parse_args()
    scales = "manual" if args.case == "manual" else "compiler"
    layout = args.case if args.case in ("warp", "direct") else "original"
    report = dict(case=args.case, scales=scales, store=layout, synthetic=True,
                  completed=False, checked=[])
    path = Path(args.case + ".json")

    def save():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(path)

    try:
        save()
        check(scales, layout, report, save)
        report["completed"] = True
        print(args.case, report["checked"], flush=True)
    except Exception as exc:
        report["error"] = repr(exc)[:2048]
        raise
    finally:
        save()
