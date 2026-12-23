# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Compile the exact decode module with Triton 3.8 and verify the launch ABI."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from simplon.pipeline import Declined, digest

VERSION = "3.8.0"


def _signature(x, weight, sx, sw, ids, probability, output):
    pass


def signature(spec):
    weight = f"tensordesc<fp8e4nv[1, {spec.rows}, 32]>" if spec.tma else "*fp8e4nv"
    return dict(x="*fp8e4nv", weight=weight, sx="*fp32", sw="*fp32",
                ids="*i32", probability="*fp32", output="*bf16")


def types(module):
    return list(module.get_function_signature(module.get_function(module.get_entry_func_name())))


def check_ptx(spec, ptx):
    if spec.rows == 64:
        expected = f"wgmma.mma_async.sync.aligned.m64n{spec.cols}k32.f32.e4m3.e4m3"
    else:
        expected = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    if expected not in ptx:
        raise Declined("Missing " + expected)
    return expected


def compile_decode(spec):
    import triton
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.backends.driver import expand_signature
    from triton.compiler.compiler import ASTSource, parse

    cfg = knobs.compilation
    if (triton.__version__ != VERSION or cfg.override or cfg.store_binary_only or cfg.use_ir_loc
            or knobs.runtime.add_stages_inspection_hook is not None):
        raise Declined("Require a clean Triton 3.8.0 compiler")
    text = spec.emit(VERSION)
    pipeline = spec.pipeline(VERSION)
    pipeline.run("ttir", text, None)
    sig = signature(spec)

    class Generated(ASTSource):
        def hash(self):
            return digest("simplon.decode.v1:" + super().hash() + ":" + digest(text))

        def make_ir(self, target, options, codegen_fns, module_map, context):
            frontend = super().make_ir(target, options, codegen_fns, module_map, context)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "decode.ttir"
                path.write_text(text)
                module = parse(str(path), "ttir", context)
            abi = expand_signature(sig.values(), spec.tma, "nvTmaDesc")
            if (not module.verify() or module.get_entry_func_name() != spec.name
                    or types(frontend) != types(module) or len(types(module)) != len(abi)):
                raise Declined("Decode interface mismatch")
            if spec.tma and abi[1:8] != ["nvTmaDesc"] + ["i32"]*3 + ["i64"]*3:
                raise Declined("Unexpected weight descriptor expansion")
            return module

    src = Generated(triton.jit(_signature), signature=sig)
    target = GPUTarget("cuda", 90, 32)
    options = dict(num_warps=4 if spec.rows == 64 else 1, num_stages=3)
    handle = triton.compile(src, target=target, options=options)
    meta = handle.metadata
    desc = meta.tensordesc_meta
    if (meta.target != target or handle.name != spec.name or meta.ir_override
            or meta.num_warps != options["num_warps"] or len(desc) != int(spec.tma)
            or (spec.tma and desc[0].get("elem_size") != 1) or not handle.asm["cubin"]):
        raise Declined("Unexpected compiled launch")
    pipeline.run("ttgir", handle.asm["ttgir"], None)
    op = check_ptx(spec, handle.asm["ptx"])
    record = dict(name=spec.name, options=options, instruction=op, shared=meta.shared,
                  source=digest(text), cubin=sha256(handle.asm["cubin"]).hexdigest())
    return handle, record


def bind(spec, handle, tokens, x, w, sx, sw, ids, probability, output):
    """Isolated benchmark only. Caller supplies checked local IDs and exclusive buffers."""
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    blocks = spec.blocks(tokens)
    k, n, fanout = spec.shape
    m = tokens * 10 // fanout
    fp8 = torch.float8_e4m3fn
    device = torch.cuda.current_device()
    if handle.name != spec.name or torch.cuda.get_device_capability() != (9, 0):
        raise Declined("Wrong kernel or GPU")
    for buf, dims, dtype in (
            (x, (m, k), fp8), (w, (512, n, k), fp8),
            (sx, (m, k//32), torch.float32), (sw, (512, n//32, k//32), torch.float32),
            (ids, (tokens, 10), torch.int32), (probability, (tokens, 10), torch.float32),
            (output, (tokens, 10, n), torch.bfloat16)):
        if (not buf.is_cuda or buf.device.index != device or tuple(buf.shape) != dims
                or buf.dtype != dtype or not buf.is_contiguous() or buf.data_ptr() % 16):
            raise Declined("Unsupported decode buffer")
    weight = TensorDescriptor.from_tensor(w, [1, spec.rows, 32]) if spec.tma else w
    run = handle[(blocks, 1, 1)]
    return lambda: run(x, weight, sx, sw, ids, probability, output)
