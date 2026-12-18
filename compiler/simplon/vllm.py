# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""An explicit, per-worker adapter for invoke_fused_moe_triton_kernel."""
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import inspect
from pathlib import Path
from types import FunctionType

from .moe import Projection, plan
from .pipeline import Declined, Tools
from .triton_backend import prepare

BASE = "21860340e4b409b01666e2ba0f0edae66b0f97b859756b174b573bab895cfaf7"
KERNEL = "1fc8212a9686898c07fe853b18d3e14e9c7cf50f7f84862b3543c6d4da8c93cf"
VERSIONS = {"triton": "3.7.1", "vllm": "0.31.0", "torch": "2.13.0+cu130"}
CONFIG = dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128,
              GROUP_SIZE_M=32, SPLIT_K=1, num_warps=4, num_stages=3)


def _check(call, torch, tl):
    down = call["mul_routed_weight"]
    if (type(down) is not bool or call["top_k"] != (1 if down else 8)
            or call["config"] != CONFIG or call["compute_type"] != tl.bfloat16
            or call["block_shape"] != [128, 128] or call["B_bias"] is not None
            or call["use_fp8_w8a8"] is not True
            or any(call[k] is not False for k in ("use_int8_w8a8", "use_int8_w8a16",
                                                 "use_int4_w4a16", "per_channel_quant"))):
        raise Declined("Unsupported MoE configuration")
    projection = Projection.W2 if down else Projection.W13
    n, k = projection.dimensions
    m = 26112 if down else 3264
    device = call["A"].device
    if device.type != "cuda" or device.index != torch.cuda.current_device():
        raise Declined("Wrong active device")
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise Declined("Requires SM90")
    specs = {
        "A": ((m, k), torch.float8_e4m3fn),
        "B": ((288, n, k), torch.float8_e4m3fn),
        "C": ((3264, 8, n), torch.bfloat16),
        "A_scale": ((m, k // 128), torch.float32),
        "B_scale": ((288, n // 128, k // 128), torch.float32),
        "sorted_token_ids": ((44256,), torch.int32),
        "expert_ids": ((692,), torch.int32),
        "num_tokens_post_padded": ((1,), torch.int32),
    }
    if down:
        specs["topk_weights"] = ((3264, 8), torch.float32)
    elif call["topk_weights"] is not None:
        raise Declined("Unexpected w13 weights")
    for name, (shape, dtype) in specs.items():
        x = call[name]
        if (x is None or x.device != device or x.dtype != dtype or tuple(x.shape) != shape
                or not x.is_contiguous() or not x.data_ptr() or x.data_ptr() % 16):
            raise Declined("Unsupported tensor " + name)
    return projection, device.index


class _Capture:
    """Bind the backport's descriptor and strides without launching a kernel."""

    def __init__(self):
        self.call = None

    def __getitem__(self, grid):
        def record(*args, **meta):
            if self.call is not None:
                raise Declined("Multiple kernel launches")
            self.call = tuple(grid(meta)), args, meta
        return record


def _arguments(module, call, projection, manual):
    fn = module.invoke_fused_moe_triton_kernel
    capture = _Capture()
    # Isolate the binding from other callers of the existing launcher.
    invoke = FunctionType(fn.__code__, dict(fn.__globals__, fused_moe_kernel=capture),
                          fn.__name__, fn.__defaults__, fn.__closure__)
    invoke(**dict(call, config=dict(CONFIG, USE_TMA=True, SCALAR_B_SCALE=manual)))
    if capture.call is None:
        raise Declined("Missing descriptor launch")
    grid, operands, meta = capture.call
    if (grid != projection.grid or len(operands) != 31 or operands[2] is None
            or operands[11:15] != (*projection.dimensions, 44256, 26112)
            or operands[29:] != (128, 128) or meta["SWAP_AB"] or meta["USE_TD"]
            or meta["naive_block_assignment"] or not meta["USE_TMA_B"]
            or meta["SCALAR_B_SCALE"] != manual or any(meta[k] != v for k, v in CONFIG.items())):
        raise Declined("Launch does not match the verified specialization")
    return grid, operands, meta


class Operator:
    """Keep one warmed handle per checked launch and device."""

    def __init__(self, stock, module, tools, scales, store, strict, failure=None):
        self.stock, self.module, self.tools = stock, module, tools
        self.scales, self.store, self.strict = scales, store, strict
        self.failure = failure
        self.calls = Counter()
        self.evidence = []
        self._cache = {}
        if failure is None:
            self._signature = inspect.signature(module.invoke_fused_moe_triton_kernel)
            self._jit_signature = inspect.signature(module.fused_moe_kernel.fn)

    def _bind(self, args, kwargs):
        if self.failure:
            raise Declined(self.failure)
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        projection, device = _check(bound.arguments, self.module.torch, self.module.tl)
        pipeline = plan(projection, self.scales, self.store)
        entry = (device, projection, self.scales, self.store)
        if entry not in self._cache and self.module.torch.cuda.is_current_stream_capturing():
            raise Declined("Warm this launch before graph capture")
        grid, operands, meta = _arguments(self.module, bound.arguments, projection, self.scales == "manual")
        sig = self._jit_signature
        ordered = sig.bind(*operands, **{k: v for k, v in meta.items() if k in sig.parameters})
        ordered.apply_defaults()
        if entry not in self._cache:
            binding = dict(versions=VERSIONS, source=KERNEL, stock=BASE, grid=grid,
                           target="cuda:90", dimensions=operands[11:15], config=CONFIG)
            runner, record = prepare(self.module.fused_moe_kernel, operands, meta, grid,
                                     pipeline, self.tools, binding)
            self._cache[entry] = runner
            self.evidence.append(dict(record, device=device, grid=grid))
        return projection.value, self._cache[entry], tuple(ordered.arguments.values())

    def __call__(self, *args, **kwargs):
        try:
            name, runner, actual = self._bind(args, kwargs)
        except Exception as exc:
            if self.strict:
                raise
            reason = str(exc) if isinstance(exc, Declined) else type(exc).__name__
            self.calls["stock/" + reason] += 1
            return self.stock(*args, **kwargs)
        # Never retry a launched operation. Its output may already have changed.
        runner(*actual)
        self.calls[name] += 1


def wrap(stock, *, scales="stock", store="original", strict=False, module=None, optimizer=None):
    """Opt in explicitly. The default returns the original vLLM callable."""
    if scales == "stock" and store == "original":
        return stock
    plan(Projection.W13, scales, store)
    tools = None
    failure = None
    try:
        if any(version(package) != expected for package, expected in VERSIONS.items()):
            raise Declined("Unsupported software versions")
        if module is None:
            from . import tma_kernel as module
        if (stock is not module._base.invoke_fused_moe_triton_kernel
                or sha256(Path(module._base.__file__).read_bytes()).hexdigest() != BASE
                or sha256(Path(module.__file__).read_bytes()).hexdigest() != KERNEL):
            raise Declined("Unexpected vLLM or backport source")
        path = Path(optimizer) if optimizer else Path(__file__).with_name("tma-scale-opt")
        tools = Tools(path.resolve(strict=True))
    except Exception as exc:
        if strict:
            raise
        failure = str(exc) if isinstance(exc, Declined) else type(exc).__name__
    return Operator(stock, module, tools, scales, store, strict, failure)
