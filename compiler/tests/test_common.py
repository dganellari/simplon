# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
import importlib.util
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

from simplon import Declined, Pipeline, Projection, Tools, plan, wrap
from simplon.pipeline import digest
from simplon.triton_backend import inspection
from simplon.vllm import CONFIG, VERSIONS, Operator
from replay import replay

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.getenv("SIMPLON_TOOLS", ROOT / "passes/.local"))
TOOLS = Tools(BIN / "tma-scale-opt", BIN / "tma-lower")
RUN = Path(os.getenv("SIMPLON_ARCHIVE", ROOT / ".local/archive"))
HAVE_IR = (RUN / "uniform.json").exists() and TOOLS.optimizer.exists() and TOOLS.lower.exists()


def knobs():
    return NS(runtime=NS(add_stages_inspection_hook=None),
              compilation=NS(override=False, store_binary_only=False, always_compile=False, use_ir_loc=None))


class Contracts(unittest.TestCase):
    def test_disabled_and_unavailable(self):
        stock = MagicMock()
        self.assertIs(wrap(stock), stock)
        with patch("simplon.vllm.version", return_value="unrecognized"):
            adapter = wrap(stock, scales="compiler")
            self.assertIs(adapter(3, sample=True), stock.return_value)
            stock.assert_called_once_with(3, sample=True)
            with self.assertRaises(Declined):
                wrap(stock, scales="compiler", strict=True)

    def test_newer_vllm_requires_revalidation(self):
        versions = dict(VERSIONS, vllm="0.35.0")
        stock = MagicMock()
        with patch("simplon.vllm.version", side_effect=versions.__getitem__):
            self.assertIs(wrap(stock, scales="compiler")(3), stock.return_value)
            stock.assert_called_once_with(3)
            with self.assertRaisesRegex(Declined, "Unsupported software versions"):
                wrap(stock, scales="compiler", strict=True)

    def test_plans(self):
        with self.assertRaises(ValueError):
            plan(Projection.W2, "vector", "direct")
        with self.assertRaises(ValueError):
            Pipeline("bad", tuple(reversed(plan(Projection.W2, "compiler").passes)))
        keys = {plan(p, s, l).key(NS(identity="x"), dict(grid=p.grid))[1]
                for p in Projection for s in ("manual", "compiler") for l in ("original", "warp", "direct")}
        self.assertEqual(len(keys), 12)
        pipeline = plan(Projection.W2, "compiler")
        k = pipeline.key(NS(identity="x"), dict(grid=22144))
        self.assertTrue(k[0].startswith("simplon:"))
        self.assertNotEqual(k, pipeline.key(NS(identity="y"), dict(grid=22144)))
        self.assertNotEqual(k, pipeline.key(NS(identity="x"), dict(grid=22145)))

    def test_hook_cleanup(self):
        runtime = knobs()
        args = (runtime, None, plan(Projection.W2, "compiler"), NS(identity="x"), {})
        with self.assertRaises(RuntimeError):
            with inspection(*args):
                with self.assertRaises(Declined):
                    with inspection(*args):
                        self.fail()
                raise RuntimeError
        self.assertIsNone(runtime.runtime.add_stages_inspection_hook)
        runtime.runtime.add_stages_inspection_hook = object()
        previous = runtime.runtime.add_stages_inspection_hook
        with self.assertRaises(Declined):
            with inspection(*args):
                self.fail()
        self.assertIs(runtime.runtime.add_stages_inspection_hook, previous)


class Tensor:
    def __init__(self, shape, dtype):
        self.shape, self.dtype, self.ndim = shape, dtype, len(shape)
        self.device = NS(type="cuda", index=0)
        self.pointer = 4096

    def stride(self, i):
        return math.prod(self.shape[i+1:])

    def size(self, i):
        return self.shape[i]

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self.pointer


def inputs(down=False):
    n, k = (4096, 512) if down else (1024, 4096)
    m = 26112 if down else 3264
    return [Tensor((m, k), "fp8"), Tensor((288, n, k), "fp8"), Tensor((3264, 8, n), "bf16"),
            Tensor((m, k//128), "fp32"), Tensor((288, n//128, k//128), "fp32"),
            Tensor((3264, 8), "fp32") if down else None, Tensor((44256,), "i32"),
            Tensor((692,), "i32"), Tensor((1,), "i32"), down, 1 if down else 8, dict(CONFIG),
            "bf16", True, False, False, False, False, [128, 128]]


class Adapter(unittest.TestCase):
    def setUp(self):
        self.stock = MagicMock()
        self.cuda = NS(current_device=lambda: 0, get_device_capability=lambda d: (9, 0),
                       is_current_stream_capturing=lambda: False)
        torch = NS(Tensor=Tensor, cuda=self.cuda, float32="fp32", int32="i32",
                   bfloat16="bf16", float8_e4m3fn="fp8")
        triton = NS(jit=lambda fn: NS(fn=fn), cdiv=lambda a,b: (a+b-1)//b, knobs=knobs())
        core = NS(triton=triton, torch=torch, tl=NS(constexpr=int, dtype=int, bfloat16="bf16"),
                  Any=object, enable_swap_ab=lambda *args: False, resolve_moe_use_td=lambda: False,
                  current_platform=NS(is_cuda=lambda: True, is_device_capability=lambda cc: cc == 90),
                  warn_if_moe_use_td_ineffective=lambda *a, **kw: None, set_triton_allocator=lambda d: None)
        desc = NS(TensorDescriptor=NS(from_tensor=lambda b, block: tuple(block)))
        self.triton = triton
        mocks = patch.dict(sys.modules, {"vllm.model_executor.layers.fused_moe.fused_moe": core,
                           "triton": triton, "triton.tools.tensor_descriptor": desc})
        mocks.start()
        self.addCleanup(mocks.stop)
        spec = importlib.util.spec_from_file_location("tma_kernel", ROOT / "kernels/tma_kernel.py")
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.op = Operator(self.stock, self.module, TOOLS, "compiler", "direct", False)
        self.runner = MagicMock()
        pre = patch("simplon.vllm.prepare", return_value=(self.runner, {}))
        self.pre = pre.start()
        self.addCleanup(pre.stop)

    def test_device_and_launch_checked_even_on_hit(self):
        for down in [False, True]:
            for _ in range(2):
                args = inputs(down)
                self.op(*args)
                a = self.runner.call_args.args
                self.assertIs(a[0], args[0])
                self.assertIs(a[3], args[2])
                self.assertEqual(a[11:15], ((4096, 512) if down else (1024, 4096)) + (44256, 26112))
                self.assertEqual(len(a), len(self.op._jit_signature.parameters))
        self.assertEqual(self.pre.call_count, 2)
        self.stock.assert_not_called()
        self.assertEqual(self.op.calls, {"w13": 2, "w2": 2})
        for index, value in [(0, Tensor((3200,4096), "fp8")), (6, Tensor((44257,), "i32")),
                             (11, dict(CONFIG, BLOCK_SIZE_N=64)), (10, 1), (14, True), (18, [64, 128])]:
            args = inputs()
            args[index] = value
            self.op(*args)
            self.stock.assert_called_with(*args)
        args = inputs()
        args[3].pointer += 1
        self.op(*args)
        self.cuda.get_device_capability = lambda d: (10,0)
        self.op(*inputs())
        self.assertEqual(self.runner.call_count, 4)
        self.assertEqual(self.stock.call_count, 8)

    def test_capture_needs_warmup(self):
        self.op(*inputs())
        self.cuda.is_current_stream_capturing = lambda: True
        self.op(*inputs())
        self.op(*inputs(True))
        self.assertEqual(self.runner.call_count, 2)
        self.assertEqual(self.stock.call_count, 1)
        self.assertEqual(self.pre.call_count, 1)

    def test_no_retry_after_launch(self):
        self.runner.side_effect = RuntimeError("driver error")
        with self.assertRaisesRegex(RuntimeError, "driver error"):
            self.op(*inputs())
        self.stock.assert_not_called()

    def test_preparation_failure(self):
        self.pre.side_effect = RuntimeError("test")
        self.op(*inputs())
        self.stock.assert_called_once()
        self.op.strict = True
        with self.assertRaises(RuntimeError):
            self.op(*inputs())
        self.stock.assert_called_once()

    @unittest.skipUnless(HAVE_IR, "Private archive and SM90 host tools required")
    def test_full_hook_and_corrupt_cache(self):
        from simplon.triton_backend import prepare
        self.pre.side_effect = prepare
        self.op.strict = True
        owner = self

        class Module(str):
            context = None

            def verify(self):
                TOOLS.mlir(self)
                return True

        class Handle:
            n_regs, n_spills, metadata = 0, 0, NS(shared=0)

            def __getitem__(self, grid):
                owner.assertEqual(grid, (5536, 1, 1))
                return owner.runner

        def compile_only(*args, grid, warmup, **kwargs):
            self.assertTrue(warmup)
            hook = self.triton.knobs.runtime.add_stages_inspection_hook
            key, uid = hook()
            self.assertEqual(uid, digest(key))
            stages = {"ttir": lambda x,md: x, "ttgir": lambda x,md: Module(TOOLS.lower_sm90(x))}
            hook(None, stages, NS(), None, 90)
            ir = stages["ttir"](Module((RUN / "uniform-w13_V.ttir").read_text()), {})
            gpu = stages["ttgir"](ir, {})
            result = Handle()
            result.asm = dict(ttir=ir, ttgir=gpu, cubin=b"fake")
            return result

        sys.modules["triton.compiler.compiler"] = NS(parse=lambda path, stage, ctx: Module(Path(path).read_text()))
        self.module.fused_moe_kernel.run = compile_only
        self.op(*inputs())
        self.assertEqual(len(self.op.evidence[0]["stages"]), 2)
        self.assertIsNone(self.triton.knobs.runtime.add_stages_inspection_hook)
        wrong = Handle()
        wrong.asm = {ext: (RUN / ("uniform-w2_C." + ext)).read_text() for ext in ("ttir", "ttgir")}
        self.module.fused_moe_kernel.run = lambda *a, **kw: wrong
        self.op._cache.clear()
        with self.assertRaises(Declined):
            self.op(*inputs())
        self.runner.assert_called_once()


@unittest.skipUnless(HAVE_IR, "Private archive and SM90 host tools required")
class Archived(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(replay(RUN, TOOLS))

    def test_replay_matrix(self):
        self.assertEqual(len(self.cases), 14)

    @unittest.skipUnless(os.getenv("SIMPLON_STORE_PATH"), "Optional reference store modules required")
    def test_reference_stores(self):
        paths = os.environ["SIMPLON_STORE_PATH"].split(os.pathsep)
        with patch.object(sys, "path", paths + sys.path):
            import store_pipeline
            for name, scales, layout, gpu in self.cases:
                if scales == "manual" and layout != "original":
                    archived = (RUN / f"uniform-{name}_T.ttgir").read_text()
                    reference = store_pipeline.change_layout(archived, name, layout + "_store")
                    self.assertEqual(TOOLS.mlir(reference), gpu)

    def test_deny_changed_module(self):
        gpu = (RUN / "uniform-w13_C.ttgir").read_text()
        for bad in [gpu.replace("arith.cmpi slt", "arith.cmpi sle", 1),
                    (RUN / "uniform-w2_C.ttgir").read_text()]:
            with self.assertRaises(Declined):
                plan(Projection.W13, "compiler", "warp").run("ttgir", bad, TOOLS)


if __name__ == "__main__":
    unittest.main()
