# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Prepare one verified compiled handle in an isolated Triton 3.7.1 worker."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, get_ident

from .pipeline import Declined, digest

_COMPILING = Lock()


@contextmanager
def inspection(knobs, parse, pipeline, tools, binding):
    runtime = knobs.runtime
    cfg = knobs.compilation
    owner = get_ident()
    key = pipeline.key(tools, binding)
    events = []

    def hook(backend=None, stages=None, options=None, language=None, capability=None):
        if get_ident() != owner:
            raise Declined("Compiler pilot requires exclusive JIT warmup")
        if stages is None:
            return key
        if (capability != 90 or getattr(options, "ir_override", None)
                or not {"ttir", "ttgir"} <= stages.keys()):
            raise Declined("Unexpected Triton backend")
        for stage in ("ttir", "ttgir"):
            def run(module, metadata, *, stage=stage, original=stages[stage]):
                if metadata.get("ir_override") or [e["stage"] for e in events] != (
                        [] if stage == "ttir" else ["ttir"]):
                    raise Declined("Unexpected stage order or IR override")
                result = original(module, metadata)
                before = str(result)
                after = pipeline.run(stage, before, tools)
                if after != before:
                    with TemporaryDirectory(prefix="moe-ir-") as d:
                        path = Path(d) / ("kernel." + stage)
                        path.write_text(after)
                        result = parse(str(path), stage, module.context)
                        if not result.verify():
                            raise Declined("Invalid transformed " + stage)
                events.append(dict(stage=stage, source=digest(before), output=digest(str(result))))
                return result
            stages[stage] = run

    if not _COMPILING.acquire(blocking=False):
        raise Declined("Concurrent compilation")
    try:
        if (runtime.add_stages_inspection_hook is not None or cfg.override or cfg.store_binary_only
                or cfg.always_compile or cfg.use_ir_loc):
            raise Declined("Incompatible Triton knobs or occupied stage hook")
        runtime.add_stages_inspection_hook = hook
        try:
            yield events
        finally:
            runtime.add_stages_inspection_hook = None
    finally:
        _COMPILING.release()


def prepare(jit, operands, meta, grid, pipeline, tools, binding):
    from triton import knobs
    from triton.compiler.compiler import parse

    with inspection(knobs, parse, pipeline, tools, binding) as events:
        # warmup=True compiles without launching. After this scope no global
        # hook is needed for dispatch, including CUDA graph capture.
        handle = jit.run(*operands, grid=grid, warmup=True, **meta)
    if not handle or getattr(handle.metadata, "ir_override", None):
        raise Declined("No usable compiled handle")
    if events and [e["stage"] for e in events] != ["ttir", "ttgir"]:
        raise Declined("Partial compiler evidence")
    for event in events:
        if digest(handle.asm[event["stage"]]) != event["output"]:
            raise Declined("Cached IR differs from callback output")
    pipeline.verify_artifact(handle.asm, tools)
    runner = handle[(*grid, 1, 1)]  # Load the binary before inspecting registers.
    evidence = dict(operation=pipeline.operation, stages=events, cache_hit=not events,
                    key=pipeline.key(tools, binding)[1],
                    passes=[p.name for p in pipeline.passes],
                    ttir=digest(handle.asm["ttir"]), ttgir=digest(handle.asm["ttgir"]),
                    cubin=sha256(handle.asm["cubin"]).hexdigest(),
                    shared=handle.metadata.shared, registers=handle.n_regs, spills=handle.n_spills)
    return runner, evidence
