# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Stage-independent compiler contract. Importing it needs no GPU runtime."""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from typing import Protocol


class Declined(Exception):
    """A pre-launch check failed. The original operation can still run."""


def digest(text):
    return sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Tools:
    optimizer: Path
    lower: Path | None = None

    @cached_property
    def identity(self):
        return sha256(self.optimizer.read_bytes()).hexdigest()

    def mlir(self, text, *flags):
        return subprocess.run([self.optimizer, *flags], input=text, text=True, capture_output=True,
                              check=True, timeout=45).stdout

    def lower_sm90(self, text):
        if not self.lower:
            raise Declined("Host replay requires tma-lower")
        return subprocess.run([self.lower, "--sm90-ttgir"], input=text, text=True,
                              capture_output=True, check=True, timeout=45).stdout


class Verifier:
    """The terminal check on a stage can also run on cached artifacts."""

    def verify(self, text, tools):
        raise NotImplementedError

    def apply(self, text, tools):
        self.verify(text, tools)
        return text


class Transform(Protocol):
    stage: str
    name: str

    def apply(self, text: str, tools: Tools) -> str: ...


@dataclass(frozen=True)
class Pipeline:
    """Same ordered passes for offline replay and Triton's two live stages."""
    operation: str
    passes: tuple[Transform, ...]

    def __post_init__(self):
        if any(p.stage not in ("ttir", "ttgir") for p in self.passes):
            raise ValueError("Unknown compiler stage")
        if any(a.stage == "ttgir" and b.stage == "ttir" for a, b in zip(self.passes, self.passes[1:])):
            raise ValueError("TTIR must precede TTGIR")

    def run(self, stage, text, tools):
        if stage not in ("ttir", "ttgir"):
            raise ValueError(stage)
        for transform in self.passes:
            if transform.stage == stage:
                text = transform.apply(text, tools)
        return text

    def replay(self, text, tools):
        ttir = self.run("ttir", text, tools)
        gpu = tools.lower_sm90(ttir)
        return ttir, gpu, self.run("ttgir", gpu, tools)

    def verify_artifact(self, asm, tools):
        # A disk-cache hit can bypass every callback. Recheck both final
        # modules once when admitting a compiled handle into the worker.
        for stage in ("ttir", "ttgir"):
            checks = [p for p in self.passes if p.stage == stage]
            if not checks or not isinstance(checks[-1], Verifier):
                raise Declined("No final module check")
            checks[-1].verify(asm[stage], tools)

    def key(self, tools, binding):
        spec = [self.operation, [(p.stage, p.name) for p in self.passes],
                binding, tools.identity, _IMPLEMENTATION]
        key = "cscs-kernels:" + digest(json.dumps(spec, sort_keys=True))
        return key, digest(key)


def _implementation():
    # A changed transformation, integration or guard must invalidate both caches.
    root = Path(__file__).parent
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(root.glob("*.py"))}


_IMPLEMENTATION = _implementation()
