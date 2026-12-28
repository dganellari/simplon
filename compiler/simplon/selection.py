# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Offline selection for paired expert-chain experiments. No runtime dispatch."""

from dataclasses import asdict, dataclass, fields
import json
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class ExpertShape:
    hidden: int
    intermediate: int
    experts: int
    top_k: int
    tensor_shards: int
    block_n: int
    block_k: int
    expert_shards: int = 1

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in vars(self).values()):
            raise ValueError("Expected positive integral dimensions")
        if (self.intermediate % self.tensor_shards or self.experts % self.expert_shards
                or self.top_k > self.experts):
            raise ValueError("Expected equal shards and a valid routing fanout")

    def layout(self):
        """Equal expert placement, tensor_shards per expert, weight order [N, K]."""
        width = self.intermediate // self.tensor_shards
        # Each gate/up half starts a separate quantization group.
        return dict(width=width, local_experts=self.experts // self.expert_shards,
                    w13=[2 * width, self.hidden], w2=[self.hidden, width],
                    w13_aligned=width % self.block_n == self.hidden % self.block_k == 0,
                    w2_aligned=self.hidden % self.block_n == width % self.block_k == 0)


@dataclass(frozen=True)
class Workload:
    """Exact identity of a reference experiment, including its timing boundary."""
    model: str
    revision: str
    shape: ExpertShape
    operation: str
    phase: str
    tokens: int
    routing: str
    precision: str
    layout: str
    backend: str
    gpu: str
    architecture: str
    topology: str
    graph_mode: str
    vllm: str
    triton: str
    torch: str
    source_id: str
    image_digest: str | None = None

    @classmethod
    def from_json(cls, text):
        """Read a complete workload without guessing missing fields from defaults."""
        def unique(pairs):
            obj = dict(pairs)
            if len(obj) != len(pairs):
                raise ValueError("Duplicate workload field")
            return obj

        def check_fields(obj, schema):
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a {schema.__name__} object")
            expected = {field.name for field in fields(schema)}
            if expected != obj.keys():
                changed = sorted(expected.symmetric_difference(obj))
                raise ValueError(f"Missing or unexpected {schema.__name__} fields: {changed}")

        data = json.loads(text, object_pairs_hook=unique)
        check_fields(data, cls)
        check_fields(data["shape"], ExpertShape)
        data["shape"] = ExpertShape(**data["shape"])
        workload = cls(**data)
        workload.key()
        return workload

    def compare_observation(self, observed):
        """Compare partial trace fields for diagnostics only. Never complete a workload."""
        self.key()
        expected = {name: value for name, value in vars(self).items() if name != "shape"}
        expected.update({"shape." + name: value for name, value in vars(self.shape).items()})
        if not isinstance(observed, dict) or observed.keys() - expected.keys():
            raise ValueError("Unexpected workload observation fields")
        result = {"consistent": [], "different": [], "unknown": []}
        for name, value in sorted(expected.items()):
            actual = observed.get(name)
            if actual is None or value is None:
                status = "unknown"
            elif type(actual) is type(value) and actual == value:
                status = "consistent"
            else:
                status = "different"
            result[status].append(name)
        return result

    def differences(self, reference):
        """List every mismatch, including individual dimensions of the local shard."""
        self.key()
        reference.key()
        return sorted(
            [name for name, value in vars(self).items()
             if name != "shape" and value != getattr(reference, name)]
            + ["shape." + name for name, value in vars(self.shape).items()
               if value != getattr(reference.shape, name)]
        )

    def key(self):
        if type(self.tokens) is not int or self.tokens < 1 or not isinstance(self.shape, ExpertShape):
            raise ValueError("Invalid workload dimensions")
        for name, value in vars(self).items():
            if name in ("shape", "tokens") or (name == "image_digest" and value is None):
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Missing workload field " + name)
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class Comparison:
    median_us: float
    ratio: float
    ratio_mad: float
    wins: int
    rounds: int

    def passes(self, limit, min_wins=0.8):
        return self.ratio <= limit and self.wins >= min_wins * self.rounds


def paired(times, reference):
    """The caller supplies one pair of arms from the same balanced rounds."""
    if len(times) != len(reference) or len(times) < 2:
        raise ValueError("Unpaired timing samples")
    if any(type(v) not in (float, int) or not isfinite(v) or v <= 0
           for series in (times, reference) for v in series):
        raise ValueError("Invalid timing")
    ratios = [x / y for x, y in zip(times, reference)]
    if not all(isfinite(r) and r > 0 for r in ratios):
        raise ValueError("Invalid timing ratio")
    center = median(ratios)
    return Comparison(median(times), center, median(abs(r-center) for r in ratios),
                      sum(r < 1 for r in ratios), len(ratios))


def research_baseline(stock, repeat, exact_settings):
    """Choose a tuned control for further experiments, never a serving override."""
    if len(stock) < 9:
        return "stock"
    control = paired(repeat, stock)
    # Require the observed gain to clear both systematic drift and typical paired noise.
    margin = max(abs(control.ratio - 1), control.ratio_mad)
    if margin > 0.03 + 1e-12:
        return "stock"
    best, ratio = "stock", 1.0 - margin
    for name in sorted(exact_settings):
        result = paired(exact_settings[name], stock)
        if result.ratio < ratio and result.passes(1.0):
            best, ratio = name, result.ratio
    return best
