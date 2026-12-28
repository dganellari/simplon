# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Select compile options for an exact, previously measured expert decode site."""
from dataclasses import dataclass, replace
import json

from .selection import Workload, paired


@dataclass(frozen=True, order=True)
class Schedule:
    warps: int
    stages: int

    def __post_init__(self):
        if (type(self.warps) is not int or self.warps not in (1, 2, 4, 8)
                or type(self.stages) is not int or self.stages <= 0):
            raise ValueError("Invalid Triton schedule")

    def options(self):
        return dict(num_warps=self.warps, num_stages=self.stages)


@dataclass(frozen=True)
class DecodeSite:
    workload: Workload
    graph_rows: int
    assignment: str
    projections: str

    def __post_init__(self):
        self.workload.key()
        if (type(self.graph_rows) is not int or self.graph_rows < self.workload.tokens
                or self.assignment not in ("direct", "grouped")):
            raise ValueError("Invalid graph or expert assignment")
        launches = json.loads(self.projections)
        if not isinstance(launches, list) or len(launches) != 2:
            raise ValueError("Expected gate/up and down projection signatures")
        for launch in launches:
            if not isinstance(launch, dict) or any(
                type(launch.get(k)) is not int or launch[k] <= 0
                for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K",
                          "num_warps", "num_stages", "blocks")
            ):
                raise ValueError("Incomplete launch signature")
            if launch.get("naive_block_assignment") is not (self.assignment == "direct"):
                raise ValueError("Inconsistent assignment")
        if any(launches[0][k] != launches[1][k] for k in ("num_warps", "num_stages")):
            raise ValueError("Expected a shared schedule")
        self.stock()

    @classmethod
    def from_launches(cls, workload, graph_rows, assignment, launches):
        return cls(workload, graph_rows, assignment,
                   json.dumps(launches, sort_keys=True, allow_nan=False, separators=(",", ":")))

    def stock(self):
        first = json.loads(self.projections)[0]
        return Schedule(first["num_warps"], first["num_stages"])


@dataclass(frozen=True)
class RankSamples:
    rank: int
    stock: tuple[float, ...]
    repeat: tuple[float, ...]
    # The caller supplies only candidates with exact, validated outputs.
    exact: dict[Schedule, tuple[float, ...]]


@dataclass(frozen=True)
class Decision:
    site: DecodeSite
    candidate: Schedule | None
    reason: str
    ratios: tuple[float, ...] = ()

    def compile_options(self, observed: DecodeSite):
        """Return only overrides for an offline compilation. Empty preserves stock."""
        if observed != self.site or self.candidate is None:
            return {}
        return self.candidate.options()


def select(site: DecodeSite, ranks: list[RankSamples]) -> Decision:
    """Choose the smallest worst-rank paired median, or decline specialization."""
    return _select(site, ranks, allow_padding=False)


def _select(site, ranks, *, allow_padding):
    def decline(reason):
        return Decision(site, None, reason)

    w = site.workload
    if (w.phase != "decode" or w.backend != "TritonExperts" or w.graph_mode != "FULL"
            or w.operation != "w13-silu-group-quant-w2-sum" or w.shape.expert_shards != 1):
        return decline("unsupported path")
    if not allow_padding and w.tokens != site.graph_rows:
        return decline("padded graph needs separate validation")
    if (any(type(r.rank) is not int for r in ranks)
            or sorted(r.rank for r in ranks) != list(range(w.shape.tensor_shards))):
        return decline("incomplete rank coverage")
    ranks = sorted(ranks, key=lambda r: r.rank)
    rounds = len(ranks[0].stock)
    # Each surviving schedule and the two controls occupy every timing
    # position twice. Rejecting a schedule shortens the balanced experiment.
    required = max(6, 2 * (2 + max(len(r.exact) for r in ranks)))
    if rounds < required or any(len(r.stock) != rounds for r in ranks):
        return decline("insufficient paired rounds")
    if any(not 0.97 <= paired(r.repeat, r.stock).ratio <= 1.03 for r in ranks):
        return decline("unstable stock repeat")
    common = set.intersection(*(set(r.exact) for r in ranks)) - {site.stock()}
    if not common:
        return decline("no exact candidates across ranks")
    qualified = []
    for candidate in sorted(common):
        per_rank = [paired(r.exact[candidate], r.stock) for r in ranks]
        if all(c.passes(0.95, min_wins=0.8) for c in per_rank):
            ratios = tuple(c.ratio for c in per_rank)
            qualified.append((max(ratios), candidate, ratios))
    if not qualified:
        return decline("no candidate met the time and win thresholds")
    _, best, ratios = min(qualified)
    return Decision(site, best, "offline candidate", ratios)


def capture_options(target: DecodeSite, active_counts: frozenset[int],
                    samples: list[tuple[DecodeSite, list[RankSamples]]]) -> dict[str, int]:
    """Plan a single graph for a closed experiment with known replay sizes.

    The caller must enforce the active counts before replay. Routing is unknown
    at capture, so require independent measured routes for each allowed count.
    A graph has one compiled schedule shared by all of its replays.
    """
    if (target.workload.routing != "unrouted" or target.workload.tokens != target.graph_rows
            or target.graph_rows not in active_counts
            or any(type(n) is not int or not 1 <= n <= target.graph_rows for n in active_counts)):
        return {}
    routes = {n: set() for n in active_counts}
    winners = set()
    for site, ranks in samples:
        work = site.workload
        if (work.tokens not in routes or work.routing == "unrouted"
                or work.routing in routes[work.tokens]
                or replace(site, workload=replace(work, tokens=target.graph_rows,
                                                   routing="unrouted")) != target):
            return {}
        routes[work.tokens].add(work.routing)
        decision = _select(site, ranks, allow_padding=True)
        if decision.candidate is None:
            return {}
        winners.add(decision.candidate)
    if len(winners) != 1 or any(len(group) < 4 for group in routes.values()):
        return {}
    return winners.pop().options()
