# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
from dataclasses import replace
import unittest

from simplon.dispatch import DecodeSite, RankSamples, Schedule, capture_options, select
from simplon.selection import ExpertShape, Workload


class TestDispatch(unittest.TestCase):
    def setUp(self):
        self.w = Workload("model", "rev", ExpertShape(2048, 512, 64, 4, 2, 32, 32),
                          "w13-silu-group-quant-w2-sum", "decode", 16, "routes", "fp8",
                          "NK", "TritonExperts", "gpu", "sm90", "tp2", "FULL",
                          "release", "compiler", "torch", "source")
        self.launches = [dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=32,
                              num_warps=4, num_stages=3, naive_block_assignment=False,
                              blocks=n, USE_TMA_B=True) for n in (256, 512)]
        self.site = DecodeSite.from_launches(self.w, 16, "grouped", self.launches)
        self.fast = Schedule(1, 3)
        self.steady = Schedule(2, 4)
        self.ranks = [RankSamples(i, (100,)*10, (101,)*10,
                                 {self.fast: (x,)*10, self.steady: (85,)*10})
                      for i, x in enumerate((60, 94))]

    def test_minimax(self):
        d = select(self.site, self.ranks[::-1])
        self.assertEqual(d.candidate, self.steady)
        self.assertEqual(d.compile_options(self.site), dict(num_warps=2, num_stages=4))
        self.assertEqual(d.ratios, (0.85, 0.85))

    def test_exact_site(self):
        d = select(self.site, self.ranks)
        for name in ("model", "revision", "gpu", "architecture", "topology", "vllm",
                     "triton", "torch", "source_id", "routing", "image_digest", "precision",
                     "graph_mode", "operation", "layout", "backend"):
            other = replace(self.site, workload=replace(self.w, **{name: "changed"}))
            self.assertEqual(d.compile_options(other), {}, name)
        for change in (dict(BLOCK_SIZE_M=64), dict(blocks=8), dict(USE_TMA_B=False),
                       dict(naive_block_assignment=True), dict(num_stages=4)):
            assignment = "direct" if "naive_block_assignment" in change else "grouped"
            other = DecodeSite.from_launches(self.w, 16, assignment,
                                             [dict(x, **change) for x in self.launches])
            self.assertFalse(d.compile_options(other))
        self.assertFalse(d.compile_options(replace(self.site, graph_rows=32)))
        self.assertFalse(d.compile_options(replace(self.site, workload=replace(self.w, tokens=15))))

    def test_rank_evidence(self):
        a, b = self.ranks
        for bad in ([a], [b, b], [a, replace(b, repeat=(104,)*10)],
                    [a, replace(b, stock=(100,)*8)], [a, replace(b, exact={})]):
            self.assertFalse(select(self.site, bad).compile_options(self.site))
        self.assertEqual(select(self.site, [a, replace(b, exact={self.fast: (95,)*10})]).candidate,
                         self.fast)

    def test_need_wins_and_margin(self):
        a, b = self.ranks
        for times in ((96,)*10, (80,)*7+(101,)*3):
            self.assertIsNone(select(self.site, [a, replace(b, exact={self.fast: times})]).candidate)
        with self.assertRaises(ValueError):
            select(self.site, [a, replace(b, exact={self.fast: (float("nan"),)*10})])

    def test_shorter_balanced_survey(self):
        ranks = [RankSamples(i, (100,)*6, (100,)*6, {self.fast: (110,)*6})
                 for i in range(2)]
        result = select(self.site, ranks)
        self.assertIsNone(result.candidate)
        self.assertIn("thresholds", result.reason)

    def test_graph_selection(self):
        target = replace(self.site, workload=replace(self.w, routing="unrouted"))
        def sample(n, i):
            return replace(self.site, workload=replace(self.w, routing=str(i), tokens=n)), self.ranks
        rows = [sample(n, i) for n in (15, 16) for i in range(4)]
        counts = frozenset({15, 16})
        self.assertEqual(capture_options(target, counts, rows), self.steady.options())
        self.assertIsNone(select(*rows[0]).candidate)
        for group in (rows[:-1], rows[1:], rows + [rows[0]], rows + [sample(14, 4)]):
            self.assertEqual(capture_options(target, counts, group), {})
        self.assertEqual(capture_options(target, frozenset({14, 15, 16}), rows), {})
        self.assertEqual(capture_options(self.site, counts, rows), {})
        for changes in (dict(vllm="other"), dict(gpu="other"), dict(phase="prefill")):
            other = replace(target, workload=replace(target.workload, **changes))
            self.assertEqual(capture_options(other, counts, rows), {})
        for bad in ([self.ranks[0]], [replace(r, exact={}) for r in self.ranks],
                    [replace(r, exact={self.fast: (70,)*10}) for r in self.ranks]):
            self.assertEqual(capture_options(target, counts, [(rows[0][0], bad), *rows[1:]]), {})

    def test_unsupported(self):
        for other in (replace(self.site, graph_rows=32),
                      replace(self.site, workload=replace(self.w, phase="prefill"))):
            self.assertIsNone(select(other, self.ranks).candidate)
        with self.assertRaises(ValueError):
            replace(self.site, assignment="direct")
        with self.assertRaises(ValueError):
            replace(self.site, graph_rows=8)
        with self.assertRaises(ValueError):
            Schedule(True, 3)
