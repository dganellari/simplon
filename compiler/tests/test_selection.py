# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
from dataclasses import replace
import json
from math import inf, nan
import unittest

from simplon.selection import ExpertShape, Workload, paired, research_baseline


class Shapes(unittest.TestCase):
    def test_partition_each_half(self):
        model = ExpertShape(2048, 512, 256, 8, 4, 128, 128)
        self.assertTrue(model.layout()["w13_aligned"])
        smaller = replace(model, tensor_shards=8).layout()
        self.assertEqual(smaller["w13"], [128, 2048])
        self.assertEqual(smaller["w2"], [2048, 64])
        self.assertFalse(smaller["w13_aligned"])
        self.assertFalse(smaller["w2_aligned"])

    def test_expert_partition(self):
        sharded = ExpertShape(6144, 2048, 256, 8, 1, 128, 128, expert_shards=8)
        self.assertEqual(sharded.layout()["local_experts"], 32)
        self.assertEqual(sharded.layout()["w13"], [4096, 6144])
        with self.assertRaises(ValueError):
            replace(sharded, expert_shards=3)

    def test_asymmetric(self):
        model = ExpertShape(2560, 640, 512, 10, 4, 32, 128)
        self.assertTrue(model.layout()["w13_aligned"])
        self.assertFalse(model.layout()["w2_aligned"])
        for kwargs in (dict(tensor_shards=3), dict(block_n=0), dict(experts=True), dict(top_k=513)):
            with self.assertRaises(ValueError):
                replace(model, **kwargs)


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        self.key = Workload(
            "example", "rev", ExpertShape(2048, 512, 16, 2, 4, 128, 128),
            "expert-chain", "decode", 8, "uniform", "fp8", "contiguous",
            "backend", "gpu", "arch", "one-device", "graph", "1", "2", "3", "source")

    def test_roundtrip(self):
        restored = Workload.from_json(self.key.key())
        self.assertEqual(restored, self.key)
        self.assertEqual(restored.differences(self.key), [])

    def test_no_defaults_or_unknown_fields(self):
        for name in ("image_digest", "expert_shards", "revision"):
            data = json.loads(self.key.key())
            (data if name in data else data["shape"]).pop(name)
            with self.assertRaises(ValueError):
                Workload.from_json(json.dumps(data))
        for suffix in (',"gpu":"gpu"}', ',"extra":false}'):
            with self.assertRaises(ValueError):
                Workload.from_json(self.key.key()[:-1] + suffix)

    def test_invalid_values(self):
        for field, value in (("tokens", True), ("tokens", 8.0), ("gpu", " "),
                             ("image_digest", 1), ("shape", None)):
            raw = json.loads(self.key.key())
            raw[field] = value
            with self.assertRaises(ValueError):
                Workload.from_json(json.dumps(raw))

    def test_partial_observation(self):
        comparison = self.key.compare_observation({
            "gpu": "gpu", "shape.hidden": 2048, "shape.expert_shards": True,
            "backend": "changed", "image_digest": "known", "phase": None})
        self.assertEqual(comparison["consistent"], ["gpu", "shape.hidden"])
        self.assertEqual(comparison["different"], ["backend", "shape.expert_shards"])
        for name in ("image_digest", "phase", "routing", "shape.top_k"):
            self.assertIn(name, comparison["unknown"])
        with self.assertRaises(ValueError):
            self.key.compare_observation({"shape.hiden": 2048})

    def test_fields(self):
        other = replace(self.key, shape=replace(self.key.shape, tensor_shards=8),
                        backend="new", image_digest="digest", graph_mode="eager")
        self.assertEqual(other.differences(self.key),
                         ["backend", "graph_mode", "image_digest", "shape.tensor_shards"])


class ComparisonTests(unittest.TestCase):
    def test_paired_not_ratio_of_medians(self):
        sample = paired([1, 8, 60], [2, 10, 100])
        self.assertEqual(sample.ratio, 0.6)
        self.assertAlmostEqual(sample.ratio_mad, 0.1)
        self.assertEqual(sample.wins, 3)

    def test_invalid_samples(self):
        for series in ([0, 1], [1], [nan, 1], [1, inf], [True, 1], [-1, 2]):
            with self.assertRaises(ValueError):
                paired(series, [1, 1])

    def test_small_gain_inside_control_spread(self):
        stock = [100]*10
        for repeat in ([102]*10, [98, 102]*5):
            self.assertEqual(research_baseline(stock, repeat, {"near": [99]*10}), "stock")
            self.assertEqual(research_baseline(stock, repeat, {"clear": [96]*10}), "clear")
        self.assertEqual(research_baseline(stock, [90, 110]*5, {"fast": [80]*10}), "stock")

    def test_stable_controls_and_ties(self):
        stock = [10] * 10
        self.assertEqual(research_baseline(stock, stock, {"tie": stock}), "stock")
        settings = {"fast": [8] * 10, "inconsistent": [7] * 7 + [11] * 3}
        self.assertEqual(research_baseline(stock, stock, settings), "fast")
        self.assertEqual(research_baseline(stock, [11] * 10, settings), "stock")
        self.assertEqual(research_baseline(stock[:7], stock[:7], {}), "stock")
