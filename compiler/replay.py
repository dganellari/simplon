# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Reproduce the initial SM90 compiler matrix using saved inputs and host tools."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from cscs_kernels import Projection, Tools, plan

ROOT = Path(__file__).resolve().parents[1]
CASES = [("vector", "original")] + [
    (scales, layout) for scales in ("manual", "compiler")
    for layout in ("original", "warp", "direct")]


def replay(archive, tools):
    info = json.loads((archive / "uniform.json").read_text())
    if info["tokens"] != 3264 or info["versions"]["triton"] != "3.7.1" or not info["completed"]:
        raise ValueError("Expected the complete 3264-token capture")
    for projection in Projection:
        def read(code, stage):
            key = projection.value + "_" + code
            data = (archive / f"uniform-{key}.{stage}").read_bytes()
            if sha256(data).hexdigest() != info["kernels"][key][stage]:
                raise ValueError("Archive hash mismatch for " + key)
            return data.decode()

        for scales, layout in CASES:
            pipeline = plan(projection, scales, layout)
            source = "T" if scales == "manual" else "V"
            target = "C" if scales == "compiler" else source
            ttir, original, gpu = pipeline.replay(read(source, "ttir"), tools)
            if (tools.mlir(ttir) != tools.mlir(read(target, "ttir"))
                    or original != tools.mlir(read(target, "ttgir"))):
                raise ValueError("Host lowering differs from the native archive")
            pipeline.verify_artifact(dict(ttir=ttir, ttgir=gpu), tools)
            yield projection.value, scales, layout, gpu


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "reviews/tma-scale/4201625")
    parser.add_argument("--tools", type=Path, default=ROOT / "experiments/glm53-uniform-scale/registered/.local")
    args = parser.parse_args()
    tools = Tools(args.tools / "tma-scale-opt", args.tools / "tma-lower")
    print("Host replay only. Columns show TTGIR sites per kernel.")
    print("projection  scales     store      convert_layout  stores")
    for op, scales, layout, gpu in replay(args.archive, tools):
        print(f"{op:11} {scales:10} {layout:10} {gpu.count('ttg.convert_layout '):14} {gpu.count('tt.store '):7}")
