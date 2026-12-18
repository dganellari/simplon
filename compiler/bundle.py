# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
"""Make a self-contained Linux ARM64 test directory from pinned local inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from simplon.vllm import KERNEL

HERE = Path(__file__).resolve().parent
ARM64 = "9bd4629a4ed7137eccf6234aedf6678642dab34060b175e74e6c7df481506dd7"


def package(out, optimizer):
    kernel = HERE.parent / "kernels/tma_kernel.py"
    for source, expected in [(optimizer, ARM64), (kernel, KERNEL)]:
        if sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Unrecognized input " + source.name)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty staging directory")
    dest = out / "simplon"
    dest.mkdir()
    for filename in ("__init__.py", "pipeline.py", "moe.py", "vllm.py", "triton_backend.py"):
        shutil.copyfile(HERE / "simplon" / filename, dest / filename)
    shutil.copyfile(kernel, dest / kernel.name)
    shutil.copyfile(optimizer, dest / "tma-scale-opt")
    (dest / "tma-scale-opt").chmod(0o700)
    for filename in ("check.py", "check.sbatch"):
        shutil.copyfile(HERE / "benchmarks" / filename, out / filename)
    subprocess.run(["bash", "-n", out / "check.sbatch"], check=True)
    entries = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            if path.suffix == ".py":
                compile(path.read_bytes(), path.name, "exec")
            entries.append(f"{sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}\n")
    (out / "SHA256SUMS").write_text("".join(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--optimizer", type=Path,
                        default=HERE.parent / "passes/.local/tma-scale-opt-linux-arm64")
    args = parser.parse_args()
    package(args.out, args.optimizer)
