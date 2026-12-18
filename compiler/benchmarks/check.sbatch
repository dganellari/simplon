#!/bin/bash -l
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
#SBATCH --job-name=moe-module
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
ulimit -c 0
if [[ ${1:-} != --worker ]]; then
    cd "${SLURM_SUBMIT_DIR:?}"
    sha256sum --check SHA256SUMS
    # Keep existing launch environments working during the rename.
    base=${SIMPLON_RESULTS:-${LIMMAT_RESULTS:-${SCRATCH:?Set SIMPLON_RESULTS or SCRATCH}}}
    export SIMPLON_IMAGE=${SIMPLON_IMAGE:-${LIMMAT_IMAGE:-}}
    : "${SIMPLON_IMAGE:?Set SIMPLON_IMAGE to the container image}"
    out=$base/simplon/compiler-check/${SLURM_JOB_ID:?}
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    echo "Run directory: $out"
    python3 - "$base" "$out" "$PWD" <<'PY'
import json, os, sys
from pathlib import Path
base, out, kit = map(Path, sys.argv[1:])
fs = os.statvfs(out)
if fs.f_bavail * fs.f_frsize < 1024**2 or (fs.f_files and fs.f_favail < 20):
    raise SystemExit("Insufficient result storage")
image = os.environ["SIMPLON_IMAGE"]
q = json.dumps
(out/"edf.toml").write_text(f'image = {q(image)}\nwritable = true\nentrypoint = false\n'
    f'mounts = [{q(str(base)+":"+str(base))}]\nworkdir = {q(str(kit))}\n')
PY
    cp SHA256SUMS "$out/"
    exec srun -N1 -n1 --environment "$out/edf.toml" bash "$PWD/check.sbatch" --worker "$out"
fi
out=${2:?}
sha256sum --check "$out/SHA256SUMS"
python3 -B - "$out" <<'PY'
import os, pathlib, subprocess, sys, tempfile
fs = os.statvfs("/tmp")
if fs.f_bavail * fs.f_frsize < 512 * 1024**2 or (fs.f_files and fs.f_favail < 500):
    raise SystemExit("Insufficient temporary storage")
program = pathlib.Path("check.py").resolve()
status = 0
for case in ("manual", "compiler", "warp", "direct"):
    with tempfile.TemporaryDirectory(prefix="moe-compile-", dir="/tmp") as cache:
        rc = subprocess.call([sys.executable, "-Bu", str(program), case], cwd=sys.argv[1],
                             env=dict(os.environ, TRITON_CACHE_DIR=cache))
        if rc:
            print(case, "failed", rc, flush=True)
            status = 1
sys.exit(status)
PY
