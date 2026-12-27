#!/usr/bin/env python3
"""Compile and compare the cuDNN, naive, online, coalesced, shuffle, and vectorized softmax kernels with Nsight Compute."""

import csv
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = ROOT / "profiles"
PERCENTAGES = (
    "DRAM Throughput",
    "L1/TEX Cache Throughput",
    "Compute (SM) Throughput",
    "Achieved Occupancy",
)


def cudnn_flags():
    """Use the cuDNN wheel from the repo's .venv if present, otherwise a system-wide install."""
    flags = ["-l:libcudnn.so.9"]  # the wheel has no unversioned libcudnn.so for -lcudnn
    for cudnn in ROOT.parents[3].glob(".venv/lib/python*/site-packages/nvidia/cudnn"):
        lib = cudnn / "lib"
        return [f"-I{cudnn / 'include'}", f"-L{lib}", "-Xlinker", "-rpath", "-Xlinker", lib, *flags]
    return flags


def profile(version, kernel="softmax", libs=()):
    binary = PROFILES / version
    report = binary.with_suffix(".ncu-rep")
    subprocess.run(
        ["nvcc", "-O3", "-lineinfo", "-arch=native", ROOT / f"{version}.cu", *libs, "-o", binary],
        check=True,
    )

    summary = ["--page", "details", "--print-summary", "per-kernel"]
    result = subprocess.run(
        [
            "ncu", "--set", "full",
            "--section", "SpeedOfLight_HierarchicalDoubleRooflineChart",
            "--section", "MemoryWorkloadAnalysis",
            "--section", "Occupancy",
            "--kernel-name", kernel,
            *summary, "--export", report, "--force-overwrite", binary,
        ],
        stdout=subprocess.PIPE, text=True, check=True,
    )
    binary.with_suffix(".txt").write_text(result.stdout)

    # Export the same run in base units so duration is always in nanoseconds.
    path = binary.with_suffix(".csv")
    with path.open("w") as output:
        subprocess.run(
            ["ncu", "--import", report, *summary, "--csv", "--print-units", "base"],
            # Use decimal points and no thousands separators for float().
            env={**os.environ, "LC_ALL": "C"},
            stdout=output, check=True,
        )
    with path.open(newline="") as source:
        metrics = {row["Metric Name"]: row["Average"] for row in csv.DictReader(source)}

    missing = {"Duration", *PERCENTAGES} - metrics.keys()
    if missing:
        raise SystemExit(f"Missing metrics in {path}: {', '.join(sorted(missing))}")
    return metrics


def summarize(title, metrics, baseline=None):
    duration_ms = float(metrics["Duration"]) / 1_000_000
    speedup = f"  ({baseline / duration_ms:.2f}x speedup)" if baseline else ""
    print(f"--- {title} ---")
    print(f"{'Duration':25} {duration_ms:8.3f} ms{speedup}")
    for name in PERCENTAGES:
        print(f"{name:25} {float(metrics[name]):8.1f} %")
    return duration_ms


if __name__ == "__main__":
    PROFILES.mkdir(exist_ok=True)
    try:
        naive = summarize("Naive Softmax (three passes)", profile("1_naive"))
        print()
        summarize("Online Softmax (two passes)", profile("2_online"), naive)
        print()
        summarize("Coalesced Softmax (one block per row)", profile("3_coalesced"), naive)
        print()
        summarize("Shuffle Softmax (warp-level reductions)", profile("4_shfl"), naive)
        print()
        summarize("Vectorized Softmax (float4 loads and stores)", profile("5_vectorized"), naive)
        print()
        # cuDNN names its internal softmax kernel "softmax_fw_kernel_resident".
        cudnn = profile("0_cudnn", kernel="softmax_fw_kernel_resident", libs=cudnn_flags())
        summarize("cuDNN Softmax", cudnn, naive)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stdout or str(error)) from None
