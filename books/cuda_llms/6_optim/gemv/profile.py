#!/usr/bin/env python3
"""Compile and compare the cuBLAS, naive, warp, warp-block and vectorized GEMV kernels with Nsight Compute."""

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


def profile(version, kernel="gemv", libs=()):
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
        naive = summarize("Naive GEMV (uncoalesced)", profile("1_naive"))
        print()
        summarize("Coalesced Warp GEMV", profile("2_coalesced_warp"), naive)
        print()
        summarize("Coalesced Warp-Block GEMV", profile("3_coalesced_warpblock"), naive)
        print()
        summarize("Vectorized GEMV", profile("4_vectorized"), naive)
        print()
        # cuBLAS names its internal gemv kernel "kernel".
        summarize("cuBLAS GEMV", profile("0_cublas", kernel="kernel", libs=["-lcublas"]), naive)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stdout or str(error)) from None
