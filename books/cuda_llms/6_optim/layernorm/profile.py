#!/usr/bin/env python3
"""Compile and compare the naive, block-per-row, and warp-per-row layernorm kernels with Nsight Compute."""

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


def profile(version):
    binary = PROFILES / version
    report = binary.with_suffix(".ncu-rep")
    subprocess.run(
        ["nvcc", "-O3", "-lineinfo", "-arch=native", ROOT / f"{version}.cu", "-o", binary],
        check=True,
    )

    summary = ["--page", "details", "--print-summary", "per-kernel"]
    result = subprocess.run(
        [
            "ncu", "--set", "full",
            "--section", "SpeedOfLight_HierarchicalDoubleRooflineChart",
            "--section", "MemoryWorkloadAnalysis",
            "--section", "Occupancy",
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
    kernels = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            name = row["Kernel Name"].split("(")[0]
            kernels.setdefault(name, {})[row["Metric Name"]] = row["Average"]

    if not kernels:
        raise SystemExit(f"No kernels found in {path}")
    for name, metrics in kernels.items():
        missing = {"Duration", *PERCENTAGES} - metrics.keys()
        if missing:
            raise SystemExit(f"Missing metrics for {name} in {path}: {', '.join(sorted(missing))}")
    return kernels


def summarize(title, kernels, baseline=None):
    durations = {name: float(metrics["Duration"]) / 1_000_000 for name, metrics in kernels.items()}
    total_ms = sum(durations.values())
    speedup = f"  ({baseline / total_ms:.2f}x speedup)" if baseline else ""
    print(f"--- {title} ---")
    print(f"{'Total duration':25} {total_ms:8.3f} ms{speedup}")
    for kernel, metrics in kernels.items():
        print(f"[{kernel}]")
        print(f"{'Duration':25} {durations[kernel]:8.3f} ms")
        for name in PERCENTAGES:
            print(f"{name:25} {float(metrics[name]):8.1f} %")
    return total_ms


if __name__ == "__main__":
    PROFILES.mkdir(exist_ok=True)
    try:
        naive = summarize("Naive LayerNorm (one thread per row)", profile("1_naive"))
        print()
        summarize("Block-per-Row LayerNorm (warp-level reductions)", profile("2_blockperrow"), naive)
        print()
        summarize("Warp-per-Row LayerNorm (single kernel)", profile("3_warpperrow"), naive)
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stdout or str(error)) from None
