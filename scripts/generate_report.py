#!/usr/bin/env python3
"""Generate an honest Air.rs v2.0.0 profiling report strictly from observed artifacts."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate honest Air.rs benchmark report")
    parser.add_argument("--profile", default="kernel_profile.json", help="Path to air-bench JSON output")
    parser.add_argument("--peaks", default=".automation/peaks.toml", help="Path to peaks.toml")
    args = parser.parse_args()

    profile_path = Path(args.profile)
    if not profile_path.exists():
        print(f"ERROR: {profile_path} not found. Run `cargo run -p air-bench -- --peak-check` first.", file=sys.stderr)
        return 1

    kp = json.loads(profile_path.read_text(encoding="utf-8"))
    gpu = kp.get("gpu", {})

    print("=" * 84)
    print("AIR.RS V2.0.0 VERIFIED HARDWARE PROFILING REPORT (G1 PHYSICS-GATED)")
    print(f"GPU: {gpu.get('name', 'unknown')} (CC {gpu.get('compute_capability', '?')}, {gpu.get('sm_count', '?')} SMs)")
    print(f"Timestamp: {kp.get('timestamp', 'unknown')} | Calibrated: {kp.get('calibrated', False)}")
    print("=" * 84)
    print()

    peaks_path = Path(args.peaks)
    if peaks_path.exists():
        peaks = tomllib.loads(peaks_path.read_text(encoding="utf-8"))
        for gpu_name, sec in peaks.get("gpu", {}).items():
            theo = sec.get("theoretical", {})
            cal = sec.get("calibrated", {})
            print(f"PEAKS ({gpu_name}):")
            print(f"  Theoretical DRAM BW:   {theo.get('dram_gbps', 0):.2f} GB/s")
            print(f"  Theoretical FP16 TC:   {theo.get('fp16_tensor_tflops', 0):.2f} TFLOPS")
            print(f"  Calibrated Memcpy BW:  {cal.get('memcpy_copy_gbps', 0):.2f} GB/s")
            print(f"  Calibrated HMMA FP16:  {cal.get('hmma_fp16_fp32acc_tflops', 0):.2f} TFLOPS")
            print(f"  Calibrated L2 Read BW: {cal.get('l2_read_gbps', 0):.2f} GB/s")
            print()

    print("MEASURED KERNELS (CUDA-event synchronized timings):")
    print(f"{'Kernel':<44} {'Time(us)':>10} {'BW(GB/s)':>10} {'BW Util%':>10} {'TFLOPS':>10}")
    print("-" * 88)
    for k in kp.get("kernels", []):
        print(
            f"  {k['name']:<42} {k['avg_us']:>10.2f} {k['achieved_bandwidth_gbps']:>10.1f} "
            f"{k['bandwidth_utilization_pct']:>9.1f}% {k['achieved_tflops']:>10.3f}"
        )
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
