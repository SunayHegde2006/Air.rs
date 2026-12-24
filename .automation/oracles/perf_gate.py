#!/usr/bin/env python3
"""G4 performance regression oracle for Air.rs air-bench JSON reports."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any


def load_kernels(data: Any, source: Path) -> dict[str, dict[str, Any]]:
    if not isinstance(data, dict) or "kernels" not in data:
        raise ValueError(f"{source}: missing top-level 'kernels' field")

    raw = data["kernels"]
    kernels: dict[str, dict[str, Any]] = {}

    if isinstance(raw, list):
        for idx, entry in enumerate(raw):
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                raise ValueError(f"{source}: kernels[{idx}] must be an object with string 'name'")
            name = entry["name"]
            if name in kernels:
                raise ValueError(f"{source}: duplicate kernel '{name}'")
            kernels[name] = entry
    elif isinstance(raw, dict):
        for name, entry in raw.items():
            if not isinstance(name, str) or not isinstance(entry, dict):
                raise ValueError(f"{source}: kernels['{name}'] must be an object")
            kernels[name] = entry
    else:
        raise ValueError(f"{source}: 'kernels' must be a list or object")

    return kernels


def extract_avg_us(entry: dict[str, Any], name: str, source: Path) -> float:
    val = entry.get("avg_us")
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ValueError(f"{source}: kernel '{name}' missing numeric 'avg_us'")
    val_f = float(val)
    if not math.isfinite(val_f) or val_f <= 0.0:
        raise ValueError(f"{source}: kernel '{name}' has invalid avg_us={val_f}")
    return val_f


def compare_reports(
    current_data: dict[str, Any],
    baseline_data: dict[str, Any],
    current_path: Path,
    baseline_path: Path,
    max_regression: float,
    require_calibrated: bool,
) -> int:
    if require_calibrated:
        if baseline_data.get("calibrated") is False:
            print(f"ERROR: baseline {baseline_path} is uncalibrated (calibrated=false)", file=sys.stderr)
            return 2
        if current_data.get("calibrated") is False:
            print(f"ERROR: current {current_path} is uncalibrated (calibrated=false)", file=sys.stderr)
            return 2

    base_kernels = load_kernels(baseline_data, baseline_path)
    curr_kernels = load_kernels(current_data, current_path)

    if not base_kernels:
        print(f"ERROR: baseline {baseline_path} contains zero kernels (fail closed)", file=sys.stderr)
        return 2

    failures: list[str] = []
    print(f"{'Kernel':<42} {'Base(us)':>10} {'Curr(us)':>10} {'Delta':>9} {'Status':>12}")
    print("-" * 87)

    for name, base_entry in base_kernels.items():
        base_us = extract_avg_us(base_entry, name, baseline_path)
        if name not in curr_kernels:
            print(f"{name:<42} {base_us:>10.2f} {'MISSING':>10} {'N/A':>9} {'MISSING':>12}")
            failures.append(f"{name}: missing in current report")
            continue

        curr_us = extract_avg_us(curr_kernels[name], name, current_path)
        regression = (curr_us - base_us) / base_us
        delta_pct = regression * 100.0

        if regression > max_regression:
            status = "REGRESSION"
            failures.append(
                f"{name}: {curr_us:.2f} us vs baseline {base_us:.2f} us "
                f"(+{delta_pct:.2f}% > +{max_regression * 100.0:.2f}%)"
            )
        else:
            status = "PASS"

        print(f"{name:<42} {base_us:>10.2f} {curr_us:>10.2f} {delta_pct:>+8.2f}% {status:>12}")

    print()
    if failures:
        print(f"PERF GATE FAILED ({len(failures)} issue(s), max regression {max_regression * 100.0:.2f}%):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"PERF GATE PASSED ({len(base_kernels)} kernel(s), max regression {max_regression * 100.0:.2f}%)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare air-bench JSON against baseline for perf regressions.")
    parser.add_argument("--current", required=True, type=Path, help="Path to current benchmark JSON")
    parser.add_argument("--baseline", required=True, type=Path, help="Path to baseline JSON")
    parser.add_argument(
        "--max-regression",
        type=float,
        default=0.05,
        help="Maximum allowed relative latency increase (default: 0.05 = 5%%)",
    )
    parser.add_argument(
        "--require-calibrated",
        action="store_true",
        help="Fail if either baseline or current JSON marks calibrated=false",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not math.isfinite(args.max_regression) or args.max_regression < 0.0:
        print(f"ERROR: --max-regression must be finite and >= 0 (got {args.max_regression})", file=sys.stderr)
        return 2

    try:
        current_data = json.loads(args.current.read_text(encoding="utf-8"))
        baseline_data = json.loads(args.baseline.read_text(encoding="utf-8"))
        return compare_reports(
            current_data=current_data,
            baseline_data=baseline_data,
            current_path=args.current,
            baseline_path=args.baseline,
            max_regression=args.max_regression,
            require_calibrated=args.require_calibrated,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
