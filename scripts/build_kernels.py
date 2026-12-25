#!/usr/bin/env python3
"""
Air.rs Kernel Build Script
Compiles CUDA kernels for RTX 3060 (sm_86) using nvcc & fatbinary,
generates libair_kernels.so for Rust FFI, produces portable compute_80 PTX
bundle in kernels/ptx/, and bundles WGSL shaders for WebGPU fallback.
"""

import shutil
import subprocess
import sys
from pathlib import Path

KERNEL_SRC = Path("kernels/src")
REF_SRC = KERNEL_SRC / "reference"
OUTPUT_DIR = Path("kernels/precompiled")
PTX_DIR = Path("kernels/ptx")


def run(cmd, desc):
    print(f"  [{desc}] {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ERROR ({desc}):\n{result.stderr}")
        sys.exit(1)
    if result.stderr.strip():
        print(f"  WARN ({desc}): {result.stderr.strip()}")
    return result.stdout


def assemble_ptx_bundle(ptx_files, bundle_path):
    """Merge per-kernel compute_80 PTX files into one valid module PTX."""
    header_lines = []
    seen_externs = set()
    body_sections = []

    for idx, ptx_path in enumerate(sorted(ptx_files)):
        text = ptx_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        body = []
        in_header = True
        for line in lines:
            stripped = line.strip()
            if in_header and (
                stripped == ""
                or stripped.startswith("//")
                or stripped.startswith(".version")
                or stripped.startswith(".target")
                or stripped.startswith(".address_size")
            ):
                if idx == 0 and stripped and not stripped.startswith("//"):
                    header_lines.append(line)
                continue
            in_header = False
            if stripped.startswith(".extern "):
                if stripped not in seen_externs:
                    seen_externs.add(stripped)
                    body.append(line)
                continue
            body.append(line)

        body_sections.append(f"// --- {ptx_path.name} ---\n" + "\n".join(body))

    bundle_text = "\n".join(header_lines) + "\n\n" + "\n\n".join(body_sections) + "\n"
    bundle_path.write_text(bundle_text, encoding="utf-8")


def build_cuda_kernels():
    """Compile CUDA kernels for sm_86 (RTX 3060) and portable compute_80 PTX."""
    cuda_files = sorted(KERNEL_SRC.glob("*.cu"))
    ref_files = sorted(REF_SRC.glob("*.cu")) if REF_SRC.exists() else []
    all_cu = cuda_files + ref_files
    if not all_cu:
        print("  No CUDA kernels found.")
        return

    sm86_cubins = []
    c80_ptx_files = []

    for cu in all_cu:
        stem = cu.stem

        # sm_86 PTX & CUBIN
        ptx_86 = OUTPUT_DIR / f"{stem}_sm86.ptx"
        run(
            ["nvcc", "-arch=sm_86", "-ptx", str(cu), "-o", str(ptx_86), "-O3", "--use_fast_math"],
            f"PTX sm_86 {stem}",
        )

        cubin_86 = OUTPUT_DIR / f"{stem}_sm86.cubin"
        run(
            ["nvcc", "-arch=sm_86", "-cubin", str(cu), "-o", str(cubin_86), "-O3", "--use_fast_math"],
            f"CUBIN sm_86 {stem}",
        )
        sm86_cubins.append(cubin_86)

        # Portable compute_80 PTX
        ptx_80 = PTX_DIR / f"{stem}_compute_80.ptx"
        run(
            ["nvcc", "-arch=compute_80", "-ptx", str(cu), "-o", str(ptx_80), "-O3", "--use_fast_math"],
            f"PTX compute_80 {stem}",
        )
        c80_ptx_files.append(ptx_80)
        print(f"  ✓ {stem} compiled (sm_86 + compute_80)")

    # Create FATBIN from all sm_86 CUBINs
    if sm86_cubins:
        fatbin = OUTPUT_DIR / "air_kernels.fatbin"
        cmd = ["fatbinary", "--create", str(fatbin)]
        for c in sm86_cubins:
            cmd.append(f"--image=profile=sm_86,file={c}")
        run(cmd, "FATBIN")
        print(f"  ✓ FATBIN created: {fatbin}")

    # Create libair_kernels.so shared library
    so = OUTPUT_DIR / "libair_kernels.so"
    cmd_so = [
        "nvcc",
        "-arch=sm_86",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        "-o",
        str(so),
        "-O3",
        "--use_fast_math",
    ] + [str(f) for f in all_cu]
    run(cmd_so, "SHARED LIB")
    print(f"  ✓ Shared library created: {so}")

    # Assemble portable compute_80 PTX bundle and validate with ptxas
    bundle_c80 = PTX_DIR / "compute_80.ptx"
    assemble_ptx_bundle(c80_ptx_files, bundle_c80)
    tmp_cubin = PTX_DIR / ".compute_80_validate.cubin"
    try:
        run(["ptxas", "-arch=sm_80", str(bundle_c80), "-o", str(tmp_cubin)], "VALIDATE compute_80.ptx")
    finally:
        if tmp_cubin.exists():
            tmp_cubin.unlink()
    print(f"  ✓ Portable PTX bundle created: {bundle_c80} ({bundle_c80.stat().st_size} bytes)")
    hal_kernels = Path("crates/air-hal/kernels")
    hal_kernels.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bundle_c80, hal_kernels / "compute_80.ptx")


def build_wgsl_kernels():
    """Copy WGSL shaders for WebGPU backend."""
    wgsl_files = sorted(KERNEL_SRC.glob("*.wgsl"))
    for wgsl in wgsl_files:
        dest = OUTPUT_DIR / wgsl.name
        shutil.copy2(wgsl, dest)
        print(f"  ✓ {wgsl.name} copied for wgpu")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PTX_DIR.mkdir(parents=True, exist_ok=True)

    print("Building kernels for Air.rs v2.0.0...")
    print(f"  Source: {KERNEL_SRC.resolve()}")
    print(f"  Output: {OUTPUT_DIR.resolve()}")
    print(f"  PTX:    {PTX_DIR.resolve()}")
    print()

    print("CUDA kernels (sm_86 + compute_80 PTX):")
    build_cuda_kernels()
    print()

    print("WGSL kernels (wgpu fallback):")
    build_wgsl_kernels()
    print()

    print("PTX bundle ready")


if __name__ == "__main__":
    main()
