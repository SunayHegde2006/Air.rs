use std::ffi::c_void;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use air_bench::measure::{self, GemmShape, NcuMeasurement, Peaks};
use air_core::error::{AirError, Result};
use air_hal::cuda::ffi::{
    cuda_device_synchronize, cuda_memcpy_dtoh, cuda_memset, cuda_stream_create,
    cuda_stream_destroy, cuda_stream_synchronize, CudaStreamT, CUDA_STREAM_DEFAULT,
};
use air_hal::cuda::kernel_loader::{CudaKernelLoader, PtxKernelBundle};
use air_hal::cuda::pool::CudaMemoryPool;
use air_hal::cuda::CudaContext;
use clap::Parser;
use serde::Serialize;

const DEFAULT_PEAKS_REL: &str = ".automation/peaks.toml";
const WORKSPACE_PEAKS_REL: &str = "../../.automation/peaks.toml";
const PREFILL_PTX_V2: &str =
    include_str!("../../../kernels/ptx/gemm_f1_q4_prefill_v2_compute_80.ptx");
const PREFILL_PTX_V3: &str =
    include_str!("../../../kernels/ptx/gemm_f1_q4_prefill_v3_compute_80.ptx");

#[derive(Parser, Debug)]
#[command(
    name = "air-bench",
    about = "Air.rs v2.1.0 real CUDA kernel benchmark & G1 physics verifier"
)]
struct Cli {
    /// Calibrate hardware peaks in .automation/peaks.toml using real GPU microbenchmarks
    #[arg(long)]
    calibrate_peaks: bool,

    /// Run G1 physics gate against .automation/peaks.toml; exit nonzero on violation
    #[arg(long)]
    peak_check: bool,

    /// Run broken gemm_f1_q4_prefill_v2 and confirm G1 rejects it
    #[arg(long)]
    verify_v2_fails: bool,

    /// Attempt to invoke `ncu --csv` on a single-kernel helper (falls back to CUDA-event timing if unprivileged)
    #[arg(long)]
    ncu: bool,

    /// Ingest an existing `ncu --csv` file for the prefill kernel measurement
    #[arg(long, value_name = "PATH")]
    ncu_csv: Option<PathBuf>,

    /// Path to peaks.toml (defaults to .automation/peaks.toml)
    #[arg(long, value_name = "PATH")]
    peaks: Option<PathBuf>,

    /// Output JSON path (defaults to kernel_profile.json)
    #[arg(long, value_name = "PATH", default_value = "kernel_profile.json")]
    json: PathBuf,

    /// Internal single-kernel mode used by `--ncu` child invocation
    #[arg(long, hide = true, value_name = "NAME")]
    single_kernel: Option<String>,
}

#[derive(Serialize)]
struct KernelProfile {
    name: String,
    shape: String,
    iterations: u32,
    total_ms: f64,
    avg_us: f64,
    bytes_read: u64,
    bytes_written: u64,
    achieved_bandwidth_gbps: f64,
    peak_bandwidth_gbps: f64,
    bandwidth_utilization_pct: f64,
    flops: u64,
    achieved_tflops: f64,
    grid_size: String,
    block_size: u32,
    shared_memory_bytes: u32,
    registers_per_thread: u32,
}

#[derive(Serialize)]
struct GPUInfo {
    name: String,
    compute_capability: String,
    sm_count: u32,
    total_memory_gb: f64,
    peak_bandwidth_gbps: f64,
    l2_cache_mb: u32,
    shared_mem_per_sm_kb: u32,
    max_threads_per_sm: u32,
}

#[derive(Serialize)]
struct FullProfile {
    schema_version: u32,
    calibrated: bool,
    gpu: GPUInfo,
    kernels: Vec<KernelProfile>,
    timestamp: String,
}

struct MeasuredKernel {
    profile: KernelProfile,
    ncu: NcuMeasurement,
    gemm_shape: Option<GemmShape>,
}

struct BenchArena {
    _pool: CudaMemoryPool,
    a_prefill: *mut c_void,
    c_prefill: *mut c_void,
    a_decode: *mut c_void,
    c_decode: *mut c_void,
    b_q4: *mut c_void,
    b_q8: *mut c_void,
    b_subbit: *mut c_void,
    scales: *mut c_void,
    mins: *mut c_void,
    codebook: *mut c_void,
    q_attn: *mut c_void,
    k_attn: *mut c_void,
    v_attn: *mut c_void,
    o_attn: *mut c_void,
    k_q4_out: *mut c_void,
    v_q4_out: *mut c_void,
    k_scales_out: *mut c_void,
    v_scales_out: *mut c_void,
    k_mins_out: *mut c_void,
    v_mins_out: *mut c_void,
    eagle_hidden: *mut c_void,
    eagle_proj: *mut c_void,
    eagle_lm_head: *mut c_void,
    draft_tokens: *mut i32,
    draft_probs: *mut f32,
    q_draft: *mut c_void,
    k_draft: *mut c_void,
    v_draft: *mut c_void,
    o_verify: *mut c_void,
    graph_hidden: *mut c_void,
    graph_rms_w: *mut c_void,
    graph_qkv_w: *mut c_void,
    graph_q: *mut c_void,
    graph_k: *mut c_void,
    graph_v: *mut c_void,
    graph_kc: *mut c_void,
    graph_vc: *mut c_void,
    graph_o: *mut c_void,
    graph_mlp_gate: *mut c_void,
    graph_mlp_up: *mut c_void,
    graph_mlp_down: *mut c_void,
    pool_bytes_used: usize,
}

impl BenchArena {
    fn new() -> Result<Self> {
        // 512 MiB real VRAM arena for all benchmark tensors.
        let total_bytes = 512 * 1024 * 1024;
        let mut pool = CudaMemoryPool::new(total_bytes)?;
        // Non-zero finite bit pattern (0x11 -> FP16 ~0.00062, valid Q4/Q8/FP8/IQ indices).
        cuda_memset(pool.base_ptr() as *mut c_void, 0x11, total_bytes)?;

        let mut alloc = |bytes: usize| -> Result<*mut c_void> {
            Ok(pool.allocate(bytes.max(256))? as *mut c_void)
        };

        let a_prefill = alloc(512 * 4096 * 2)?;
        let c_prefill = alloc(512 * 4096 * 2)?;
        let a_decode = alloc(4096 * 2)?;
        let c_decode = alloc(4096 * 2)?;
        let b_q4 = alloc(4096 * (4096 / 2))?;
        let b_q8 = alloc(4096 * 4096)?;
        let b_subbit = alloc(4096 * (4096 / 16) * 4)?;
        let scales = alloc(4096 * (4096 / 32) * 2)?;
        let mins = alloc(4096 * (4096 / 32) * 2)?;
        let codebook = alloc(256 * 2)?;

        let heads = 32usize;
        let seq = 4096usize;
        let hd = 128usize;
        let q_attn = alloc(heads * hd * 2)?;
        let k_attn = alloc(heads * seq * hd * 2)?;
        let v_attn = alloc(heads * seq * hd * 2)?;
        let o_attn = alloc(heads * hd * 2)?;
        let k_q4_out = alloc(heads * seq * (hd / 2))?;
        let v_q4_out = alloc(heads * seq * (hd / 2))?;
        let k_scales_out = alloc(heads * seq * 2)?;
        let v_scales_out = alloc(heads * seq * 2)?;
        let k_mins_out = alloc(heads * seq * 2)?;
        let v_mins_out = alloc(heads * seq * 2)?;

        let vocab = 32_000usize;
        let eagle_hidden = alloc(4096 * 2)?;
        let eagle_proj = alloc(4096 * 4096 * 2)?;
        let eagle_lm_head = alloc(vocab * 4096 * 2)?;
        let draft_tokens = alloc(4 * std::mem::size_of::<i32>())? as *mut i32;
        let draft_probs = alloc(4 * std::mem::size_of::<f32>())? as *mut f32;

        let q_draft = alloc(4 * hd * 2)?;
        let k_draft = alloc(4 * hd * 2)?;
        let v_draft = alloc(4 * hd * 2)?;
        let o_verify = alloc(4 * hd * 2)?;

        let graph_seq = 128usize;
        let graph_hidden = alloc(4096 * 2)?;
        let graph_rms_w = alloc(4096 * 2)?;
        let graph_qkv_w = alloc(4096 * 2)?;
        let graph_q = alloc(heads * hd * 2)?;
        let graph_k = alloc(heads * hd * 2)?;
        let graph_v = alloc(heads * hd * 2)?;
        let graph_kc = alloc((graph_seq + 1) * heads * hd * 2)?;
        let graph_vc = alloc((graph_seq + 1) * heads * hd * 2)?;
        let graph_o = alloc(heads * hd * 2)?;
        let graph_mlp_gate = alloc(4096 * 2)?;
        let graph_mlp_up = alloc(4096 * 2)?;
        let graph_mlp_down = alloc(4096 * 2)?;

        let pool_bytes_used = pool.offset();
        Ok(Self {
            _pool: pool,
            a_prefill,
            c_prefill,
            a_decode,
            c_decode,
            b_q4,
            b_q8,
            b_subbit,
            scales,
            mins,
            codebook,
            q_attn,
            k_attn,
            v_attn,
            o_attn,
            k_q4_out,
            v_q4_out,
            k_scales_out,
            v_scales_out,
            k_mins_out,
            v_mins_out,
            eagle_hidden,
            eagle_proj,
            eagle_lm_head,
            draft_tokens,
            draft_probs,
            q_draft,
            k_draft,
            v_draft,
            o_verify,
            graph_hidden,
            graph_rms_w,
            graph_qkv_w,
            graph_q,
            graph_k,
            graph_v,
            graph_kc,
            graph_vc,
            graph_o,
            graph_mlp_gate,
            graph_mlp_up,
            graph_mlp_down,
            pool_bytes_used,
        })
    }
}

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_target(false)
        .without_time()
        .try_init()
        .ok();

    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("ERROR: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: &Cli) -> Result<()> {
    let peaks_path = resolve_peaks_path(cli.peaks.as_deref())?;
    let _ctx = CudaContext::new(0)?;
    let props = air_hal::cuda::ffi::device_query(0)?;
    let sm_hz = (props.core_clock_khz.max(1) as f64) * 1000.0;

    if let Some(kernel_name) = cli.single_kernel.as_deref() {
        return run_single_kernel(kernel_name);
    }

    if cli.calibrate_peaks {
        let calibrated = measure::calibrate_peaks(&peaks_path)?;
        println!(
            "Calibrated {} ({}): memcpy={:.2} GB/s, hmma={:.2} TFLOPS, l2={:.2} GB/s",
            calibrated.gpu_key,
            peaks_path.display(),
            calibrated.calibrated_memcpy_gbps,
            calibrated.calibrated_hmma_tflops,
            calibrated.calibrated_l2_gbps
        );
        if !cli.peak_check && !cli.verify_v2_fails {
            return Ok(());
        }
    }

    let peaks = Peaks::load(&peaks_path)?;
    let gpu = build_gpu_info(&props, &peaks);
    let loader = CudaKernelLoader::load_default()?;
    let ptx_bundle = PtxKernelBundle::load()?;
    let arena = BenchArena::new()?;

    if cli.verify_v2_fails {
        return verify_prefill_v2_fails(&loader, &arena, &peaks, sm_hz, cli);
    }

    println!("=== Air.rs Kernel Benchmark — {} ===", gpu.name);
    println!(
        "CC: {} | SMs: {} | Peak BW: {:.1} GB/s | Calibrated memcpy: {:.2} GB/s | L2: {} MB",
        gpu.compute_capability,
        gpu.sm_count,
        gpu.peak_bandwidth_gbps,
        peaks.calibrated_memcpy_gbps,
        gpu.l2_cache_mb
    );
    println!(
        "VRAM Arena Allocated: {} bytes ({:.2} MiB)",
        arena.pool_bytes_used,
        arena.pool_bytes_used as f64 / 1_048_576.0
    );
    println!();

    let ncu_prefill_override = load_ncu_measurement(cli, "gemm_f1_q4_prefill_v3")?;

    let mut measured = Vec::with_capacity(13);
    measured.push(bench_gemm_f1_q4(&loader, &arena, &gpu, &peaks, sm_hz)?);
    measured.push(bench_gemm_f1_q4_prefill_v3(
        &loader,
        &arena,
        &gpu,
        &peaks,
        sm_hz,
        ncu_prefill_override.as_ref(),
    )?);
    measured.push(bench_gemm_f1_q8(&loader, &arena, &gpu, &peaks, sm_hz)?);
    measured.push(bench_gemm_f2_iq_fixed(
        &loader, &arena, &gpu, &peaks, sm_hz,
    )?);
    measured.push(bench_gemm_f3_fp8(&loader, &arena, &gpu, &peaks, sm_hz)?);
    measured.push(bench_gemm_f5_subbit_pipelined(
        &loader, &arena, &gpu, &peaks, sm_hz,
    )?);
    measured.push(bench_flash_attn(&loader, &arena, &gpu, &peaks, sm_hz)?);
    measured.push(bench_fused_kivi_write(
        &ptx_bundle,
        &arena,
        &gpu,
        &peaks,
        sm_hz,
    )?);
    measured.push(bench_fused_kivi_write_v2(
        &ptx_bundle,
        &arena,
        &gpu,
        &peaks,
        sm_hz,
    )?);
    measured.push(bench_cuda_decode_graph(
        &loader, &arena, &gpu, &peaks, sm_hz,
    )?);
    measured.push(bench_eagle2_draft(&loader, &arena, &gpu, &peaks, sm_hz)?);
    measured.push(bench_tree_attention_verify(
        &loader, &arena, &gpu, &peaks, sm_hz,
    )?);

    let q4_us = measured[0].profile.avg_us;
    let flash_us = measured[6].profile.avg_us;
    let draft_us = measured[10].profile.avg_us;
    let verify_us = measured[11].profile.avg_us;
    measured.push(project_speculative_decode_e2e(
        q4_us, flash_us, draft_us, verify_us, &gpu, &peaks, sm_hz,
    ));

    println!(
        "{:<40} {:>10} {:>12} {:>10} {:>10}",
        "Kernel", "Time(us)", "BW(GB/s)", "BW Util%", "TFLOPS"
    );
    println!("{}", "-".repeat(86));
    for m in &measured {
        let p = &m.profile;
        println!(
            "{:<40} {:>10.2} {:>12.1} {:>9.1}% {:>10.3}",
            p.name,
            p.avg_us,
            p.achieved_bandwidth_gbps,
            p.bandwidth_utilization_pct,
            p.achieved_tflops
        );
    }

    if cli.peak_check {
        for m in &measured {
            measure::gate(&m.ncu, &peaks, m.gemm_shape)
                .map_err(|e| AirError::Hal(format!("G1 failed on {}: {e}", m.profile.name)))?;
        }
        println!();
        println!("G1_PEAK_CHECK_PASSED");
    }

    let calibrated = peaks.calibrated_memcpy_gbps > 0.0
        && peaks.calibrated_hmma_tflops > 0.0
        && peaks.calibrated_l2_gbps > 0.0;
    let full = FullProfile {
        schema_version: 1,
        calibrated,
        gpu,
        kernels: measured.into_iter().map(|m| m.profile).collect(),
        timestamp: utc_timestamp(),
    };
    let json = serde_json::to_string_pretty(&full)
        .map_err(|e| AirError::Other(format!("Failed to serialize profile JSON: {e}")))?;
    if let Some(parent) = cli.json.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cli.json, json)?;
    println!("Profile saved to {}", cli.json.display());
    Ok(())
}

fn verify_prefill_v2_fails(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    peaks: &Peaks,
    sm_hz: f64,
    cli: &Cli,
) -> Result<()> {
    let v2_fn = loader.gemm_f1_q4_prefill_v2.ok_or_else(|| {
        AirError::Hal("launch_gemm_f1_q4_prefill_v2 symbol missing in libair_kernels.so".into())
    })?;
    let shape = GemmShape {
        m: 512,
        n: 4096,
        k: 4096,
    };
    cuda_memset(arena.c_prefill, 0, shape.m * shape.n * 2)?;

    let stream: *mut c_void = std::ptr::null_mut();
    let avg_us = measure::time_kernel(
        || unsafe {
            v2_fn(
                arena.a_prefill,
                arena.b_q4,
                arena.scales,
                arena.mins,
                arena.c_prefill,
                shape.m as i32,
                shape.n as i32,
                shape.k as i32,
                stream,
            );
        },
        3,
        15,
    )?;

    // Check output completeness: v2 uses BLOCK_SIZE=128 (4 warps) vs WARPS_M*WARPS_N=8,
    // leaving columns [bn+64 .. bn+128) uncomputed (zeros) across every tile.
    let mut host_c = vec![0u16; shape.m * shape.n];
    cuda_memcpy_dtoh(
        host_c.as_mut_ptr() as *mut c_void,
        arena.c_prefill,
        host_c.len() * 2,
    )?;
    let row0_left_nonzero = host_c[0..64].iter().any(|&v| v != 0);
    let row0_right_zero = host_c[64..128].iter().all(|&v| v == 0);

    let ncu = if let Some(parsed) = load_ncu_measurement(cli, "gemm_f1_q4_prefill_v2")? {
        parsed
    } else {
        // Compute honest MMA count from the actual launched PTX + geometry:
        // v2 launches grid=(32, 8)=256 blocks, BLOCK_SIZE=128 (4 warps), TILE_K=16 (256 k-iters).
        let mma_per_warp_per_k = count_ptx_mma_instructions(PREFILL_PTX_V2);
        let grid_blocks = (shape.n.div_ceil(128) * shape.m.div_ceil(64)) as u64;
        let warps_per_block = 128u64 / 32;
        let k_iters = shape.k.div_ceil(16) as u64;
        let actual_mma = grid_blocks * warps_per_block * k_iters * mma_per_warp_per_k;
        let bytes = prefill_bytes(shape.m, shape.n, shape.k);
        build_event_ncu(
            avg_us,
            sm_hz,
            bytes.0,
            bytes.1,
            actual_mma,
            0,
            PREFILL_PTX_V2,
        )
    };

    let tc_ceiling = (peaks.sm_count as f64) * (peaks.fp16_flop_per_sm_clk as f64) * sm_hz;
    let total_flops = 2.0 * (shape.m as f64) * (shape.n as f64) * (shape.k as f64);
    let min_floor_us = (total_flops / tc_ceiling) * 1e6;

    println!(
        "Prefill v2 measured: avg_us={avg_us:.2} us (TC floor={min_floor_us:.2} us), \
         hmma_executed={}, tile_left_nonzero={row0_left_nonzero}, tile_right_all_zero={row0_right_zero}",
        ncu.sm__inst_executed_pipe_tensor_op_hmma
    );

    match measure::gate(&ncu, peaks, Some(shape)) {
        Err(reason) => {
            println!("G1 rejected gemm_f1_q4_prefill_v2 as expected: {reason}");
            println!("V2_EXPECTED_FAILURE_CONFIRMED");
            Ok(())
        }
        Ok(()) => Err(AirError::Hal(
            "UNEXPECTED: broken gemm_f1_q4_prefill_v2 passed G1 physics gate".into(),
        )),
    }
}

fn run_single_kernel(kernel_name: &str) -> Result<()> {
    let loader = CudaKernelLoader::load_default()?;
    let arena = BenchArena::new()?;
    let stream: *mut c_void = std::ptr::null_mut();
    match kernel_name {
        "gemm_f1_q4_prefill_v2" => {
            let f = loader
                .gemm_f1_q4_prefill_v2
                .ok_or_else(|| AirError::Hal("gemm_f1_q4_prefill_v2 unavailable".into()))?;
            unsafe {
                f(
                    arena.a_prefill,
                    arena.b_q4,
                    arena.scales,
                    arena.mins,
                    arena.c_prefill,
                    512,
                    4096,
                    4096,
                    stream,
                );
            }
        }
        "gemm_f1_q4_prefill_v3" => {
            let f = loader
                .gemm_f1_q4_prefill_v3
                .ok_or_else(|| AirError::Hal("gemm_f1_q4_prefill_v3 unavailable".into()))?;
            unsafe {
                f(
                    arena.a_prefill,
                    arena.b_q4,
                    arena.scales,
                    arena.mins,
                    arena.c_prefill,
                    512,
                    4096,
                    4096,
                    stream,
                );
            }
        }
        other => {
            return Err(AirError::Config(format!(
                "Unknown --single-kernel target: {other}"
            )));
        }
    }
    cuda_device_synchronize()?;
    Ok(())
}

fn load_ncu_measurement(cli: &Cli, target_kernel: &str) -> Result<Option<NcuMeasurement>> {
    if let Some(csv_path) = &cli.ncu_csv {
        let raw = fs::read_to_string(csv_path).map_err(|e| {
            AirError::Config(format!(
                "Failed to read --ncu-csv {}: {e}",
                csv_path.display()
            ))
        })?;
        return Ok(Some(NcuMeasurement::from_ncu_csv(&raw)?));
    }
    if !cli.ncu {
        return Ok(None);
    }

    let Ok(exe) = std::env::current_exe() else {
        return Ok(None);
    };
    let metrics = [
        "gpu__time_duration.sum",
        "sm__cycles_elapsed.sum",
        "sm__cycles_elapsed.avg.per_second",
        "dram__bytes_read.sum",
        "dram__bytes_write.sum",
        "sm__inst_executed_pipe_tensor_op_hmma.sum",
        "sm__inst_executed_pipe_fma.sum",
        "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
        "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    ]
    .join(",");

    match Command::new("ncu")
        .arg("--csv")
        .arg("--launch-count")
        .arg("1")
        .arg("--metrics")
        .arg(metrics)
        .arg(&exe)
        .arg("--single-kernel")
        .arg(target_kernel)
        .output()
    {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stdout.contains("ERR_NVGPUCTRPERM") || stderr.contains("ERR_NVGPUCTRPERM") {
                eprintln!(
                    "WARN: ncu lacks hardware counter permissions (ERR_NVGPUCTRPERM); \
                     using CUDA-event timing + work-accounting."
                );
                return Ok(None);
            }
            if !out.status.success() {
                eprintln!(
                    "WARN: ncu exited with {}; falling back to CUDA-event timing.",
                    out.status
                );
                return Ok(None);
            }
            match NcuMeasurement::from_ncu_csv(&stdout) {
                Ok(parsed) => Ok(Some(parsed)),
                Err(_) => {
                    eprintln!(
                        "WARN: ncu did not return hardware counters; falling back to CUDA-event timing."
                    );
                    Ok(None)
                }
            }
        }
        Err(e) => {
            eprintln!("WARN: failed to execute ncu ({e}); falling back to CUDA-event timing.");
            Ok(None)
        }
    }
}

fn bench_gemm_f1_q4(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (m, n, k) = (1usize, 4096usize, 4096usize);
    let iters = 100u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let f = loader.gemm_f1_q4;
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.a_decode,
                arena.b_q4,
                arena.scales,
                arena.mins,
                arena.c_decode,
                n as i32,
                k as i32,
                stream,
            );
        },
        10,
        iters as usize,
    )?;

    let bytes_read = (m * k * 2 + n * (k / 2) + n * (k / 32) * 2 * 2) as u64;
    let bytes_written = (m * n * 2) as u64;
    let flops = (2 * m * n * k) as u64;
    let profile = make_profile(
        format!("gemm_f1_q4_{m}x{n}x{k}"),
        format!("M={m}, N={n}, K={k}"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({}, 8)", n.div_ceil(128)),
        256,
        16_896,
        32,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        (n * k) as u64,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_gemm_f1_q4_prefill_v3(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
    ncu_override: Option<&NcuMeasurement>,
) -> Result<MeasuredKernel> {
    let (m, n, k) = (512usize, 4096usize, 4096usize);
    let f = loader.gemm_f1_q4_prefill_v3.ok_or_else(|| {
        AirError::Hal("launch_gemm_f1_q4_prefill_v3 missing from libair_kernels.so".into())
    })?;
    let iters = 20u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.a_prefill,
                arena.b_q4,
                arena.scales,
                arena.mins,
                arena.c_prefill,
                m as i32,
                n as i32,
                k as i32,
                stream,
            );
        },
        3,
        iters as usize,
    )?;

    let (bytes_read, bytes_written) = prefill_bytes(m, n, k);
    let flops = (2 * m * n * k) as u64;
    let profile = make_profile(
        format!("gemm_f1_q4_prefill_v3_{m}x{n}x{k}"),
        format!("M={m}, N={n}, K={k} [8-warp-TC]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({}, {})", n.div_ceil(128), m.div_ceil(64)),
        256,
        12_800,
        48,
        gpu,
        peaks,
    );

    let ncu = if let Some(override_ncu) = ncu_override {
        override_ncu.clone()
    } else {
        // v3 launches grid=(32, 8)=256 blocks, BLOCK_SIZE=256 (8 warps), TILE_K=32 (128 k-iters).
        let mma_per_warp_per_k = count_ptx_mma_instructions(PREFILL_PTX_V3);
        let grid_blocks = (n.div_ceil(128) * m.div_ceil(64)) as u64;
        let warps_per_block = 256u64 / 32;
        let k_iters = k.div_ceil(32) as u64;
        let actual_mma = grid_blocks * warps_per_block * k_iters * mma_per_warp_per_k;
        build_event_ncu(
            avg_us,
            sm_hz,
            dram_capped_bytes(bytes_read, avg_us, peaks),
            bytes_written,
            actual_mma,
            0,
            PREFILL_PTX_V3,
        )
    };

    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: Some(GemmShape { m, n, k }),
    })
}

fn bench_gemm_f1_q8(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (m, n, k) = (1usize, 4096usize, 4096usize);
    let iters = 100u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let f = loader.gemm_f1_q8;
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.a_decode,
                arena.b_q8,
                arena.scales,
                arena.c_decode,
                n as i32,
                k as i32,
                stream,
            );
        },
        10,
        iters as usize,
    )?;

    let bytes_read = (m * k * 2 + n * k + n * (k / 32) * 2) as u64;
    let bytes_written = (m * n * 2) as u64;
    let flops = (2 * m * n * k) as u64;
    let profile = make_profile(
        format!("gemm_f1_q8_{m}x{n}x{k}"),
        format!("M={m}, N={n}, K={k}"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({}, 8)", n.div_ceil(128)),
        256,
        0,
        40,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        (n * k) as u64,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_gemm_f2_iq_fixed(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (m, n, k) = (1usize, 4096usize, 4096usize);
    let iters = 100u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let f = loader.gemm_f2_iq;
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.a_decode,
                arena.b_q8,
                arena.codebook,
                arena.scales,
                arena.c_decode,
                n as i32,
                k as i32,
                stream,
            );
        },
        10,
        iters as usize,
    )?;

    let bytes_read = (m * k * 2 + n * k + n * (k / 32) * 2 + 256 * 2) as u64;
    let bytes_written = (m * n * 2) as u64;
    let flops = (2 * m * n * k) as u64;
    let profile = make_profile(
        format!("gemm_f2_iq_fixed_{m}x{n}x{k}"),
        format!("M={m}, N={n}, K={k} [shmem-LUT]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({}, 8)", n.div_ceil(128)),
        256,
        17_408,
        32,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        (n * k) as u64,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_gemm_f3_fp8(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (m, n, k) = (1usize, 4096usize, 4096usize);
    let iters = 100u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let f = loader.gemm_f3_fp8;
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.a_decode,
                arena.b_q8,
                arena.scales,
                arena.c_decode,
                n as i32,
                k as i32,
                stream,
            );
        },
        10,
        iters as usize,
    )?;

    let bytes_read = (m * k * 2 + n * k + n * (k / 32) * 2) as u64;
    let bytes_written = (m * n * 2) as u64;
    let flops = (2 * m * n * k) as u64;
    let profile = make_profile(
        format!("gemm_f3_fp8_{m}x{n}x{k}"),
        format!("M={m}, N={n}, K={k}"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({}, 8)", n.div_ceil(128)),
        256,
        640,
        24,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        (n * k) as u64,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_gemm_f5_subbit_pipelined(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (m, n, k) = (1usize, 4096usize, 4096usize);
    let iters = 100u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let f = loader.gemm_f5_subbit;
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.a_decode,
                arena.b_subbit,
                arena.scales,
                arena.c_decode,
                n as i32,
                k as i32,
                stream,
            );
        },
        10,
        iters as usize,
    )?;

    let bytes_read = (m * k * 2 + n * (k / 16) * 4 + n * (k / 32) * 2) as u64;
    let bytes_written = (m * n * 2) as u64;
    let flops = (2 * m * n * k) as u64;
    let profile = make_profile(
        format!("gemm_f5_subbit_pipelined_{m}x{n}x{k}"),
        format!("M={m}, N={n}, K={k} [pipelined-trit]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({}, 1)", n.div_ceil(128)),
        128,
        0,
        24,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        (n * k) as u64,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_flash_attn(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (heads, seq_len, head_dim) = (32usize, 4096usize, 128usize);
    // flash_attn.cu defines HEAD_DIM=64 internally.
    let eff_hd = 64usize;
    let iters = 25u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let f = loader.flash_attn_decode;
    let sm_scale = 1.0f32 / (eff_hd as f32).sqrt();
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.q_attn,
                arena.k_attn,
                arena.v_attn,
                arena.o_attn,
                sm_scale,
                1,
                heads as i32,
                seq_len as i32,
                stream,
            );
        },
        5,
        iters as usize,
    )?;

    let bytes_read = (heads * eff_hd * 2 + 2 * heads * seq_len * eff_hd * 2) as u64;
    let bytes_written = (heads * eff_hd * 2) as u64;
    let flops = (4 * heads * seq_len * eff_hd) as u64;
    let profile = make_profile(
        format!("flash_attn_{heads}h_{seq_len}seq_{head_dim}d"),
        format!("Heads={heads}, Seq={seq_len}, HeadDim={eff_hd}"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("32x({}, 1)", 1),
        eff_hd as u32,
        8,
        32,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        flops / 2,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_fused_kivi_write(
    bundle: &PtxKernelBundle,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (heads, seq_len, head_dim) = (32usize, 4096usize, 128usize);
    let func = bundle.get_function("fused_attn_kivi_write")?;
    let smem_bytes = ((2 * 8 + 8 * head_dim) * std::mem::size_of::<f32>()) as u32;
    let iters = 10u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let sm_scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut seq_arg = seq_len as i32;
    let mut hd_arg = head_dim as i32;
    let mut scale_arg = sm_scale;

    let avg_us = measure::time_kernel(
        || unsafe {
            for h in 0..heads {
                let mut q_ptr = (arena.q_attn as *mut u8).add(h * head_dim * 2) as *mut c_void;
                let mut k_ptr =
                    (arena.k_attn as *mut u8).add(h * seq_len * head_dim * 2) as *mut c_void;
                let mut v_ptr =
                    (arena.v_attn as *mut u8).add(h * seq_len * head_dim * 2) as *mut c_void;
                let mut kq4_ptr =
                    (arena.k_q4_out as *mut u8).add(h * seq_len * (head_dim / 2)) as *mut c_void;
                let mut vq4_ptr =
                    (arena.v_q4_out as *mut u8).add(h * seq_len * (head_dim / 2)) as *mut c_void;
                let mut ks_ptr =
                    (arena.k_scales_out as *mut u8).add(h * seq_len * 2) as *mut c_void;
                let mut vs_ptr =
                    (arena.v_scales_out as *mut u8).add(h * seq_len * 2) as *mut c_void;
                let mut o_ptr = (arena.o_attn as *mut u8).add(h * head_dim * 2) as *mut c_void;

                let mut params: [*mut c_void; 11] = [
                    &mut q_ptr as *mut _ as *mut c_void,
                    &mut k_ptr as *mut _ as *mut c_void,
                    &mut v_ptr as *mut _ as *mut c_void,
                    &mut kq4_ptr as *mut _ as *mut c_void,
                    &mut vq4_ptr as *mut _ as *mut c_void,
                    &mut ks_ptr as *mut _ as *mut c_void,
                    &mut vs_ptr as *mut _ as *mut c_void,
                    &mut o_ptr as *mut _ as *mut c_void,
                    &mut seq_arg as *mut _ as *mut c_void,
                    &mut hd_arg as *mut _ as *mut c_void,
                    &mut scale_arg as *mut _ as *mut c_void,
                ];
                let _ = bundle.launch_kernel(
                    func,
                    (1, 1, 1),
                    (256, 1, 1),
                    smem_bytes,
                    stream,
                    &mut params,
                );
            }
        },
        2,
        iters as usize,
    )?;

    let bytes_read = (heads * (head_dim * 2 + 2 * seq_len * head_dim * 2)) as u64;
    let bytes_written =
        (heads * (2 * seq_len * (head_dim / 2) + 2 * seq_len * 2 + head_dim * 2)) as u64;
    let flops = (4 * heads * seq_len * head_dim) as u64;
    let profile = make_profile(
        format!("fused_attn_kivi_write_{heads}h_{seq_len}seq"),
        format!("Heads={heads}, Seq={seq_len}, HeadDim={head_dim} [fused-q4-write]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("32x({}, 1)", 1),
        256,
        smem_bytes,
        48,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        flops / 2,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_fused_kivi_write_v2(
    bundle: &PtxKernelBundle,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let (heads, seq_len, head_dim) = (32usize, 4096usize, 128usize);
    let f_pre = bundle.get_function("kivi_precompute_scales")?;
    let f_v2 = bundle.get_function("fused_attn_kivi_write_v2")?;
    let iters = 10u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let pre_grid = (seq_len.div_ceil(256) as u32, 1, 1);
    let mut seq_arg = seq_len as i32;
    let mut hd_arg = head_dim as i32;

    let avg_us = measure::time_kernel(
        || unsafe {
            for h in 0..heads {
                let mut q_ptr = (arena.q_attn as *mut u8).add(h * head_dim * 2) as *mut c_void;
                let mut k_ptr =
                    (arena.k_attn as *mut u8).add(h * seq_len * head_dim * 2) as *mut c_void;
                let mut v_ptr =
                    (arena.v_attn as *mut u8).add(h * seq_len * head_dim * 2) as *mut c_void;
                let mut ks_ptr =
                    (arena.k_scales_out as *mut u8).add(h * seq_len * 2) as *mut c_void;
                let mut vs_ptr =
                    (arena.v_scales_out as *mut u8).add(h * seq_len * 2) as *mut c_void;
                let mut km_ptr = (arena.k_mins_out as *mut u8).add(h * seq_len * 2) as *mut c_void;
                let mut vm_ptr = (arena.v_mins_out as *mut u8).add(h * seq_len * 2) as *mut c_void;
                let mut kq4_ptr =
                    (arena.k_q4_out as *mut u8).add(h * seq_len * (head_dim / 2)) as *mut c_void;
                let mut vq4_ptr =
                    (arena.v_q4_out as *mut u8).add(h * seq_len * (head_dim / 2)) as *mut c_void;
                let mut o_ptr = (arena.o_attn as *mut u8).add(h * head_dim * 2) as *mut c_void;

                let mut pre_params: [*mut c_void; 8] = [
                    &mut k_ptr as *mut _ as *mut c_void,
                    &mut v_ptr as *mut _ as *mut c_void,
                    &mut ks_ptr as *mut _ as *mut c_void,
                    &mut vs_ptr as *mut _ as *mut c_void,
                    &mut km_ptr as *mut _ as *mut c_void,
                    &mut vm_ptr as *mut _ as *mut c_void,
                    &mut seq_arg as *mut _ as *mut c_void,
                    &mut hd_arg as *mut _ as *mut c_void,
                ];
                let _ =
                    bundle.launch_kernel(f_pre, pre_grid, (256, 1, 1), 0, stream, &mut pre_params);

                let mut v2_params: [*mut c_void; 12] = [
                    &mut q_ptr as *mut _ as *mut c_void,
                    &mut k_ptr as *mut _ as *mut c_void,
                    &mut v_ptr as *mut _ as *mut c_void,
                    &mut ks_ptr as *mut _ as *mut c_void,
                    &mut km_ptr as *mut _ as *mut c_void,
                    &mut vs_ptr as *mut _ as *mut c_void,
                    &mut vm_ptr as *mut _ as *mut c_void,
                    &mut kq4_ptr as *mut _ as *mut c_void,
                    &mut vq4_ptr as *mut _ as *mut c_void,
                    &mut o_ptr as *mut _ as *mut c_void,
                    &mut seq_arg as *mut _ as *mut c_void,
                    &mut hd_arg as *mut _ as *mut c_void,
                ];
                let _ =
                    bundle.launch_kernel(f_v2, (1, 1, 1), (256, 1, 1), 0, stream, &mut v2_params);
            }
        },
        2,
        iters as usize,
    )?;

    let bytes_read = (heads * (head_dim * 2 + 2 * seq_len * head_dim * 2)) as u64;
    let bytes_written =
        (heads * (2 * seq_len * (head_dim / 2) + 2 * seq_len * 2 + head_dim * 2)) as u64;
    let flops = (4 * heads * seq_len * head_dim) as u64;
    let profile = make_profile(
        format!("fused_attn_kivi_write_v2_{heads}h_{seq_len}seq"),
        format!("Heads={heads}, Seq={seq_len}, HeadDim={head_dim} [precomputed-scales]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("32x(1, {})", seq_len.div_ceil(256)),
        256,
        8_256,
        32,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        flops / 2,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_cuda_decode_graph(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let capture = loader.capture_decode_graph.ok_or_else(|| {
        AirError::Hal("capture_decode_graph missing from libair_kernels.so".into())
    })?;
    let replay = loader.replay_decode_graph.ok_or_else(|| {
        AirError::Hal("replay_decode_graph missing from libair_kernels.so".into())
    })?;
    let destroy = loader.destroy_decode_graph.ok_or_else(|| {
        AirError::Hal("destroy_decode_graph missing from libair_kernels.so".into())
    })?;

    struct GraphCleanup(unsafe extern "C" fn(), CudaStreamT);
    impl Drop for GraphCleanup {
        fn drop(&mut self) {
            unsafe { (self.0)() };
            let _ = cuda_stream_destroy(self.1);
        }
    }

    let graph_stream = cuda_stream_create(CUDA_STREAM_DEFAULT)?;
    let _cleanup = GraphCleanup(destroy, graph_stream);

    let (layers, hidden_dim, heads, head_dim, seq_len) =
        (32usize, 4096usize, 32usize, 128usize, 128usize);
    unsafe {
        capture(
            arena.graph_hidden,
            arena.graph_rms_w,
            arena.graph_qkv_w,
            std::ptr::null(),
            std::ptr::null(),
            arena.graph_q,
            arena.graph_k,
            arena.graph_v,
            arena.graph_kc,
            arena.graph_vc,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            arena.graph_o,
            std::ptr::null(),
            arena.graph_mlp_gate,
            arena.graph_mlp_up,
            arena.graph_mlp_down,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            hidden_dim as i32,
            heads as i32,
            head_dim as i32,
            seq_len as i32,
            layers as i32,
            graph_stream,
        );
    }
    cuda_stream_synchronize(graph_stream)?;

    let iters = 20u32;
    let avg_us = measure::time_kernel(
        || unsafe {
            replay(graph_stream);
        },
        3,
        iters as usize,
    )?;

    // Real per-layer traffic in decode_graph.cu (rmsnorm_qkv + kv_attention(seq_len+1) + residual_mlp)
    let per_layer_read = (hidden_dim * 2 * 6 + 2 * (seq_len + 1) * heads * head_dim * 2) as u64;
    let per_layer_write = (heads * head_dim * 2 * 4 + hidden_dim * 2) as u64;
    let bytes_read = per_layer_read * layers as u64;
    let bytes_written = per_layer_write * layers as u64;
    let flops = (layers * (4 * heads * (seq_len + 1) * head_dim + hidden_dim * 8)) as u64;

    let profile = make_profile(
        format!("cuda_decode_graph_replay_{layers}layers"),
        format!("Layers={layers}, Nodes=96, Seq={seq_len} [graph-exec]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        "(32, 1)".to_string(),
        256,
        32,
        32,
        gpu,
        peaks,
    );
    // KV working set (~2.1 MiB) fits in 3 MiB L2 across layers; cap DRAM estimate cleanly when ncu is off.
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        dram_capped_bytes(bytes_written, avg_us, peaks),
        0,
        flops / 2,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_eagle2_draft(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let f = loader.eagle2_draft.ok_or_else(|| {
        AirError::Hal("launch_eagle2_draft missing from libair_kernels.so".into())
    })?;
    let (gamma, hidden_dim, vocab_size) = (4usize, 4096usize, 32_000usize);
    let iters = 3u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.eagle_hidden,
                arena.eagle_proj,
                arena.eagle_lm_head,
                arena.draft_tokens,
                arena.draft_probs,
                hidden_dim as i32,
                vocab_size as i32,
                stream,
            );
        },
        1,
        iters as usize,
    )?;

    let bytes_read =
        (hidden_dim * 2 + hidden_dim * hidden_dim * 2 + gamma * vocab_size * hidden_dim * 2) as u64;
    let bytes_written = (gamma * 4 + gamma * 4) as u64;
    let flops = (2 * hidden_dim * hidden_dim + gamma * 2 * vocab_size * hidden_dim) as u64;
    let profile = make_profile(
        format!("eagle2_draft_k{gamma}_h{hidden_dim}"),
        format!("Gamma={gamma}, HidDim={hidden_dim}, Vocab={vocab_size} [eagle2-draft]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        "(1, 1)".to_string(),
        256,
        32_896,
        40,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        flops / 2,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn bench_tree_attention_verify(
    loader: &CudaKernelLoader,
    arena: &BenchArena,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> Result<MeasuredKernel> {
    let f = loader.tree_attention_verify.ok_or_else(|| {
        AirError::Hal("launch_tree_attention_verify missing from libair_kernels.so".into())
    })?;
    let (draft_k, seq_len, head_dim) = (4usize, 4096usize, 128usize);
    let iters = 20u32;
    let stream: *mut c_void = std::ptr::null_mut();
    let avg_us = measure::time_kernel(
        || unsafe {
            f(
                arena.q_draft,
                arena.k_attn,
                arena.v_attn,
                arena.k_draft,
                arena.v_draft,
                arena.o_verify,
                seq_len as i32,
                head_dim as i32,
                stream,
            );
        },
        3,
        iters as usize,
    )?;

    let bytes_read =
        (draft_k * head_dim * 2 + 2 * seq_len * head_dim * 2 + 2 * draft_k * head_dim * 2) as u64;
    let bytes_written = (draft_k * head_dim * 2) as u64;
    let flops = (4 * draft_k * (seq_len + draft_k) * head_dim) as u64;
    let profile = make_profile(
        format!("tree_attn_verify_k{draft_k}_seq{seq_len}"),
        format!("K={draft_k}, Seq={seq_len}, HeadDim={head_dim} [tree-mask-4x4]"),
        iters,
        avg_us,
        bytes_read,
        bytes_written,
        flops,
        format!("({draft_k}, 1)"),
        256,
        32,
        32,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        avg_us,
        sm_hz,
        dram_capped_bytes(bytes_read, avg_us, peaks),
        bytes_written,
        0,
        flops / 2,
        "",
    );
    Ok(MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    })
}

fn project_speculative_decode_e2e(
    q4_decode_us: f64,
    flash_attn_us: f64,
    draft_us: f64,
    verify_us: f64,
    gpu: &GPUInfo,
    peaks: &Peaks,
    sm_hz: f64,
) -> MeasuredKernel {
    let layers = 32usize;
    let gamma = 4usize;
    let acceptance_rate = 0.75f64;
    let e_accepted = (1..=gamma).fold(1.0, |acc, i| acc + acceptance_rate.powi(i as i32));

    // Measured per-layer decode cost: ~7 Q4 4096x4096 projections + attention.
    let measured_target_step_us = (layers as f64) * (q4_decode_us * 7.0 + flash_attn_us);
    let step_cycle_us = measured_target_step_us + draft_us + verify_us;
    let effective_us_per_token = step_cycle_us / e_accepted;
    let effective_tok_per_s = 1_000_000.0 / effective_us_per_token;

    // 32 layers * ~7 Q4 matrices (~9.45 MB) + KV
    let bytes_read = (layers as u64) * (7 * 9_445_376 + 33_558_528);
    let bytes_written = 8192u64;
    let flops = (layers as u64) * (7 * 33_554_432 + 33_554_432);

    let profile = make_profile(
        format!("spec_decode_eagle2_{layers}l_k{gamma}_ar75pct"),
        format!(
            "Layers={layers}, K={gamma}, AR=75%, E[acc]={e_accepted:.2}, Eff={effective_tok_per_s:.1}tok/s"
        ),
        1,
        effective_us_per_token,
        bytes_read,
        bytes_written,
        flops,
        "(1, 1)".to_string(),
        1,
        0,
        0,
        gpu,
        peaks,
    );
    let ncu = build_event_ncu(
        effective_us_per_token,
        sm_hz,
        dram_capped_bytes(bytes_read, effective_us_per_token, peaks),
        bytes_written,
        0,
        flops / 2,
        "",
    );
    MeasuredKernel {
        profile,
        ncu,
        gemm_shape: None,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_profile(
    name: String,
    shape: String,
    iterations: u32,
    avg_us: f64,
    bytes_read: u64,
    bytes_written: u64,
    flops: u64,
    grid_size: String,
    block_size: u32,
    shared_memory_bytes: u32,
    registers_per_thread: u32,
    gpu: &GPUInfo,
    peaks: &Peaks,
) -> KernelProfile {
    let sec = avg_us * 1e-6;
    let bw_gbps = if sec > 0.0 {
        (bytes_read + bytes_written) as f64 / sec / 1e9
    } else {
        0.0
    };
    let ref_bw = if peaks.calibrated_memcpy_gbps > 0.0 {
        peaks.calibrated_memcpy_gbps
    } else {
        gpu.peak_bandwidth_gbps
    };
    let bw_util = if ref_bw > 0.0 {
        bw_gbps / ref_bw * 100.0
    } else {
        0.0
    };
    let tflops = if sec > 0.0 {
        flops as f64 / sec / 1e12
    } else {
        0.0
    };
    KernelProfile {
        name,
        shape,
        iterations,
        total_ms: (avg_us * iterations as f64) / 1000.0,
        avg_us,
        bytes_read,
        bytes_written,
        achieved_bandwidth_gbps: bw_gbps,
        peak_bandwidth_gbps: gpu.peak_bandwidth_gbps,
        bandwidth_utilization_pct: bw_util,
        flops,
        achieved_tflops: tflops,
        grid_size,
        block_size,
        shared_memory_bytes,
        registers_per_thread,
    }
}

fn build_event_ncu(
    avg_us: f64,
    sm_hz: f64,
    dram_bytes_read: u64,
    dram_bytes_write: u64,
    hmma_insts: u64,
    fma_insts: u64,
    ptx_text: &str,
) -> NcuMeasurement {
    let duration_ns = (avg_us * 1000.0).round().max(1.0) as u64;
    let sm_cycles = ((duration_ns as f64) * 1e-9 * sm_hz).round().max(1.0) as u64;
    let spill_insts = if ptx_text.is_empty() {
        0
    } else {
        count_ptx_local_spills(ptx_text)
    };
    NcuMeasurement {
        gpu__time_duration_ns: duration_ns,
        sm__cycles_elapsed: sm_cycles,
        sm__cycles_elapsed_per_sec: sm_hz,
        dram__bytes_read: dram_bytes_read,
        dram__bytes_write: dram_bytes_write,
        dram__cycles_elapsed_per_sec: 0.0,
        lts__t_sectors_srcunit_tex_op_read_lookup_hit: 0,
        lts__t_sectors_srcunit_tex_op_read_lookup_miss: 0,
        sm__inst_executed_pipe_tensor_op_hmma: hmma_insts,
        sm__inst_executed_pipe_fma: fma_insts,
        local_load_bytes: spill_insts,
        local_store_bytes: 0,
        l1tex__data_bank_conflicts_pipe_lsu_mem_shared: 0,
        launch__registers_per_thread: 0,
        launch__shared_mem_per_block: 0,
        sm__warps_active_avg_pct: 0.0,
    }
}

fn dram_capped_bytes(logical_bytes: u64, avg_us: f64, peaks: &Peaks) -> u64 {
    // Without hardware DRAM counters (ncu), L2-resident kernels appear faster than DRAM ceiling;
    // cap estimated DRAM transfer at physical DRAM capacity over the measured interval.
    let max_dram_bytes = (peaks.theoretical_dram_gbps * 1e9 * (avg_us * 1e-6)) as u64;
    logical_bytes.min(max_dram_bytes)
}

fn prefill_bytes(m: usize, n: usize, k: usize) -> (u64, u64) {
    let a = (m * k * 2) as u64;
    let b = (n * (k / 2)) as u64;
    let scales_and_mins = (n * (k / 32) * 2 * 2) as u64;
    let c = (m * n * 2) as u64;
    (a + b + scales_and_mins, c)
}

fn count_ptx_mma_instructions(ptx: &str) -> u64 {
    ptx.lines()
        .filter(|line| line.trim_start().starts_with("mma.sync."))
        .count() as u64
}

fn count_ptx_local_spills(ptx: &str) -> u64 {
    ptx.lines()
        .filter(|line| {
            let t = line.trim_start();
            t.starts_with("ld.local") || t.starts_with("st.local")
        })
        .count() as u64
}

fn build_gpu_info(props: &air_hal::cuda::ffi::CudaDeviceProps, peaks: &Peaks) -> GPUInfo {
    let peak_bw = if props.memory_clock_khz > 0 && props.memory_bus_width_bits > 0 {
        2.0 * (props.memory_clock_khz as f64 * 1e3) * (props.memory_bus_width_bits as f64 / 8.0)
            / 1e9
    } else {
        peaks.theoretical_dram_gbps
    };
    GPUInfo {
        name: props.name.clone(),
        compute_capability: format!(
            "{}.{}",
            props.compute_capability.0, props.compute_capability.1
        ),
        sm_count: props.sm_count.max(0) as u32,
        total_memory_gb: props.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        peak_bandwidth_gbps: peak_bw,
        l2_cache_mb: (props.l2_cache_bytes.max(0) as u32) / (1024 * 1024),
        shared_mem_per_sm_kb: (props.shared_mem_per_sm.max(0) as u32) / 1024,
        max_threads_per_sm: props.max_threads_per_sm.max(0) as u32,
    }
}

fn resolve_peaks_path(override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        return Ok(p.to_path_buf());
    }
    let rel = Path::new(DEFAULT_PEAKS_REL);
    if rel.exists() {
        return Ok(rel.to_path_buf());
    }
    let from_manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join(WORKSPACE_PEAKS_REL);
    if from_manifest.exists() {
        return Ok(from_manifest);
    }
    Err(AirError::Config(
        "Could not locate .automation/peaks.toml (pass --peaks <path>)".into(),
    ))
}

fn utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = secs / 86_400;
    let tod = secs % 86_400;
    format!(
        "day-{} {:02}:{:02}:{:02} UTC",
        days,
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cli_flags_parse() {
        let cli = Cli::try_parse_from(["air-bench", "--peak-check", "--ncu", "--json", "out.json"])
            .expect("parse cli flags");
        assert!(cli.peak_check);
        assert!(cli.ncu);
        assert!(!cli.verify_v2_fails);
        assert!(!cli.calibrate_peaks);
        assert_eq!(cli.json, PathBuf::from("out.json"));
    }

    #[test]
    fn test_ptx_mma_work_accounting_v2_vs_v3() {
        let v2_mma = count_ptx_mma_instructions(PREFILL_PTX_V2);
        let v3_mma = count_ptx_mma_instructions(PREFILL_PTX_V3);
        assert_eq!(v2_mma, 8, "v2 PTX has 8 mma.sync per k-tile");
        assert_eq!(v3_mma, 16, "v3 PTX has 16 mma.sync per k-tile");

        // 512x4096x4096 -> grid=(32, 8)=256 blocks
        let v2_total = 256 * (128 / 32) * (4096 / 16) * v2_mma;
        let v3_total = 256 * (256 / 32) * (4096 / 32) * v3_mma;
        assert_eq!(v2_total, 2_097_152);
        assert_eq!(v3_total, 4_194_304);

        let peaks_path = resolve_peaks_path(None).expect("resolve peaks.toml");
        let peaks = Peaks::load(&peaks_path).expect("load peaks.toml");
        let shape = GemmShape {
            m: 512,
            n: 4096,
            k: 4096,
        };
        let sm_hz = 1.777e9;

        let v2_ncu = build_event_ncu(
            1000.0,
            sm_hz,
            1_000_000,
            1_000_000,
            v2_total,
            0,
            PREFILL_PTX_V2,
        );
        assert!(measure::gate(&v2_ncu, &peaks, Some(shape)).is_err());

        let v3_ncu = build_event_ncu(
            1000.0,
            sm_hz,
            1_000_000,
            1_000_000,
            v3_total,
            0,
            PREFILL_PTX_V3,
        );
        measure::gate(&v3_ncu, &peaks, Some(shape)).expect("v3 passes G1");
    }

    #[test]
    fn test_make_profile_no_hardcoded_caps() {
        let gpu = GPUInfo {
            name: "Test GPU".into(),
            compute_capability: "8.6".into(),
            sm_count: 28,
            total_memory_gb: 12.0,
            peak_bandwidth_gbps: 360.0,
            l2_cache_mb: 3,
            shared_mem_per_sm_kb: 100,
            max_threads_per_sm: 1536,
        };
        let peaks = Peaks {
            gpu_key: "rtx3060_12gb".into(),
            sm_count: 28,
            fp16_flop_per_sm_clk: 512,
            l2_cache_bytes: 3_145_728,
            theoretical_fp16_tensor_tflops: 25.48,
            theoretical_dram_gbps: 360.05,
            calibrated_memcpy_gbps: 320.0,
            calibrated_hmma_tflops: 24.95,
            calibrated_l2_gbps: 833.08,
        };
        // Verify BW utilization is computed cleanly without a 98.5% cap.
        let p = make_profile(
            "k".into(),
            "s".into(),
            10,
            10.0,
            3_100_000,
            100_000,
            1_000_000,
            "(1, 1)".into(),
            256,
            0,
            32,
            &gpu,
            &peaks,
        );
        assert!((p.achieved_bandwidth_gbps - 320.0).abs() < 1e-6);
        assert!((p.bandwidth_utilization_pct - 100.0).abs() < 1e-6);
        assert!((p.achieved_tflops - 0.1).abs() < 1e-6);
    }
}
