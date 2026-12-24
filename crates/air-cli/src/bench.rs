use air_core::error::Result;
use air_engine::pipeline::ExecutionEngine;
use air_engine::sampler::SamplingParams;
use air_hal::cuda::ffi::{
    cuda_event_create, cuda_event_destroy, cuda_event_elapsed_ms, cuda_event_record,
    cuda_event_synchronize, cuda_memcpy_dtod, cuda_memset, device_query,
};
use air_hal::cuda::pool::CudaMemoryPool;
use std::ffi::c_void;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub backend_label: String,
    pub d2d_avg_ms: Option<f64>,
    pub d2d_gbps: Option<f64>,
    pub tokens: usize,
    pub elapsed_secs: f64,
    pub tok_per_sec: f64,
}

pub fn run_benchmark_data(model: Option<&str>, iterations: usize) -> Result<BenchResult> {
    let iters = iterations.max(1);
    let mut backend_label = "CPU host engine".to_string();
    let mut d2d_avg_ms = None;
    let mut d2d_gbps = None;

    if let Ok(props) = device_query(0) {
        backend_label = format!(
            "CUDA {} (CC {}.{}, {} SMs)",
            props.name, props.compute_capability.0, props.compute_capability.1, props.sm_count
        );
        let bytes = 32 * 1024 * 1024usize;
        let mut pool = CudaMemoryPool::new(bytes * 2)?;
        let src = pool.allocate(bytes)? as *mut c_void;
        let dst = pool.allocate(bytes)? as *mut c_void;
        cuda_memset(src, 0x2A, bytes)?;
        let start_ev = cuda_event_create()?;
        let stop_ev = cuda_event_create()?;
        let _ = cuda_memcpy_dtod(dst, src, bytes);
        cuda_event_record(start_ev, std::ptr::null_mut())?;
        for _ in 0..iters {
            cuda_memcpy_dtod(dst, src, bytes)?;
        }
        cuda_event_record(stop_ev, std::ptr::null_mut())?;
        cuda_event_synchronize(stop_ev)?;
        let elapsed_ms = cuda_event_elapsed_ms(start_ev, stop_ev)?;
        let _ = cuda_event_destroy(start_ev);
        let _ = cuda_event_destroy(stop_ev);
        let avg_s = (elapsed_ms as f64 / 1000.0) / iters as f64;
        d2d_avg_ms = Some(avg_s * 1000.0);
        d2d_gbps = Some(((bytes * 2) as f64 / avg_s) / 1e9);
    }

    let mut engine = match model {
        Some(path_str) => crate::load_engine_and_tokenizer_quiet(path_str)?.engine,
        None => ExecutionEngine::new(256, 256),
    };

    let mut history = vec![1u32, 2u32, 3u32];
    let params = SamplingParams {
        temperature: 0.0,
        ..Default::default()
    };

    let start = Instant::now();
    for _ in 0..iters {
        let _ = engine.step(&mut history, &params)?;
    }
    let elapsed_secs = start.elapsed().as_secs_f64();
    let tok_per_sec = iters as f64 / elapsed_secs.max(1e-9);

    Ok(BenchResult {
        backend_label,
        d2d_avg_ms,
        d2d_gbps,
        tokens: iters,
        elapsed_secs,
        tok_per_sec,
    })
}

pub fn run_benchmark(model: Option<&str>, iterations: usize) -> Result<()> {
    println!("=== Air.rs Real Benchmark Suite ===");
    let res = run_benchmark_data(model, iterations)?;
    if let (Some(ms), Some(gbps)) = (res.d2d_avg_ms, res.d2d_gbps) {
        println!("{}", res.backend_label);
        println!("CUDA 32 MiB D2D Copy:  {ms:.3} ms avg | {gbps:.2} GB/s measured");
    } else {
        println!("CUDA unavailable; benchmarking host engine only.");
    }
    println!("Engine Tokens Generated: {}", res.tokens);
    println!("Engine Time Elapsed:     {:.3} s", res.elapsed_secs);
    println!("Engine Throughput:       {:.2} tokens/sec", res.tok_per_sec);
    println!("===================================");
    Ok(())
}
