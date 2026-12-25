pub mod context;
pub mod ffi;
pub mod graph;
pub mod kernel_loader;
pub mod pool;
pub mod stream;

pub use context::*;
pub use ffi::*;
pub use graph::*;
pub use kernel_loader::*;
pub use pool::*;
pub use stream::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::Mutex;

    // libair_kernels.so capture_decode_graph uses cudaStreamCaptureModeGlobal; serialize GPU tests.
    static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_device_query_and_context() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let props = ctx.device_props();
        println!(
            "CUDA GPU: {} | CC {}.{} | SMs={} | VRAM={} MiB | L2={} KiB",
            props.name,
            props.compute_capability.0,
            props.compute_capability.1,
            props.sm_count,
            props.total_vram_bytes / (1024 * 1024),
            props.l2_cache_bytes / 1024
        );
        assert!(!props.name.is_empty());
        assert!(props.sm_count > 0);
        assert!(props.compute_capability.0 >= 7);
        assert!(props.total_vram_bytes > 512 * 1024 * 1024);
        assert!(props.l2_cache_bytes > 0);
    }

    #[test]
    fn test_memory_pool_vram_roundtrip_and_drop() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(_ctx) = CudaContext::new(0) else {
            return;
        };
        let mut pool = CudaMemoryPool::new(1024 * 1024).expect("VRAM pool alloc");
        assert!(!pool.base_ptr().is_null());
        assert_eq!(pool.total_bytes(), 1024 * 1024);
        assert_eq!(pool.offset(), 0);

        pool.zero().expect("cudaMemset pool");

        let dev_a = pool.allocate(1024).expect("pool allocate A");
        let dev_b = pool.allocate(1024).expect("pool allocate B");
        assert_eq!(pool.offset(), 2048);
        assert!((pool.utilization_pct() - (2048.0 / 1_048_576.0) * 100.0).abs() < 1e-6);

        let host_in: Vec<f32> = (0..256).map(|i| i as f32 * 1.25 + 0.5).collect();
        let mut host_out = vec![0.0_f32; 256];

        cuda_memcpy_htod(
            dev_a as *mut c_void,
            host_in.as_ptr() as *const c_void,
            host_in.len() * 4,
        )
        .expect("HtoD");
        cuda_memcpy_dtod(
            dev_b as *mut c_void,
            dev_a as *const c_void,
            host_in.len() * 4,
        )
        .expect("DtoD");
        cuda_memcpy_dtoh(
            host_out.as_mut_ptr() as *mut c_void,
            dev_b as *const c_void,
            host_out.len() * 4,
        )
        .expect("DtoH");
        assert_eq!(host_in, host_out);

        pool.reset();
        assert_eq!(pool.offset(), 0);
    }

    #[test]
    fn test_stream_manager_and_l2_persistence() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let streams = CudaStreamManager::new().expect("stream manager");
        assert!(!streams.compute_stream.is_null());
        assert!(!streams.kv_stream.is_null());
        assert!(!streams.io_stream.is_null());

        let pool = CudaMemoryPool::new(512 * 1024).expect("VRAM pool");
        unsafe {
            enable_kv_l2_persistence(pool.base_ptr(), 256 * 1024, streams.kv_stream)
                .expect("L2 persistence on kv_stream");
        }
        ctx.set_l2_persistence(pool.base_ptr() as *const c_void, 256 * 1024)
            .expect("L2 persistence on default stream");

        streams.synchronize_compute().expect("sync compute");
        streams.synchronize_all().expect("sync all");
    }

    #[test]
    fn test_cuda_event_timing() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(_ctx) = CudaContext::new(0) else {
            return;
        };
        let streams = CudaStreamManager::new().expect("streams");
        let mut pool = CudaMemoryPool::new(4 * 1024 * 1024).expect("pool");
        let ptr = pool.allocate(4 * 1024 * 1024).expect("alloc");

        let start = CudaEvent::new().expect("start event");
        let stop = CudaEvent::new().expect("stop event");

        start.record(streams.compute_stream).expect("record start");
        cuda_memset_async(
            ptr as *mut c_void,
            0x2A,
            4 * 1024 * 1024,
            streams.compute_stream,
        )
        .expect("memset async");
        stop.record(streams.compute_stream).expect("record stop");
        stop.synchronize().expect("sync stop");

        let elapsed_ms = stop.elapsed_ms_since(&start).expect("elapsed ms");
        println!("4 MiB memset elapsed: {:.4} ms", elapsed_ms);
        assert!(elapsed_ms > 0.0);
    }

    #[test]
    fn test_ptx_kernel_bundle_jit_and_launch() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(_ctx) = CudaContext::new(0) else {
            return;
        };
        let bundle = PtxKernelBundle::load().expect("JIT compute_80.ptx via cuModuleLoadDataEx");

        let f_prefill_v3 = bundle
            .get_function("gemm_f1_q4_prefill_v3")
            .expect("resolve gemm_f1_q4_prefill_v3");
        let f_decode = bundle
            .get_function("gemm_f1_q4_decode")
            .expect("resolve gemm_f1_q4_decode");
        let f_rms_qkv = bundle
            .get_function("graph_rmsnorm_qkv_kernel")
            .expect("resolve graph_rmsnorm_qkv_kernel");
        assert!(!f_prefill_v3.is_null());
        assert!(!f_decode.is_null());
        assert!(!f_rms_qkv.is_null());

        // Launch graph_rmsnorm_qkv_kernel on real FP16 device buffers and check output
        let hidden_dim: i32 = 64;
        let qkv_dim: i32 = 64;
        let streams = CudaStreamManager::new().expect("streams");
        let mut pool = CudaMemoryPool::new(64 * 1024).expect("pool");
        let d_hidden = pool.allocate(128).expect("hidden") as *mut c_void;
        let d_q = pool.allocate(128).expect("q") as *mut c_void;
        let d_k = pool.allocate(128).expect("k") as *mut c_void;
        let d_v = pool.allocate(128).expect("v") as *mut c_void;

        let h_in: Vec<u16> = vec![half::f16::from_f32(2.0).to_bits(); hidden_dim as usize];
        cuda_memcpy_htod(d_hidden, h_in.as_ptr() as *const c_void, h_in.len() * 2).expect("HtoD");

        let mut p_hidden = d_hidden;
        let mut p_rms: *mut c_void = std::ptr::null_mut();
        let mut p_qkv_w: *mut c_void = std::ptr::null_mut();
        let mut p_q = d_q;
        let mut p_k = d_k;
        let mut p_v = d_v;
        let mut p_hdim = hidden_dim;
        let mut p_qkv = qkv_dim;
        let mut args = [
            &mut p_hidden as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut p_qkv_w as *mut _ as *mut c_void,
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_hdim as *mut _ as *mut c_void,
            &mut p_qkv as *mut _ as *mut c_void,
        ];
        unsafe {
            bundle
                .launch_kernel(
                    f_rms_qkv,
                    (1, 1, 1),
                    (64, 1, 1),
                    0,
                    streams.compute_stream,
                    &mut args,
                )
                .expect("cuLaunchKernel graph_rmsnorm_qkv_kernel");
        }
        streams.synchronize_compute().expect("sync compute");

        let mut h_q = vec![0u16; hidden_dim as usize];
        cuda_memcpy_dtoh(h_q.as_mut_ptr() as *mut c_void, d_q, h_q.len() * 2).expect("DtoH");
        let q0 = half::f16::from_bits(h_q[0]).to_f32();
        // RMSNorm of constant 2.0 vector with unit weights produces ~1.0
        assert!((q0 - 1.0).abs() < 1e-2, "expected ~1.0, got {q0}");
    }

    #[test]
    fn test_kernel_loader_symbols() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return;
        };
        assert!(loader.gemm_f1_q4_prefill_v2.is_some());
        assert!(loader.gemm_f1_q4_prefill_v3.is_some());
        assert!(loader.gated_deltanet_step.is_some());
        assert!(loader.gated_deltanet_chunk.is_some());
        assert!(loader.gated_deltanet_qk_norm_rope.is_some());
        assert!(loader.swa_flash_decode.is_some());
        assert!(loader.gemm_f1_q4_warp_spec.is_some());
        assert!(loader.fused_attn_kivi_write.is_some());
        assert!(loader.register_kv_attention.is_some());
        assert!(loader.eagle2_draft.is_some());
        assert!(loader.tree_attention_verify.is_some());
        assert!(loader.capture_decode_graph.is_some());
        assert!(loader.replay_decode_graph.is_some());
        assert!(loader.update_graph_kv_pointers.is_some());
        assert!(loader.destroy_decode_graph.is_some());
    }

    #[test]
    fn test_cuda_graph_exec_and_decode_graph() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(_ctx) = CudaContext::new(0) else {
            return;
        };
        let streams = CudaStreamManager::new().expect("streams");
        let mut pool = CudaMemoryPool::new(256 * 1024).expect("pool");

        // 1. Test CudaGraphExec directly with PTX kernel capture + replay
        let bundle = PtxKernelBundle::load().expect("PTX bundle");
        let f_rms = bundle
            .get_function("graph_rmsnorm_qkv_kernel")
            .expect("graph_rmsnorm_qkv_kernel");

        let d_hidden = pool.allocate(128).expect("hidden") as *mut c_void;
        let d_q = pool.allocate(128).expect("q") as *mut c_void;
        let d_k = pool.allocate(128).expect("k") as *mut c_void;
        let d_v = pool.allocate(128).expect("v") as *mut c_void;
        let h_in = [half::f16::from_f32(3.0).to_bits(); 64];
        cuda_memcpy_htod(d_hidden, h_in.as_ptr() as *const c_void, h_in.len() * 2).expect("HtoD");
        cuda_memset(d_q, 0, 128).expect("zero q");

        let mut graph_exec = CudaGraphExec::new();
        graph_exec
            .begin_capture(streams.compute_stream)
            .expect("begin_capture");
        let mut p_hidden = d_hidden;
        let mut p_rms: *mut c_void = std::ptr::null_mut();
        let mut p_qkv_w: *mut c_void = std::ptr::null_mut();
        let mut p_q = d_q;
        let mut p_k = d_k;
        let mut p_v = d_v;
        let mut p_hdim: i32 = 64;
        let mut p_qkv: i32 = 64;
        let mut args = [
            &mut p_hidden as *mut _ as *mut c_void,
            &mut p_rms as *mut _ as *mut c_void,
            &mut p_qkv_w as *mut _ as *mut c_void,
            &mut p_q as *mut _ as *mut c_void,
            &mut p_k as *mut _ as *mut c_void,
            &mut p_v as *mut _ as *mut c_void,
            &mut p_hdim as *mut _ as *mut c_void,
            &mut p_qkv as *mut _ as *mut c_void,
        ];
        unsafe {
            bundle
                .launch_kernel(
                    f_rms,
                    (1, 1, 1),
                    (64, 1, 1),
                    0,
                    streams.compute_stream,
                    &mut args,
                )
                .expect("capture kernel launch");
        }
        graph_exec.end_capture().expect("end_capture");
        assert!(graph_exec.is_captured());
        assert!(!graph_exec.graph_handle().is_null());
        assert!(!graph_exec.exec_handle().is_null());

        graph_exec
            .launch_replay(streams.compute_stream)
            .expect("launch_replay");
        streams.synchronize_compute().expect("sync");

        let mut h_q = vec![0u16; 64];
        cuda_memcpy_dtoh(h_q.as_mut_ptr() as *mut c_void, d_q, 128).expect("DtoH");
        assert!((half::f16::from_bits(h_q[0]).to_f32() - 1.0).abs() < 1e-2);
        drop(graph_exec);

        // 2. Test CudaDecodeGraph capture, replay, update_kv_blocks, and drop
        let d_kc1 = pool.allocate(4096).expect("kc1") as *mut c_void;
        let d_vc1 = pool.allocate(4096).expect("vc1") as *mut c_void;
        let d_kc2 = pool.allocate(4096).expect("kc2") as *mut c_void;
        let d_vc2 = pool.allocate(4096).expect("vc2") as *mut c_void;
        let d_o = pool.allocate(128).expect("o") as *mut c_void;
        cuda_memset(d_kc1, 0, 4096).expect("zero kc1");
        cuda_memset(d_vc1, 0, 4096).expect("zero vc1");
        cuda_memset(d_kc2, 0, 4096).expect("zero kc2");
        cuda_memset(d_vc2, 0, 4096).expect("zero vc2");

        let mut decode_graph = CudaDecodeGraph::new();
        unsafe {
            decode_graph
                .capture(
                    d_hidden,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    d_q,
                    d_k,
                    d_v,
                    d_kc1,
                    d_vc1,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    d_o,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    64,
                    1,
                    64,
                    0,
                    1,
                    streams.compute_stream,
                )
                .expect("decode graph capture");
            assert!(decode_graph.is_captured());

            decode_graph
                .replay(streams.compute_stream)
                .expect("decode graph replay 1");
            decode_graph
                .update_kv_blocks(d_kc2, d_vc2, streams.compute_stream)
                .expect("update_kv_blocks");
            decode_graph
                .replay(streams.compute_stream)
                .expect("decode graph replay 2");
        }
        streams.synchronize_compute().expect("sync after replay");
    }

    #[test]
    fn test_ptq1_0_175bpw_cuda_kernel_matches_cpu_oracle() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(_ctx) = CudaContext::new(0) else {
            return;
        };
        let Ok(loader) = CudaKernelLoader::load_default() else {
            return;
        };
        let ptq1_0_fn = loader.gemm_f5_ptq1_0.expect("launch_gemm_f5_ptq1_0");

        let n = 32usize;
        let k = 256usize; // 2 PTQ1_0 blocks per row -> 2 * 28B = 56B/row = 1.75 bpw
        let weights_f32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.25)
            .collect();
        let a_f32: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.11).sin() * 0.5).collect();

        let b_ptq = air_uqe::quantize_ptq1_0(&weights_f32);
        let mut b_dequant = vec![0.0_f32; n * k];
        air_uqe::dequantize_ptq1_0(&b_ptq, &mut b_dequant);
        let mut ref_out = vec![0.0_f32; n];
        for row in 0..n {
            let mut acc = 0.0_f32;
            for col in 0..k {
                acc += half::f16::from_f32(a_f32[col]).to_f32() * b_dequant[row * k + col];
            }
            ref_out[row] = acc;
        }

        let a_f16: Vec<u16> = a_f32
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect();
        let mut pool = CudaMemoryPool::new(1024 * 1024).expect("pool");
        let d_a = pool.allocate(a_f16.len() * 2).expect("alloc A") as *mut c_void;
        let d_b = pool.allocate(b_ptq.len()).expect("alloc B") as *mut c_void;
        let d_c = pool.allocate(n * 2).expect("alloc C") as *mut c_void;

        cuda_memcpy_htod(d_a, a_f16.as_ptr() as *const c_void, a_f16.len() * 2).expect("HtoD A");
        cuda_memcpy_htod(d_b, b_ptq.as_ptr() as *const c_void, b_ptq.len()).expect("HtoD B");
        unsafe {
            ptq1_0_fn(d_a, d_b, d_c, n as i32, k as i32, std::ptr::null_mut());
        }
        cuda_device_synchronize().expect("sync PTQ1_0");

        let mut c_f16 = vec![0u16; n];
        cuda_memcpy_dtoh(c_f16.as_mut_ptr() as *mut c_void, d_c, n * 2).expect("DtoH C");
        for row in 0..n {
            let gpu_val = half::f16::from_bits(c_f16[row]).to_f32();
            assert!(
                (gpu_val - ref_out[row]).abs() < 5e-2,
                "PTQ1_0 GPU mismatch at row {row}: gpu={gpu_val}, ref={}",
                ref_out[row]
            );
        }
    }
}
