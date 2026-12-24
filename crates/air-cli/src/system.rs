use air_hal::cuda::ffi::device_query;
use air_hal::device::{ComputeDevice, CpuDevice};

#[derive(Debug, Clone)]
pub struct SystemSnapshot {
    pub backend: String,
    pub device_name: String,
    pub compute_cap: Option<(i32, i32)>,
    pub total_mem_bytes: u64,
    pub compute_units: u32,
    pub l2_cache_bytes: u64,
    pub bus_width_bits: u32,
    pub peak_bandwidth_gbps: f64,
    pub is_cuda: bool,
}

pub fn collect_system_snapshot() -> SystemSnapshot {
    if let Ok(props) = device_query(0) {
        let peak_bw = if props.memory_clock_khz > 0 && props.memory_bus_width_bits > 0 {
            2.0 * (props.memory_clock_khz as f64 * 1e3) * (props.memory_bus_width_bits as f64 / 8.0)
                / 1e9
        } else {
            0.0
        };
        SystemSnapshot {
            backend: "CUDA".to_string(),
            device_name: props.name,
            compute_cap: Some(props.compute_capability),
            total_mem_bytes: props.total_vram_bytes as u64,
            compute_units: props.sm_count as u32,
            l2_cache_bytes: props.l2_cache_bytes as u64,
            bus_width_bits: props.memory_bus_width_bits as u32,
            peak_bandwidth_gbps: peak_bw,
            is_cuda: true,
        }
    } else {
        let cpu_dev = CpuDevice::new();
        let info = cpu_dev.info();
        SystemSnapshot {
            backend: info.kind.to_string(),
            device_name: info.name,
            compute_cap: None,
            total_mem_bytes: info.total_vram_bytes as u64,
            compute_units: info.sm_count as u32,
            l2_cache_bytes: 0,
            bus_width_bits: info.memory_bus_bits,
            peak_bandwidth_gbps: info.max_bandwidth_gbps as f64,
            is_cuda: false,
        }
    }
}

pub fn profile_system() {
    let snap = collect_system_snapshot();
    println!("=== Air.rs System Hardware Profiler ===");
    println!("Detected Backend: {}", snap.backend);
    println!("Device Name:      {}", snap.device_name);
    if let Some((maj, min)) = snap.compute_cap {
        println!("Compute Cap:      {maj}.{min}");
        println!(
            "VRAM Total:       {:.2} GiB",
            snap.total_mem_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        println!("SM Count:         {}", snap.compute_units);
        println!("L2 Cache:         {} KiB", snap.l2_cache_bytes / 1024);
        println!("Bus Width:        {}-bit", snap.bus_width_bits);
        println!("Theoretical BW:   {:.1} GB/s", snap.peak_bandwidth_gbps);
    } else {
        println!(
            "RAM Total:        {:.2} GB",
            snap.total_mem_bytes as f64 / 1e9
        );
        println!("Compute Units:    {}", snap.compute_units);
        println!("Bus Width:        {}-bit", snap.bus_width_bits);
        println!("Max Bandwidth:    {:.1} GB/s", snap.peak_bandwidth_gbps);
    }
    println!("=======================================");
}
