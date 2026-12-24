use crate::buffer::DeviceBuffer;
use air_core::error::Result;
use air_core::types::DeviceInfo;

pub trait ComputeDevice: Send + Sync {
    fn info(&self) -> DeviceInfo;
    fn allocate(&self, size_bytes: usize) -> Result<DeviceBuffer>;
    fn synchronize(&self) -> Result<()>;
}

pub struct CpuDevice {
    info: DeviceInfo,
}

fn query_host_ram_bytes() -> (usize, usize) {
    #[cfg(target_os = "linux")]
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        let mut total_kib = 0usize;
        let mut avail_kib = 0usize;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    total_kib = kb;
                }
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    avail_kib = kb;
                }
            }
        }
        if total_kib > 0 {
            let total = total_kib.saturating_mul(1024);
            let free = if avail_kib > 0 {
                avail_kib.saturating_mul(1024)
            } else {
                total / 2
            };
            return (total, free);
        }
    }
    #[cfg(target_os = "macos")]
    if let Ok(out) = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
    {
        if out.status.success() {
            if let Ok(total) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                if total > 0 {
                    return (total, total / 2);
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_total_phys > 0 {
            return (st.ull_total_phys as usize, st.ull_avail_phys as usize);
        }
    }
    (16 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024)
}

impl CpuDevice {
    pub fn new() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let (total_ram, free_ram) = query_host_ram_bytes();
        Self {
            info: DeviceInfo {
                kind: air_core::types::DeviceKind::Cpu,
                name: format!("Host CPU ({cores} threads)"),
                total_vram_bytes: total_ram,
                free_vram_bytes: free_ram,
                compute_capability: 0,
                sm_count: cores,
                memory_bus_bits: 128,
                max_bandwidth_gbps: 50.0,
            },
        }
    }
}

impl ComputeDevice for CpuDevice {
    fn info(&self) -> DeviceInfo {
        self.info.clone()
    }

    fn allocate(&self, size_bytes: usize) -> Result<DeviceBuffer> {
        DeviceBuffer::alloc_cpu(size_bytes)
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}
