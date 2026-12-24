use air_core::error::{AirError, Result};
use air_hal::cuda::ffi::{
    cu_launch_kernel, cu_module_get_function, cu_module_load_ptx, cu_module_unload,
    cuda_device_synchronize, cuda_event_elapsed_ms, cuda_event_record, cuda_event_synchronize,
    cuda_free, cuda_malloc, cuda_memcpy_dtod, cuda_memset, CudaEvent,
};
use air_hal::cuda::CudaContext;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

/// Hardware performance counter snapshot from NVIDIA Nsight Compute (`ncu --csv`).
#[allow(non_snake_case)]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NcuMeasurement {
    pub gpu__time_duration_ns: u64,
    pub sm__cycles_elapsed: u64,
    pub sm__cycles_elapsed_per_sec: f64, // MEASURED clock, not nominal
    pub dram__bytes_read: u64,
    pub dram__bytes_write: u64,
    pub dram__cycles_elapsed_per_sec: f64,
    pub lts__t_sectors_srcunit_tex_op_read_lookup_hit: u64,
    pub lts__t_sectors_srcunit_tex_op_read_lookup_miss: u64,
    pub sm__inst_executed_pipe_tensor_op_hmma: u64,
    pub sm__inst_executed_pipe_fma: u64,
    pub local_load_bytes: u64, // register spill
    pub local_store_bytes: u64,
    pub l1tex__data_bank_conflicts_pipe_lsu_mem_shared: u64,
    pub launch__registers_per_thread: u32,
    pub launch__shared_mem_per_block: u32,
    pub sm__warps_active_avg_pct: f64,
}

impl NcuMeasurement {
    /// Parse `ncu --csv` output (both standard long format and `--page raw` wide format).
    pub fn from_ncu_csv(csv: &str) -> Result<Self> {
        let rows: Vec<Vec<String>> = csv
            .lines()
            .map(str::trim)
            .filter(|l| {
                !l.is_empty() && !l.starts_with("==PROF==") && !l.starts_with("==WARNING==")
            })
            .map(parse_csv_row)
            .filter(|r| !r.is_empty())
            .collect();

        if rows.len() < 2 {
            return Err(AirError::Config(
                "NCU CSV contains insufficient rows (need header + data)".into(),
            ));
        }

        let header = &rows[0];
        let mut col_idx = HashMap::with_capacity(header.len());
        for (i, name) in header.iter().enumerate() {
            col_idx.insert(name.trim(), i);
        }

        let mut out = Self::default();
        let mut parsed_any = false;

        if let (Some(&name_i), Some(&val_i)) =
            (col_idx.get("Metric Name"), col_idx.get("Metric Value"))
        {
            let unit_i = col_idx.get("Metric Unit").copied();
            let id_i = col_idx.get("ID").copied();
            let mut first_id: Option<String> = None;

            for row in &rows[1..] {
                if row.len() <= name_i.max(val_i) {
                    continue;
                }
                if let Some(id_col) = id_i {
                    let row_id = row.get(id_col).map(|s| s.trim()).unwrap_or("");
                    match &first_id {
                        None => first_id = Some(row_id.to_string()),
                        Some(expected) if expected != row_id => continue,
                        _ => {}
                    }
                }
                let metric = row[name_i].trim();
                let unit = unit_i
                    .and_then(|u| row.get(u))
                    .map(|s| s.trim())
                    .unwrap_or("");
                let raw_val = row[val_i].trim();
                if let Some(val) = parse_ncu_number(raw_val) {
                    if out.apply_metric(metric, unit, val) {
                        parsed_any = true;
                    }
                }
            }
        } else {
            // Wide format (`ncu --csv --page raw`): row 0 = metric names, optional row 1 = units, data row next.
            let (units_row, data_row) = if rows.len() >= 3 && looks_like_units_row(&rows[1]) {
                (Some(&rows[1]), &rows[2])
            } else {
                (None, &rows[1])
            };
            for (i, metric) in header.iter().enumerate() {
                let Some(raw_val) = data_row.get(i).map(|s| s.trim()) else {
                    continue;
                };
                let unit = units_row
                    .and_then(|u| u.get(i))
                    .map(|s| s.trim())
                    .unwrap_or("");
                if let Some(val) = parse_ncu_number(raw_val) {
                    if out.apply_metric(metric.trim(), unit, val) {
                        parsed_any = true;
                    }
                }
            }
        }

        if !parsed_any {
            return Err(AirError::Config(
                "NCU CSV did not contain any recognized performance metrics".into(),
            ));
        }
        Ok(out)
    }

    fn apply_metric(&mut self, metric: &str, unit: &str, val: f64) -> bool {
        let norm = normalize_metric_name(metric);
        match norm.as_str() {
            "gpu__time_duration_ns" | "gpu__time_duration" => {
                self.gpu__time_duration_ns = (val * duration_unit_to_ns(unit)).round() as u64;
                true
            }
            "sm__cycles_elapsed" => {
                self.sm__cycles_elapsed = (val * count_unit_scale(unit)).round() as u64;
                true
            }
            "sm__cycles_elapsed_per_sec" | "sm__cycles_elapsed.avg.per_second" => {
                self.sm__cycles_elapsed_per_sec = val * freq_unit_to_hz(unit);
                true
            }
            "dram__bytes_read" => {
                self.dram__bytes_read = (val * bytes_unit_scale(unit)).round() as u64;
                true
            }
            "dram__bytes_write" => {
                self.dram__bytes_write = (val * bytes_unit_scale(unit)).round() as u64;
                true
            }
            "dram__cycles_elapsed_per_sec" | "dram__cycles_elapsed.avg.per_second" => {
                self.dram__cycles_elapsed_per_sec = val * freq_unit_to_hz(unit);
                true
            }
            "lts__t_sectors_srcunit_tex_op_read_lookup_hit" => {
                self.lts__t_sectors_srcunit_tex_op_read_lookup_hit =
                    (val * count_unit_scale(unit)).round() as u64;
                true
            }
            "lts__t_sectors_srcunit_tex_op_read_lookup_miss" => {
                self.lts__t_sectors_srcunit_tex_op_read_lookup_miss =
                    (val * count_unit_scale(unit)).round() as u64;
                true
            }
            "sm__inst_executed_pipe_tensor_op_hmma" => {
                self.sm__inst_executed_pipe_tensor_op_hmma =
                    (val * count_unit_scale(unit)).round() as u64;
                true
            }
            "sm__inst_executed_pipe_fma" => {
                self.sm__inst_executed_pipe_fma = (val * count_unit_scale(unit)).round() as u64;
                true
            }
            "local_load_bytes" | "l1tex__t_bytes_pipe_lsu_mem_local_op_ld" => {
                self.local_load_bytes = (val * bytes_unit_scale(unit)).round() as u64;
                true
            }
            "local_store_bytes" | "l1tex__t_bytes_pipe_lsu_mem_local_op_st" => {
                self.local_store_bytes = (val * bytes_unit_scale(unit)).round() as u64;
                true
            }
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared" => {
                self.l1tex__data_bank_conflicts_pipe_lsu_mem_shared =
                    (val * count_unit_scale(unit)).round() as u64;
                true
            }
            "launch__registers_per_thread" => {
                self.launch__registers_per_thread = val.round() as u32;
                true
            }
            "launch__shared_mem_per_block" => {
                self.launch__shared_mem_per_block = (val * bytes_unit_scale(unit)).round() as u32;
                true
            }
            "sm__warps_active_avg_pct" | "sm__warps_active.avg.pct_of_peak_sustained_active" => {
                self.sm__warps_active_avg_pct = val;
                true
            }
            _ => false,
        }
    }
}

fn parse_csv_row(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    current.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut current));
            }
            _ => current.push(c),
        }
    }
    fields.push(current);
    fields
}

fn parse_ncu_number(raw: &str) -> Option<f64> {
    let cleaned = raw.trim().replace(',', "");
    if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("n/a") {
        return None;
    }
    cleaned.parse::<f64>().ok()
}

fn looks_like_units_row(row: &[String]) -> bool {
    row.iter().any(|cell| {
        let c = cell.trim().to_ascii_lowercase();
        matches!(
            c.as_str(),
            "ns" | "us"
                | "ms"
                | "s"
                | "byte"
                | "bytes"
                | "kbyte"
                | "mbyte"
                | "cycle"
                | "cycle/s"
                | "hz"
                | "khz"
                | "mhz"
                | "ghz"
                | "%"
                | "inst"
                | "sector"
                | "register/thread"
                | "byte/block"
        )
    })
}

fn normalize_metric_name(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed == "sm__cycles_elapsed.avg.per_second"
        || trimmed == "dram__cycles_elapsed.avg.per_second"
        || trimmed == "sm__warps_active.avg.pct_of_peak_sustained_active"
    {
        return trimmed.to_string();
    }
    for suffix in [".sum", ".avg", ".max", ".min"] {
        if let Some(base) = trimmed.strip_suffix(suffix) {
            return base.to_string();
        }
    }
    trimmed.to_string()
}

fn duration_unit_to_ns(unit: &str) -> f64 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "" | "ns" | "nsecond" => 1.0,
        "us" | "µs" | "usecond" => 1e3,
        "ms" | "msecond" => 1e6,
        "s" | "second" => 1e9,
        _ => 1.0,
    }
}

fn freq_unit_to_hz(unit: &str) -> f64 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "" | "hz" | "cycle/s" | "cycle/second" => 1.0,
        "khz" | "kcycle/s" => 1e3,
        "mhz" | "mcycle/s" => 1e6,
        "ghz" | "gcycle/s" | "cycle/ns" => 1e9,
        "cycle/us" => 1e6,
        _ => 1.0,
    }
}

fn bytes_unit_scale(unit: &str) -> f64 {
    let u = unit.trim().to_ascii_lowercase();
    let base = u.split('/').next().unwrap_or("");
    match base {
        "" | "byte" | "bytes" | "b" => 1.0,
        "kbyte" | "kb" => 1e3,
        "kib" => 1024.0,
        "mbyte" | "mb" => 1e6,
        "mib" => 1024.0 * 1024.0,
        "gbyte" | "gb" => 1e9,
        "gib" => 1024.0 * 1024.0 * 1024.0,
        _ => 1.0,
    }
}

fn count_unit_scale(unit: &str) -> f64 {
    match unit.trim().to_ascii_lowercase().as_str() {
        "k" | "kinst" | "kcycle" => 1e3,
        "m" | "minst" | "mcycle" => 1e6,
        "g" | "ginst" | "gcycle" => 1e9,
        _ => 1.0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// Hardware physics limits and empirically calibrated peaks loaded from `.automation/peaks.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Peaks {
    pub gpu_key: String,
    pub sm_count: u32,
    pub fp16_flop_per_sm_clk: u32,
    pub l2_cache_bytes: usize,
    pub theoretical_fp16_tensor_tflops: f64,
    pub theoretical_dram_gbps: f64,
    pub calibrated_memcpy_gbps: f64,
    pub calibrated_hmma_tflops: f64,
    pub calibrated_l2_gbps: f64,
}

impl Peaks {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            AirError::Config(format!("Failed to read peaks file {}: {e}", path.display()))
        })?;
        Self::from_toml_str(&raw)
    }

    pub fn from_toml_str(toml_str: &str) -> Result<Self> {
        // Minimal zero-dependency parser for `[gpu.<key>.<section>]` tables in peaks.toml.
        let mut gpus: HashMap<String, HashMap<String, String>> = HashMap::new();
        let mut cur_gpu: Option<String> = None;
        let mut cur_sec: Option<String> = None;
        for raw_line in toml_str.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                let mut parts = header.trim().splitn(3, '.');
                match (parts.next(), parts.next(), parts.next()) {
                    (Some("gpu"), Some(key), Some(sec)) if !key.is_empty() && !sec.is_empty() => {
                        cur_gpu = Some(key.to_string());
                        cur_sec = Some(sec.to_string());
                        gpus.entry(key.to_string()).or_default();
                    }
                    _ => {
                        cur_gpu = None;
                        cur_sec = None;
                    }
                }
                continue;
            }
            if let (Some(gk), Some(sec)) = (&cur_gpu, &cur_sec) {
                if let Some((k, v)) = line.split_once('=') {
                    let full_key = format!("{sec}.{}", k.trim());
                    gpus.entry(gk.clone())
                        .or_default()
                        .insert(full_key, v.trim().replace('_', ""));
                }
            }
        }
        let (gpu_key, fields) = if let Some(f) = gpus.get("rtx3060_12gb") {
            ("rtx3060_12gb".to_string(), f)
        } else {
            gpus.iter()
                .next()
                .map(|(k, v)| (k.clone(), v))
                .ok_or_else(|| AirError::Config("peaks.toml has no [gpu.*] section".into()))?
        };
        let req_u32 = |k: &str| -> Result<u32> {
            fields
                .get(k)
                .ok_or_else(|| AirError::Config(format!("Invalid peaks.toml: missing {k}")))?
                .parse::<u32>()
                .map_err(|e| AirError::Config(format!("Invalid peaks.toml field {k}: {e}")))
        };
        let req_usize = |k: &str| -> Result<usize> {
            fields
                .get(k)
                .ok_or_else(|| AirError::Config(format!("Invalid peaks.toml: missing {k}")))?
                .parse::<usize>()
                .map_err(|e| AirError::Config(format!("Invalid peaks.toml field {k}: {e}")))
        };
        let req_f64 = |k: &str| -> Result<f64> {
            fields
                .get(k)
                .ok_or_else(|| AirError::Config(format!("Invalid peaks.toml: missing {k}")))?
                .parse::<f64>()
                .map_err(|e| AirError::Config(format!("Invalid peaks.toml field {k}: {e}")))
        };

        Ok(Self {
            gpu_key,
            sm_count: req_u32("arch.sm_count")?,
            fp16_flop_per_sm_clk: req_u32("throughput.tensor_fp16_fp32acc_flop_per_sm_clk")?,
            l2_cache_bytes: req_usize("arch.l2_cache_bytes")?,
            theoretical_fp16_tensor_tflops: req_f64("theoretical.fp16_tensor_tflops")?,
            theoretical_dram_gbps: req_f64("theoretical.dram_gbps")?,
            calibrated_memcpy_gbps: req_f64("calibrated.memcpy_copy_gbps")?,
            calibrated_hmma_tflops: req_f64("calibrated.hmma_fp16_fp32acc_tflops")?,
            calibrated_l2_gbps: req_f64("calibrated.l2_read_gbps")?,
        })
    }
}

/// CUDA-event kernel timer returning average microseconds per iteration.
///
/// The `cuda_event_synchronize(stop)` call is mandatory so CPU launch latency is
/// never mistaken for GPU execution time.
pub fn time_kernel<F: FnMut()>(mut launch: F, warmup: usize, iters: usize) -> Result<f64> {
    if iters == 0 {
        return Err(AirError::Config("time_kernel requires iters > 0".into()));
    }
    for _ in 0..warmup {
        launch();
    }
    cuda_device_synchronize()?;
    let start = CudaEvent::new()?;
    let stop = CudaEvent::new()?;
    cuda_event_record(start.raw(), std::ptr::null_mut())?;
    for _ in 0..iters {
        launch();
    }
    cuda_event_record(stop.raw(), std::ptr::null_mut())?;
    cuda_event_synchronize(stop.raw())?;
    let elapsed_ms = cuda_event_elapsed_ms(start.raw(), stop.raw())?;
    Ok((elapsed_ms as f64 * 1000.0) / iters as f64)
}

/// Independent work-accounting check against MMA/FMA instruction counts (catches truncated K-loops).
pub fn verify_work_done(m: &NcuMeasurement, shape: GemmShape) -> Result<()> {
    let mma_tiles = (shape.m as u128) * (shape.n as u128) * (shape.k as u128) / (16 * 8 * 16);
    if mma_tiles == 0 {
        return Err(AirError::Config(format!(
            "GemmShape {:?} yields zero 16x8x16 MMA tiles",
            shape
        )));
    }
    let required_mma = mma_tiles as u64;
    let actual = m.sm__inst_executed_pipe_tensor_op_hmma + m.sm__inst_executed_pipe_fma / 32;
    let ratio = actual as f64 / required_mma as f64;
    if ratio <= 0.95 {
        return Err(AirError::Hal(format!(
            "INCOMPLETE KERNEL: executed {:.1}% of required MACs. Expected {} mma, saw {}. Check K-loop bounds and warp tiling.",
            ratio * 100.0,
            required_mma,
            actual
        )));
    }
    Ok(())
}

/// G1 Physics, units-consistency, register-spill, and L2-contamination gate.
pub fn gate(m: &NcuMeasurement, p: &Peaks, shape: Option<GemmShape>) -> Result<()> {
    if p.calibrated_memcpy_gbps <= 0.0
        || p.calibrated_hmma_tflops <= 0.0
        || p.calibrated_l2_gbps <= 0.0
    {
        return Err(AirError::Hal(
            "UNCALIBRATED DEVICE: run air-bench --calibrate-peaks".into(),
        ));
    }

    if m.gpu__time_duration_ns == 0 || m.sm__cycles_elapsed_per_sec <= 0.0 {
        return Err(AirError::Hal(
            "INVALID MEASUREMENT: zero gpu__time_duration_ns or sm__cycles_elapsed_per_sec".into(),
        ));
    }

    let sm_hz = m.sm__cycles_elapsed_per_sec;
    let tc_ceiling = p.sm_count as f64 * p.fp16_flop_per_sm_clk as f64 * sm_hz;
    let dram_ceiling = p.theoretical_dram_gbps * 1e9;

    let gbps =
        (m.dram__bytes_read + m.dram__bytes_write) as f64 / (m.gpu__time_duration_ns as f64 * 1e-9);
    if gbps > dram_ceiling * 1.05 {
        return Err(AirError::Hal(format!(
            "PHYSICS: {:.1} GB/s > {:.1} GB/s",
            gbps / 1e9,
            dram_ceiling / 1e9
        )));
    }

    if gbps > p.calibrated_memcpy_gbps * 1e9 * 1.10 {
        tracing::warn!(
            "Likely L2 hits counted as DRAM ({:.1} GB/s > 1.10x calibrated memcpy {:.1} GB/s). calibrated L2 = {:.0} GB/s",
            gbps / 1e9,
            p.calibrated_memcpy_gbps,
            p.calibrated_l2_gbps
        );
    }

    if m.local_load_bytes + m.local_store_bytes > 0 {
        return Err(AirError::Hal(format!(
            "REGISTER SPILL: local_load_bytes={} + local_store_bytes={}",
            m.local_load_bytes, m.local_store_bytes
        )));
    }

    let cycle_us = m.sm__cycles_elapsed as f64 / sm_hz * 1e6;
    let reported_us = m.gpu__time_duration_ns as f64 / 1000.0;
    if (cycle_us - reported_us).abs() / reported_us >= 0.05 {
        return Err(AirError::Hal(format!(
            "UNITS BUG: cycles imply {cycle_us:.2} us, duration says {reported_us:.2} us"
        )));
    }

    if let Some(s) = shape {
        verify_work_done(m, s)?;
        let total_flops = 2.0 * (s.m as f64) * (s.n as f64) * (s.k as f64);
        let min_floor_us = (total_flops / tc_ceiling) * 1e6;
        if reported_us < min_floor_us * 0.95 {
            return Err(AirError::Hal(format!(
                "PHYSICS: reported {reported_us:.2} us < physical TC floor {min_floor_us:.2} us"
            )));
        }
    }

    Ok(())
}

// Embedded sm_80 PTX microbenchmarks for L2 read bandwidth and FP16 tensor-core HMMA peak.
const CALIBRATION_PTX: &str = r#"
.version 7.0
.target sm_80
.address_size 64

.visible .entry l2_read_bw_kernel(
    .param .u64 param_ptr,
    .param .u64 param_out,
    .param .u32 param_num_vec4,
    .param .u32 param_passes
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<8>;

    ld.param.u64 %rd1, [param_ptr];
    ld.param.u64 %rd2, [param_out];
    ld.param.u32 %r1, [param_num_vec4];
    ld.param.u32 %r2, [param_passes];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;     // tid
    mov.u32 %r7, %nctaid.x;
    mul.lo.u32 %r8, %r7, %r4;          // stride
    mul.lo.u32 %r23, %r8, 2;           // step = 2 * stride

    mov.u32 %r9, 0;                    // acc0
    mov.u32 %r10, 0;                   // acc1
    mov.u32 %r11, 0;                   // acc2
    mov.u32 %r12, 0;                   // acc3
    mov.u32 %r13, 0;                   // pass = 0

    setp.ge.u32 %p1, %r13, %r2;
    @%p1 bra L2_DONE;

L2_PASS:
    mov.u32 %r14, %r6;                 // idx = tid
    setp.ge.u32 %p1, %r14, %r1;
    @%p1 bra L2_PASS_NEXT;

L2_INNER:
    mul.wide.u32 %rd3, %r14, 16;
    add.u64 %rd4, %rd1, %rd3;
    mul.wide.u32 %rd5, %r8, 16;
    add.u64 %rd6, %rd4, %rd5;

    ld.global.cg.v4.u32 {%r15, %r16, %r17, %r18}, [%rd4];
    ld.global.cg.v4.u32 {%r19, %r20, %r21, %r22}, [%rd6];

    xor.b32 %r9, %r9, %r15;
    xor.b32 %r10, %r10, %r16;
    xor.b32 %r11, %r11, %r17;
    xor.b32 %r12, %r12, %r18;
    xor.b32 %r9, %r9, %r19;
    xor.b32 %r10, %r10, %r20;
    xor.b32 %r11, %r11, %r21;
    xor.b32 %r12, %r12, %r22;

    add.u32 %r14, %r14, %r23;
    setp.lt.u32 %p1, %r14, %r1;
    @%p1 bra L2_INNER;

L2_PASS_NEXT:
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p1, %r13, %r2;
    @%p1 bra L2_PASS;

L2_DONE:
    xor.b32 %r15, %r9, %r10;
    xor.b32 %r15, %r15, %r11;
    xor.b32 %r15, %r15, %r12;
    setp.eq.u32 %p1, %r15, 0x13572468;
    @%p1 st.global.u32 [%rd2], %r9;
    ret;
}

.visible .entry hmma_peak_kernel(
    .param .u64 param_out,
    .param .u32 param_iters
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .f32 %f<20>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd1, [param_out];
    ld.param.u32 %r1, [param_iters];

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;
    // Small positive fp16 pairs seeded by lane id so constant folding cannot occur.
    or.b32 %r4, %r3, 0x04000400;
    mov.b32 %r5, 0x04000400;
    mov.b32 %r6, 0x04000400;
    mov.b32 %r7, 0x04000400;
    mov.b32 %r8, 0x04000400;
    mov.b32 %r9, 0x04000400;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.f32 %f9, 0f00000000;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;

    mov.u32 %r10, 0;
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra HMMA_DONE;

HMMA_LOOP:
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f0, %f1, %f2, %f3}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%f0, %f1, %f2, %f3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f4, %f5, %f6, %f7}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%f4, %f5, %f6, %f7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f8, %f9, %f10, %f11}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%f8, %f9, %f10, %f11};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f12, %f13, %f14, %f15}, {%r4, %r5, %r6, %r7}, {%r8, %r9}, {%f12, %f13, %f14, %f15};
    add.u32 %r10, %r10, 1;
    setp.lt.u32 %p1, %r10, %r1;
    @%p1 bra HMMA_LOOP;

HMMA_DONE:
    add.f32 %f16, %f0, %f4;
    add.f32 %f17, %f8, %f12;
    add.f32 %f18, %f16, %f17;
    setp.eq.f32 %p2, %f18, 0fC7C35000; // -100000.0f
    @%p2 st.global.f32 [%rd1], %f18;
    ret;
}
"#;

struct CudaBuffer(*mut c_void);

impl CudaBuffer {
    fn alloc(bytes: usize) -> Result<Self> {
        Ok(Self(cuda_malloc(bytes)?))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = cuda_free(self.0);
            self.0 = std::ptr::null_mut();
        }
    }
}

struct CudaModuleGuard(*mut c_void);

impl Drop for CudaModuleGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = cu_module_unload(self.0);
            self.0 = std::ptr::null_mut();
        }
    }
}

/// Run real GPU microbenchmarks on the active CUDA device and persist calibrated
/// `[gpu.<key>.calibrated]` peaks to `peaks_path`.
pub fn calibrate_peaks(peaks_path: &Path) -> Result<Peaks> {
    let ctx = CudaContext::new(0)?;
    let props = ctx.device_props().clone();
    let existing_raw = std::fs::read_to_string(peaks_path).map_err(|e| {
        AirError::Config(format!(
            "Failed to read peaks file {}: {e}",
            peaks_path.display()
        ))
    })?;
    let mut peaks = Peaks::from_toml_str(&existing_raw)?;

    // 1. Large device-to-device memcpy (128 MiB -> 256 MiB DRAM read+write per call).
    let copy_bytes: usize = 128 * 1024 * 1024;
    let src = CudaBuffer::alloc(copy_bytes)?;
    let dst = CudaBuffer::alloc(copy_bytes)?;
    cuda_memset(src.as_ptr(), 0x5a, copy_bytes)?;
    cuda_memset(dst.as_ptr(), 0, copy_bytes)?;

    let memcpy_us = peak_time_kernel(
        || {
            let _ = cuda_memcpy_dtod(dst.as_ptr(), src.as_ptr(), copy_bytes);
        },
        5,
        20,
        5,
    )?;
    let memcpy_copy_gbps = (2.0 * copy_bytes as f64) / (memcpy_us * 1e-6) / 1e9;
    drop(src);
    drop(dst);

    // Load embedded PTX module for L2 and HMMA microbenchmarks.
    let module = cu_module_load_ptx(CALIBRATION_PTX.as_bytes())?;
    let _module_guard = CudaModuleGuard(module);
    let l2_fn = cu_module_get_function(module, "l2_read_bw_kernel")?;
    let hmma_fn = cu_module_get_function(module, "hmma_peak_kernel")?;

    let sm_count = props.sm_count.max(1) as u32;

    // 2. L2-resident read bandwidth (half of L2 cache so working set fits cleanly in L2).
    let l2_grid = (sm_count * 6, 1, 1);
    let l2_block = (256, 1, 1);
    let chunk_vec4 = (l2_grid.0 * l2_block.0 * 2) as usize;
    let max_vec4 = (props.l2_cache_bytes.max(1024 * 1024) as usize / 2) / 16;
    let num_vec4_usize = ((max_vec4 / chunk_vec4).max(1)) * chunk_vec4;
    let l2_target = num_vec4_usize * 16;
    let num_vec4 = num_vec4_usize as u32;
    let passes: u32 = 512;
    let l2_buf = CudaBuffer::alloc(l2_target)?;
    let sink_buf = CudaBuffer::alloc(64)?;
    cuda_memset(l2_buf.as_ptr(), 0x33, l2_target)?;
    cuda_memset(sink_buf.as_ptr(), 0, 64)?;

    let mut ptr_arg = l2_buf.as_ptr();
    let mut sink_arg = sink_buf.as_ptr();
    let mut vec4_arg = num_vec4;
    let mut passes_arg = passes;

    let l2_us = peak_time_kernel(
        || {
            let mut params: [*mut c_void; 4] = [
                &mut ptr_arg as *mut *mut c_void as *mut c_void,
                &mut sink_arg as *mut *mut c_void as *mut c_void,
                &mut vec4_arg as *mut u32 as *mut c_void,
                &mut passes_arg as *mut u32 as *mut c_void,
            ];
            let _ = cu_launch_kernel(
                l2_fn,
                l2_grid,
                l2_block,
                0,
                std::ptr::null_mut(),
                &mut params,
            );
        },
        5,
        15,
        5,
    )?;
    let l2_total_bytes = (num_vec4 as f64) * 16.0 * (passes as f64);
    let l2_read_gbps = l2_total_bytes / (l2_us * 1e-6) / 1e9;
    drop(l2_buf);

    // 3. Dense FP16 Tensor-Core HMMA peak (m16n8k16 f32.f16.f16.f32).
    let hmma_blocks = sm_count * 8;
    let warps_per_block: u32 = 4;
    let threads_per_block = warps_per_block * 32;
    let k_iters: u32 = 4096;
    let mut hmma_out_arg = sink_buf.as_ptr();
    let mut iters_arg = k_iters;

    let hmma_us = peak_time_kernel(
        || {
            let mut params: [*mut c_void; 2] = [
                &mut hmma_out_arg as *mut *mut c_void as *mut c_void,
                &mut iters_arg as *mut u32 as *mut c_void,
            ];
            let _ = cu_launch_kernel(
                hmma_fn,
                (hmma_blocks, 1, 1),
                (threads_per_block, 1, 1),
                0,
                std::ptr::null_mut(),
                &mut params,
            );
        },
        5,
        15,
        5,
    )?;
    let total_warps = (hmma_blocks as f64) * (warps_per_block as f64);
    let mmas_per_iter = 4.0;
    let flops_per_mma = (2 * 16 * 8 * 16) as f64;
    let hmma_total_flops = total_warps * mmas_per_iter * (k_iters as f64) * flops_per_mma;
    let hmma_fp16_fp32acc_tflops = hmma_total_flops / (hmma_us * 1e-6) / 1e12;

    let updated = update_calibrated_toml(
        &existing_raw,
        &peaks.gpu_key,
        round2(memcpy_copy_gbps),
        round2(hmma_fp16_fp32acc_tflops),
        round2(l2_read_gbps),
    )?;
    std::fs::write(peaks_path, &updated).map_err(|e| {
        AirError::Config(format!(
            "Failed to write calibrated peaks to {}: {e}",
            peaks_path.display()
        ))
    })?;

    peaks = Peaks::from_toml_str(&updated)?;
    Ok(peaks)
}

/// Runs `bursts` independent timed measurement bursts after clock warmup and returns the
/// fastest burst average (peak ceiling resistant to transient OS/driver scheduling jitter).
fn peak_time_kernel<F: FnMut()>(
    mut f: F,
    warmup: usize,
    iters: usize,
    bursts: usize,
) -> Result<f64> {
    let mut best = f64::INFINITY;
    for b in 0..bursts.max(1) {
        let w = if b == 0 { warmup } else { 2 };
        let us = time_kernel(&mut f, w, iters)?;
        if us < best {
            best = us;
        }
    }
    Ok(best)
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn update_calibrated_toml(
    raw: &str,
    gpu_key: &str,
    memcpy_gbps: f64,
    hmma_tflops: f64,
    l2_gbps: f64,
) -> Result<String> {
    let target_header = format!("[gpu.{gpu_key}.calibrated]");
    let mut in_target = false;
    let mut found_section = false;
    let mut replaced_memcpy = false;
    let mut replaced_hmma = false;
    let mut replaced_l2 = false;
    let mut out_lines: Vec<String> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if in_target {
                append_missing_calibrated(
                    &mut out_lines,
                    &mut replaced_memcpy,
                    &mut replaced_hmma,
                    &mut replaced_l2,
                    memcpy_gbps,
                    hmma_tflops,
                    l2_gbps,
                );
            }
            in_target = trimmed == target_header;
            if in_target {
                found_section = true;
            }
            out_lines.push(line.to_string());
            continue;
        }

        if in_target {
            if is_toml_key(trimmed, "memcpy_copy_gbps") {
                out_lines.push(replace_toml_value(line, &format!("{memcpy_gbps:.2}")));
                replaced_memcpy = true;
                continue;
            }
            if is_toml_key(trimmed, "hmma_fp16_fp32acc_tflops") {
                out_lines.push(replace_toml_value(line, &format!("{hmma_tflops:.2}")));
                replaced_hmma = true;
                continue;
            }
            if is_toml_key(trimmed, "l2_read_gbps") {
                out_lines.push(replace_toml_value(line, &format!("{l2_gbps:.2}")));
                replaced_l2 = true;
                continue;
            }
        }
        out_lines.push(line.to_string());
    }

    if in_target {
        append_missing_calibrated(
            &mut out_lines,
            &mut replaced_memcpy,
            &mut replaced_hmma,
            &mut replaced_l2,
            memcpy_gbps,
            hmma_tflops,
            l2_gbps,
        );
    }

    if !found_section {
        return Err(AirError::Config(format!(
            "Missing section {target_header} in peaks.toml"
        )));
    }

    let mut result = out_lines.join("\n");
    if raw.ends_with('\n') {
        result.push('\n');
    }
    Peaks::from_toml_str(&result)?;
    Ok(result)
}

fn is_toml_key(trimmed_line: &str, key: &str) -> bool {
    if let Some(rest) = trimmed_line.strip_prefix(key) {
        let rest = rest.trim_start();
        return rest.starts_with('=');
    }
    false
}

fn replace_toml_value(line: &str, new_val: &str) -> String {
    let Some(eq_pos) = line.find('=') else {
        return line.to_string();
    };
    let lhs = &line[..=eq_pos];
    let rhs = &line[eq_pos + 1..];
    if let Some(hash_pos) = rhs.find('#') {
        let comment = &rhs[hash_pos..];
        let val_slot_width = hash_pos;
        let formatted = format!(" {new_val}");
        if formatted.len() < val_slot_width {
            let pad = " ".repeat(val_slot_width - formatted.len());
            format!("{lhs}{formatted}{pad}{comment}")
        } else {
            format!("{lhs} {new_val} {comment}")
        }
    } else {
        format!("{lhs} {new_val}")
    }
}

fn append_missing_calibrated(
    out_lines: &mut Vec<String>,
    replaced_memcpy: &mut bool,
    replaced_hmma: &mut bool,
    replaced_l2: &mut bool,
    memcpy_gbps: f64,
    hmma_tflops: f64,
    l2_gbps: f64,
) {
    if !*replaced_memcpy {
        out_lines.push(format!("memcpy_copy_gbps = {memcpy_gbps:.2}"));
        *replaced_memcpy = true;
    }
    if !*replaced_hmma {
        out_lines.push(format!("hmma_fp16_fp32acc_tflops = {hmma_tflops:.2}"));
        *replaced_hmma = true;
    }
    if !*replaced_l2 {
        out_lines.push(format!("l2_read_gbps = {l2_gbps:.2}"));
        *replaced_l2 = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn calibrated_peaks() -> Peaks {
        Peaks {
            gpu_key: "rtx3060_12gb".into(),
            sm_count: 28,
            fp16_flop_per_sm_clk: 512,
            l2_cache_bytes: 3_145_728,
            theoretical_fp16_tensor_tflops: 25.48,
            theoretical_dram_gbps: 360.05,
            calibrated_memcpy_gbps: 315.0,
            calibrated_hmma_tflops: 23.2,
            calibrated_l2_gbps: 1850.0,
        }
    }

    fn valid_prefill_measurement(shape: GemmShape) -> NcuMeasurement {
        // M=512, N=4096, K=4096 => 1.718e10 FLOPs, 4_194_304 MMA instructions.
        // At 1.777 GHz and ~17 TFLOPS -> ~1000 us = 1_000_000 ns.
        let sm_hz = 1.777e9_f64;
        let duration_ns = 1_000_000_u64;
        let sm_cycles = (duration_ns as f64 * 1e-9 * sm_hz).round() as u64;
        let required_mma = (shape.m * shape.n * shape.k) as u64 / (16 * 8 * 16);
        NcuMeasurement {
            gpu__time_duration_ns: duration_ns,
            sm__cycles_elapsed: sm_cycles,
            sm__cycles_elapsed_per_sec: sm_hz,
            dram__bytes_read: 16_000_000,
            dram__bytes_write: 4_000_000,
            dram__cycles_elapsed_per_sec: 7.5e9,
            lts__t_sectors_srcunit_tex_op_read_lookup_hit: 1000,
            lts__t_sectors_srcunit_tex_op_read_lookup_miss: 200,
            sm__inst_executed_pipe_tensor_op_hmma: required_mma,
            sm__inst_executed_pipe_fma: 0,
            local_load_bytes: 0,
            local_store_bytes: 0,
            l1tex__data_bank_conflicts_pipe_lsu_mem_shared: 0,
            launch__registers_per_thread: 64,
            launch__shared_mem_per_block: 16384,
            sm__warps_active_avg_pct: 66.0,
        }
    }

    #[test]
    fn test_uncalibrated_peaks_fails_closed() {
        let uncalibrated_toml = r#"
[gpu.rtx3060_12gb.arch]
sm_count = 28
l2_cache_bytes = 3145728

[gpu.rtx3060_12gb.throughput]
tensor_fp16_fp32acc_flop_per_sm_clk = 512

[gpu.rtx3060_12gb.theoretical]
fp16_tensor_tflops = 25.48
dram_gbps = 360.05

[gpu.rtx3060_12gb.calibrated]
memcpy_copy_gbps = 0.0
hmma_fp16_fp32acc_tflops = 0.0
l2_read_gbps = 0.0
"#;
        let peaks = Peaks::from_toml_str(uncalibrated_toml).expect("parse uncalibrated peaks");
        let shape = GemmShape {
            m: 512,
            n: 4096,
            k: 4096,
        };
        let m = valid_prefill_measurement(shape);
        let err = gate(&m, &peaks, Some(shape)).unwrap_err();
        assert!(
            err.to_string().contains("UNCALIBRATED DEVICE"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_units_bug_10x_fails_gate() {
        let peaks = calibrated_peaks();
        let shape = GemmShape {
            m: 512,
            n: 4096,
            k: 4096,
        };
        let mut m = valid_prefill_measurement(shape);
        // Simulate 10x units bug in gpu__time_duration_ns vs sm__cycles_elapsed
        m.gpu__time_duration_ns *= 10;
        let err = gate(&m, &peaks, Some(shape)).unwrap_err();
        assert!(
            err.to_string().contains("UNITS BUG"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_truncated_k_loop_fails_verify_work_done() {
        let peaks = calibrated_peaks();
        let shape = GemmShape {
            m: 512,
            n: 4096,
            k: 4096,
        };
        let mut m = valid_prefill_measurement(shape);
        // Truncated K-loop: 40,960 executed vs 4,194,304 required
        m.sm__inst_executed_pipe_tensor_op_hmma = 40_960;
        let err = gate(&m, &peaks, Some(shape)).unwrap_err();
        assert!(
            err.to_string().contains("INCOMPLETE KERNEL"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_register_spill_fails_gate() {
        let peaks = calibrated_peaks();
        let shape = GemmShape {
            m: 512,
            n: 4096,
            k: 4096,
        };
        let mut m = valid_prefill_measurement(shape);
        m.local_load_bytes = 64;
        let err = gate(&m, &peaks, Some(shape)).unwrap_err();
        assert!(
            err.to_string().contains("REGISTER SPILL"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_physical_floor_rejects_impossible_speedup() {
        let peaks = calibrated_peaks();
        let shape = GemmShape {
            m: 512,
            n: 4096,
            k: 4096,
        };
        let mut m = valid_prefill_measurement(shape);
        // Physical TC floor is ~674 us; claim 100 us with matching cycles
        m.gpu__time_duration_ns = 100_000;
        m.sm__cycles_elapsed = (100_000e-9 * m.sm__cycles_elapsed_per_sec).round() as u64;
        let err = gate(&m, &peaks, Some(shape)).unwrap_err();
        assert!(
            err.to_string().contains("PHYSICS"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn test_ncu_csv_parser_long_and_wide() {
        let long_csv = r#"==PROF== Connected to process 1234
"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"
"0","gemm_v3","gpu__time_duration.sum","us","1,000.0"
"0","gemm_v3","sm__cycles_elapsed.sum","cycle","1,777,000"
"0","gemm_v3","sm__cycles_elapsed.avg.per_second","GHz","1.777"
"0","gemm_v3","dram__bytes_read.sum","Mbyte","16.0"
"0","gemm_v3","dram__bytes_write.sum","Mbyte","4.0"
"0","gemm_v3","dram__cycles_elapsed.avg.per_second","GHz","7.5"
"0","gemm_v3","lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum","sector","1,000"
"0","gemm_v3","lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum","sector","200"
"0","gemm_v3","sm__inst_executed_pipe_tensor_op_hmma.sum","inst","4,194,304"
"0","gemm_v3","sm__inst_executed_pipe_fma.sum","inst","0"
"0","gemm_v3","l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum","byte","0"
"0","gemm_v3","l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum","byte","0"
"0","gemm_v3","l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum","conflict","0"
"0","gemm_v3","launch__registers_per_thread","register/thread","64"
"0","gemm_v3","launch__shared_mem_per_block","Kbyte","16.384"
"0","gemm_v3","sm__warps_active.avg.pct_of_peak_sustained_active","%","66.0"
"#;
        let parsed = NcuMeasurement::from_ncu_csv(long_csv).expect("parse long ncu csv");
        assert_eq!(parsed.gpu__time_duration_ns, 1_000_000);
        assert_eq!(parsed.sm__cycles_elapsed, 1_777_000);
        assert!((parsed.sm__cycles_elapsed_per_sec - 1.777e9).abs() < 1.0);
        assert_eq!(parsed.dram__bytes_read, 16_000_000);
        assert_eq!(parsed.dram__bytes_write, 4_000_000);
        assert_eq!(parsed.sm__inst_executed_pipe_tensor_op_hmma, 4_194_304);
        assert_eq!(parsed.launch__registers_per_thread, 64);
        assert_eq!(parsed.launch__shared_mem_per_block, 16384);
        assert!((parsed.sm__warps_active_avg_pct - 66.0).abs() < 1e-6);

        let peaks = calibrated_peaks();
        gate(
            &parsed,
            &peaks,
            Some(GemmShape {
                m: 512,
                n: 4096,
                k: 4096,
            }),
        )
        .expect("valid parsed ncu measurement should pass G1 gate");

        let wide_csv = "\
gpu__time_duration.sum,sm__cycles_elapsed.sum,sm__cycles_elapsed.avg.per_second,dram__bytes_read.sum,dram__bytes_write.sum,sm__inst_executed_pipe_tensor_op_hmma.sum,local_load_bytes,local_store_bytes\n\
ns,cycle,Hz,byte,byte,inst,byte,byte\n\
1000000,1777000,1777000000,16000000,4000000,4194304,0,0\n";
        let parsed_wide = NcuMeasurement::from_ncu_csv(wide_csv).expect("parse wide ncu csv");
        assert_eq!(parsed_wide.gpu__time_duration_ns, 1_000_000);
        assert_eq!(parsed_wide.sm__cycles_elapsed, 1_777_000);
        assert_eq!(parsed_wide.dram__bytes_read, 16_000_000);
        assert_eq!(parsed_wide.sm__inst_executed_pipe_tensor_op_hmma, 4_194_304);
    }

    #[test]
    fn test_real_time_kernel_and_calibrate_peaks_on_rtx3060() {
        let Ok(_ctx) = CudaContext::new(0) else {
            return; // Skip cleanly on CPU-only CI runners without CUDA driver.
        };
        let buf = CudaBuffer::alloc(1024 * 1024).expect("cudaMalloc");
        let us = time_kernel(
            || {
                let _ = cuda_memset(buf.as_ptr(), 0x11, 1024 * 1024);
            },
            2,
            10,
        )
        .expect("time_kernel");
        assert!(us > 0.0, "expected positive microseconds, got {us}");

        // Calibrate into a temporary copy of .automation/peaks.toml so unit tests remain hermetic.
        let repo_peaks =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.automation/peaks.toml");
        if std::env::var("AIR_WRITE_REPO_PEAKS").as_deref() == Ok("1") {
            let repo_calibrated = calibrate_peaks(&repo_peaks).expect("calibrate repo peaks.toml");
            assert!(repo_calibrated.calibrated_memcpy_gbps > 150.0);
        }
        let template = std::fs::read_to_string(&repo_peaks).expect("read .automation/peaks.toml");
        let uncalibrated_template =
            update_calibrated_toml(&template, "rtx3060_12gb", 0.0, 0.0, 0.0)
                .expect("reset temp peaks to 0.0");
        let tmp_path =
            std::env::temp_dir().join(format!("air_bench_peaks_test_{}.toml", std::process::id()));
        std::fs::write(&tmp_path, uncalibrated_template).expect("write temp peaks.toml");

        let peaks = calibrate_peaks(&tmp_path).expect("calibrate_peaks");
        let _ = std::fs::remove_file(&tmp_path);

        println!(
            "RTX 3060 Calibrated: memcpy={:.2} GB/s, hmma={:.2} TFLOPS, l2={:.2} GB/s",
            peaks.calibrated_memcpy_gbps, peaks.calibrated_hmma_tflops, peaks.calibrated_l2_gbps
        );
        assert!(peaks.calibrated_memcpy_gbps > 150.0);
        assert!(peaks.calibrated_hmma_tflops > 10.0);
        assert!(peaks.calibrated_l2_gbps > 500.0);
    }
}
