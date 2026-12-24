use crate::paged_cache::{PagedKvCache, PhysicalBlockId};
use crate::sinks::AttentionSinkManager;
use air_core::error::{AirError, Result};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;

/// Page alignment required for Linux `O_DIRECT` NVMe block transfers.
pub const DIRECT_IO_ALIGN: usize = 4096;
const MAX_PREFETCH_ENTRIES: usize = 64;

#[inline]
fn align_up(n: usize, align: usize) -> Result<usize> {
    n.div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| AirError::Ice("Aligned transfer size overflow".into()))
}

struct AlignedBuffer {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedBuffer {
    fn new(min_len: usize) -> Result<Self> {
        let len = align_up(min_len.max(DIRECT_IO_ALIGN), DIRECT_IO_ALIGN)?;
        if len == 0 {
            return Err(AirError::Ice("AlignedBuffer cannot be zero-sized".into()));
        }
        let layout = Layout::from_size_align(len, DIRECT_IO_ALIGN)
            .map_err(|e| AirError::Ice(format!("AlignedBuffer layout failed: {e}")))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(AirError::Ice("AlignedBuffer allocation failed".into()));
        }
        Ok(Self { ptr, layout })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

#[cfg(target_os = "linux")]
const O_DIRECT_FLAG: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) {
    0x10000
} else if cfg!(any(
    target_arch = "x86_64",
    target_arch = "x86",
    target_arch = "riscv64"
)) {
    0x4000
} else {
    0
};

fn read_at_file(file: &File, direct_io: bool, offset: u64, buffer: &mut [u8]) -> Result<()> {
    if direct_io && !buffer.is_empty() {
        let aligned_off = (offset / DIRECT_IO_ALIGN as u64) * DIRECT_IO_ALIGN as u64;
        let head_skip = (offset - aligned_off) as usize;
        let span = head_skip
            .checked_add(buffer.len())
            .ok_or_else(|| AirError::Ice("Direct read span overflow".into()))?;
        let total = align_up(span, DIRECT_IO_ALIGN)?;
        let mut abuf = AlignedBuffer::new(total)?;
        #[cfg(unix)]
        {
            file.read_exact_at(&mut abuf.as_mut_slice()[..total], aligned_off)
                .map_err(|e| AirError::Ice(format!("Spill direct read failed: {e}")))?;
        }
        #[cfg(not(unix))]
        {
            raw_read_at(file, aligned_off, &mut abuf.as_mut_slice()[..total])?;
        }
        buffer.copy_from_slice(&abuf.as_slice()[head_skip..head_skip + buffer.len()]);
        return Ok(());
    }
    raw_read_at(file, offset, buffer)
}

fn raw_read_at(file: &File, offset: u64, buffer: &mut [u8]) -> Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buffer, offset)
            .map_err(|e| AirError::Ice(format!("Spill read failed: {e}")))?;
        Ok(())
    }
    #[cfg(windows)]
    {
        let mut cur = offset;
        let mut remaining = buffer;
        while !remaining.is_empty() {
            let n = file
                .seek_read(remaining, cur)
                .map_err(|e| AirError::Ice(format!("Spill read failed: {e}")))?;
            if n == 0 {
                return Err(AirError::Ice("Spill read failed: unexpected EOF".into()));
            }
            cur += n as u64;
            remaining = &mut remaining[n..];
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| AirError::Ice(format!("Spill seek failed: {e}")))?;
        f.read_exact(buffer)
            .map_err(|e| AirError::Ice(format!("Spill read failed: {e}")))?;
        Ok(())
    }
}

type PrefetchCache = Arc<Mutex<HashMap<u64, Vec<u8>>>>;

pub struct NvmeSpillManager {
    spill_file_path: PathBuf,
    file: Arc<File>,
    direct_io: bool,
    prefetch_tx: Option<mpsc::Sender<(u64, usize)>>,
    prefetch_cache: PrefetchCache,
    prefetch_cancel: Arc<AtomicBool>,
    prefetch_worker: Option<JoinHandle<()>>,
}

impl Drop for NvmeSpillManager {
    fn drop(&mut self) {
        self.prefetch_cancel.store(true, Ordering::Relaxed);
        self.prefetch_tx.take();
        if let Some(h) = self.prefetch_worker.take() {
            let _ = h.join();
        }
    }
}

impl NvmeSpillManager {
    pub fn new(spill_dir: PathBuf) -> Result<Self> {
        Self::new_with_direct_io(spill_dir, false)
    }

    /// Opens the spill backing file, requesting Linux `O_DIRECT` when `direct_io` is true
    /// (gracefully falls back to buffered I/O on filesystems that reject `O_DIRECT`, e.g. `tmpfs`).
    pub fn new_with_direct_io(spill_dir: PathBuf, direct_io: bool) -> Result<Self> {
        std::fs::create_dir_all(&spill_dir)?;
        let spill_file_path = spill_dir.join("kv_cache_spill.bin");

        let (file, active_direct) = {
            #[cfg(target_os = "linux")]
            {
                if direct_io && O_DIRECT_FLAG != 0 {
                    use std::os::unix::fs::OpenOptionsExt;
                    match File::options()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .custom_flags(O_DIRECT_FLAG)
                        .open(&spill_file_path)
                    {
                        Ok(f) => (f, true),
                        Err(e) if matches!(e.raw_os_error(), Some(22) | Some(95)) => (
                            File::options()
                                .read(true)
                                .write(true)
                                .create(true)
                                .truncate(true)
                                .open(&spill_file_path)?,
                            false,
                        ),
                        Err(e) => return Err(e.into()),
                    }
                } else {
                    (
                        File::options()
                            .read(true)
                            .write(true)
                            .create(true)
                            .truncate(true)
                            .open(&spill_file_path)?,
                        false,
                    )
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = direct_io;
                (
                    File::options()
                        .read(true)
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(&spill_file_path)?,
                    false,
                )
            }
        };

        Ok(Self {
            spill_file_path,
            file: Arc::new(file),
            direct_io: active_direct,
            prefetch_tx: None,
            prefetch_cache: Arc::new(Mutex::new(HashMap::new())),
            prefetch_cancel: Arc::new(AtomicBool::new(false)),
            prefetch_worker: None,
        })
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    /// Starts the background prefetch worker thread so NVMe reads overlap compute.
    pub fn enable_prefetch(&mut self) {
        if self.prefetch_worker.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel::<(u64, usize)>();
        let file = Arc::clone(&self.file);
        let cache = Arc::clone(&self.prefetch_cache);
        let cancel = Arc::clone(&self.prefetch_cancel);
        let direct = self.direct_io;
        let handle = std::thread::spawn(move || {
            while let Ok((offset, len)) = rx.recv() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if len == 0 {
                    continue;
                }
                let mut buf = vec![0u8; len];
                if read_at_file(&file, direct, offset, &mut buf).is_ok() {
                    if let Ok(mut g) = cache.lock() {
                        if g.len() >= MAX_PREFETCH_ENTRIES {
                            if let Some(evict_k) = g.keys().next().copied() {
                                g.remove(&evict_k);
                            }
                        }
                        g.insert(offset, buf);
                    }
                }
            }
        });
        self.prefetch_tx = Some(tx);
        self.prefetch_worker = Some(handle);
    }

    /// Queues an asynchronous background prefetch for `(block_offset_bytes, len)`.
    pub fn prefetch_block(&self, block_offset_bytes: u64, len: usize) -> bool {
        self.prefetch_tx
            .as_ref()
            .is_some_and(|tx| tx.send((block_offset_bytes, len)).is_ok())
    }

    /// Consumes a completed prefetched block if present, else falls back to sync read.
    pub fn take_prefetched_or_read(
        &self,
        block_offset_bytes: u64,
        buffer: &mut [u8],
    ) -> Result<bool> {
        if let Ok(mut g) = self.prefetch_cache.lock() {
            if let Some(hit) = g.remove(&block_offset_bytes) {
                if hit.len() == buffer.len() {
                    buffer.copy_from_slice(&hit);
                    return Ok(true);
                }
            }
        }
        self.read_block_dma(block_offset_bytes, buffer)?;
        Ok(false)
    }

    pub fn spill_file_path(&self) -> &PathBuf {
        &self.spill_file_path
    }

    pub fn write_block_dma(&self, block_offset_bytes: u64, data: &[u8]) -> Result<()> {
        // Invalidate any prefetched copy overlapping this offset before writing.
        if let Ok(mut g) = self.prefetch_cache.lock() {
            let write_end = block_offset_bytes.saturating_add(data.len() as u64);
            g.retain(|&off, buf| {
                let end = off.saturating_add(buf.len() as u64);
                end <= block_offset_bytes || off >= write_end
            });
        }
        if self.direct_io && !data.is_empty() {
            if !block_offset_bytes.is_multiple_of(DIRECT_IO_ALIGN as u64) {
                return Err(AirError::Ice(
                    "O_DIRECT write offset must be 4096-byte aligned".into(),
                ));
            }
            let total = align_up(data.len(), DIRECT_IO_ALIGN)?;
            let mut abuf = AlignedBuffer::new(total)?;
            abuf.as_mut_slice()[..data.len()].copy_from_slice(data);
            #[cfg(unix)]
            {
                self.file
                    .write_all_at(&abuf.as_slice()[..total], block_offset_bytes)
                    .map_err(|e| AirError::Ice(format!("Spill direct write failed: {e}")))?;
                return Ok(());
            }
        }
        #[cfg(unix)]
        {
            self.file
                .write_all_at(data, block_offset_bytes)
                .map_err(|e| AirError::Ice(format!("Spill write failed: {e}")))?;
            Ok(())
        }
        #[cfg(windows)]
        {
            let mut offset = block_offset_bytes;
            let mut remaining = data;
            while !remaining.is_empty() {
                let n = self
                    .file
                    .seek_write(remaining, offset)
                    .map_err(|e| AirError::Ice(format!("Spill write failed: {e}")))?;
                if n == 0 {
                    return Err(AirError::Ice(
                        "Spill write failed: wrote zero bytes before EOF".into(),
                    ));
                }
                offset += n as u64;
                remaining = &remaining[n..];
            }
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = &*self.file;
            f.seek(SeekFrom::Start(block_offset_bytes))
                .map_err(|e| AirError::Ice(format!("Spill seek failed: {e}")))?;
            f.write_all(data)
                .map_err(|e| AirError::Ice(format!("Spill write failed: {e}")))?;
            Ok(())
        }
    }

    pub fn read_block_dma(&self, block_offset_bytes: u64, buffer: &mut [u8]) -> Result<()> {
        read_at_file(&self.file, self.direct_io, block_offset_bytes, buffer)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorState {
    Optimal,
    Pressure,
    Spilling,
    Recovered,
}

#[derive(Debug, Clone, Copy)]
pub struct GovernorThresholds {
    pub pressure_utilization: f32,
    pub spill_utilization: f32,
    pub recovery_utilization: f32,
}

impl Default for GovernorThresholds {
    fn default() -> Self {
        Self {
            pressure_utilization: 0.75,
            spill_utilization: 0.90,
            recovery_utilization: 0.60,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GovernorReport {
    pub state: GovernorState,
    pub active_token_indices: Vec<usize>,
    pub spilled_block_count: usize,
    pub evicted_block_count: usize,
}

/// Coordinates `PagedKvCache`, `AttentionSinkManager`, and `NvmeSpillManager`
/// across the `Optimal -> Pressure -> Spilling -> Recovered` lifecycle.
pub struct ResourceGovernor {
    state: GovernorState,
    thresholds: GovernorThresholds,
    sinks: AttentionSinkManager,
    spill: NvmeSpillManager,
    next_spill_offset: u64,
    spilled_blocks: HashMap<PhysicalBlockId, (u64, usize)>,
}

impl ResourceGovernor {
    pub fn new(
        sinks: AttentionSinkManager,
        spill: NvmeSpillManager,
        thresholds: GovernorThresholds,
    ) -> Self {
        Self {
            state: GovernorState::Optimal,
            thresholds,
            sinks,
            spill,
            next_spill_offset: 0,
            spilled_blocks: HashMap::new(),
        }
    }

    pub fn state(&self) -> GovernorState {
        self.state
    }

    pub fn spilled_count(&self) -> usize {
        self.spilled_blocks.len()
    }

    pub fn evaluate_pressure(&mut self, cache: &PagedKvCache) -> GovernorState {
        let util = cache.utilization();
        self.state = match self.state {
            GovernorState::Optimal => {
                if util >= self.thresholds.spill_utilization {
                    GovernorState::Spilling
                } else if util >= self.thresholds.pressure_utilization {
                    GovernorState::Pressure
                } else {
                    GovernorState::Optimal
                }
            }
            GovernorState::Pressure => {
                if util >= self.thresholds.spill_utilization {
                    GovernorState::Spilling
                } else if util <= self.thresholds.recovery_utilization {
                    GovernorState::Recovered
                } else {
                    GovernorState::Pressure
                }
            }
            GovernorState::Spilling => {
                if util <= self.thresholds.recovery_utilization {
                    GovernorState::Recovered
                } else {
                    GovernorState::Spilling
                }
            }
            GovernorState::Recovered => {
                if util >= self.thresholds.spill_utilization {
                    GovernorState::Spilling
                } else if util >= self.thresholds.pressure_utilization {
                    GovernorState::Pressure
                } else {
                    GovernorState::Optimal
                }
            }
        };
        self.state
    }

    /// Enforce memory budget for `seq_id` based on current cache utilization.
    /// - In `Pressure`: applies sink+window active token selection when sequence exceeds sink+window.
    /// - In `Spilling`: spills non-sink cold blocks to NVMe via `NvmeSpillManager` and frees them in `PagedKvCache`
    ///   until utilization drops below `spill_utilization`.
    pub fn enforce_budget(
        &mut self,
        cache: &mut PagedKvCache,
        seq_id: usize,
        seq_len: usize,
        block_payloads: &[(PhysicalBlockId, Vec<u8>)],
    ) -> Result<GovernorReport> {
        let state = self.evaluate_pressure(cache);
        let active_token_indices = if state == GovernorState::Optimal {
            (0..seq_len).collect()
        } else {
            self.sinks.select_active_token_indices(seq_len)
        };

        let mut spilled_now = 0usize;
        let mut evicted_now = 0usize;

        if state == GovernorState::Spilling {
            let sink_blocks = self.sinks.num_sink_tokens().div_ceil(cache.block_size());
            for (idx, (block_id, data)) in block_payloads.iter().enumerate() {
                if cache.utilization() < self.thresholds.spill_utilization {
                    break;
                }
                // Preserve attention sink blocks in VRAM.
                if idx < sink_blocks {
                    continue;
                }
                let offset = self.next_spill_offset;
                self.spill.write_block_dma(offset, data)?;
                let step = if self.spill.is_direct_io() {
                    align_up(data.len(), DIRECT_IO_ALIGN)? as u64
                } else {
                    data.len() as u64
                };
                self.next_spill_offset += step;
                self.spilled_blocks.insert(*block_id, (offset, data.len()));
                if cache.evict_block_from_sequence(seq_id, *block_id)? {
                    evicted_now += 1;
                }
                spilled_now += 1;
            }
            self.evaluate_pressure(cache);
        }

        Ok(GovernorReport {
            state: self.state,
            active_token_indices,
            spilled_block_count: spilled_now,
            evicted_block_count: evicted_now,
        })
    }

    /// Restore a previously spilled block's bytes from NVMe and re-evaluate governor state.
    pub fn restore_spilled_block(
        &mut self,
        cache: &PagedKvCache,
        block_id: PhysicalBlockId,
    ) -> Result<Vec<u8>> {
        let (offset, len) = self
            .spilled_blocks
            .remove(&block_id)
            .ok_or_else(|| AirError::Ice(format!("Block {:?} is not spilled", block_id)))?;
        let mut buf = vec![0u8; len];
        self.spill.read_block_dma(offset, &mut buf)?;
        self.evaluate_pressure(cache);
        Ok(buf)
    }
}
