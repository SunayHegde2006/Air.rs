use crate::error::{AirError, Result};
use crate::types::DType;
use half::{bf16, f16};
use serde_json::Value;
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Per-tensor metadata extracted from a SafeTensors header.
#[derive(Debug, Clone)]
pub struct SafeTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    /// Byte offset from the start of the shard file (includes 8 + header_size).
    pub data_offset: u64,
    /// Tensor payload size in bytes.
    pub size_bytes: usize,
    /// Path to the shard file containing this tensor.
    pub shard_path: PathBuf,
}

impl SafeTensorInfo {
    pub fn num_elements(&self) -> usize {
        self.shape.iter().copied().product()
    }

    /// Reads the raw payload bytes for this tensor from disk with bounds validation.
    pub fn read_raw_bytes(&self) -> Result<Vec<u8>> {
        let mut file = File::open(&self.shard_path)?;
        let file_size = file.metadata()?.len();
        let end = self
            .data_offset
            .checked_add(self.size_bytes as u64)
            .ok_or_else(|| AirError::Other("safetensors offset overflow".into()))?;
        if end > file_size {
            return Err(AirError::Other(format!(
                "safetensors tensor '{}' range [{}, {}) exceeds file size {}",
                self.name, self.data_offset, end, file_size
            )));
        }
        file.seek(SeekFrom::Start(self.data_offset))?;
        let mut buf = vec![0u8; self.size_bytes];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads and converts the tensor payload into `Vec<f32>`.
    /// Supports `F32`, `F16`, `BF16`, `I8`, `U8`, `I16`, and `I32`.
    pub fn read_f32_vec(&self) -> Result<Vec<f32>> {
        let bytes = self.read_raw_bytes()?;
        decode_bytes_to_f32(&bytes, self.dtype, self.num_elements(), &self.name)
    }
}

/// Parsed SafeTensors model (single-file or sharded).
#[derive(Debug, Clone)]
pub struct SafeTensorModel {
    pub tensors: Vec<SafeTensorInfo>,
    pub n_shards: usize,
}

impl SafeTensorModel {
    pub fn get(&self, name: &str) -> Option<&SafeTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn read_raw_bytes(&self, name: &str) -> Result<Vec<u8>> {
        self.get(name)
            .ok_or_else(|| AirError::Other(format!("tensor not found in SafeTensorModel: {name}")))?
            .read_raw_bytes()
    }

    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        self.get(name)
            .ok_or_else(|| AirError::Other(format!("tensor not found in SafeTensorModel: {name}")))?
            .read_f32_vec()
    }

    /// Finds an optional paired quantization scale tensor (`.weight_scale_inv`, `.weight_scale`, `_scale_inv`, `_scale`).
    pub fn paired_scale_tensor(&self, weight_name: &str) -> Option<&SafeTensorInfo> {
        for suffix in ["_scale_inv", "_scale"] {
            let candidate = format!("{weight_name}{suffix}");
            if let Some(info) = self.get(&candidate) {
                return Some(info);
            }
        }
        if let Some(prefix) = weight_name.strip_suffix(".weight") {
            for suffix in [".scale_inv", ".scale"] {
                let candidate = format!("{prefix}{suffix}");
                if let Some(info) = self.get(&candidate) {
                    return Some(info);
                }
            }
        }
        None
    }

    /// Reads `weight_name` as `Vec<f32>`, delegating to `custom` when a paired scale tensor exists or dtype requires custom unpacking.
    pub fn read_dequantized_f32_with<F>(&self, weight_name: &str, custom: F) -> Result<Vec<f32>>
    where
        F: FnOnce(&SafeTensorModel, &SafeTensorInfo, &[u8]) -> Result<Vec<f32>>,
    {
        let info = self.get(weight_name).ok_or_else(|| {
            AirError::Other(format!(
                "tensor not found in SafeTensorModel: {weight_name}"
            ))
        })?;
        let bytes = info.read_raw_bytes()?;
        if self.paired_scale_tensor(weight_name).is_none()
            && matches!(
                info.dtype,
                DType::F32
                    | DType::F16
                    | DType::BF16
                    | DType::I8
                    | DType::U8
                    | DType::I16
                    | DType::I32
                    | DType::FP8_E4M3
                    | DType::FP8_E5M2
            )
        {
            return decode_bytes_to_f32(&bytes, info.dtype, info.num_elements(), &info.name);
        }
        custom(self, info, &bytes)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// Errors that can occur during SafeTensors parsing.
#[derive(Debug)]
pub enum SafeTensorError {
    Io(std::io::Error),
    FileTooSmall,
    HeaderTooLarge(u64),
    InvalidJson(String),
    UnknownDtype(String),
    InvalidIndex(String),
    ShardNotFound(PathBuf),
    InvalidOffsets(String),
}

impl std::fmt::Display for SafeTensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "SafeTensors I/O error: {e}"),
            Self::FileTooSmall => write!(f, "SafeTensors file too small for header"),
            Self::HeaderTooLarge(n) => write!(f, "SafeTensors header too large: {n} bytes"),
            Self::InvalidJson(e) => write!(f, "SafeTensors invalid JSON header: {e}"),
            Self::UnknownDtype(s) => write!(f, "SafeTensors unknown dtype: {s}"),
            Self::InvalidIndex(e) => write!(f, "SafeTensors shard index error: {e}"),
            Self::ShardNotFound(p) => write!(f, "SafeTensors shard not found: {}", p.display()),
            Self::InvalidOffsets(e) => write!(f, "SafeTensors invalid offsets: {e}"),
        }
    }
}

impl std::error::Error for SafeTensorError {}

impl From<std::io::Error> for SafeTensorError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<SafeTensorError> for AirError {
    fn from(e: SafeTensorError) -> Self {
        AirError::Other(e.to_string())
    }
}

fn map_safetensor_dtype(s: &str) -> std::result::Result<DType, SafeTensorError> {
    match s {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "I32" => Ok(DType::I32),
        "I16" => Ok(DType::I16),
        "I8" => Ok(DType::I8),
        "U8" | "BOOL" => Ok(DType::U8),
        "F8_E4M3" => Ok(DType::FP8_E4M3),
        "F8_E5M2" => Ok(DType::FP8_E5M2),
        other => Err(SafeTensorError::UnknownDtype(other.to_string())),
    }
}

fn decode_bytes_to_f32(
    bytes: &[u8],
    dtype: DType,
    expected_elems: usize,
    name: &str,
) -> Result<Vec<f32>> {
    let elem_bytes = dtype.element_size_bytes();
    let expected_bytes = expected_elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| AirError::Other(format!("element count overflow for '{name}'")))?;
    if bytes.len() != expected_bytes {
        return Err(AirError::Other(format!(
            "tensor '{name}' byte length {} != expected {} ({expected_elems} x {elem_bytes})",
            bytes.len(),
            expected_bytes
        )));
    }

    let out = match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16::from_le_bytes(c).to_f32())
            .collect(),
        DType::I8 => bytes.iter().map(|&b| (b as i8) as f32).collect(),
        DType::U8 => bytes.iter().map(|&b| b as f32).collect(),
        DType::I16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c) as f32)
            .collect(),
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect(),
        DType::FP8_E4M3 => bytes.iter().map(|&b| decode_fp8_e4m3_byte(b)).collect(),
        DType::FP8_E5M2 => bytes.iter().map(|&b| decode_fp8_e5m2_byte(b)).collect(),
        other => {
            return Err(AirError::Quantization(format!(
                "unsupported safetensors dtype {other:?} for f32 decode of '{name}'"
            )));
        }
    };
    Ok(out)
}

/// Decode a single IEEE/OFP8 E4M3FN byte (`sign:1 | exp:4 (bias=7) | mant:3`, NaN at `0x7F`/`0xFF`).
#[inline]
pub fn decode_fp8_e4m3_byte(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp_bits = (byte >> 3) & 0x0F;
    let mant_bits = byte & 0x07;
    if exp_bits == 0x0F && mant_bits == 0x07 {
        f32::NAN
    } else if exp_bits == 0 {
        sign * (mant_bits as f32 / 8.0) * 2.0_f32.powi(-6)
    } else {
        sign * (1.0 + mant_bits as f32 / 8.0) * 2.0_f32.powi(exp_bits as i32 - 7)
    }
}

/// Decode a single IEEE/OFP8 E5M2 byte (`sign:1 | exp:5 (bias=15) | mant:2`).
#[inline]
pub fn decode_fp8_e5m2_byte(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 {
        -1.0_f32
    } else {
        1.0_f32
    };
    let exp_bits = (byte >> 2) & 0x1F;
    let mant_bits = byte & 0x03;
    if exp_bits == 0x1F {
        if mant_bits == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else if exp_bits == 0 {
        sign * (mant_bits as f32 / 4.0) * 2.0_f32.powi(-14)
    } else {
        sign * (1.0 + mant_bits as f32 / 4.0) * 2.0_f32.powi(exp_bits as i32 - 15)
    }
}

/// Parse a single SafeTensors file header, returning tensor metadata without reading payloads.
pub fn parse_safetensors(path: &Path) -> std::result::Result<SafeTensorModel, SafeTensorError> {
    let mut file = File::open(path)?;
    let file_size = file.metadata()?.len();

    if file_size < 8 {
        return Err(SafeTensorError::FileTooSmall);
    }

    let mut size_buf = [0u8; 8];
    file.read_exact(&mut size_buf)?;
    let header_size = u64::from_le_bytes(size_buf);

    let data_offset_base = header_size
        .checked_add(8)
        .ok_or(SafeTensorError::HeaderTooLarge(header_size))?;
    if header_size > MAX_HEADER_BYTES || data_offset_base > file_size {
        return Err(SafeTensorError::HeaderTooLarge(header_size));
    }

    let mut header_buf = vec![0u8; header_size as usize];
    file.read_exact(&mut header_buf)?;
    let header_str = std::str::from_utf8(&header_buf)
        .map_err(|e| SafeTensorError::InvalidJson(format!("non-UTF8 header: {e}")))?;

    let root: Value = serde_json::from_str(header_str)
        .map_err(|e| SafeTensorError::InvalidJson(e.to_string()))?;
    let entries = root
        .as_object()
        .ok_or_else(|| SafeTensorError::InvalidJson("root must be JSON object".into()))?;

    let mut tensors = Vec::new();
    for (name, val) in entries {
        if name == "__metadata__" {
            continue;
        }
        let obj = val.as_object().ok_or_else(|| {
            SafeTensorError::InvalidJson(format!("tensor '{name}' entry must be object"))
        })?;

        let dtype_str = obj.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| {
            SafeTensorError::InvalidJson(format!("tensor '{name}' missing dtype"))
        })?;
        let dtype = map_safetensor_dtype(dtype_str)?;

        let shape_arr = obj.get("shape").and_then(|v| v.as_array()).ok_or_else(|| {
            SafeTensorError::InvalidJson(format!("tensor '{name}' missing shape"))
        })?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut n_elems: usize = 1;
        for item in shape_arr {
            let dim_u64 = item
                .as_u64()
                .ok_or_else(|| SafeTensorError::InvalidJson(format!("invalid dim in '{name}'")))?;
            let dim = usize::try_from(dim_u64).map_err(|_| {
                SafeTensorError::InvalidOffsets(format!("dimension overflow in '{name}'"))
            })?;
            n_elems = n_elems.checked_mul(dim).ok_or_else(|| {
                SafeTensorError::InvalidOffsets(format!("shape product overflow in '{name}'"))
            })?;
            shape.push(dim);
        }

        let offsets_arr = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                SafeTensorError::InvalidJson(format!("tensor '{name}' missing data_offsets"))
            })?;
        if offsets_arr.len() != 2 {
            return Err(SafeTensorError::InvalidOffsets(format!(
                "tensor '{name}' data_offsets must have 2 elements"
            )));
        }
        let start = offsets_arr[0].as_u64().ok_or_else(|| {
            SafeTensorError::InvalidOffsets(format!("tensor '{name}' invalid start offset"))
        })?;
        let end = offsets_arr[1].as_u64().ok_or_else(|| {
            SafeTensorError::InvalidOffsets(format!("tensor '{name}' invalid end offset"))
        })?;
        if end < start {
            return Err(SafeTensorError::InvalidOffsets(format!(
                "tensor '{name}' end offset {end} < start {start}"
            )));
        }

        let abs_end = data_offset_base.checked_add(end).ok_or_else(|| {
            SafeTensorError::InvalidOffsets(format!("tensor '{name}' offset overflow"))
        })?;
        if abs_end > file_size {
            return Err(SafeTensorError::InvalidOffsets(format!(
                "tensor '{name}' end {abs_end} exceeds file size {file_size}"
            )));
        }

        let size_bytes = usize::try_from(end - start).map_err(|_| {
            SafeTensorError::InvalidOffsets(format!("tensor '{name}' size overflow"))
        })?;
        let expected_bytes = n_elems
            .checked_mul(dtype.element_size_bytes())
            .ok_or_else(|| {
                SafeTensorError::InvalidOffsets(format!("tensor '{name}' byte size overflow"))
            })?;
        if size_bytes != expected_bytes {
            return Err(SafeTensorError::InvalidOffsets(format!(
                "tensor '{name}' payload size {size_bytes} != expected {expected_bytes}"
            )));
        }

        tensors.push(SafeTensorInfo {
            name: name.clone(),
            shape,
            dtype,
            data_offset: data_offset_base + start,
            size_bytes,
            shard_path: path.to_path_buf(),
        });
    }

    tensors.sort_by_key(|t| t.data_offset);

    Ok(SafeTensorModel {
        tensors,
        n_shards: 1,
    })
}

/// Parse a sharded SafeTensors model from its `model.safetensors.index.json` file.
pub fn parse_safetensors_sharded(
    index_path: &Path,
) -> std::result::Result<SafeTensorModel, SafeTensorError> {
    let index_bytes = std::fs::read(index_path)?;
    let root: Value = serde_json::from_slice(&index_bytes)
        .map_err(|e| SafeTensorError::InvalidIndex(e.to_string()))?;

    let weight_map = root
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| SafeTensorError::InvalidIndex("missing or invalid weight_map".into()))?;

    let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
    let mut seen = HashSet::new();
    let mut shard_files = Vec::new();
    for val in weight_map.values() {
        let shard_name = val.as_str().ok_or_else(|| {
            SafeTensorError::InvalidIndex("non-string shard in weight_map".into())
        })?;
        let shard_path = parent.join(shard_name);
        if seen.insert(shard_path.clone()) {
            shard_files.push(shard_path);
        }
    }

    let mut all_tensors = Vec::new();
    for shard_path in &shard_files {
        if !shard_path.exists() {
            return Err(SafeTensorError::ShardNotFound(shard_path.clone()));
        }
        let shard = parse_safetensors(shard_path)?;
        all_tensors.extend(shard.tensors);
    }

    Ok(SafeTensorModel {
        tensors: all_tensors,
        n_shards: shard_files.len(),
    })
}

/// Auto-detect whether a path is a single `.safetensors` file, a `.index.json`, or a directory.
pub fn parse_safetensors_auto(
    path: &Path,
) -> std::result::Result<SafeTensorModel, SafeTensorError> {
    if path.is_dir() {
        let idx = path.join("model.safetensors.index.json");
        if idx.exists() {
            return parse_safetensors_sharded(&idx);
        }
        let single = path.join("model.safetensors");
        if single.exists() {
            return parse_safetensors(&single);
        }
        return Err(SafeTensorError::ShardNotFound(single));
    }

    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.ends_with(".index.json") {
        parse_safetensors_sharded(path)
    } else {
        parse_safetensors(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_safetensors_fp8_and_paired_scale_helper() {
        let header = serde_json::json!({
            "layer.weight": {
                "dtype": "F8_E4M3",
                "shape": [2],
                "data_offsets": [0, 2]
            },
            "layer.weight_scale_inv": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [2, 6]
            },
            "e5": {
                "dtype": "F8_E5M2",
                "shape": [2],
                "data_offsets": [6, 8]
            }
        });
        let hdr_bytes = serde_json::to_vec(&header).unwrap();
        let mut payload = Vec::new();
        payload.extend_from_slice(&[0x38, 0xB8]); // +1.0, -1.0 in E4M3
        payload.extend_from_slice(&2.5f32.to_le_bytes());
        payload.extend_from_slice(&[0x3C, 0xBC]); // +1.0, -1.0 in E5M2

        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);

        let path = std::env::temp_dir().join(format!(
            "air_st_fp8_{}_{:?}.safetensors",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &file_bytes).unwrap();
        let model = parse_safetensors(&path).unwrap();

        assert_eq!(model.get("layer.weight").unwrap().dtype, DType::FP8_E4M3);
        assert_eq!(model.get("e5").unwrap().dtype, DType::FP8_E5M2);
        assert_eq!(model.read_f32_vec("layer.weight").unwrap(), vec![1.0, -1.0]);
        assert_eq!(model.read_f32_vec("e5").unwrap(), vec![1.0, -1.0]);

        // Unscaled e5 decodes directly via read_dequantized_f32_with without invoking custom closure
        let e5_direct = model
            .read_dequantized_f32_with("e5", |_, _, _| unreachable!("no paired scale"))
            .unwrap();
        assert_eq!(e5_direct, vec![1.0, -1.0]);

        // Paired weight invokes custom closure with model + scale tensor accessible
        let scaled = model
            .read_dequantized_f32_with("layer.weight", |m, info, raw| {
                let scale = m.paired_scale_tensor(&info.name).unwrap().read_f32_vec()?[0];
                let base = decode_bytes_to_f32(raw, info.dtype, info.num_elements(), &info.name)?;
                Ok(base.into_iter().map(|v| v * scale).collect())
            })
            .unwrap();
        assert_eq!(scaled, vec![2.5, -2.5]);
        let _ = std::fs::remove_file(&path);
    }
}
