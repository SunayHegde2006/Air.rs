use crate::error::{AirError, Result};
use crate::types::DType;
use half::{bf16, f16};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF"
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 4_000_000;
const MAX_KV_OR_TENSORS: u64 = 1_000_000;
const MAX_DIMS: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    pub fn from_u32(val: u32) -> Result<Self> {
        match val {
            0 => Ok(GgufValueType::Uint8),
            1 => Ok(GgufValueType::Int8),
            2 => Ok(GgufValueType::Uint16),
            3 => Ok(GgufValueType::Int16),
            4 => Ok(GgufValueType::Uint32),
            5 => Ok(GgufValueType::Int32),
            6 => Ok(GgufValueType::Float32),
            7 => Ok(GgufValueType::Bool),
            8 => Ok(GgufValueType::String),
            9 => Ok(GgufValueType::Array),
            10 => Ok(GgufValueType::Uint64),
            11 => Ok(GgufValueType::Int64),
            12 => Ok(GgufValueType::Float64),
            _ => Err(AirError::GgufParse(format!("Unknown GgufValueType: {val}"))),
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub tensor_type: DType,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn num_elements(&self) -> Result<usize> {
        let mut total: u64 = 1;
        for &d in &self.dimensions {
            total = total.checked_mul(d).ok_or_else(|| {
                AirError::GgufParse(format!("dimension overflow in '{}'", self.name))
            })?;
        }
        usize::try_from(total)
            .map_err(|_| AirError::GgufParse(format!("element count overflow in '{}'", self.name)))
    }

    pub fn byte_size(&self) -> Result<usize> {
        let n_elem = self.num_elements()?;
        match self.tensor_type {
            DType::F64 | DType::I64 => checked_mul(n_elem, 8, &self.name),
            DType::F32 | DType::I32 => checked_mul(n_elem, 4, &self.name),
            DType::F16 | DType::BF16 | DType::I16 => checked_mul(n_elem, 2, &self.name),
            DType::I8 | DType::U8 | DType::FP8_E4M3 | DType::FP8_E5M2 => Ok(n_elem),
            DType::Q4_0 => block_bytes(n_elem, 32, 18, &self.name),
            DType::Q4_1 => block_bytes(n_elem, 32, 20, &self.name),
            DType::Q5_0 => block_bytes(n_elem, 32, 22, &self.name),
            DType::Q5_1 => block_bytes(n_elem, 32, 24, &self.name),
            DType::Q8_0 => block_bytes(n_elem, 32, 34, &self.name),
            DType::Q2_K => block_bytes(n_elem, 256, 84, &self.name),
            DType::Q3_K_S | DType::Q3_K_M | DType::Q3_K_L => {
                block_bytes(n_elem, 256, 110, &self.name)
            }
            DType::Q4_K_S | DType::Q4_K_M | DType::Q4_K_L => {
                block_bytes(n_elem, 256, 144, &self.name)
            }
            DType::Q5_K_S | DType::Q5_K_M | DType::Q5_K_L => {
                block_bytes(n_elem, 256, 176, &self.name)
            }
            DType::Q6_K => block_bytes(n_elem, 256, 210, &self.name),
            DType::Q8_K => block_bytes(n_elem, 256, 292, &self.name),
            DType::IQ1_S => block_bytes(n_elem, 256, 50, &self.name),
            DType::IQ1_M => block_bytes(n_elem, 256, 56, &self.name),
            DType::IQ2_XXS => block_bytes(n_elem, 256, 66, &self.name),
            DType::IQ3_XXS => block_bytes(n_elem, 256, 98, &self.name),
            DType::IQ4_XS => block_bytes(n_elem, 256, 136, &self.name),
            DType::IQ4_NL => block_bytes(n_elem, 32, 18, &self.name),
            DType::TQ1_0 => block_bytes(n_elem, 256, 54, &self.name),
            DType::TQ2_0 => block_bytes(n_elem, 256, 66, &self.name),
            DType::Q1_0 | DType::Q1_0_g128 => block_bytes(n_elem, 128, 18, &self.name),
            DType::PTQ1_0 => block_bytes(n_elem, 128, 28, &self.name),
            DType::PQ2_0 => block_bytes(n_elem, 128, 34, &self.name),
            DType::MXFP4 => block_bytes(n_elem, 32, 17, &self.name),
            DType::MXFP6 => block_bytes(n_elem, 32, 25, &self.name),
            DType::MXFP8 => block_bytes(n_elem, 32, 33, &self.name),
            other => Err(AirError::Quantization(format!(
                "cannot compute byte size for GGUF dtype {other:?} in '{}'",
                self.name
            ))),
        }
    }
}

/// Dequantize a single 32-element Q4_0 nibble payload with scale `d`.
#[inline]
pub fn dequantize_q4_0_nibble_block(qs: &[u8], scale: f32, out_block: &mut [f32]) {
    for i in 0..16 {
        let byte = qs[i];
        let q0 = (byte & 0x0F) as i8 - 8;
        let q1 = ((byte >> 4) & 0x0F) as i8 - 8;
        out_block[i] = q0 as f32 * scale;
        out_block[i + 16] = q1 as f32 * scale;
    }
}

/// Dequantize raw GGML Q4_0 blocks (`[d: f16 (2B), qs: [u8; 16]]`, 18 bytes -> 32 elements).
pub fn dequantize_q4_0_blocks(raw: &[u8], output: &mut [f32]) {
    let num_blocks = (raw.len() / 18).min(output.len() / 32);
    for b in 0..num_blocks {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        dequantize_q4_0_nibble_block(&blk[2..18], d, &mut output[b * 32..(b + 1) * 32]);
    }
}

/// Dequantize raw GGML Q8_0 blocks (`[d: f16 (2B), qs: [i8; 32]]`, 34 bytes -> 32 elements).
pub fn dequantize_q8_0_blocks(raw: &[u8], output: &mut [f32]) {
    let num_blocks = (raw.len() / 34).min(output.len() / 32);
    for b in 0..num_blocks {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let out_block = &mut output[b * 32..(b + 1) * 32];
        for (dst, &q) in out_block.iter_mut().zip(&blk[2..34]) {
            *dst = (q as i8) as f32 * d;
        }
    }
}

fn checked_mul(a: usize, b: usize, name: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| AirError::GgufParse(format!("byte size overflow in '{name}'")))
}

fn block_bytes(n_elem: usize, block_elems: usize, block_bytes: usize, name: &str) -> Result<usize> {
    if !n_elem.is_multiple_of(block_elems) {
        return Err(AirError::GgufParse(format!(
            "tensor '{name}' element count {n_elem} not divisible by block size {block_elems}"
        )));
    }
    checked_mul(n_elem / block_elems, block_bytes, name)
}

#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub file_size: u64,
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub data_offset: u64,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let file_size = file.metadata()?.len();
        if file_size < 24 {
            return Err(AirError::GgufParse(format!(
                "GGUF file too small: {file_size} bytes"
            )));
        }
        let mut reader = BufReader::new(file);

        let magic = read_u32(&mut reader)?;
        if magic != GGUF_MAGIC {
            return Err(AirError::GgufParse(format!(
                "Invalid GGUF magic: {magic:#x}"
            )));
        }

        let version = read_u32(&mut reader)?;
        if !(1..=3).contains(&version) {
            return Err(AirError::GgufParse(format!(
                "Unsupported GGUF version: {version}"
            )));
        }

        let tensor_count = read_u64(&mut reader)?;
        let kv_count = read_u64(&mut reader)?;
        if tensor_count > MAX_KV_OR_TENSORS || kv_count > MAX_KV_OR_TENSORS {
            return Err(AirError::GgufParse(format!(
                "GGUF header counts exceed bounds: tensors={tensor_count}, kv={kv_count}"
            )));
        }

        let mut metadata = HashMap::with_capacity((kv_count as usize).min(1024));
        for _ in 0..kv_count {
            let key = read_string(&mut reader, file_size)?;
            let vtype_u32 = read_u32(&mut reader)?;
            let vtype = GgufValueType::from_u32(vtype_u32)?;
            let value = read_value(&mut reader, vtype, file_size, 0)?;
            metadata.insert(key, value);
        }

        let mut tensors = HashMap::with_capacity((tensor_count as usize).min(1024));
        for _ in 0..tensor_count {
            let name = read_string(&mut reader, file_size)?;
            let n_dims = read_u32(&mut reader)?;
            if n_dims > MAX_DIMS {
                return Err(AirError::GgufParse(format!(
                    "Tensor '{name}' n_dims {n_dims} exceeds max {MAX_DIMS}"
                )));
            }
            let mut dimensions = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dimensions.push(read_u64(&mut reader)?);
            }
            let type_u32 = read_u32(&mut reader)?;
            let offset = read_u64(&mut reader)?;
            let tensor_type = parse_dtype_from_gguf_type(type_u32)?;

            let info = GgufTensorInfo {
                name: name.clone(),
                dimensions,
                tensor_type,
                offset,
            };
            let _ = info.num_elements()?;
            tensors.insert(name, info);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(GgufValue::Uint32(v)) => *v as u64,
            Some(GgufValue::Uint64(v)) => *v,
            _ => 32,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(AirError::GgufParse(format!(
                "Invalid GGUF alignment: {alignment}"
            )));
        }

        let current_pos = reader.stream_position()?;
        let data_offset = current_pos
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| AirError::GgufParse("data_offset overflow".into()))?;
        if data_offset > file_size {
            return Err(AirError::GgufParse(format!(
                "GGUF data_offset {data_offset} exceeds file size {file_size}"
            )));
        }

        for info in tensors.values() {
            if let Ok(sz) = info.byte_size() {
                let end = data_offset
                    .checked_add(info.offset)
                    .and_then(|s| s.checked_add(sz as u64))
                    .ok_or_else(|| {
                        AirError::GgufParse(format!("offset overflow for tensor '{}'", info.name))
                    })?;
                if end > file_size {
                    return Err(AirError::GgufParse(format!(
                        "tensor '{}' payload end {} exceeds file size {}",
                        info.name, end, file_size
                    )));
                }
            }
        }

        Ok(GgufFile {
            path: path_buf,
            file_size,
            version,
            tensor_count,
            kv_count,
            metadata,
            tensors,
            data_offset,
        })
    }

    /// Reads the raw payload bytes for `name` with full bounds validation.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| AirError::GgufParse(format!("Tensor '{name}' not found in GGUF")))?;
        let byte_len = info.byte_size()?;
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| AirError::GgufParse(format!("Offset overflow for '{name}'")))?;
        let end = start
            .checked_add(byte_len as u64)
            .ok_or_else(|| AirError::GgufParse(format!("End offset overflow for '{name}'")))?;
        if end > self.file_size {
            return Err(AirError::GgufParse(format!(
                "Tensor '{name}' slice [{start}, {end}) out of bounds (file size {})",
                self.file_size
            )));
        }

        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads and dequantizes `name` to `Vec<f32>`.
    /// Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `I8`, and `U8`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.read_tensor_f32_with(name, |dtype, _, _| {
            Err(AirError::Quantization(format!(
                "Unsupported GGUF dtype {dtype:?} for f32 dequantization of '{name}'"
            )))
        })
    }

    /// Reads and dequantizes `name` to `Vec<f32>`, delegating non-core dtypes to `custom_decoder`.
    pub fn read_tensor_f32_with<F>(&self, name: &str, custom_decoder: F) -> Result<Vec<f32>>
    where
        F: FnOnce(DType, &[u8], usize) -> Result<Vec<f32>>,
    {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| AirError::GgufParse(format!("Tensor '{name}' not found in GGUF")))?;
        let bytes = self.read_tensor_bytes(name)?;
        let n_elem = info.num_elements()?;

        match info.tensor_type {
            DType::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            DType::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect()),
            DType::BF16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect()),
            DType::F64 => Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c) as f32)
                .collect()),
            DType::I64 => Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| i64::from_le_bytes(c) as f32)
                .collect()),
            DType::I32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c) as f32)
                .collect()),
            DType::I16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c) as f32)
                .collect()),
            DType::I8 => Ok(bytes.iter().map(|&b| (b as i8) as f32).collect()),
            DType::U8 => Ok(bytes.iter().map(|&b| b as f32).collect()),
            DType::Q4_0 => {
                let mut out = vec![0.0f32; n_elem];
                dequantize_q4_0_blocks(&bytes, &mut out);
                Ok(out)
            }
            DType::Q8_0 => {
                let mut out = vec![0.0f32; n_elem];
                dequantize_q8_0_blocks(&bytes, &mut out);
                Ok(out)
            }
            other => custom_decoder(other, &bytes, n_elem),
        }
    }

    /// Extracts an embedded tokenizer (`tokenizer.ggml.tokens` / `merges` / `scores`) from GGUF metadata when present.
    pub fn extract_tokenizer(&self) -> Option<Box<dyn crate::tokenizer::Tokenizer>> {
        let GgufValue::Array(tok_vals) = self.metadata.get("tokenizer.ggml.tokens")? else {
            return None;
        };
        let mut vocab = HashMap::with_capacity(tok_vals.len());
        let mut pieces = Vec::with_capacity(tok_vals.len());
        for (idx, val) in tok_vals.iter().enumerate() {
            let s = match val {
                GgufValue::String(s) => s.clone(),
                _ => format!("<tok_{idx}>"),
            };
            vocab.insert(s.clone(), idx as u32);
            pieces.push(s);
        }
        if vocab.is_empty() {
            return None;
        }
        let bos_id = match self.metadata.get("tokenizer.ggml.bos_token_id") {
            Some(GgufValue::Uint32(v)) => Some(*v),
            Some(GgufValue::Int32(v)) if *v >= 0 => Some(*v as u32),
            _ => None,
        };
        let eos_id = match self.metadata.get("tokenizer.ggml.eos_token_id") {
            Some(GgufValue::Uint32(v)) => Some(*v),
            Some(GgufValue::Int32(v)) if *v >= 0 => Some(*v as u32),
            _ => None,
        };

        let model_kind = match self.metadata.get("tokenizer.ggml.model") {
            Some(GgufValue::String(s)) => s.as_str(),
            _ => "bpe",
        };
        if model_kind == "llama" {
            let scores_vec: Vec<f32> = match self.metadata.get("tokenizer.ggml.scores") {
                Some(GgufValue::Array(arr)) => arr
                    .iter()
                    .map(|v| match v {
                        GgufValue::Float32(f) => *f,
                        _ => -1.0,
                    })
                    .collect(),
                _ => vec![-1.0; pieces.len()],
            };
            let mut sp_scores = HashMap::with_capacity(pieces.len());
            for (idx, score) in scores_vec.into_iter().enumerate() {
                sp_scores.insert(idx as u32, score);
            }
            return Some(Box::new(crate::tokenizer::SentencePieceTokenizer::new(
                vocab, sp_scores, bos_id, eos_id,
            )));
        }

        if model_kind == "tiktoken" {
            let token_types = match self.metadata.get("tokenizer.ggml.token_type") {
                Some(GgufValue::Array(arr)) => Some(arr),
                _ => None,
            };
            let mut encoder = HashMap::with_capacity(pieces.len());
            let mut special_tokens = HashMap::new();
            for (idx, piece) in pieces.iter().enumerate() {
                let is_special = match token_types.and_then(|arr| arr.get(idx)) {
                    Some(GgufValue::Int32(t)) => *t == 3 || *t == 4,
                    Some(GgufValue::Uint32(t)) => *t == 3 || *t == 4,
                    _ => piece.starts_with("<|") && piece.ends_with("|>"),
                };
                if is_special {
                    special_tokens.insert(piece.clone(), idx as u32);
                } else {
                    encoder.insert(piece.as_bytes().to_vec(), idx as u32);
                }
            }
            return Some(Box::new(crate::tokenizer::TiktokenTokenizer::new(
                encoder,
                special_tokens,
                bos_id,
                eos_id,
            )));
        }

        let mut merges = HashMap::new();
        if let Some(GgufValue::Array(m_arr)) = self.metadata.get("tokenizer.ggml.merges") {
            for (rank, entry) in m_arr.iter().enumerate() {
                if let GgufValue::String(s) = entry {
                    if let Some((a, b)) = s.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        let pre_kind = match self.metadata.get("tokenizer.ggml.pre") {
            Some(GgufValue::String(s)) => s.as_str(),
            _ => "",
        };
        let is_byte_level_pre = matches!(
            pre_kind,
            "qwen2"
                | "llama-b3"
                | "llama3"
                | "deepseek-llm"
                | "deepseek-v3"
                | "gpt-2"
                | "gpt2"
                | "smollm"
                | "falcon"
                | "mpt"
                | "command-r"
                | "dbrx"
        );
        if model_kind != "wordpiece"
            && is_byte_level_pre
            && !vocab.keys().any(|k| k.starts_with('\u{0120}'))
            && !merges
                .keys()
                .any(|(a, b)| a.starts_with('\u{0120}') || b.starts_with('\u{0120}'))
        {
            // Inert marker (`rank == usize::MAX` never wins `rank < best_rank`) so BpeTokenizer enables byte-level mode.
            merges.insert(("\u{0120}".to_string(), "\u{0120}".to_string()), usize::MAX);
        }
        let _ = matches!(model_kind, "gpt2" | "bpe" | "wordpiece");
        let mut tok = crate::tokenizer::BpeTokenizer::new(vocab, merges, bos_id, eos_id);
        if let Some(pre) = crate::tokenizer::from_gguf_pre(pre_kind) {
            tok = tok.with_pre_tokenizer(pre);
        }
        Some(Box::new(tok))
    }
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_string<R: Read + Seek>(r: &mut R, file_size: u64) -> Result<String> {
    let len_u64 = read_u64(r)?;
    let pos = r.stream_position()?;
    let remaining = file_size.saturating_sub(pos);
    if len_u64 > MAX_STRING_BYTES || len_u64 > remaining {
        return Err(AirError::GgufParse(format!(
            "GGUF string length {len_u64} exceeds bounds (remaining {remaining})"
        )));
    }
    let len = len_u64 as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| AirError::GgufParse(e.to_string()))
}

fn read_value<R: Read + Seek>(
    r: &mut R,
    vtype: GgufValueType,
    file_size: u64,
    depth: usize,
) -> Result<GgufValue> {
    if depth > 16 {
        return Err(AirError::GgufParse("GGUF array nesting too deep".into()));
    }
    match vtype {
        GgufValueType::Uint8 => {
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Uint8(buf[0]))
        }
        GgufValueType::Int8 => {
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Int8(buf[0] as i8))
        }
        GgufValueType::Uint16 => {
            let mut buf = [0u8; 2];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Uint16(u16::from_le_bytes(buf)))
        }
        GgufValueType::Int16 => {
            let mut buf = [0u8; 2];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Int16(i16::from_le_bytes(buf)))
        }
        GgufValueType::Uint32 => Ok(GgufValue::Uint32(read_u32(r)?)),
        GgufValueType::Int32 => Ok(GgufValue::Int32(read_u32(r)? as i32)),
        GgufValueType::Float32 => {
            let mut buf = [0u8; 4];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Float32(f32::from_le_bytes(buf)))
        }
        GgufValueType::Bool => {
            let mut buf = [0u8; 1];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Bool(buf[0] != 0))
        }
        GgufValueType::String => Ok(GgufValue::String(read_string(r, file_size)?)),
        GgufValueType::Array => {
            let elem_type_u32 = read_u32(r)?;
            let elem_type = GgufValueType::from_u32(elem_type_u32)?;
            let len_u64 = read_u64(r)?;
            let pos = r.stream_position()?;
            let remaining = file_size.saturating_sub(pos);
            if len_u64 > MAX_ARRAY_LEN || len_u64 > remaining {
                return Err(AirError::GgufParse(format!(
                    "GGUF array length {len_u64} exceeds bounds (remaining {remaining})"
                )));
            }
            let len = len_u64 as usize;
            let mut arr = Vec::with_capacity(len.min(4096));
            for _ in 0..len {
                arr.push(read_value(r, elem_type, file_size, depth + 1)?);
            }
            Ok(GgufValue::Array(arr))
        }
        GgufValueType::Uint64 => Ok(GgufValue::Uint64(read_u64(r)?)),
        GgufValueType::Int64 => Ok(GgufValue::Int64(read_u64(r)? as i64)),
        GgufValueType::Float64 => {
            let mut buf = [0u8; 8];
            r.read_exact(&mut buf)?;
            Ok(GgufValue::Float64(f64::from_le_bytes(buf)))
        }
    }
}

fn parse_dtype_from_gguf_type(type_u32: u32) -> Result<DType> {
    match type_u32 {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::Q4_0),
        3 => Ok(DType::Q4_1),
        6 => Ok(DType::Q5_0),
        7 => Ok(DType::Q5_1),
        8 => Ok(DType::Q8_0),
        10 => Ok(DType::Q2_K),
        11 => Ok(DType::Q3_K_S),
        12 => Ok(DType::Q4_K_M),
        13 => Ok(DType::Q5_K_M),
        14 => Ok(DType::Q6_K),
        15 => Ok(DType::Q8_K),
        16 => Ok(DType::IQ2_XXS),
        17 => Ok(DType::IQ1_S),
        18 => Ok(DType::IQ3_XXS),
        19 => Ok(DType::IQ4_XS),
        20 => Ok(DType::IQ4_NL),
        24 => Ok(DType::I8),
        25 => Ok(DType::I16),
        26 => Ok(DType::I32),
        27 => Ok(DType::I64),
        28 => Ok(DType::F64),
        29 => Ok(DType::IQ1_M),
        30 => Ok(DType::BF16),
        34 => Ok(DType::TQ1_0),
        35 => Ok(DType::TQ2_0),
        39 => Ok(DType::MXFP4),
        // PrismML Bonsai custom ggml_type IDs (`ggml/include/ggml.h` on prism branch)
        41 => Ok(DType::Q1_0_g128),
        42 => Ok(DType::PQ2_0),
        142 => Ok(DType::PQ2_0),
        143 => Ok(DType::PTQ1_0),
        _ => Err(AirError::GgufParse(format!(
            "Unknown GGUF tensor type id: {type_u32}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_gguf_extended_dtypes_byte_size_and_custom_decoder() {
        let cases = [
            (20, DType::IQ4_NL, 32, 18),
            (24, DType::I8, 4, 4),
            (25, DType::I16, 4, 8),
            (26, DType::I32, 4, 16),
            (27, DType::I64, 4, 32),
            (28, DType::F64, 4, 32),
            (29, DType::IQ1_M, 256, 56),
            (30, DType::BF16, 4, 8),
            (34, DType::TQ1_0, 256, 54),
            (35, DType::TQ2_0, 256, 66),
            (39, DType::MXFP4, 32, 17),
            (41, DType::Q1_0_g128, 128, 18),
            (42, DType::PQ2_0, 128, 34),
            (142, DType::PQ2_0, 128, 34),
            (143, DType::PTQ1_0, 128, 28),
        ];
        for (id, dtype, elems, expected_bytes) in cases {
            assert_eq!(parse_dtype_from_gguf_type(id).unwrap(), dtype);
            let info = GgufTensorInfo {
                name: "w".into(),
                dimensions: vec![elems as u64],
                tensor_type: dtype,
                offset: 0,
            };
            assert_eq!(info.byte_size().unwrap(), expected_bytes);
        }

        for (dtype, elems, expected_bytes) in [
            (DType::IQ1_S, 256, 50),
            (DType::IQ2_XXS, 256, 66),
            (DType::IQ3_XXS, 256, 98),
            (DType::IQ4_XS, 256, 136),
            (DType::MXFP6, 32, 25),
            (DType::MXFP8, 32, 33),
            (DType::FP8_E4M3, 16, 16),
            (DType::FP8_E5M2, 16, 16),
        ] {
            let info = GgufTensorInfo {
                name: "w".into(),
                dimensions: vec![elems],
                tensor_type: dtype,
                offset: 0,
            };
            assert_eq!(info.byte_size().unwrap(), expected_bytes);
        }

        // Build a minimal GGUF with a Q4_1 tensor (type id 3) and test read_tensor_f32_with vs read_tensor_f32
        let mut gguf = Vec::new();
        gguf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        gguf.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        write_gguf_str(&mut gguf, "q41");
        gguf.extend_from_slice(&1u32.to_le_bytes());
        gguf.extend_from_slice(&32u64.to_le_bytes());
        gguf.extend_from_slice(&3u32.to_le_bytes()); // Q4_1
        gguf.extend_from_slice(&0u64.to_le_bytes());
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        gguf.extend_from_slice(&[0xAAu8; 20]);

        let path = std::env::temp_dir().join(format!(
            "air_gguf_ext_{}_{:?}.gguf",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, &gguf).unwrap();
        let gf = GgufFile::open(&path).unwrap();
        assert!(matches!(
            gf.read_tensor_f32("q41"),
            Err(AirError::Quantization(_))
        ));
        let decoded = gf
            .read_tensor_f32_with("q41", |dt, bytes, n| {
                assert_eq!(dt, DType::Q4_1);
                assert_eq!(bytes.len(), 20);
                assert_eq!(n, 32);
                Ok(vec![42.0; n])
            })
            .unwrap();
        assert_eq!(decoded, vec![42.0; 32]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_extract_tokenizer_tiktoken_and_pre_hints() {
        let mut meta_tik = HashMap::new();
        meta_tik.insert(
            "tokenizer.ggml.model".to_string(),
            GgufValue::String("tiktoken".to_string()),
        );
        meta_tik.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("hello".to_string()),
                GgufValue::String(" ".to_string()),
                GgufValue::String("world".to_string()),
                GgufValue::String("<|endoftext|>".to_string()),
            ]),
        );
        meta_tik.insert(
            "tokenizer.ggml.eos_token_id".to_string(),
            GgufValue::Uint32(3),
        );
        let gf_tik = GgufFile {
            path: PathBuf::new(),
            file_size: 0,
            version: 3,
            tensor_count: 0,
            kv_count: 3,
            metadata: meta_tik,
            tensors: HashMap::new(),
            data_offset: 0,
        };
        let tik = gf_tik.extract_tokenizer().unwrap();
        assert_eq!(tik.vocab_size(), 4);
        assert_eq!(tik.encode("hello world", false).unwrap(), vec![0, 1, 2]);
        assert_eq!(tik.decode(&[0, 1, 2, 3]).unwrap(), "hello world");

        // gpt2 with pre="qwen2" enables byte-level BPE even without leading \u{0120} in vocab
        let mut meta_qwen = HashMap::new();
        meta_qwen.insert(
            "tokenizer.ggml.model".to_string(),
            GgufValue::String("gpt2".to_string()),
        );
        meta_qwen.insert(
            "tokenizer.ggml.pre".to_string(),
            GgufValue::String("qwen2".to_string()),
        );
        meta_qwen.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("a".to_string()),
                GgufValue::String("\u{010A}".to_string()), // newline byte 0x0A -> Ċ
            ]),
        );
        let gf_qwen = GgufFile {
            path: PathBuf::new(),
            file_size: 0,
            version: 3,
            tensor_count: 0,
            kv_count: 3,
            metadata: meta_qwen,
            tensors: HashMap::new(),
            data_offset: 0,
        };
        let qwen_tok = gf_qwen.extract_tokenizer().unwrap();
        assert_eq!(qwen_tok.vocab_size(), 2);
        assert_eq!(qwen_tok.encode("a\n", false).unwrap(), vec![0, 1]);
        assert_eq!(qwen_tok.decode(&[0, 1]).unwrap(), "a\n");
    }
}
