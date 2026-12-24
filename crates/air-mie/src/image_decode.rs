//! Pure-Rust, zero-dependency image decoder supporting:
//! - PNG (8-bit Gray, RGB, Palette, GrayA, RGBA; stored, fixed, and dynamic Huffman DEFLATE; all 5 filters)
//! - Baseline JPEG (SOF0, DQT, DHT, SOS, restart markers, 4:4:4 / 4:2:0 / grayscale, 2D IDCT, YCbCr->RGB)
//! - BMP (24-bit & 32-bit, top-down and bottom-up)
//! - PPM (`P6` binary RGB)
//! - Headerless raw RGB24 fallback

use air_core::error::{AirError, Result};

/// Decodes raw image bytes into packed RGB24 and resizes with nearest-neighbor to `target_side x target_side`.
pub fn decode_image_to_square_rgb(raw: &[u8], target_side: usize) -> Result<Vec<u8>> {
    if raw.is_empty() {
        return Err(AirError::Mie("Empty image buffer".into()));
    }
    if target_side == 0 {
        return Err(AirError::Mie("target_side must be > 0".into()));
    }
    let (src_w, src_h, rgb) = decode_image_rgb(raw, target_side)?;
    if src_w == target_side && src_h == target_side {
        return Ok(rgb);
    }
    let mut resized = vec![0u8; target_side * target_side * 3];
    for y in 0..target_side {
        let sy = (y * src_h) / target_side;
        for x in 0..target_side {
            let sx = (x * src_w) / target_side;
            let src = (sy * src_w + sx) * 3;
            let dst = (y * target_side + x) * 3;
            resized[dst..dst + 3].copy_from_slice(&rgb[src..src + 3]);
        }
    }
    Ok(resized)
}

/// Decodes PNG, JPEG, BMP, PPM, or raw RGB bytes into `(width, height, rgb24)`.
pub fn decode_image_rgb(raw: &[u8], fallback_side: usize) -> Result<(usize, usize, Vec<u8>)> {
    if raw.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(raw)
    } else if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xD8 {
        decode_jpeg(raw)
    } else if raw.starts_with(b"P6") {
        decode_ppm(raw)
    } else if raw.len() >= 54 && raw.starts_with(b"BM") {
        decode_bmp(raw)
    } else {
        decode_raw_rgb(raw, fallback_side)
    }
}

fn decode_ppm(raw: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let mut i = 2usize;
    let mut hdr = Vec::with_capacity(3);
    while hdr.len() < 3 && i < raw.len() {
        while i < raw.len() && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < raw.len() && raw[i] == b'#' {
            while i < raw.len() && raw[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < raw.len() && !raw[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = std::str::from_utf8(&raw[start..i])
            .map_err(|_| AirError::Mie("Invalid PPM header".into()))?;
        let val: usize = tok
            .parse()
            .map_err(|_| AirError::Mie("Invalid PPM numeric field".into()))?;
        hdr.push(val);
    }
    if hdr.len() != 3 || i >= raw.len() {
        return Err(AirError::Mie("Truncated PPM header".into()));
    }
    i += 1;
    let (w, h, maxv) = (hdr[0], hdr[1], hdr[2]);
    let needed = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| AirError::Mie("PPM dimensions overflow".into()))?;
    if w == 0 || h == 0 || maxv == 0 || raw.len() < i + needed {
        return Err(AirError::Mie(
            "Truncated or invalid PPM raster payload".into(),
        ));
    }
    Ok((w, h, raw[i..i + needed].to_vec()))
}

fn decode_bmp(raw: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let data_off = u32::from_le_bytes([raw[10], raw[11], raw[12], raw[13]]) as usize;
    let w = i32::from_le_bytes([raw[18], raw[19], raw[20], raw[21]]).unsigned_abs() as usize;
    let h_raw = i32::from_le_bytes([raw[22], raw[23], raw[24], raw[25]]);
    let top_down = h_raw < 0;
    let h = h_raw.unsigned_abs() as usize;
    let bpp = u16::from_le_bytes([raw[28], raw[29]]) as usize;
    if w == 0 || h == 0 || (bpp != 24 && bpp != 32) {
        return Err(AirError::Mie(format!(
            "Unsupported BMP format ({w}x{h} @ {bpp}bpp)"
        )));
    }
    let row_bytes = (w * (bpp / 8)).div_ceil(4) * 4;
    if raw.len() < data_off + row_bytes * h {
        return Err(AirError::Mie("Truncated BMP pixel payload".into()));
    }
    let mut out = vec![0u8; w * h * 3];
    let step = bpp / 8;
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &raw[data_off + src_y * row_bytes..data_off + (src_y + 1) * row_bytes];
        for x in 0..w {
            let s = x * step;
            let d = (y * w + x) * 3;
            out[d] = row[s + 2];
            out[d + 1] = row[s + 1];
            out[d + 2] = row[s];
        }
    }
    Ok((w, h, out))
}

fn decode_raw_rgb(raw: &[u8], fallback_side: usize) -> Result<(usize, usize, Vec<u8>)> {
    let pixels = raw.len() / 3;
    if pixels == 0 {
        return Err(AirError::Mie(
            "Image file contains less than one RGB pixel".into(),
        ));
    }
    let side = (pixels as f64).sqrt().floor() as usize;
    if side > 0 && side * side * 3 == raw.len() {
        Ok((side, side, raw.to_vec()))
    } else {
        let needed = fallback_side * fallback_side * 3;
        let mut buf = vec![0u8; needed];
        let n = raw.len().min(needed);
        buf[..n].copy_from_slice(&raw[..n]);
        Ok((fallback_side, fallback_side, buf))
    }
}

// ============================================================================
// PNG Decoder (IHDR, PLTE, IDAT, IEND + RFC 1950/1951 DEFLATE + 5 filters)
// ============================================================================

fn decode_png(raw: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut palette: Vec<u8> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= raw.len() {
        let len = u32::from_be_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
        let ctype = &raw[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| AirError::Mie("PNG chunk length overflow".into()))?;
        if data_end + 4 > raw.len() {
            return Err(AirError::Mie("Truncated PNG chunk".into()));
        }
        let data = &raw[data_start..data_end];
        match ctype {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err(AirError::Mie("Invalid PNG IHDR".into()));
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
                bit_depth = data[8];
                color_type = data[9];
                interlace = data[12];
            }
            b"PLTE" => palette.extend_from_slice(data),
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if width == 0 || height == 0 || idat.is_empty() {
        return Err(AirError::Mie("PNG missing IHDR or IDAT".into()));
    }
    if bit_depth != 8 || interlace != 0 {
        return Err(AirError::Mie(format!(
            "Unsupported PNG bit_depth={bit_depth} interlace={interlace} (only 8-bit non-interlaced)"
        )));
    }
    let bpp = match color_type {
        0 | 3 => 1usize, // Gray / Palette
        2 => 3,          // RGB
        4 => 2,          // GrayA
        6 => 4,          // RGBA
        _ => {
            return Err(AirError::Mie(format!(
                "Unsupported PNG color_type={color_type}"
            )))
        }
    };

    let inflated = inflate_zlib(&idat)?;
    let stride = width
        .checked_mul(bpp)
        .ok_or_else(|| AirError::Mie("PNG stride overflow".into()))?;
    let expected = height
        .checked_mul(stride + 1)
        .ok_or_else(|| AirError::Mie("PNG raster size overflow".into()))?;
    if inflated.len() < expected {
        return Err(AirError::Mie(
            "PNG IDAT shorter than expected scanlines".into(),
        ));
    }

    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgb = vec![0u8; width * height * 3];

    for y in 0..height {
        let row_start = y * (stride + 1);
        let filter = inflated[row_start];
        let src = &inflated[row_start + 1..row_start + 1 + stride];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let x = src[i];
            cur[i] = match filter {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add((((a as u16) + (b as u16)) / 2) as u8),
                4 => x.wrapping_add(paeth(a, b, c)),
                _ => return Err(AirError::Mie(format!("Invalid PNG filter byte {filter}"))),
            };
        }
        for x in 0..width {
            let d = (y * width + x) * 3;
            match color_type {
                0 => {
                    let g = cur[x];
                    rgb[d] = g;
                    rgb[d + 1] = g;
                    rgb[d + 2] = g;
                }
                2 => {
                    let s = x * 3;
                    rgb[d..d + 3].copy_from_slice(&cur[s..s + 3]);
                }
                3 => {
                    let idx = (cur[x] as usize) * 3;
                    if idx + 2 < palette.len() {
                        rgb[d..d + 3].copy_from_slice(&palette[idx..idx + 3]);
                    }
                }
                4 => {
                    let g = cur[x * 2];
                    rgb[d] = g;
                    rgb[d + 1] = g;
                    rgb[d + 2] = g;
                }
                6 => {
                    let s = x * 4;
                    rgb[d..d + 3].copy_from_slice(&cur[s..s + 3]);
                }
                _ => {}
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok((width, height, rgb))
}

#[inline]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i32 + b as i32 - c as i32;
    let pa = (p - a as i32).abs();
    let pb = (p - b as i32).abs();
    let pc = (p - c as i32).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

struct BitReaderLsb<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReaderLsb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn fill(&mut self, need: u32) {
        while self.bits < need && self.pos < self.data.len() {
            self.buf |= (self.data[self.pos] as u64) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bits < n {
            return Err(AirError::Mie("Unexpected EOF in DEFLATE stream".into()));
        }
        let val = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bits % 8;
        self.buf >>= drop;
        self.bits -= drop;
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        self.align_byte();
        let mut out = Vec::with_capacity(n);
        while out.len() < n && self.bits >= 8 {
            out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
        let rem = n - out.len();
        if self.pos + rem > self.data.len() {
            return Err(AirError::Mie("Truncated stored DEFLATE block".into()));
        }
        out.extend_from_slice(&self.data[self.pos..self.pos + rem]);
        self.pos += rem;
        Ok(out)
    }
}

struct HuffTable {
    max_bits: usize,
    counts: Vec<usize>,
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let max_bits = lengths.iter().copied().max().unwrap_or(0) as usize;
        if max_bits > 15 {
            return Err(AirError::Mie("DEFLATE Huffman code > 15 bits".into()));
        }
        let mut counts = vec![0usize; max_bits + 1];
        for &l in lengths {
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = vec![0usize; max_bits + 1];
        let mut total = 0usize;
        for b in 1..=max_bits {
            offsets[b] = total;
            total += counts[b];
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let b = l as usize;
                symbols[offsets[b]] = sym as u16;
                offsets[b] += 1;
            }
        }
        Ok(Self {
            max_bits,
            counts,
            symbols,
        })
    }

    fn decode(&self, br: &mut BitReaderLsb<'_>) -> Result<u16> {
        let mut code = 0usize;
        let mut first = 0usize;
        let mut index = 0usize;
        for len in 1..=self.max_bits {
            code |= br.read_bits(1)? as usize;
            let cnt = self.counts[len];
            if code < first + cnt {
                return Ok(self.symbols[index + (code - first)]);
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err(AirError::Mie("Invalid DEFLATE Huffman symbol".into()))
    }
}

fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(AirError::Mie("Truncated zlib stream".into()));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || !(((cmf as u16) * 256 + flg as u16).is_multiple_of(31)) {
        return Err(AirError::Mie("Invalid zlib header".into()));
    }
    let fdict = (flg & 0x20) != 0;
    let start = if fdict { 6 } else { 2 };
    let mut br = BitReaderLsb::new(&data[start..data.len().saturating_sub(4)]);
    let mut out = Vec::new();

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if (len as u16) != !nlen {
                    return Err(AirError::Mie("Invalid stored DEFLATE block length".into()));
                }
                let blk = br.read_aligned_bytes(len)?;
                out.extend_from_slice(&blk);
            }
            1 | 2 => {
                let (lit_tab, dist_tab) = if btype == 1 {
                    let mut ll = vec![0u8; 288];
                    for v in &mut ll[0..144] {
                        *v = 8;
                    }
                    for v in &mut ll[144..256] {
                        *v = 9;
                    }
                    for v in &mut ll[256..280] {
                        *v = 7;
                    }
                    for v in &mut ll[280..288] {
                        *v = 8;
                    }
                    let dl = vec![5u8; 32];
                    (HuffTable::from_lengths(&ll)?, HuffTable::from_lengths(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for &idx in CL_ORDER.iter().take(hclen) {
                        cl_lens[idx] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tab.decode(&mut br)? as usize;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let rep = br.read_bits(2)? as usize + 3;
                                let last = *lens.last().ok_or_else(|| {
                                    AirError::Mie("DEFLATE repeat with empty history".into())
                                })?;
                                lens.extend(std::iter::repeat_n(last, rep));
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.extend(std::iter::repeat_n(0u8, rep));
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.extend(std::iter::repeat_n(0u8, rep));
                            }
                            _ => {
                                return Err(AirError::Mie("Invalid DEFLATE code length sym".into()))
                            }
                        }
                    }
                    if lens.len() < hlit + hdist {
                        return Err(AirError::Mie("Truncated dynamic DEFLATE lengths".into()));
                    }
                    (
                        HuffTable::from_lengths(&lens[..hlit])?,
                        HuffTable::from_lengths(&lens[hlit..hlit + hdist])?,
                    )
                };

                loop {
                    let sym = lit_tab.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else if sym <= 285 {
                        let li = sym - 257;
                        let length = LEN_BASE[li] + br.read_bits(LEN_EXTRA[li])? as usize;
                        let di = dist_tab.decode(&mut br)? as usize;
                        if di >= 30 {
                            return Err(AirError::Mie("Invalid DEFLATE dist symbol".into()));
                        }
                        let dist = DIST_BASE[di] + br.read_bits(DIST_EXTRA[di])? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err(AirError::Mie("Invalid DEFLATE back-reference".into()));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    } else {
                        return Err(AirError::Mie("Invalid DEFLATE lit/len symbol".into()));
                    }
                }
            }
            _ => return Err(AirError::Mie("Reserved DEFLATE block type".into())),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

// ============================================================================
// Baseline JPEG Decoder (SOF0, DQT, DHT, SOS, DRI, 4:4:4/4:2:0/Gray, 2D IDCT)
// ============================================================================

const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone)]
struct JpegHuff {
    min_code: [u32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    values: Vec<u8>,
}

impl JpegHuff {
    fn from_counts(counts: &[u8; 16], values: Vec<u8>) -> Self {
        let mut min_code = [0u32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];
        let mut code = 0u32;
        let mut ptr = 0usize;
        for len in 1..=16 {
            let cnt = counts[len - 1] as usize;
            if cnt > 0 {
                val_ptr[len] = ptr;
                min_code[len] = code;
                max_code[len] = (code + cnt as u32 - 1) as i32;
                code += cnt as u32;
                ptr += cnt;
            }
            code <<= 1;
        }
        Self {
            min_code,
            max_code,
            val_ptr,
            values,
        }
    }

    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8> {
        let mut code = 0u32;
        for len in 1..=16 {
            code = (code << 1) | br.read_bit()?;
            if (code as i32) <= self.max_code[len] {
                let idx = self.val_ptr[len] + (code - self.min_code[len]) as usize;
                return self
                    .values
                    .get(idx)
                    .copied()
                    .ok_or_else(|| AirError::Mie("JPEG Huffman index out of bounds".into()));
            }
        }
        Err(AirError::Mie("Invalid JPEG Huffman code".into()))
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                if self.pos < self.data.len() {
                    let nxt = self.data[self.pos];
                    if nxt == 0x00 {
                        self.pos += 1;
                        return Some(0xFF);
                    }
                    if nxt == 0xFF {
                        continue;
                    }
                    // Hit marker (RST or EOI): pad with zeros
                    self.pos -= 1;
                    return None;
                }
                return None;
            }
            return Some(b);
        }
        None
    }

    fn read_bit(&mut self) -> Result<u32> {
        if self.bits == 0 {
            let b = self.next_byte().unwrap_or(0);
            self.buf = b as u64;
            self.bits = 8;
        }
        self.bits -= 1;
        Ok(((self.buf >> self.bits) & 1) as u32)
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    fn receive_extend(&mut self, n: u32) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        let val = self.read_bits(n)? as i32;
        let vt = 1 << (n - 1);
        Ok(if val < vt {
            val + ((-1i32) << n) + 1
        } else {
            val
        })
    }

    fn skip_restart_marker(&mut self) {
        self.bits = 0;
        self.buf = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
                self.pos += 2;
                break;
            }
            self.pos += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    dc_id: usize,
    ac_id: usize,
}

fn idct_8x8(block: &[f32; 64], out: &mut [f32; 64]) {
    let pi = std::f32::consts::PI;
    let mut tmp = [0.0f32; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut s = 0.0f32;
            for u in 0..8 {
                let cu = if u == 0 {
                    std::f32::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                s += cu * block[y * 8 + u] * (((2 * x + 1) * u) as f32 * pi / 16.0).cos();
            }
            tmp[y * 8 + x] = s * 0.5;
        }
    }
    for x in 0..8 {
        for y in 0..8 {
            let mut s = 0.0f32;
            for v in 0..8 {
                let cv = if v == 0 {
                    std::f32::consts::FRAC_1_SQRT_2
                } else {
                    1.0
                };
                s += cv * tmp[v * 8 + x] * (((2 * y + 1) * v) as f32 * pi / 16.0).cos();
            }
            out[y * 8 + x] = s * 0.5 + 128.0;
        }
    }
}

fn decode_jpeg(raw: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let mut pos = 2usize;
    let mut qtables: [Option<[i32; 64]>; 4] = [None, None, None, None];
    let mut dc_tabs: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut ac_tabs: [Option<JpegHuff>; 4] = [None, None, None, None];
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut width = 0usize;
    let mut height = 0usize;
    let mut restart_interval = 0usize;
    let mut scan_start = 0usize;

    while pos + 2 <= raw.len() {
        if raw[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < raw.len() && raw[pos] == 0xFF {
            pos += 1;
        }
        if pos >= raw.len() {
            break;
        }
        let marker = raw[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0xD8 {
            continue;
        }
        if pos + 2 > raw.len() {
            return Err(AirError::Mie("Truncated JPEG marker length".into()));
        }
        let seg_len = u16::from_be_bytes([raw[pos], raw[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > raw.len() {
            return Err(AirError::Mie("Invalid JPEG segment length".into()));
        }
        let seg = &raw[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut p = 0usize;
                while p < seg.len() {
                    let info = seg[p];
                    p += 1;
                    let prec = info >> 4;
                    let id = (info & 0x0F) as usize;
                    if id >= 4 {
                        return Err(AirError::Mie("JPEG DQT id out of range".into()));
                    }
                    let mut qt = [0i32; 64];
                    if prec == 0 {
                        if p + 64 > seg.len() {
                            return Err(AirError::Mie("Truncated JPEG DQT".into()));
                        }
                        for (i, dst) in qt.iter_mut().enumerate() {
                            *dst = seg[p + i] as i32;
                        }
                        p += 64;
                    } else {
                        if p + 128 > seg.len() {
                            return Err(AirError::Mie("Truncated JPEG 16-bit DQT".into()));
                        }
                        for (i, dst) in qt.iter_mut().enumerate() {
                            *dst = u16::from_be_bytes([seg[p + 2 * i], seg[p + 2 * i + 1]]) as i32;
                        }
                        p += 128;
                    }
                    qtables[id] = Some(qt);
                }
            }
            0xC0 => {
                // SOF0 Baseline DCT
                if seg.len() < 6 || seg[0] != 8 {
                    return Err(AirError::Mie(
                        "Only 8-bit baseline JPEG (SOF0) supported".into(),
                    ));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = seg[5] as usize;
                if seg.len() < 6 + nf * 3 {
                    return Err(AirError::Mie("Truncated JPEG SOF0".into()));
                }
                comps.clear();
                for i in 0..nf {
                    let id = seg[6 + i * 3];
                    let hv = seg[7 + i * 3];
                    let qt_id = seg[8 + i * 3] as usize;
                    comps.push(JpegComp {
                        id,
                        h_samp: (hv >> 4).max(1) as usize,
                        v_samp: (hv & 0x0F).max(1) as usize,
                        qt_id,
                        dc_id: 0,
                        ac_id: 0,
                    });
                }
            }
            0xC2 => {
                return Err(AirError::Mie(
                    "Progressive JPEG (SOF2) not supported; use baseline SOF0, PNG, BMP, or PPM"
                        .into(),
                ));
            }
            0xC4 => {
                // DHT
                let mut p = 0usize;
                while p < seg.len() {
                    if p + 17 > seg.len() {
                        return Err(AirError::Mie("Truncated JPEG DHT".into()));
                    }
                    let info = seg[p];
                    let cls = info >> 4;
                    let id = (info & 0x0F) as usize;
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[p + 1..p + 17]);
                    p += 17;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if p + total > seg.len() || id >= 4 {
                        return Err(AirError::Mie("Invalid JPEG DHT payload".into()));
                    }
                    let vals = seg[p..p + total].to_vec();
                    p += total;
                    let tab = JpegHuff::from_counts(&counts, vals);
                    if cls == 0 {
                        dc_tabs[id] = Some(tab);
                    } else {
                        ac_tabs[id] = Some(tab);
                    }
                }
            }
            0xDD => {
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xDA => {
                // SOS
                let ns = seg[0] as usize;
                if seg.len() < 1 + ns * 2 {
                    return Err(AirError::Mie("Truncated JPEG SOS".into()));
                }
                for i in 0..ns {
                    let cid = seg[1 + i * 2];
                    let ta = seg[2 + i * 2];
                    if let Some(c) = comps.iter_mut().find(|c| c.id == cid) {
                        c.dc_id = (ta >> 4) as usize;
                        c.ac_id = (ta & 0x0F) as usize;
                    }
                }
                scan_start = pos;
                break;
            }
            _ => {}
        }
    }

    if width == 0 || height == 0 || comps.is_empty() || scan_start == 0 {
        return Err(AirError::Mie("JPEG missing SOF0 or SOS marker".into()));
    }
    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let mcus_x = width.div_ceil(mcu_w);
    let mcus_y = height.div_ceil(mcu_h);

    let mut planes: Vec<Vec<f32>> = comps
        .iter()
        .map(|c| vec![128.0f32; (mcus_x * c.h_samp * 8) * (mcus_y * c.v_samp * 8)])
        .collect();
    let plane_w: Vec<usize> = comps.iter().map(|c| mcus_x * c.h_samp * 8).collect();
    let mut dc_pred = vec![0i32; comps.len()];
    let mut br = JpegBitReader::new(&raw[scan_start..]);
    let mut mcu_count = 0usize;

    for my in 0..mcus_y {
        for mx in 0..mcus_x {
            if restart_interval > 0 && mcu_count > 0 && mcu_count.is_multiple_of(restart_interval) {
                dc_pred.fill(0);
                br.skip_restart_marker();
            }
            for (ci, comp) in comps.iter().enumerate() {
                let qt = qtables[comp.qt_id]
                    .as_ref()
                    .ok_or_else(|| AirError::Mie("JPEG missing DQT table".into()))?;
                let dc_t = dc_tabs[comp.dc_id]
                    .as_ref()
                    .ok_or_else(|| AirError::Mie("JPEG missing DC DHT table".into()))?;
                let ac_t = ac_tabs[comp.ac_id]
                    .as_ref()
                    .ok_or_else(|| AirError::Mie("JPEG missing AC DHT table".into()))?;

                for vy in 0..comp.v_samp {
                    for hx in 0..comp.h_samp {
                        let mut coeffs = [0.0f32; 64];
                        let s = dc_t.decode(&mut br)? as u32;
                        let diff = br.receive_extend(s)?;
                        dc_pred[ci] += diff;
                        coeffs[0] = (dc_pred[ci] * qt[0]) as f32;

                        let mut k = 1usize;
                        while k < 64 {
                            let rs = ac_t.decode(&mut br)?;
                            if rs == 0x00 {
                                break;
                            }
                            let run = (rs >> 4) as usize;
                            let sz = (rs & 0x0F) as u32;
                            k += run;
                            if k >= 64 {
                                break;
                            }
                            let val = br.receive_extend(sz)?;
                            coeffs[ZIGZAG[k]] = (val * qt[k]) as f32;
                            k += 1;
                        }
                        let mut spatial = [0.0f32; 64];
                        idct_8x8(&coeffs, &mut spatial);
                        let pw = plane_w[ci];
                        let bx = (mx * comp.h_samp + hx) * 8;
                        let by = (my * comp.v_samp + vy) * 8;
                        for sy in 0..8 {
                            for sx in 0..8 {
                                planes[ci][(by + sy) * pw + bx + sx] = spatial[sy * 8 + sx];
                            }
                        }
                    }
                }
            }
            mcu_count += 1;
        }
    }

    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let d = (y * width + x) * 3;
            let sample = |ci: usize| -> f32 {
                let c = &comps[ci];
                let sx = (x * c.h_samp) / max_h;
                let sy = (y * c.v_samp) / max_v;
                planes[ci][sy * plane_w[ci] + sx]
            };
            if comps.len() == 1 {
                let g = sample(0).clamp(0.0, 255.0) as u8;
                rgb[d] = g;
                rgb[d + 1] = g;
                rgb[d + 2] = g;
            } else {
                let yv = sample(0);
                let cb = sample(1) - 128.0;
                let cr = sample(2) - 128.0;
                rgb[d] = (yv + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                rgb[d + 1] = (yv - 0.344_136 * cb - 0.714_136 * cr)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                rgb[d + 2] = (yv + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok((width, height, rgb))
}
