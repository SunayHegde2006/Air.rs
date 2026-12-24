use half::f16;

pub const IQ4_NL_BLOCK_SIZE: usize = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const IQ4_XS_BLOCK_SIZE: usize = 256;
pub const IQ4_XS_BLOCK_BYTES: usize = 136;
pub const IQ2_XXS_BLOCK_SIZE: usize = 256;
pub const IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const IQ1_S_BLOCK_SIZE: usize = 256;
pub const IQ1_S_BLOCK_BYTES: usize = 50;
pub const IQ1_M_BLOCK_SIZE: usize = 256;
pub const IQ1_M_BLOCK_BYTES: usize = 56;
pub const IQ3_XXS_BLOCK_SIZE: usize = 256;
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;

const IQ1S_DELTA: f32 = 0.125;

/// Standard GGML non-linear 4-bit codebook values (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

/// Exact GGML `ksigns_iq2xs` 7-bit-to-8-bit parity sign expansion.
#[inline]
const fn ksign_iq2xs(idx: u8) -> u8 {
    let i = idx & 0x7F;
    i | (((i.count_ones() as u8) & 1) << 7)
}

#[rustfmt::skip]
const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b082b080808, 0x08082b082b2b0808,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b19082b0808, 0x08082b1919080808,
    0x08082b192b081908, 0x08082b2b08080808, 0x08082b2b0808082b, 0x08082b2b082b082b,
    0x08082b2b2b08082b, 0x0819080808080819, 0x0819080808081908, 0x0819080808190808,
    0x0819080808191919, 0x08190808082b0808, 0x0819080819080808, 0x0819080819081919,
    0x0819080819190808, 0x081908082b080808, 0x081908082b191908, 0x0819081908080808,
    0x081908190808192b, 0x0819081908190808, 0x0819081919080808, 0x08190819192b0808,
    0x081908192b080808, 0x0819082b08080808, 0x0819082b08190808, 0x0819082b19080808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808082b08, 0x08191908082b0808,
    0x0819190819080808, 0x081919082b080808, 0x0819191908080808, 0x081919190808082b,
    0x0819191908082b08, 0x08191919082b0808, 0x0819191919080808, 0x081919192b080808,
    0x0819192b08080808, 0x08192b0808080808, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b0819080808, 0x08192b1908080808, 0x082b080808080808, 0x082b08080808082b,
    0x082b080808081919, 0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819,
    0x082b080808191908, 0x082b0808082b0808, 0x082b0808082b082b, 0x082b0808082b2b08,
    0x082b0808082b2b2b, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b0808192b0819, 0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b08082b,
    0x082b08082b082b2b, 0x082b08082b2b082b, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081908191919, 0x082b081919080808, 0x082b08192b081908,
    0x082b082b08080808, 0x082b082b0808082b, 0x082b082b082b082b, 0x082b082b2b08082b,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b0819,
    0x082b1908082b1908, 0x082b190819080808, 0x082b19081908082b, 0x082b190819082b08,
    0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908, 0x082b19082b190808,
    0x082b191908080808, 0x082b19190808082b, 0x082b191908082b08, 0x082b1919082b0808,
    0x082b192b08082b19, 0x082b192b08190808, 0x082b192b19080808, 0x082b2b0808080808,
    0x082b2b0808081919, 0x082b2b0808082b08, 0x082b2b0808191908, 0x082b2b08082b2b08,
    0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808, 0x082b2b082b080808,
    0x082b2b082b2b0808, 0x082b2b1908081908, 0x082b2b1908190808, 0x082b2b19082b0808,
    0x082b2b1919080808, 0x082b2b192b081908, 0x082b2b2b08080808, 0x082b2b2b0808082b,
    0x082b2b2b082b082b, 0x082b2b2b2b08082b, 0x1908080808080819, 0x1908080808081908,
    0x1908080808190808, 0x1908080808191919, 0x19080808082b0808, 0x1908080819080808,
    0x1908080819081919, 0x1908080819190808, 0x190808082b080808, 0x190808082b191908,
    0x1908081908080808, 0x190808190808192b, 0x1908081908190808, 0x1908081919080808,
    0x19080819192b0808, 0x190808192b080808, 0x1908082b08080808, 0x1908082b08190808,
    0x1908082b19080808, 0x1908190808080808, 0x190819080808082b, 0x1908190808082b08,
    0x19081908082b0808, 0x1908190819080808, 0x190819082b080808, 0x1908191908080808,
    0x190819190808082b, 0x1908191908082b08, 0x19081919082b0808, 0x1908191919080808,
    0x190819192b080808, 0x1908192b08080808, 0x19082b0808080808, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b1908080808, 0x1919080808080808,
    0x191908080808082b, 0x1919080808082b08, 0x19190808082b0808, 0x1919080819080808,
    0x191908082b080808, 0x1919081908080808, 0x191908190808082b, 0x1919081908082b08,
    0x19190819082b0808, 0x1919081919080808, 0x191908192b080808, 0x1919082b08080808,
    0x1919190808080808, 0x191919080808082b, 0x1919190808082b08, 0x19191908082b0808,
    0x1919190819080808, 0x191919082b080808, 0x1919191908080808, 0x1919192b08080808,
    0x19192b0808080808, 0x192b080808080808, 0x192b080808081908, 0x192b080808190808,
    0x192b080819080808, 0x192b081908080808, 0x192b190808080808, 0x2b08080808080808,
    0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b080808082b0808, 0x2b08080819080819, 0x2b08080819081908,
];

#[rustfmt::skip]
const IQ3XXS_GRID: [u32; 256] = [
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040424, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414,
    0x14041c0c, 0x14041c1c, 0x1404240c, 0x14042c1c, 0x14043e0c, 0x140c040c, 0x140c041c, 0x140c0c04,
    0x140c0c14, 0x140c140c, 0x140c141c, 0x140c1c04, 0x140c1c14, 0x140c240c, 0x140c3e24, 0x14140404,
    0x14140414, 0x14140c0c, 0x14140c1c, 0x14141404, 0x14141414, 0x14141c0c, 0x14142404, 0x14142414,
    0x14143e14, 0x141c040c, 0x141c0c04, 0x141c0c14, 0x141c140c, 0x141c1c04, 0x141c1c14, 0x141c240c,
    0x141c3e3e, 0x14240414, 0x14240c0c, 0x14241404, 0x14241c1c, 0x142c0404, 0x142c0c1c, 0x142c140c,
    0x142c1c04, 0x14340c04, 0x143e0c14, 0x143e1404, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c041c04, 0x1c041c14, 0x1c04240c, 0x1c043e24, 0x1c0c0404, 0x1c0c0414, 0x1c0c0c0c, 0x1c0c1404,
    0x1c0c1c04, 0x1c14040c, 0x1c140c04, 0x1c140c14, 0x1c14140c, 0x1c141c04, 0x1c1c0404, 0x1c1c0414,
    0x1c1c0c0c, 0x1c1c1404, 0x1c1c1c04, 0x1c24040c, 0x1c240c04, 0x1c2c0404, 0x1c340414, 0x1c3e0404,
    0x24040414, 0x24040424, 0x24040c1c, 0x2404140c, 0x24041c04, 0x24041c24, 0x24042c04, 0x240c040c,
    0x240c0c04, 0x240c1404, 0x24140404, 0x24140414, 0x24140c0c, 0x241c040c, 0x24240404, 0x24240414,
    0x242c0404, 0x2c04040c, 0x2c040c04, 0x2c0c0404, 0x34040c04, 0x340c0404, 0x3e040404, 0x3e040414,
    0x3e040c04, 0x3e041404, 0x3e041c04, 0x3e0c0404, 0x3e140404, 0x3e1c0404, 0x3e240404, 0x3e2c0404,
    0x3e340404, 0x3e3e0404, 0x42040404, 0x42040414, 0x42040c04, 0x42041404, 0x42041c04, 0x420c0404,
    0x42140404, 0x421c0404, 0x42240404, 0x422c0404, 0x42340404, 0x423e0404, 0x46040404, 0x46040414,
    0x46040c04, 0x46041404, 0x46041c04, 0x460c0404, 0x46140404, 0x461c0404, 0x46240404, 0x462c0404,
    0x46340404, 0x463e0404, 0x4a040404, 0x4a040414, 0x4a040c04, 0x4a041404, 0x4a041c04, 0x4a0c0404,
    0x4a140404, 0x4a1c0404, 0x4a240404, 0x4a2c0404, 0x4a340404, 0x4a3e0404, 0x4e040404, 0x4e040414,
    0x4e040c04, 0x4e041404, 0x4e041c04, 0x4e0c0404, 0x4e140404, 0x4e1c0404, 0x4e240404, 0x4e2c0404,
];

#[rustfmt::skip]
const IQ1S_GRID_HEAD: [u64; 48] = [
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff,
    0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000,
    0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101,
    0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00,
    0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100,
    0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000,
    0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
];

const fn build_iq1s_grid() -> [u64; 2048] {
    const TRIT_BYTES: [u8; 3] = [0xFF, 0x00, 0x01];
    let mut grid = [0u64; 2048];
    let mut out_idx = 0usize;
    while out_idx < IQ1S_GRID_HEAD.len() {
        grid[out_idx] = IQ1S_GRID_HEAD[out_idx];
        out_idx += 1;
    }

    let mut code = 0u32;
    while code < 6561 && out_idx < 2048 {
        let mut x = code;
        let mut word = 0u64;
        let mut nz = 0u8;
        let mut pos = 0u32;
        while pos < 8 {
            let d = (x % 3) as usize;
            x /= 3;
            if d != 1 {
                nz += 1;
            }
            let byte = TRIT_BYTES[d] as u64;
            word |= byte << ((7 - pos) * 8);
            pos += 1;
        }
        if nz == 3 || nz == 5 || nz == 6 || nz == 8 {
            let mut k = 0usize;
            let mut dup = false;
            while k < IQ1S_GRID_HEAD.len() {
                if IQ1S_GRID_HEAD[k] == word {
                    dup = true;
                    break;
                }
                k += 1;
            }
            if !dup {
                grid[out_idx] = word;
                out_idx += 1;
            }
        }
        code += 1;
    }
    grid
}

const IQ1S_GRID: [u64; 2048] = build_iq1s_grid();

pub struct CodebookQuantizer;

impl CodebookQuantizer {
    /// Dequantize IQ4_NL blocks (32 elements per block, 16 packed bytes, custom 16-entry LUT).
    pub fn dequantize_iq4_nl(packed: &[u8], scales: &[f32], lut: &[f32; 16], output: &mut [f32]) {
        let block_size = 32;
        let num_blocks = (packed.len() / 16)
            .min(scales.len())
            .min(output.len() / block_size);

        for b in 0..num_blocks {
            let scale = scales[b];
            let block_packed = &packed[b * 16..(b + 1) * 16];
            let out_block = &mut output[b * block_size..(b + 1) * block_size];

            for i in 0..16 {
                let byte = block_packed[i];
                let idx0 = (byte & 0x0F) as usize;
                let idx1 = ((byte >> 4) & 0x0F) as usize;
                out_block[i] = lut[idx0] * scale;
                out_block[i + 16] = lut[idx1] * scale;
            }
        }
    }

    /// Dequantize GGML IQ4_XS superblocks (136 bytes -> 256 `f32` elements per superblock).
    /// Layout: `[d: f16 (2B), scales_h: u16 (2B), scales_l: [u8; 4], qs: [u8; 128]]`.
    /// Each of the 8 sub-blocks (32 elements) reconstructs a 6-bit scale from 4-bit `scales_l`
    /// and 2-bit `scales_h` (`dl = d * (ls - 32)`).
    pub fn dequantize_iq4_xs(raw_blocks: &[u8], output: &mut [f32]) {
        Self::dequantize_iq4_xs_with_lut(raw_blocks, &KVALUES_IQ4NL, output);
    }

    /// Dequantize IQ4_XS superblocks using a caller-supplied 16-entry codebook LUT.
    pub fn dequantize_iq4_xs_with_lut(raw_blocks: &[u8], lut: &[f32; 16], output: &mut [f32]) {
        let num_blocks =
            (raw_blocks.len() / IQ4_XS_BLOCK_BYTES).min(output.len() / IQ4_XS_BLOCK_SIZE);

        for b in 0..num_blocks {
            let blk = &raw_blocks[b * IQ4_XS_BLOCK_BYTES..(b + 1) * IQ4_XS_BLOCK_BYTES];
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            let out_blk = &mut output[b * IQ4_XS_BLOCK_SIZE..(b + 1) * IQ4_XS_BLOCK_SIZE];

            for ib in 0..8 {
                let low4 = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                let high2 = ((scales_h >> (2 * ib)) & 0x03) as u8;
                let ls = (low4 | (high2 << 4)) as i32;
                let dl = d * (ls - 32) as f32;

                let sub_qs = &qs[ib * 16..(ib + 1) * 16];
                let sub_out = &mut out_blk[ib * 32..(ib + 1) * 32];
                for j in 0..16 {
                    let byte = sub_qs[j];
                    sub_out[j] = dl * lut[(byte & 0x0F) as usize];
                    sub_out[j + 16] = dl * lut[(byte >> 4) as usize];
                }
            }
        }
    }

    /// Dequantize raw GGML IQ4_NL blocks (`18B -> 32` elements: `[d: f16 (2B), qs: [u8; 16]]`).
    pub fn dequantize_iq4_nl_blocks(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<IQ4_NL_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(IQ4_NL_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let qs = &blk[2..18];
            for (j, &byte) in qs.iter().enumerate() {
                if j < out_blk.len() {
                    out_blk[j] = d * KVALUES_IQ4NL[(byte & 0x0F) as usize];
                }
                if j + 16 < out_blk.len() {
                    out_blk[j + 16] = d * KVALUES_IQ4NL[(byte >> 4) as usize];
                }
            }
        }
    }

    /// Dequantize GGML IQ2_XXS superblocks (`66B -> 256` elements: `[d: f16 (2B), qs: [u16; 32]]`).
    /// 8 subblocks x 4 `u16` words (low 32 bits = 4 grid bytes, high 32 bits = 4x7-bit sign indices + 4-bit scale).
    pub fn dequantize_iq2_xxs(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<IQ2_XXS_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(IQ2_XXS_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let qs = &blk[2..66];
            for ib in 0..8 {
                let aux0 = u32::from_le_bytes([
                    qs[8 * ib],
                    qs[8 * ib + 1],
                    qs[8 * ib + 2],
                    qs[8 * ib + 3],
                ]);
                let aux1 = u32::from_le_bytes([
                    qs[8 * ib + 4],
                    qs[8 * ib + 5],
                    qs[8 * ib + 6],
                    qs[8 * ib + 7],
                ]);
                let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;

                for l in 0..4 {
                    let grid_idx = ((aux0 >> (8 * l)) & 0xFF) as usize;
                    let grid = IQ2XXS_GRID[grid_idx].to_le_bytes();
                    let signs = ksign_iq2xs(((aux1 >> (7 * l)) & 127) as u8);
                    for (j, &g) in grid.iter().enumerate() {
                        let out_idx = ib * 32 + l * 8 + j;
                        if out_idx >= out_blk.len() {
                            return;
                        }
                        let sign = if (signs & (1 << j)) != 0 {
                            -1.0_f32
                        } else {
                            1.0_f32
                        };
                        out_blk[out_idx] = db * g as f32 * sign;
                    }
                }
            }
        }
    }

    /// Dequantize GGML IQ1_S superblocks (`50B -> 256` elements: `[d: f16 (2B), qs: [u8; 32], qh: [u16; 8]]`).
    pub fn dequantize_iq1_s(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<IQ1_S_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(IQ1_S_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let qs = &blk[2..34];
            let qh = &blk[34..50];

            for ib in 0..8 {
                let qh_val = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
                let dl = d * (2 * ((qh_val >> 12) & 7) + 1) as f32;
                let delta = if (qh_val & 0x8000) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                };

                for l in 0..4 {
                    let grid_idx =
                        (qs[4 * ib + l] as usize) | ((((qh_val >> (3 * l)) & 7) as usize) << 8);
                    let grid = IQ1S_GRID[grid_idx].to_le_bytes();
                    for (j, &g) in grid.iter().enumerate() {
                        let out_idx = ib * 32 + l * 8 + j;
                        if out_idx >= out_blk.len() {
                            return;
                        }
                        out_blk[out_idx] = dl * ((g as i8) as f32 + delta);
                    }
                }
            }
        }
    }

    /// Dequantize GGML IQ1_M superblocks (`56B -> 256` elements: `[qs: [u8; 32], qh: [u8; 16], scales: [u8; 8]]`).
    pub fn dequantize_iq1_m(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<IQ1_M_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(IQ1_M_BLOCK_SIZE))
        {
            let qs_all = &blk[0..32];
            let qh_all = &blk[32..48];
            let sc_bytes = &blk[48..56];
            let sc = [
                u16::from_le_bytes([sc_bytes[0], sc_bytes[1]]),
                u16::from_le_bytes([sc_bytes[2], sc_bytes[3]]),
                u16::from_le_bytes([sc_bytes[4], sc_bytes[5]]),
                u16::from_le_bytes([sc_bytes[6], sc_bytes[7]]),
            ];
            let d_bits = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00F0)
                | ((sc[2] >> 4) & 0x0F00)
                | (sc[3] & 0xF000);
            let d = f16::from_bits(d_bits).to_f32();

            for ib in 0..8 {
                let shift = 6 * (ib % 2);
                let dl1 = d * (2 * ((sc[ib / 2] >> shift) & 0x07) + 1) as f32;
                let dl2 = d * (2 * ((sc[ib / 2] >> (shift + 3)) & 0x07) + 1) as f32;

                let qs = &qs_all[ib * 4..ib * 4 + 4];
                let qh = &qh_all[ib * 2..ib * 2 + 2];

                let idxs = [
                    (qs[0] as usize) | (((qh[0] as usize) << 8) & 0x700),
                    (qs[1] as usize) | (((qh[0] as usize) << 4) & 0x700),
                    (qs[2] as usize) | (((qh[1] as usize) << 8) & 0x700),
                    (qs[3] as usize) | (((qh[1] as usize) << 4) & 0x700),
                ];
                let deltas = [
                    if (qh[0] & 0x08) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                    if (qh[0] & 0x80) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                    if (qh[1] & 0x08) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                    if (qh[1] & 0x80) != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    },
                ];

                for l in 0..4 {
                    let dl = if l < 2 { dl1 } else { dl2 };
                    let grid = IQ1S_GRID[idxs[l]].to_le_bytes();
                    for (j, &g) in grid.iter().enumerate() {
                        let out_idx = ib * 32 + l * 8 + j;
                        if out_idx >= out_blk.len() {
                            return;
                        }
                        out_blk[out_idx] = dl * ((g as i8) as f32 + deltas[l]);
                    }
                }
            }
        }
    }

    /// Dequantize GGML IQ3_XXS superblocks (`98B -> 256` elements: `[d: f16 (2B), qs: [u8; 96]]`).
    pub fn dequantize_iq3_xxs(raw_blocks: &[u8], output: &mut [f32]) {
        for (blk, out_blk) in raw_blocks
            .as_chunks::<IQ3_XXS_BLOCK_BYTES>()
            .0
            .iter()
            .zip(output.chunks_mut(IQ3_XXS_BLOCK_SIZE))
        {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let qs = &blk[2..66];
            let scales_and_signs = &blk[66..98];

            for ib in 0..8 {
                let aux = u32::from_le_bytes([
                    scales_and_signs[4 * ib],
                    scales_and_signs[4 * ib + 1],
                    scales_and_signs[4 * ib + 2],
                    scales_and_signs[4 * ib + 3],
                ]);
                let db = d * (0.5 + (aux >> 28) as f32) * 0.25;

                for l in 0..4 {
                    let grid1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                    let grid2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                    let signs = ksign_iq2xs(((aux >> (7 * l)) & 127) as u8);
                    for j in 0..4 {
                        let idx0 = ib * 32 + l * 8 + j;
                        if idx0 >= out_blk.len() {
                            return;
                        }
                        let s0 = if (signs & (1 << j)) != 0 {
                            -1.0_f32
                        } else {
                            1.0_f32
                        };
                        out_blk[idx0] = db * grid1[j] as f32 * s0;

                        let idx1 = idx0 + 4;
                        if idx1 >= out_blk.len() {
                            return;
                        }
                        let s1 = if (signs & (1 << (j + 4))) != 0 {
                            -1.0_f32
                        } else {
                            1.0_f32
                        };
                        out_blk[idx1] = db * grid2[j] as f32 * s1;
                    }
                }
            }
        }
    }
}

pub fn dequantize_iq4_nl(packed: &[u8], scales: &[f32], lut: &[f32; 16], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq4_nl(packed, scales, lut, output);
}

pub fn dequantize_iq4_nl_blocks(raw_blocks: &[u8], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq4_nl_blocks(raw_blocks, output);
}

pub fn dequantize_iq4_xs(raw_blocks: &[u8], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq4_xs(raw_blocks, output);
}

pub fn dequantize_iq4_xs_with_lut(raw_blocks: &[u8], lut: &[f32; 16], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq4_xs_with_lut(raw_blocks, lut, output);
}

pub fn dequantize_iq2_xxs(raw_blocks: &[u8], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq2_xxs(raw_blocks, output);
}

pub fn dequantize_iq1_s(raw_blocks: &[u8], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq1_s(raw_blocks, output);
}

pub fn dequantize_iq1_m(raw_blocks: &[u8], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq1_m(raw_blocks, output);
}

pub fn dequantize_iq3_xxs(raw_blocks: &[u8], output: &mut [f32]) {
    CodebookQuantizer::dequantize_iq3_xxs(raw_blocks, output);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iq4_nl_blocks_and_truncation() {
        let mut raw = vec![0u8; IQ4_NL_BLOCK_BYTES + 7];
        raw[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        raw[2..18].fill(0x80); // low=0 (-127), high=8 (+1)

        let mut out = vec![0.0_f32; IQ4_NL_BLOCK_SIZE];
        dequantize_iq4_nl_blocks(&raw, &mut out);
        assert!((out[0] - (-63.5)).abs() < 1e-5);
        assert!((out[16] - 0.5).abs() < 1e-5);

        let mut short_out = vec![1.0_f32; 5];
        dequantize_iq4_nl_blocks(&raw[..17], &mut short_out);
        assert_eq!(short_out, vec![1.0; 5]);

        dequantize_iq4_nl_blocks(&raw, &mut short_out);
        assert!((short_out[4] - (-63.5)).abs() < 1e-5);
    }

    #[test]
    fn test_iq2_xxs_superblock_and_bounds() {
        let mut raw = [0u8; IQ2_XXS_BLOCK_BYTES];
        raw[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        // Subblock 0: aux0 = 0 (grid index 0 -> all 0x08), aux1 = (3 << 28) | 1 (sign idx 1 -> 0b1000_0001)
        // db = 1.0 * (0.5 + 3) * 0.25 = 0.875; grid byte = 8 => magnitude = 7.0
        // signs[0] = 0b1000_0001 => elem 0 is -7.0, elem 1..6 are +7.0, elem 7 is -7.0
        raw[2..6].copy_from_slice(&0u32.to_le_bytes());
        raw[6..10].copy_from_slice(&((3u32 << 28) | 1u32).to_le_bytes());

        let mut out = vec![0.0_f32; 256];
        dequantize_iq2_xxs(&raw, &mut out);
        assert!((out[0] - (-7.0)).abs() < 1e-5);
        assert!((out[1] - 7.0).abs() < 1e-5);
        assert!((out[6] - 7.0).abs() < 1e-5);
        assert!((out[7] - (-7.0)).abs() < 1e-5);

        let mut short_out = vec![0.0_f32; 5];
        dequantize_iq2_xxs(&raw, &mut short_out);
        assert!((short_out[0] - (-7.0)).abs() < 1e-5);
        dequantize_iq2_xxs(&raw[..65], &mut out);
    }

    #[test]
    fn test_iq1_s_superblock_and_bounds() {
        let mut raw = [0u8; IQ1_S_BLOCK_BYTES];
        raw[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        // Subblock 0: qh = (1 << 12) | 0x8000 => dl = 2.0 * 3 = 6.0, delta = -0.125
        // grid_idx = 0 => IQ1S_GRID[0] = 0xffffffffffffffff (all -1) => val = 6.0 * (-1.0 - 0.125) = -6.75
        raw[34..36].copy_from_slice(&((1u16 << 12) | 0x8000).to_le_bytes());

        let mut out = vec![0.0_f32; 256];
        dequantize_iq1_s(&raw, &mut out);
        assert!((out[0] - (-6.75)).abs() < 1e-5);
        assert!((out[7] - (-6.75)).abs() < 1e-5);

        // Verify grid table populated cleanly with ternary entries
        assert_eq!(IQ1S_GRID[0], 0xffffffffffffffff);
        assert_ne!(IQ1S_GRID[2047], 0);

        let mut short_out = vec![0.0_f32; 3];
        dequantize_iq1_s(&raw, &mut short_out);
        assert!((short_out[2] - (-6.75)).abs() < 1e-5);
        dequantize_iq1_s(&raw[..49], &mut out);
    }

    #[test]
    fn test_iq3_xxs_superblock_and_bounds() {
        let mut raw = [0u8; IQ3_XXS_BLOCK_BYTES];
        raw[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        // Subblock 0: aux = (1 << 28) | 1 => db = (0.5 + 1.0) * 0.25 = 0.375
        // qs[0] = 0, qs[1] = 0 => IQ3XXS_GRID[0] = 0x04040404 (bytes = [4,4,4,4])
        // signs = ksign_iq2xs(1) = 0b1000_0001 => elem 0 negative, elem 1..6 positive, elem 7 negative
        raw[66..70].copy_from_slice(&((1u32 << 28) | 1u32).to_le_bytes());

        let mut out = vec![0.0_f32; 256];
        dequantize_iq3_xxs(&raw, &mut out);
        assert!((out[0] - (-1.5)).abs() < 1e-5);
        assert!((out[1] - 1.5).abs() < 1e-5);
        assert!((out[6] - 1.5).abs() < 1e-5);
        assert!((out[7] - (-1.5)).abs() < 1e-5);

        let mut short_out = vec![0.0_f32; 6];
        dequantize_iq3_xxs(&raw, &mut short_out);
        assert!((short_out[5] - 1.5).abs() < 1e-5);
        dequantize_iq3_xxs(&raw[..97], &mut out);
    }

    #[test]
    fn test_iq1_m_superblock_and_bounds() {
        let mut raw = [0u8; IQ1_M_BLOCK_BYTES];
        // d = 2.0 (f16 0x4000): top 4 nibbles across sc[0..4] (sc[3] & 0xf000 = 0x4000), dl1 = 2*(2*0+1) = 2.0
        raw[54..56].copy_from_slice(&0x4000u16.to_le_bytes());
        // grid_idx 0 => all -1 bytes, delta[0] = +0.125 => -0.875 * 2.0 = -1.75
        let mut out = vec![0.0_f32; IQ1_M_BLOCK_SIZE];
        dequantize_iq1_m(&raw, &mut out);
        assert!((out[0] - (-1.75)).abs() < 1e-5);
        dequantize_iq1_m(&raw[..55], &mut out);
    }
}
