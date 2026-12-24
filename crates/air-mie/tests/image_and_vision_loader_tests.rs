use air_core::model::safetensors::parse_safetensors_auto;
use air_mie::image_decode::{decode_image_rgb, decode_image_to_square_rgb};
use air_mie::neural_towers::{AudioEncoder, VisionTower};

// Real 16x16 RGB gradient (x*16, y*16, 255-x*16) encoded by Python Pillow.
const RGB_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAHklEQVR4nGNkYPgvwPCBeMTCIMBAEhjVMKph6GgAADlSES1ZvtAJAAAAAElFTkSuQmCC";
const RGBA_PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAIklEQVR4nGNkYPj/X4DhAwO5mIVBgIEiMGrAqAGjBgwWAwBhchIsluM2lwAAAABJRU5ErkJggg==";
const JPEG_444_B64: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAQABADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4g8E/sqfcxpv/AI5X+j3jFxh/E97ufIeFXHv8P3+x6/4J/ZU+5/xLv/Ha/wAqfGHjD+J73c/0q8KuPf4fv9j7O8E/sqfc/wCJb/45X9WeMPGH8T3u5/z/APhVx7/D9/sev+Cf2VPuf8S3H/Aa/wAqfGLjD+J73c/0q8KuPf4fv9j/2Q==";
const JPEG_420_B64: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4RDgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAQABADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5q0T4U/d/c/pXoGifCr7v7n9K+idE+FP3f3P6V3+ifCr7v7n9K9Txh4w/i+93I8KuPf4fv9j/2Q==";

fn b64_decode(s: &str) -> Vec<u8> {
    let lut = |b: u8| -> u8 {
        match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => 0,
        }
    };
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        if chunk.len() < 4 {
            break;
        }
        let v = ((lut(chunk[0]) as u32) << 18)
            | ((lut(chunk[1]) as u32) << 12)
            | ((lut(chunk[2]) as u32) << 6)
            | (lut(chunk[3]) as u32);
        out.push(((v >> 16) & 0xFF) as u8);
        if chunk[2] != b'=' {
            out.push(((v >> 8) & 0xFF) as u8);
        }
        if chunk[3] != b'=' {
            out.push((v & 0xFF) as u8);
        }
    }
    out
}

#[test]
fn test_pure_rust_png_and_jpeg_decode_pillow_fixtures() {
    for (label, b64, tol) in [
        ("rgb_png", RGB_PNG_B64, 0i32),
        ("rgba_png", RGBA_PNG_B64, 0i32),
        ("jpeg_444", JPEG_444_B64, 18i32),
        ("jpeg_420", JPEG_420_B64, 24i32),
    ] {
        let raw = b64_decode(b64);
        let (w, h, rgb) =
            decode_image_rgb(&raw, 16).unwrap_or_else(|e| panic!("{label} decode failed: {e}"));
        assert_eq!((w, h), (16, 16), "{label} dims mismatch");
        assert_eq!(rgb.len(), 16 * 16 * 3);
        let mut max_err = 0i32;
        for y in 0..16usize {
            for x in 0..16usize {
                let d = (y * 16 + x) * 3;
                let er = ((rgb[d] as i32) - (x * 16) as i32).abs();
                let eg = ((rgb[d + 1] as i32) - (y * 16) as i32).abs();
                let eb = ((rgb[d + 2] as i32) - (255 - x * 16) as i32).abs();
                max_err = max_err.max(er).max(eg).max(eb);
            }
        }
        assert!(
            max_err <= tol,
            "{label} max pixel err {max_err} exceeded tolerance {tol}"
        );

        let sq = decode_image_to_square_rgb(&raw, 28).unwrap();
        assert_eq!(sq.len(), 28 * 28 * 3);
    }
}

fn write_st(path: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut parts = Vec::new();
    let mut data = Vec::<u8>::new();
    for (name, shape, vals) in tensors {
        let start = data.len();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let end = data.len();
        let shape_s = shape
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        parts.push(format!(
            "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_s}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header = format!("{{{}}}", parts.join(","));
    let hb = header.as_bytes();
    let mut buf = Vec::with_capacity(8 + hb.len() + data.len());
    buf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    buf.extend_from_slice(hb);
    buf.extend_from_slice(&data);
    std::fs::write(path, buf).unwrap();
}

#[test]
fn test_vision_and_audio_towers_load_from_safetensors() {
    let path =
        std::env::temp_dir().join(format!("air_mm_tower_{}.safetensors", std::process::id()));
    let h = 8usize;
    let patch_dim = 12usize;
    write_st(
        &path,
        &[
            (
                "visual.patch_embed.proj.weight",
                vec![h, patch_dim],
                vec![0.1; h * patch_dim],
            ),
            ("visual.pos_embed.weight", vec![4, h], vec![0.02; 4 * h]),
            (
                "visual.blocks.0.attn.q.weight",
                vec![h, h],
                vec![0.05; h * h],
            ),
            (
                "visual.blocks.0.attn.k.weight",
                vec![h, h],
                vec![0.05; h * h],
            ),
            (
                "visual.blocks.0.attn.v.weight",
                vec![h, h],
                vec![0.05; h * h],
            ),
            (
                "visual.blocks.0.attn.proj.weight",
                vec![h, h],
                vec![0.05; h * h],
            ),
            (
                "visual.blocks.0.mlp.fc1.weight",
                vec![16, h],
                vec![0.04; 16 * h],
            ),
            (
                "visual.blocks.0.mlp.fc2.weight",
                vec![h, 16],
                vec![0.04; h * 16],
            ),
            (
                "visual.merger.weight",
                vec![6, h * 2],
                vec![0.08; 6 * h * 2],
            ),
            (
                "audio_tower.conv1.weight",
                vec![h, 4, 3],
                vec![0.05; h * 4 * 3],
            ),
            (
                "audio_tower.conv2.weight",
                vec![h, h, 3],
                vec![0.05; h * h * 3],
            ),
            (
                "audio_tower.layers.0.self_attn.q_proj.weight",
                vec![h, h],
                vec![0.05; h * h],
            ),
        ],
    );
    let st = parse_safetensors_auto(&path).unwrap();
    let vit = VisionTower::from_safetensors(&st)
        .unwrap()
        .expect("VisionTower should load from visual.* keys");
    assert_eq!(
        (vit.patch_dim, vit.hidden_dim, vit.out_dim, vit.merge_factor),
        (12, 8, 6, 2)
    );
    assert_eq!(vit.layers.len(), 1);
    let v_a = vit.forward(&[0.1f32; 4 * 12], 4).unwrap();
    let v_b = vit.forward(&[0.9f32; 4 * 12], 4).unwrap();
    assert_eq!(v_a.len(), 2 * 6);
    assert!(v_a.iter().all(|v| v.is_finite()));
    let diff: f32 = v_a.iter().zip(v_b.iter()).map(|(a, b)| (a - b).abs()).sum();
    assert!(diff > 1e-3, "ViT output must depend on input pixels");

    let aud = AudioEncoder::from_safetensors(&st)
        .unwrap()
        .expect("AudioEncoder should load from audio_tower.* keys");
    assert_eq!((aud.n_mels, aud.hidden_dim), (4, 8));
    let a_out = aud.forward(&[0.2f32; 6 * 4], 6).unwrap();
    assert_eq!(a_out.len(), 3 * 8);
    assert!(a_out.iter().all(|v| v.is_finite()));

    let _ = std::fs::remove_file(&path);
}

fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn encode_q8_0_row(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in vals.chunks(32) {
        let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
        out.extend_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        for &v in chunk {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

#[test]
fn test_mmproj_bf16_and_q8_0_gguf_load_packed_and_tts_loader() {
    use air_core::model::gguf_parser::GgufFile;
    use air_mie::neural_towers::TtsAcousticDecoder;

    let patch_dim = 64usize; // multiple of 32 for Q8_0
    let hidden = 32usize;
    let out_dim = 32usize;
    let make_gguf =
        |path: &std::path::Path, dtype_id: u32, raw_proj: &[u8], raw_qkv: &[u8], raw_mm: &[u8]| {
            let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
                (
                    "v.patch_embd.weight",
                    vec![patch_dim as u64, hidden as u64],
                    dtype_id,
                    raw_proj.to_vec(),
                ),
                (
                    "v.blk.0.attn_q.weight",
                    vec![hidden as u64, hidden as u64],
                    dtype_id,
                    raw_qkv.to_vec(),
                ),
                (
                    "v.blk.0.attn_k.weight",
                    vec![hidden as u64, hidden as u64],
                    dtype_id,
                    raw_qkv.to_vec(),
                ),
                (
                    "v.blk.0.attn_v.weight",
                    vec![hidden as u64, hidden as u64],
                    dtype_id,
                    raw_qkv.to_vec(),
                ),
                (
                    "v.blk.0.attn_out.weight",
                    vec![hidden as u64, hidden as u64],
                    dtype_id,
                    raw_qkv.to_vec(),
                ),
                (
                    "v.blk.0.ffn_up.weight",
                    vec![hidden as u64, hidden as u64],
                    dtype_id,
                    raw_qkv.to_vec(),
                ),
                (
                    "v.blk.0.ffn_down.weight",
                    vec![hidden as u64, hidden as u64],
                    dtype_id,
                    raw_qkv.to_vec(),
                ),
                (
                    "mm.0.weight",
                    vec![hidden as u64, out_dim as u64],
                    dtype_id,
                    raw_mm.to_vec(),
                ),
            ];
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&0u64.to_le_bytes()); // kv_count
            let mut offset = 0u64;
            let mut payload = Vec::new();
            for (name, dims, tid, bytes) in &tensors {
                write_gguf_str(&mut hdr, name);
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&tid.to_le_bytes());
                hdr.extend_from_slice(&offset.to_le_bytes());
                offset += bytes.len() as u64;
                payload.extend_from_slice(bytes);
            }
            let pad = (32 - (hdr.len() % 32)) % 32;
            hdr.resize(hdr.len() + pad, 0);
            hdr.extend_from_slice(&payload);
            std::fs::write(path, hdr).unwrap();
        };

    let f32_proj: Vec<f32> = (0..hidden * patch_dim)
        .map(|i| ((i as f32) * 0.01).sin() * 0.2)
        .collect();
    let f32_qkv: Vec<f32> = (0..hidden * hidden)
        .map(|i| ((i as f32) * 0.02).cos() * 0.1)
        .collect();
    let f32_mm: Vec<f32> = (0..out_dim * hidden)
        .map(|i| ((i as f32) * 0.03).sin() * 0.1)
        .collect();

    let to_bf16 = |xs: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &v in xs {
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    };
    let bf16_path =
        std::env::temp_dir().join(format!("air_mmproj_bf16_{}.gguf", std::process::id()));
    let q8_path = std::env::temp_dir().join(format!("air_mmproj_q8_{}.gguf", std::process::id()));
    let f32_path = std::env::temp_dir().join(format!("air_mmproj_f32_{}.gguf", std::process::id()));

    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    make_gguf(
        &f32_path,
        0,
        &f32_bytes(&f32_proj),
        &f32_bytes(&f32_qkv),
        &f32_bytes(&f32_mm),
    );
    make_gguf(
        &bf16_path,
        30,
        &to_bf16(&f32_proj),
        &to_bf16(&f32_qkv),
        &to_bf16(&f32_mm),
    );
    make_gguf(
        &q8_path,
        8,
        &encode_q8_0_row(&f32_proj),
        &encode_q8_0_row(&f32_qkv),
        &encode_q8_0_row(&f32_mm),
    );

    let vit_f32 = VisionTower::from_gguf(&GgufFile::open(&f32_path).unwrap())
        .unwrap()
        .unwrap();
    let vit_bf16 = VisionTower::from_gguf(&GgufFile::open(&bf16_path).unwrap())
        .unwrap()
        .unwrap();
    let vit_q8 = VisionTower::from_gguf(&GgufFile::open(&q8_path).unwrap())
        .unwrap()
        .unwrap();

    assert_eq!(vit_bf16.weight_dtype_label(), "BF16");
    assert_eq!(vit_q8.weight_dtype_label(), "Q8_0");
    assert_eq!(
        vit_bf16.weight_bytes() * 2,
        vit_f32.weight_bytes(),
        "BF16 must use exact 2x less RAM"
    );
    assert!(
        (vit_q8.weight_bytes() as f64) < (vit_f32.weight_bytes() as f64) / 3.5,
        "Q8_0 must use >3.5x less RAM than FP32"
    );

    let patches: Vec<f32> = (0..2 * patch_dim)
        .map(|i| ((i as f32) * 0.05).sin())
        .collect();
    let y_f32 = vit_f32.forward(&patches, 2).unwrap();
    let y_bf16 = vit_bf16.forward(&patches, 2).unwrap();
    let y_q8 = vit_q8.forward(&patches, 2).unwrap();
    let diff_bf16 = y_f32
        .iter()
        .zip(&y_bf16)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let diff_q8 = y_f32
        .iter()
        .zip(&y_q8)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_bf16 < 0.05, "BF16 vs FP32 max diff={diff_bf16}");
    assert!(diff_q8 < 0.05, "Q8_0 vs FP32 max diff={diff_q8}");

    // TTS acoustic decoder SafeTensors checkpoint loader
    let tts_path =
        std::env::temp_dir().join(format!("air_tts_ckpt_{}.safetensors", std::process::id()));
    write_st(
        &tts_path,
        &[
            ("decoder.in_proj.weight", vec![8, 4], vec![0.1; 32]),
            ("decoder.style_gamma.weight", vec![8, 2], vec![0.2; 16]),
            ("decoder.style_beta.weight", vec![8, 2], vec![0.1; 16]),
            ("decoder.res_conv.weight", vec![8, 8, 3], vec![0.05; 192]),
            ("decoder.out_proj.weight", vec![6, 8], vec![0.15; 48]),
        ],
    );
    let tts_st = parse_safetensors_auto(&tts_path).unwrap();
    let tts = TtsAcousticDecoder::from_safetensors(&tts_st)
        .unwrap()
        .expect("TTS loader should succeed");
    let wav = tts.forward(&[0.3f32; 3 * 4], 3, &[0.5, -0.5]).unwrap();
    assert_eq!(wav.len(), 18);
    assert!(wav.iter().all(|v| v.is_finite() && *v >= -1.0 && *v <= 1.0));

    let _ = std::fs::remove_file(&f32_path);
    let _ = std::fs::remove_file(&bf16_path);
    let _ = std::fs::remove_file(&q8_path);
    let _ = std::fs::remove_file(&tts_path);
}
