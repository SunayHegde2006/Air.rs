use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::error::{AirError, Result};

fn default_block_size() -> usize {
    128
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HadamardConfig {
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    #[serde(default)]
    pub sign_flips: HashMap<String, Vec<f32>>,
    #[serde(default)]
    pub apply_to_activations: bool,
}

impl Default for HadamardConfig {
    fn default() -> Self {
        Self {
            block_size: default_block_size(),
            sign_flips: HashMap::new(),
            apply_to_activations: false,
        }
    }
}

impl HadamardConfig {
    pub fn from_json_str(s: &str) -> Result<Self> {
        if s.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(s).map_err(|e| AirError::Config(format!("invalid hadamard.json: {e}")))
    }
}

#[inline]
fn prev_power_of_two(n: usize) -> usize {
    debug_assert!(n > 0);
    1usize << (usize::BITS - 1 - n.leading_zeros())
}

/// In-place orthonormal Walsh-Hadamard transform over the largest power-of-two prefix of `block`.
pub fn hadamard_transform_block(block: &mut [f32]) {
    let n = block.len();
    if n <= 1 {
        return;
    }
    let eff_bs = prev_power_of_two(n);
    let mut h = 1;
    while h < eff_bs {
        for chunk in block[..eff_bs].chunks_exact_mut(h * 2) {
            let (left, right) = chunk.split_at_mut(h);
            for (a, b) in left.iter_mut().zip(right.iter_mut()) {
                let x = *a;
                let y = *b;
                *a = x + y;
                *b = x - y;
            }
        }
        h <<= 1;
    }
    let scale = 1.0 / (eff_bs as f32).sqrt();
    for x in &mut block[..eff_bs] {
        *x *= scale;
    }
}

/// Applies optional periodic `signs` flip and blockwise orthonormal Walsh-Hadamard transform.
pub fn hadamard_transform(data: &mut [f32], block_size: usize, signs: Option<&[f32]>) {
    if let Some(s) = signs.filter(|s| !s.is_empty()) {
        for (i, x) in data.iter_mut().enumerate() {
            *x *= s[i % s.len()];
        }
    }
    let n = data.len();
    if n <= 1 {
        return;
    }
    let eff_bs = prev_power_of_two(block_size.max(1).min(n));
    if eff_bs <= 1 {
        return;
    }
    for chunk in data.chunks_exact_mut(eff_bs) {
        hadamard_transform_block(chunk);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l2_norm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    #[test]
    fn test_hadamard_involution_and_norm() {
        for &(len, bs) in &[
            (16, 16),
            (64, 32),
            (128, 128),
            (100, 128),
            (1, 128),
            (0, 64),
        ] {
            let orig: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.37).sin() * 2.5).collect();
            let mut buf = orig.clone();

            hadamard_transform(&mut buf, bs, None);
            assert!(
                (l2_norm(&buf) - l2_norm(&orig)).abs() < 1e-4,
                "norm mismatch for len={len}, bs={bs}"
            );

            hadamard_transform(&mut buf, bs, None);
            for (i, (&got, &want)) in buf.iter().zip(orig.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-5,
                    "involution mismatch at {i} for len={len}, bs={bs}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn test_hadamard_block_and_sign_flips() {
        let orig = vec![1.0, -2.0, 3.5, 0.25, -1.5, 4.0, 0.5, -0.75];
        let signs = vec![1.0, -1.0, 1.0, -1.0];
        let mut buf = orig.clone();

        hadamard_transform(&mut buf, 8, Some(&signs));
        assert!((l2_norm(&buf) - l2_norm(&orig)).abs() < 1e-5);

        // Inverse of (H * diag(signs)) is (diag(signs) * H).
        hadamard_transform_block(&mut buf);
        for (i, x) in buf.iter_mut().enumerate() {
            *x *= signs[i % signs.len()];
        }
        for (got, want) in buf.iter().zip(orig.iter()) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    #[test]
    fn test_hadamard_config_from_json_str() {
        let full = HadamardConfig::from_json_str(
            r#"{"block_size": 1024, "apply_to_activations": true, "sign_flips": {"default": [1.0, -1.0]}}"#,
        )
        .unwrap();
        assert_eq!(full.block_size, 1024);
        assert!(full.apply_to_activations);
        assert_eq!(full.sign_flips.get("default").unwrap(), &[1.0, -1.0]);

        let empty_obj = HadamardConfig::from_json_str("{}").unwrap();
        assert_eq!(empty_obj, HadamardConfig::default());
        assert_eq!(empty_obj.block_size, 128);
        assert!(!empty_obj.apply_to_activations);

        let empty_str = HadamardConfig::from_json_str("   ").unwrap();
        assert_eq!(empty_str, HadamardConfig::default());

        assert!(HadamardConfig::from_json_str("{bad json").is_err());
    }
}
