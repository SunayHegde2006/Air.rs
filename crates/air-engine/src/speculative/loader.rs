//! Shared SafeTensors weight loader for speculative drafters (MTP, EAGLE-2/3, DFlash 1/2, DSpark, Medusa).

use air_core::error::Result;
use air_core::model::safetensors::{parse_safetensors_auto, SafeTensorModel};
use std::path::Path;

pub(crate) fn load_safetensors_model(path: &Path) -> Result<SafeTensorModel> {
    if path.is_dir() {
        let single = path.join("model.safetensors");
        let idx = path.join("model.safetensors.index.json");
        let target = if single.exists() {
            single
        } else if idx.exists() {
            idx
        } else {
            single
        };
        Ok(parse_safetensors_auto(&target)?)
    } else {
        Ok(parse_safetensors_auto(path)?)
    }
}

pub(crate) fn read_tensor_exact(
    model: &SafeTensorModel,
    candidates: &[&str],
    expected_len: usize,
) -> Result<Option<Vec<f32>>> {
    for name in candidates {
        if let Some(info) = model.get(name) {
            if info.num_elements() == expected_len {
                return Ok(Some(info.read_f32_vec()?));
            }
        }
    }
    Ok(None)
}
