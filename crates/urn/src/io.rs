// crates/urn/src/io.rs
use alloc::vec::Vec;

use crate::safetensors::{Dtype, SafeTensors};
use crate::{Error, Tensor};

pub fn load_f32(st: &SafeTensors<'_>, name: &str) -> Result<Tensor, Error> {
    let view = st.tensor(name)?;
    if *view.dtype() != Dtype::F32 {
        return Err(Error::UnsupportedDtype(view.dtype().clone()));
    }
    let values: Vec<f32> = view
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(Tensor::from_f32(values, view.shape()))
}
