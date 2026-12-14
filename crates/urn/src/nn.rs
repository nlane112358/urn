// crates/urn/src/nn.rs
use alloc::vec::Vec;

use crate::safetensors::SafeTensors;
use crate::{io, Error, Tensor};

pub struct Linear {
    weight_t: Tensor, // Pre-transposed to [in_features, out_features]
    bias: Tensor,     // Reshaped to [1, out_features]
}

impl Linear {
    /// Loads a PyTorch nn.Linear layer (weight: [out, in], bias: [out]).
    pub fn from_safetensors(
        st: &SafeTensors<'_>,
        weight_key: &str,
        bias_key: &str,
    ) -> Result<Self, Error> {
        let weight_t = io::load_f32(st, weight_key)?.transpose_2d();
        let bias_view = st.tensor(bias_key)?;
        if bias_view.shape().len() != 1 {
            return Err(Error::InvalidShape);
        }
        let out_dim = bias_view.shape()[0];
        let bias = io::load_f32(st, bias_key)?.reshape(&[1, out_dim]);
        Ok(Self { weight_t, bias })
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.weight_t).add(&self.bias)
    }
}

pub struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let st = SafeTensors::deserialize(bytes)?;
        Ok(Self {
            fc1: Linear::from_safetensors(&st, "fc1.weight", "fc1.bias")?,
            fc2: Linear::from_safetensors(&st, "fc2.weight", "fc2.bias")?,
        })
    }

    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, Error> {
        let x = Tensor::from_f32(input.to_vec(), &[1, input.len()]);
        let h = self.fc1.forward(&x).relu();
        self.fc2.forward(&h).to_vec_f32()
    }
}
