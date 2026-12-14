// crates/urn/src/lib.rs
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod io;
pub mod nn;
pub mod safetensors;
pub mod tensor;

pub use nn::{Linear, Mlp};
pub use tensor::Tensor;

#[derive(Debug)]
pub enum Error {
    SafeTensors(safetensors::SafeTensorError),
    UnsupportedDtype(safetensors::Dtype),
    InvalidShape,
    DataConversion,
}

impl From<safetensors::SafeTensorError> for Error {
    fn from(e: safetensors::SafeTensorError) -> Self {
        Self::SafeTensors(e)
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::safetensors::{Dtype, SafeTensorError, SafeTensors};
    use crate::{Error, Mlp, Tensor};

    fn make_safetensors(header_json: &str, data: &[u8]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(8 + header_json.len() + data.len());
        buf.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json.as_bytes());
        buf.extend_from_slice(data);
        buf
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn tensor_ops_and_broadcast() {
        let a = Tensor::from_f32(vec![1.0, -2.0, 3.0, 4.0, 5.0, -6.0], &[2, 3]);
        let b = Tensor::from_f32(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3])
            .transpose_2d();
        let bias = Tensor::from_f32(vec![1.0, -100.0], &[1, 2]);

        let y = a.matmul(&b).add(&bias).relu().to_vec_f32().unwrap();
        // row 0: [1*10-2*20+3*30, 1*40-2*50+3*60] = [60, 120] + [1, -100] = [61, 20]
        // row 1: [4*10+5*20-6*30, 4*40+5*50-6*60] = [-40, 50] + [1, -100] = [-39, -50] -> [0, 0]
        assert_eq!(y, vec![61.0, 20.0, 0.0, 0.0]);
    }

    #[test]
    fn safetensors_mlp_and_metadata() {
        // fc1: Linear(2 -> 2), weight [2, 2], bias [2]
        // fc2: Linear(2 -> 1), weight [1, 2], bias [1]
        let fc1_w = [1.0f32, 2.0, -1.0, 0.5];
        let fc1_b = [0.0f32, 1.0];
        let fc2_w = [3.0f32, 4.0];
        let fc2_b = [-1.0f32];

        let mut data = Vec::new();
        data.extend_from_slice(&f32_bytes(&fc1_w)); // 0..16
        data.extend_from_slice(&f32_bytes(&fc1_b)); // 16..24
        data.extend_from_slice(&f32_bytes(&fc2_w)); // 24..32
        data.extend_from_slice(&f32_bytes(&fc2_b)); // 32..36

        let header = r#"{
            "__metadata__": {"format": "pt", "note": "escaped \"quote\" \u0041"},
            "fc1.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},
            "fc1.bias": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]},
            "fc2.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [24, 32]},
            "fc2.bias": {"dtype": "F32", "shape": [1], "data_offsets": [32, 36]}
        }"#;
        let bytes = make_safetensors(header, &data);
        let model = Mlp::from_bytes(&bytes).unwrap();
        // h = relu([1*2 + 2*1 + 0, -1*2 + 0.5*1 + 1]) = relu([4.0, -0.5]) = [4.0, 0.0]
        // y = 3*4 + 4*0 - 1 = 11.0
        let out = model.forward(&[2.0, 1.0]).unwrap();
        assert_eq!(out, vec![11.0]);
    }

    #[test]
    fn safetensors_rejects_bad_headers_and_dtypes() {
        assert!(matches!(
            SafeTensors::deserialize(&[0; 7]),
            Err(SafeTensorError::HeaderTooSmall)
        ));

        let bad_offset = make_safetensors(
            r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}"#,
            &[0; 8],
        );
        assert!(matches!(
            SafeTensors::deserialize(&bad_offset),
            Err(SafeTensorError::InvalidOffset)
        ));

        let oob = make_safetensors(
            r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}"#,
            &[0; 4],
        );
        assert!(matches!(
            SafeTensors::deserialize(&oob),
            Err(SafeTensorError::InvalidOffset)
        ));

        let trailing = make_safetensors("{} trailing", &[]);
        assert!(matches!(
            SafeTensors::deserialize(&trailing),
            Err(SafeTensorError::InvalidHeader)
        ));

        let dup = make_safetensors(
            r#"{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}"#,
            &[0; 4],
        );
        assert!(matches!(
            SafeTensors::deserialize(&dup),
            Err(SafeTensorError::InvalidHeader)
        ));

        let f16 = make_safetensors(
            r#"{"fc1.weight": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}"#,
            &[0; 2],
        );
        let st = SafeTensors::deserialize(&f16).unwrap();
        assert!(matches!(
            crate::io::load_f32(&st, "fc1.weight"),
            Err(Error::UnsupportedDtype(Dtype::Other(s))) if s == String::from("F16")
        ));
    }
}
