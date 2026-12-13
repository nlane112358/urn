// crates/urn/src/lib.rs
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod io;
pub mod nn;
pub mod tensor;

pub use nn::{Linear, Mlp};
pub use tensor::Tensor;

#[derive(Debug)]
pub enum Error {
    Execution(urn_ops::ExecutionError),
    SafeTensors(safetensors::SafeTensorError),
    UnsupportedDtype(safetensors::Dtype),
    InvalidShape,
    DataConversion,
}

impl From<urn_ops::ExecutionError> for Error {
    fn from(e: urn_ops::ExecutionError) -> Self {
        Self::Execution(e)
    }
}

impl From<safetensors::SafeTensorError> for Error {
    fn from(e: safetensors::SafeTensorError) -> Self {
        Self::SafeTensors(e)
    }
}
