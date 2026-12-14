// crates/urn/src/tensor.rs
use alloc::vec::Vec;
use urn_cpu::{Flex, FlexDevice, FlexTensor};
use urn_ops::{
    ops::{ActivationOps, FloatTensorOps},
    read_sync, Shape, TensorData,
};

use crate::Error;

#[derive(Clone)]
pub struct Tensor {
    inner: FlexTensor,
}

impl Tensor {
    pub fn from_f32(data: Vec<f32>, shape: &[usize]) -> Self {
        let device = FlexDevice::default();
        let td = TensorData::new(data, shape.to_vec());
        Self {
            inner: Flex::float_from_data(td, &device),
        }
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        Self {
            inner: Flex::float_matmul(self.inner.clone(), rhs.inner.clone()),
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        Self {
            inner: Flex::float_add(self.inner.clone(), rhs.inner.clone()),
        }
    }

    pub fn relu(&self) -> Self {
        Self {
            inner: Flex::relu(self.inner.clone()),
        }
    }

    pub fn transpose_2d(&self) -> Self {
        Self {
            inner: Flex::float_swap_dims(self.inner.clone(), 0, 1),
        }
    }

    pub fn reshape(&self, shape: &[usize]) -> Self {
        Self {
            inner: Flex::float_reshape(self.inner.clone(), Shape::from(shape)),
        }
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>, Error> {
        let td = read_sync(Flex::float_into_data(self.inner.clone()))?;
        td.try_to_vec::<f32>().map_err(|_| Error::DataConversion)
    }
}
