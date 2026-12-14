// crates/urn/src/tensor.rs
use alloc::vec;
use alloc::vec::Vec;

use crate::Error;

fn checked_numel(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    pub fn from_f32(data: Vec<f32>, shape: &[usize]) -> Self {
        assert_eq!(
            checked_numel(shape),
            Some(data.len()),
            "tensor data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        Self {
            data,
            shape: shape.to_vec(),
        }
    }

    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(self.shape.len(), 2, "matmul lhs must be 2D");
        assert_eq!(rhs.shape.len(), 2, "matmul rhs must be 2D");
        let (m, k) = (self.shape[0], self.shape[1]);
        let (rhs_k, n) = (rhs.shape[0], rhs.shape[1]);
        assert_eq!(k, rhs_k, "matmul inner dimension mismatch: {k} != {rhs_k}");

        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let out_row = &mut out[i * n..(i + 1) * n];
            for k_idx in 0..k {
                let a = self.data[i * k + k_idx];
                let rhs_row = &rhs.data[k_idx * n..(k_idx + 1) * n];
                for (o, &b) in out_row.iter_mut().zip(rhs_row.iter()) {
                    *o += a * b;
                }
            }
        }
        Self {
            data: out,
            shape: vec![m, n],
        }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        if self.shape == rhs.shape {
            let data = self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(&a, &b)| a + b)
                .collect();
            return Self {
                data,
                shape: self.shape.clone(),
            };
        }
        if self.shape.len() == 2 && rhs.shape.len() == 2 && self.shape[1] == rhs.shape[1] {
            if rhs.shape[0] == 1 {
                return Self::add_row_broadcast(&self.data, self.shape[0], self.shape[1], &rhs.data);
            }
            if self.shape[0] == 1 {
                return Self::add_row_broadcast(&rhs.data, rhs.shape[0], rhs.shape[1], &self.data);
            }
        }
        panic!(
            "incompatible shapes for add: {:?} and {:?}",
            self.shape, rhs.shape
        );
    }

    fn add_row_broadcast(mat: &[f32], rows: usize, cols: usize, row: &[f32]) -> Self {
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let src = &mat[r * cols..(r + 1) * cols];
            for (&a, &b) in src.iter().zip(row.iter()) {
                out.push(a + b);
            }
        }
        Self {
            data: out,
            shape: vec![rows, cols],
        }
    }

    pub fn relu(&self) -> Self {
        let data = self
            .data
            .iter()
            .map(|&x| if x <= 0.0 { 0.0 } else { x })
            .collect();
        Self {
            data,
            shape: self.shape.clone(),
        }
    }

    pub fn transpose_2d(&self) -> Self {
        assert_eq!(self.shape.len(), 2, "transpose_2d expects a 2D tensor");
        let (rows, cols) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let src = &self.data[r * cols..(r + 1) * cols];
            for (c, &v) in src.iter().enumerate() {
                out[c * rows + r] = v;
            }
        }
        Self {
            data: out,
            shape: vec![cols, rows],
        }
    }

    pub fn reshape(&self, shape: &[usize]) -> Self {
        assert_eq!(
            checked_numel(shape),
            Some(self.data.len()),
            "cannot reshape {} elements into {:?}",
            self.data.len(),
            shape
        );
        Self {
            data: self.data.clone(),
            shape: shape.to_vec(),
        }
    }

    pub fn to_vec_f32(&self) -> Result<Vec<f32>, Error> {
        Ok(self.data.clone())
    }
}
