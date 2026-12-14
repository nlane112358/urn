# urn-prim

> Core types and utilities shared across the [urn](../../README.md) workspace (derived from `burn-std` `0.22.1`)

- `Shape`, slicing (`s!`) and indexing helpers.
- `DType`, the element traits and conversions, and `TensorData`, the backend-independent
  representation of tensor contents.
- `Distribution` for random tensor initialization.
- `DeviceSettings`, per-device defaults such as dtypes.
- Quantization schemes, `Bytes`, identifiers and errors.
- `config`: runtime configuration read from `burn.toml`.
- `network`: file downloads with a progress bar (`network` feature).

In this workspace, [`urn-ops`](../urn-ops/README.md) re-exports the core types needed by backend
implementations such as [`urn-cpu`](../urn-cpu/README.md); there is no `burn` umbrella crate. This
crate supports both `std` and `no_std` (with `alloc`) environments and must compile with
`cargo check -p urn-prim --no-default-features` as well.

## Feature Flags

- `std` (default): standard library support.
- `network`: file downloads.
- `tracing`: instrument operations with the `tracing` crate.

---

Part of the [urn](../../README.md) workspace. Derived from `burn-std` `0.22.1` in
[tracel-ai/burn](https://github.com/tracel-ai/burn) (`MIT OR Apache-2.0`); see
[LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), and
[THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md).
