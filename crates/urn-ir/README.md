# urn-ir

> Description of tensors and tensor operations as data (derived from `burn-ir` `0.22.1`)

Every backend operation has a serializable description here. `OperationIr` and its per-kind enums
(`FloatOperationIr`, `IntOperationIr`, `BaseOperationIr`, ...) name an operation and the
`TensorIr`s it reads and writes. `GraphIr` groups operations with explicit inputs and outputs, and
`CustomOpIr` carries operations defined by backend extensions.

Describing work as data rather than as calls lets it be inspected, optimized and moved before it
runs. Upstream Burn builds kernel fusion (`burn-fusion`), remote execution (`burn-remote` through
`burn-router`), and graph capture (`burn-capture`) on top of this IR; those crates are not part of
this workspace.

A backend that implements `BackendIr` can execute operations received in this form. In this
workspace, `urn-ir` provides `BackendIr`, `HandleKind`, and `TensorHandle` for
[`urn-cpu`](../urn-cpu/README.md). Applications do not use this crate directly.

## Feature Flags

- `std` (default): standard library support. Without it the crate is `no_std` with `alloc`.
- `tracing`: instrument operations with the `tracing` crate.

---

Part of the [urn](../../README.md) workspace. Derived from `burn-ir` `0.22.1` in
[tracel-ai/burn](https://github.com/tracel-ai/burn) (`MIT OR Apache-2.0`); see
[LICENSE-MIT](../urn-prim/LICENSE-MIT), [LICENSE-APACHE](../urn-prim/LICENSE-APACHE), and
[THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md).
