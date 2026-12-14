# urn-ops

> The contract between tensor APIs and the backends that execute them (derived from `burn-backend` `0.22.1`)

Application code does not normally use this crate directly: `urn-ops` is for code below the
tensor API boundary, such as backend implementations like [`urn-cpu`](../urn-cpu/README.md) and
backend extensions. (`urn` itself uses its own zero-dependency tensor kernels and does not depend
on `urn-ops`.) Higher-level upstream Burn crates (such as `burn`, autodiff, and fusion decorators)
are not part of this workspace.

It defines:

- `BackendTypes`, which names a backend's tensor primitives and device type.
- `Backend` and the operation traits in `ops`, every tensor operation a backend implements.
  `AutodiffBackend` adds gradient support (no autodiff backend crate is included in this workspace).
- `DeviceOps`, a backend device and its default dtypes.
- `TensorData`, `DType`, `Shape` and the element traits (re-exported from
  [`urn-prim`](../urn-prim/README.md)), which describe tensor data independently of any backend.

Operations report device failures as `ExecutionError` instead of panicking.

## Feature Flags

- `std` (default): standard library support. Without it the crate is `no_std` with `alloc`.
- `serde`: enables `serde` support for `enumset`.
- `cubecl`: optional conversions between `urn-ops` and [CubeCL](https://github.com/tracel-ai/cubecl) types.
- `cubecl-device` and `cubecl-<runtime>` (`cubecl-cpu`, `cubecl-cuda`, `cubecl-hip`, `cubecl-metal`,
  `cubecl-vulkan`, `cubecl-webgpu`, `cubecl-wgpu`): implement `DeviceOps` for `cubecl::Device`.
- `tracing`: instrument operations with the `tracing` crate.

No `burn-cubecl` or GPU backend crates are included in this workspace; the `cubecl*` features are
disabled by default.

---

Part of the [urn](../../README.md) workspace. Derived from `burn-backend` `0.22.1` in
[tracel-ai/burn](https://github.com/tracel-ai/burn) (`MIT OR Apache-2.0`); see
[LICENSE-MIT](../urn-prim/LICENSE-MIT), [LICENSE-APACHE](../urn-prim/LICENSE-APACHE), and
[THIRD_PARTY_LICENSES.md](../../THIRD_PARTY_LICENSES.md).
