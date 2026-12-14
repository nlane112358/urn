# urn

> A minimal, `no_std`-capable Rust inference library and Unix CLI filter built on owned core crates derived from Burn `0.22.1`

Requires Rust 1.85+ (edition 2024, Cargo resolver 3).

`urn` extracts only the pieces needed for pure-Rust CPU inference — no `burn` umbrella crate,
autodiff, fusion, GPU backends, remote execution, graph capture, `burn-ndarray`, or `burn-onnx` are
part of this workspace.

## Workspace Crates

| Crate | Path | Description |
| --- | --- | --- |
| `urn` | `crates/urn` | Inference library (`rlib` and `staticlib`, emitting `liburn.a`) wrapping `urn-cpu::Flex` behind `Tensor`, `Linear`, and `Mlp` with `safetensors` loading. |
| `urn-cli` | `crates/urn-cli` | Unix CLI filter binary (`urn`) that loads an `Mlp` from a `.safetensors` file and runs inference on floats from stdin. |
| [`urn-cpu`](crates/urn-cpu/README.md) | `crates/urn-cpu` | Pure-Rust, SIMD-accelerated CPU backend (`Flex`), derived from `burn-flex` `0.22.1`. |
| [`urn-ir`](crates/urn-ir/README.md) | `crates/urn-ir` | Serializable tensor and operation IR (`BackendIr`, `HandleKind`, `TensorHandle`), derived from `burn-ir` `0.22.1`. |
| [`urn-ops`](crates/urn-ops/README.md) | `crates/urn-ops` | Backend trait contract and tensor operation traits, derived from `burn-backend` `0.22.1`. |
| [`urn-prim`](crates/urn-prim/README.md) | `crates/urn-prim` | Core types (`Shape`, `DType`, `TensorData`, `Bytes`, quantization, element traits), derived from `burn-std` `0.22.1`. |

## Feature Flags (`urn`)

`urn` always enables `urn-cpu/simd`.

- `std` (default): standard library support (`urn-ops/std`, `urn-cpu/std`, `safetensors/std`).
  Without it, `urn` compiles as `no_std` with `alloc`.
- `rayon` (default): parallel execution for large tensors (`urn-cpu/rayon`).
- `critical-section`: support for `no_std` targets without atomic CAS (`urn-cpu/critical-section`).

See each crate's README above for crate-specific feature flags.

## Build

Build the entire workspace in release mode (produces `target/release/urn` and `target/release/liburn.a`):

```bash
cargo build --workspace --release
```

Verify `no_std` + `alloc` compilation on the core library crate:

```bash
cargo check -p urn --no-default-features
```

Confirm no external `burn-*` crates appear in the `urn` dependency graph:

```bash
cargo tree -p urn | grep -i burn || echo "Clean: zero external burn crates"
```

Inspect the compiled release artifacts:

```bash
ls -lh target/release/urn target/release/liburn.a
```

## Test

Run all unit, integration, and doc tests across the workspace:

```bash
cargo test --workspace
```

### End-to-end PyTorch parity check

Requires Python 3 with `torch` and `safetensors` installed:

```bash
python3 scripts/export_demo.py
printf '0.25 %.0s' {1..16} | ./target/release/urn -w demo.safetensors
```

Both commands should print matching float outputs (to ~5–6 decimal places). Remove `demo.safetensors` afterward if you don't want it lying around (it is ignored by `.gitignore`).

## Usage

```bash
./target/release/urn --help
./target/release/urn -w <model.safetensors> < input.txt
```

## Licenses

See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attribution of the crates derived from `tracel-ai/burn` `0.22.1` (`MIT OR Apache-2.0`).
