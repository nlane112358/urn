# urn

<p align="center">
  <img src="https://img.shields.io/badge/Rust-2024%20%7C%201.85%2B-dea584?logo=rust&logoColor=white" alt="Rust 2024 | 1.85+" />
  <img src="https://img.shields.io/badge/Target-no__std%20%2B%20alloc-0284c7" alt="no_std + alloc" />
  <img src="https://img.shields.io/badge/Dependencies-0%20external%20crates-16a34a" alt="0 external dependencies" />
  <a href="THIRD_PARTY_LICENSES.md"><img src="https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-lightgrey" alt="License: MIT OR Apache-2.0" /></a>
</p>

**Zero-Dependency, `no_std`-Capable Rust Inference Library, Static Archive (`liburn.a`), and Unix CLI Filter.**

`urn` runs pure-Rust CPU inference using self-contained tensor kernels (`matmul`, `add` with row broadcast, `relu`, `transpose_2d`, `reshape`) and a built-in SafeTensors parser—**zero external crates** in `urn` and `urn-cli`. The Burn `0.22.1`-derived crates (`urn-prim`, `urn-ops`, `urn-ir`, `urn-cpu`) remain in the workspace as non-default members for optional future use.

---

## Architecture

1. **Inference Library (`urn`, zero external dependencies):**
   `crates/urn` compiles as both `rlib` and `staticlib` (`liburn.a` for C FFI / Unikraft) in `#![no_std]` + `alloc` (`std` is a no-op default feature). Includes a minimal SafeTensors reader (`urn::safetensors`), f32 loader (`urn::io`), contiguous row-major tensor ops (`urn::Tensor`), and `Linear` / `Mlp` layers (`urn::nn`).
2. **Unix CLI Filter (`urn-cli`, zero external dependencies):**
   `crates/urn-cli` builds the `urn` binary (`-w`/`--weights <model.safetensors>`), reading whitespace- or comma-separated floats from stdin and printing formatted outputs.
3. **Optional Workspace Backend Crates ([`urn-prim`](crates/urn-prim/README.md), [`urn-ops`](crates/urn-ops/README.md), [`urn-ir`](crates/urn-ir/README.md), [`urn-cpu`](crates/urn-cpu/README.md)):**
   Locally owned crates derived from [tracel-ai/burn](https://github.com/tracel-ai/burn) `0.22.1`, kept in the workspace `members` (excluded from `default-members` so normal builds and tests only touch `urn` and `urn-cli`).

---

## Quickstart

### 1. Build & Verify

Requires Rust 1.85+ (edition 2024, Cargo resolver 3).

```bash
# Build release binary (target/release/urn) and static archive (target/release/liburn.a)
make build

# Run no_std check, zero-dependency audit, and tests
make verify

# Or directly with Cargo (use --crate-type rlib for no_std; a no_std staticlib expects the host to supply panic_handler/global_allocator)
cargo build --release
cargo rustc -p urn --no-default-features --lib --crate-type rlib -- --emit=metadata
cargo tree -p urn
cargo test
```

Inspect the release artifacts:

```bash
ls -lh target/release/urn target/release/liburn.a
```

### 2. CLI & PyTorch Parity Check

Requires Python 3 with `torch` and `safetensors` installed for the parity script (`demo.safetensors` is ignored by `.gitignore`):

```bash
# Export a PyTorch MLP, run urn on the same weights/input, and compare outputs
make demo
```

Usage:

```bash
./target/release/urn --help
./target/release/urn -w <model.safetensors> < input.txt
```

### 3. Rust Library (`urn`)

```rust
use urn::Mlp;

let bytes = std::fs::read("demo.safetensors")?;
let model = Mlp::from_bytes(&bytes)?;
let output = model.forward(&[0.25; 16])?;
println!("{output:?}");
```

To also build or test the optional Burn-derived workspace crates, run `make build-all` / `make test-all`. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for attribution of those crates (`MIT OR Apache-2.0`).
