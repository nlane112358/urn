CARGO ?= cargo
PYTHON ?= python3
BIN := target/release/urn
STATICLIB := target/release/liburn.a
DEMO_WEIGHTS := demo.safetensors
DEMO_INPUT ?= 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25 0.25

.DEFAULT_GOAL := help
.PHONY: help build build-all build-debug check check-no-std check-deps test test-all demo verify clean

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_-]+:.*## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

build: ## Build release binary (urn) and static archive (liburn.a)
	$(CARGO) build --release
	ls -lh $(BIN) $(STATICLIB)

build-all: ## Build all workspace crates in release mode (including urn-{prim,ops,ir,cpu})
	$(CARGO) build --workspace --release

build-debug: ## Build urn and urn-cli in debug mode
	$(CARGO) build

check: ## Type-check urn and urn-cli
	$(CARGO) check --all-targets

check-no-std: ## Verify no_std + alloc compilation for urn (rlib)
	$(CARGO) rustc -p urn --no-default-features --lib --crate-type rlib -- --emit=metadata

check-deps: ## Verify zero external dependencies in urn
	@deps="$$($(CARGO) tree -p urn -e normal --prefix none)"; \
	count="$$(printf '%s\n' "$$deps" | grep -c .)"; \
	if [ "$$count" -ne 1 ]; then \
		echo "ERROR: expected 0 external dependencies for urn, got:" >&2; \
		printf '%s\n' "$$deps" >&2; \
		exit 1; \
	else \
		echo "Clean: zero external dependencies for urn"; \
	fi

test: ## Run tests for urn and urn-cli
	$(CARGO) test

test-all: ## Run tests across all workspace crates (including urn-{prim,ops,ir,cpu})
	$(CARGO) test --workspace

demo: build ## Run end-to-end PyTorch parity check (requires torch + safetensors)
	$(PYTHON) scripts/export_demo.py
	@printf 'urn:     '
	@printf '%s\n' "$(DEMO_INPUT)" | ./$(BIN) -w $(DEMO_WEIGHTS)

verify: check-no-std check-deps test ## Run no_std check, dependency audit, and tests

clean: ## Remove build artifacts and demo weights
	$(CARGO) clean
	rm -f $(DEMO_WEIGHTS)
