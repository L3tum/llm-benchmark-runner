# llm-benchmark-runner — Quality & Development Makefile
# Run with `make` or `make <target>`

.PHONY: check fmt clippy test test-all-features test-network test-python python-ruff miri deny all build-release swebench-harness-image docs

# Quick pre-commit checks
check:
	cargo check --all-targets --all-features

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

clippy:
	cargo clippy --all-targets --all-features -- -D warnings

test: test-all-features

test-all-features:
	cargo test --all-features --all-targets

# Live-download regression tests are opt-in because they use the network.
test-network:
	cargo test --all-features -- --ignored

# Offline Python collector tests and quality checks.
test-python:
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s scripts -p 'test_*.py' -v

python-ruff:
	ruff check scripts/*.py
	ruff format --check scripts/*.py

# MIRI — detects undefined behavior (slow, needs nightly toolchain + miri component)
# Tests use mock data — no real network calls, so isolation is safe
miri:
	cargo +nightly miri test

# cargo-deny — license, security, banned crate checks
deny:
	cargo deny check licenses advisories ban

# Full pre-merge check suite
all: check fmt-check clippy test test-python python-ruff deny

# Build for release (static musl binary)
build-release:
	cargo build --release --target x86_64-unknown-linux-musl

# Build the reusable SWE-Bench harness image used by docker.images.swebench_harness
# SECURITY (H1): the tag is a pinned release tag (must match
# SWE_BENCH_HARNESS_IMAGE in src/benchmarks/swe_bench.rs). Never tag it
# `:latest` — bump the tag when the Dockerfile changes.
swebench-harness-image:
	docker build -f docker/swebench-harness/Dockerfile -t llm-benchmark-runner/swebench-harness:v1.0.0 docker/swebench-harness

# Build Docker image (default: includes official minebench renderer, requires Node.js during build)
docker:
	docker build -t llm-benchmark-runner .

# Build docs
docs:
	cargo doc --open --no-deps

# Run the benchmarks (for local testing)
run:
	cargo run run --config models_config.yaml

# Run without resuming
run-no-resume:
	cargo run run --config models_config.yaml --no-resume

# Generate report from existing results
report:
	cargo run report

# Generate mock report with synthetic minebench data (tests the voxel viewer)
mock-report:
	cargo run mock-report

# Generate mock report with the official minebench renderer (requires Node.js)
mock-report-official:
	cargo run --features renderer-official mock-report
