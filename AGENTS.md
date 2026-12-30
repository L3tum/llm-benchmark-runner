# AGENTS.md

Project notes and scoping decisions for code review agents and future maintainers.

## Security Scoping Decisions

### Command Injection via Config (runner.rs) — NOT actioned

The `cmd` and optional `cmd_stop` strings from `models_config.yaml` are passed to `/bin/bash -c` in `runner.rs` (`start_model` and `stop_model`). When the runner is run directly, these commands execute on the **host** with the runner user's privileges; the Docker sandbox defaults for benchmark execution containers do not sandbox this host shell. When packaged in Docker, the container is the execution boundary, but the config still supplies arbitrary shell commands inside it.

**Decision:** Accept the risk only for trusted operator configuration. Treat shared or CI-generated YAML as untrusted input and validate or allowlist commands if that trust boundary changes.

### Shell Command Denylist (docker_runner.rs) — NOT actioned

The `DockerRunner::exec()` method uses a denylist approach (`command.contains("docker")`) to block container escape attempts. While denylists are inherently bypassable, **the exec commands run inside already-sandboxed Docker containers** that have:
- `--cap-drop=ALL` (no Linux capabilities)
- `--network=none` (no network access)
- `--read-only` root filesystem
- PID and memory limits
- No Docker socket mounted by default

**Decision:** Accept the current approach. The container sandboxing provides the primary security boundary. A future allowlist approach could be added if benchmarks require more permissive container configurations.

## Codebase Notes

### Disabled Benchmark Modules

The legacy `factbench.rs`, `scifact.rs`, `hdm_bench.rs`, and `stable_toolbench.rs` modules are not declared in `src/benchmarks/mod.rs`, and their source files are absent from the current tree. They are **not compiled or registered**. The earlier note that reference files remained in the tree is obsolete; use git history if one needs to be restored.

**Decision:** Leave these modules disabled. Do not count their names as available benchmarks or select them from configuration.

**Deferred issue (hdm_bench):** If `hdm_bench.rs` is restored, its grader still has the known correctness bug (Bug B7) in its scoring logic that would need fixing before the module can be re-enabled. This is tracked here so it is not lost if the benchmark is ever re-enabled.

### Mutex Poisoning Recovery

Benchmark state uses `std::sync::Mutex` with `unwrap_or_else(|e| e.into_inner())` for graceful recovery from poisoned locks (if a task panics while holding the lock, the guard is recovered and execution continues).

### Benchmark Consolidation

SWE-Bench variants are consolidated into one parameterized `SweBenchBenchmark` in
`benchmarks/swe_bench.rs`. The string transformation benchmarks (base64, hex,
morse_code, reverse) were likewise consolidated into one parameterized
`EncodeDecodeBenchmark` in `benchmarks/encode_decode.rs` (Phase 7.6). Their
registry names remain available, while the old per-benchmark source files are no
longer present in the tree.

### Generated Python Bytecode

`scripts/__pycache__/*.pyc` files are generated artifacts from the Python helper
and its tests. They are covered by `.gitignore` (`__pycache__/`, `*.pyc`, and
`*.pyo`) and must not be tracked. If an older revision still tracks them, remove
them from the index with `git rm --cached` rather than editing generated contents.
