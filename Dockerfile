# syntax=docker/dockerfile:1

# Build a static musl binary so the runtime can use the tiny Alpine-based
# Docker CLI image. That image gives coding_eval access to `docker run` when
# /var/run/docker.sock is mounted, without shipping a Docker daemon here.
FROM rust:1.96 AS builder

ENV PATH="/root/.cargo/bin:${PATH}"

RUN rustup target add x86_64-unknown-linux-musl \
    && apt-get update \
    && apt-get install -y --no-install-recommends musl-tools nodejs npm \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY . .

RUN --mount=type=cache,id=llm-benchmark-runner-cargo-registry,target=/root/.cargo/registry \
    --mount=type=cache,id=llm-benchmark-runner-target,target=/build/target \
    cargo build --target x86_64-unknown-linux-musl --release --features renderer-official \
    && cp target/x86_64-unknown-linux-musl/release/llm-benchmark-runner /llm-benchmark-runner

# Runtime includes only the Docker CLI and our static binary.
# rusqlite bundles SQLite so no external sqlite3 CLI is needed.
FROM docker:27-cli

WORKDIR /app
EXPOSE 5050

# NOTE: intentionally runs as root. The image's purpose is to talk to the
# mounted /var/run/docker.sock (Docker CLI requires it), and the host mounts
# the socket read-only. A non-root user would need group access to the socket
# device and gain no meaningful isolation — the sandboxing happens in the
# child containers, not here.
COPY --from=builder /llm-benchmark-runner /app/llm-benchmark-runner
COPY models_config.yaml /models_config.yaml

VOLUME /app/benchmark_results
ENTRYPOINT ["/app/llm-benchmark-runner"]
