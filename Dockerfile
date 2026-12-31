# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183

# Build a static musl binary so the runtime can use the tiny Alpine-based
# Docker CLI image. That image gives coding_eval access to `docker run` when
# /var/run/docker.sock is mounted, without shipping a Docker daemon here.
FROM rust:1.96@sha256:1f0dbad1df66647807e6952d1db85d0b2bda7606cb2139d82517e4f009967376 AS builder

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

# DeepSWE host tools are built from immutable commits. Python and Node are
# copied from musl-based images so the final Docker CLI image can run Pier and
# the little-coder PiRpc proxy without a host installation.
FROM python:3.12-alpine@sha256:3ed2b2d6f92e4b4fce1ae0ea0e6759f05799626387ec288962e947565ab7d3dc AS deep-swe-python
RUN apk add --no-cache git build-base libffi-dev openssl-dev \
    && python3 -m venv /opt/deep-swe-venv \
    && /opt/deep-swe-venv/bin/pip install --no-cache-dir \
        'git+https://github.com/datacurve-ai/pier.git@df89f994623a0a6a57229103b6fe910766693c30' \
    && /opt/deep-swe-venv/bin/pier --version | grep -q '0.3.1'

FROM node:22.22.3-alpine@sha256:e58326d0d441090181ac150dc2078d3e2cf6a0d42e809aebba3ef5880935ffdd AS deep-swe-node
RUN apk add --no-cache git python3 make g++ bash \
    && git clone --quiet https://github.com/l3tum/little-coder.git /opt/little-coder \
    && git -C /opt/little-coder checkout --quiet 7b271d6c6cb83dac6bf221260f966364c0ced04f \
    && npm --prefix /opt/little-coder ci --no-audit --no-fund

# Runtime includes the Docker CLI, static benchmark binary, and the pinned
# DeepSWE host toolchain. rusqlite bundles SQLite so no sqlite3 CLI is needed.
FROM docker:27-cli@sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c

WORKDIR /app
EXPOSE 5050

# NOTE: intentionally runs as root. The image's purpose is to talk to the
# mounted /var/run/docker.sock (Docker CLI requires it), and the host mounts
# the socket read-only. A non-root user would need group access to the socket
# device and gain no meaningful isolation — the sandboxing happens in the
# child containers, not here.
COPY --from=builder /llm-benchmark-runner /app/llm-benchmark-runner
COPY --from=deep-swe-python /usr/local/ /usr/local/
COPY --from=deep-swe-python /opt/deep-swe-venv/ /opt/deep-swe-venv/
COPY --from=deep-swe-node /usr/local/ /usr/local/
COPY --from=deep-swe-node /opt/little-coder/ /opt/little-coder/
# The runner itself uses /bin/bash -c; the copied Python/Node toolchains also
# need the Alpine runtime libraries supplied by these packages.
RUN apk add --no-cache bash git python3 nodejs npm libstdc++ libatomic libffi
COPY models_config.yaml /models_config.yaml
COPY scripts/pier_little_coder.py scripts/deep_swe_shell_extension.ts scripts/install_little_coder.sh /app/scripts/
# The Rust manifest path is compiled as /build in the builder stage. Keep a
# second copy there for binaries built with that path embedded.
COPY scripts/pier_little_coder.py scripts/deep_swe_shell_extension.ts scripts/install_little_coder.sh /build/scripts/
ENV PATH="/opt/deep-swe-venv/bin:${PATH}" \
    LITTLE_CODER_ROOT="/opt/little-coder" \
    PIER_BIN="/opt/deep-swe-venv/bin/pier"

VOLUME /app/benchmark_results
ENTRYPOINT ["/app/llm-benchmark-runner"]
