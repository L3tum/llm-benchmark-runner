# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183

# Reusable SWE-Bench harness image for llm-benchmark-runner.
#
# The runner auto-builds this image when docker.build_images=true and the
# configured docker.images.swebench_harness tag is missing. Manual equivalent:
#   docker build -f docker/swebench-harness/Dockerfile \
#     -t llm-benchmark-runner/swebench-harness:v1.0.0 \
#     docker/swebench-harness
#
# SECURITY: the tag must be a pinned release tag (never `:latest`) and must
# stay in sync with SWE_BENCH_HARNESS_IMAGE in src/benchmarks/swe_bench.rs.
# Bump the tag whenever this Dockerfile changes.
#
# The benchmark runner overrides CMD with:
#   python -m swebench.harness.run_evaluation ...
# and mounts /var/run/docker.sock so the harness can create per-instance
# evaluation containers on the host Docker daemon.

FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254

ARG SWEBENCH_VERSION=4.1.0

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    XDG_CACHE_HOME=/cache

# git is useful for harness utilities and debugging. ca-certificates keeps
# HuggingFace/GitHub downloads working from slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip \
    && python -m pip install "swebench==${SWEBENCH_VERSION}" \
    && python -m swebench.harness.run_evaluation --help >/tmp/swebench-run-evaluation-help.txt

WORKDIR /work

CMD ["python", "-m", "swebench.harness.run_evaluation", "--help"]
