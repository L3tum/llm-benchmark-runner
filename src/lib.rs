//! LLM Benchmark Runner library.
//!
//! This crate provides benchmark implementations for evaluating LLM models
//! across various tasks including MMLU-Pro, KLD, SuperGPQA, MultiPL-E,
//! and translation benchmarks.

pub mod benchmarks;
pub mod client;
pub mod config;
pub mod datasets;
mod docker_runner;
mod download;
mod error_classes;
// SHA-256 verification helpers, shared with build.rs via include! so the
// download-integrity checks are unit-tested here (build-script tests are not
// run by `cargo test`).
mod checksum;
pub mod report;
pub mod reports;
pub mod runner;
pub mod shared;
mod token_tracker;
pub mod utils;
