#![allow(
    clippy::assigning_clones,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::format_push_string,
    clippy::missing_errors_doc,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::implicit_hasher,
    clippy::float_cmp,
    clippy::match_same_arms,
    clippy::unnecessary_wraps,
    clippy::similar_names,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    clippy::ref_option,
    clippy::semicolon_if_nothing_returned,
    clippy::manual_let_else,
    clippy::trivially_copy_pass_by_ref,
    clippy::format_collect,
    clippy::return_self_not_must_use,
    clippy::map_unwrap_or,
    clippy::default_trait_access,
    clippy::comparison_chain,
    clippy::needless_continue,
    clippy::unused_self,
    clippy::struct_excessive_bools,
    clippy::no_effect_underscore_binding,
    clippy::case_sensitive_file_extension_comparisons
)]
// These targeted pedantic exceptions preserve existing public APIs and
// benchmark module organization; all other pedantic lints remain enforced.
//! LLM Benchmark Runner library.
//!
//! This crate provides benchmark implementations for evaluating LLM models
//! across various tasks including MMLU-Pro, KLD, `SuperGPQA`, MultiPL-E,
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
