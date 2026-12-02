#![forbid(unsafe_code)]

//! Differential testing, FIPS 180-4 SHA-256 hashing, and immutable golden
//! reference artifact management for `amdrive`.

pub mod compare;
pub mod golden;
pub mod sha256;

pub use compare::{
    ByteDiff, NumericalConfig, NumericalReport, StrictReport, compare_f32_numerical,
    compare_strict, format_strict_report,
};
pub use golden::{ArtifactMetadata, GoldenStore, GoldenStoreError, MetadataInput};
pub use sha256::{Sha256Digest, sha256};
