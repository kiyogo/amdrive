//! Immutable golden reference and candidate artifact storage.
//!
//! Enforces separation between `artifacts/reference/` (golden) and
//! `artifacts/candidate/` / `artifacts/diffs/`. Candidates never overwrite
//! golden references.

use crate::compare::{StrictReport, escape_json, format_strict_report};
use crate::sha256::sha256;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub enum GoldenStoreError {
    Io(io::Error),
    GoldenAlreadyExists(PathBuf),
    InvalidTestName(String),
}

impl fmt::Display for GoldenStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::GoldenAlreadyExists(p) => write!(
                f,
                "golden reference already exists at {} (refusing overwrite without explicit reason)",
                p.display()
            ),
            Self::InvalidTestName(n) => write!(f, "invalid test name: {n}"),
        }
    }
}

impl std::error::Error for GoldenStoreError {}

impl From<io::Error> for GoldenStoreError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactMetadata {
    pub test_id: String,
    pub backend: String,
    pub device_name: String,
    pub pci_id: String,
    pub driver_version: String,
    pub workload_version: String,
    pub input_sha256: String,
    pub output_sha256: String,
    pub output_bytes: usize,
    pub return_code: i32,
    pub status: String,
    pub timestamp: String,
    pub config: String,
}

impl ArtifactMetadata {
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"test_id\": \"{}\",\n  \"backend\": \"{}\",\n  \"device_name\": \"{}\",\n  \"pci_id\": \"{}\",\n  \"driver_version\": \"{}\",\n  \"workload_version\": \"{}\",\n  \"input_sha256\": \"{}\",\n  \"output_sha256\": \"{}\",\n  \"output_bytes\": {},\n  \"return_code\": {},\n  \"status\": \"{}\",\n  \"timestamp\": \"{}\",\n  \"config\": \"{}\"\n}}\n",
            escape_json(&self.test_id),
            escape_json(&self.backend),
            escape_json(&self.device_name),
            escape_json(&self.pci_id),
            escape_json(&self.driver_version),
            escape_json(&self.workload_version),
            escape_json(&self.input_sha256),
            escape_json(&self.output_sha256),
            self.output_bytes,
            self.return_code,
            escape_json(&self.status),
            escape_json(&self.timestamp),
            escape_json(&self.config),
        )
    }
}

#[derive(Clone, Debug)]
pub struct GoldenStore {
    root: PathBuf,
}

impl GoldenStore {
    pub fn new(artifacts_root: impl AsRef<Path>) -> Self {
        Self {
            root: artifacts_root.as_ref().to_path_buf(),
        }
    }

    fn validate_test_name(name: &str) -> Result<(), GoldenStoreError> {
        if name.is_empty()
            || name.contains("..")
            || name.contains('/')
            || name.contains('\\')
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            return Err(GoldenStoreError::InvalidTestName(name.to_string()));
        }
        Ok(())
    }

    pub fn reference_dir(&self, test_name: &str) -> Result<PathBuf, GoldenStoreError> {
        Self::validate_test_name(test_name)?;
        Ok(self.root.join("reference").join(test_name))
    }

    pub fn candidate_dir(&self, test_name: &str) -> Result<PathBuf, GoldenStoreError> {
        Self::validate_test_name(test_name)?;
        Ok(self.root.join("candidate").join(test_name))
    }

    pub fn diff_dir(&self, test_name: &str) -> Result<PathBuf, GoldenStoreError> {
        Self::validate_test_name(test_name)?;
        Ok(self.root.join("diffs").join(test_name))
    }

    /// Saves an immutable golden reference output + metadata.
    /// Refuses to overwrite an existing golden reference unless `overwrite_reason` is `Some`.
    pub fn save_reference(
        &self,
        test_name: &str,
        output: &[u8],
        metadata: &ArtifactMetadata,
        overwrite_reason: Option<&str>,
    ) -> Result<PathBuf, GoldenStoreError> {
        let dir = self.reference_dir(test_name)?;
        let out_path = dir.join("output.bin");
        if out_path.exists() && overwrite_reason.is_none() {
            return Err(GoldenStoreError::GoldenAlreadyExists(out_path));
        }
        fs::create_dir_all(&dir)?;
        fs::write(&out_path, output)?;
        fs::write(dir.join("metadata.json"), metadata.to_json())?;
        if let Some(reason) = overwrite_reason {
            let log_line = format!("{} | overwrite_reason: {reason}\n", metadata.timestamp);
            fs::write(dir.join("UPDATE_LOG.txt"), log_line)?;
        }
        Ok(out_path)
    }

    /// Saves a candidate execution output + metadata (never modifies `reference/`).
    pub fn save_candidate(
        &self,
        test_name: &str,
        output: &[u8],
        metadata: &ArtifactMetadata,
    ) -> Result<PathBuf, GoldenStoreError> {
        let dir = self.candidate_dir(test_name)?;
        fs::create_dir_all(&dir)?;
        let out_path = dir.join("output.bin");
        fs::write(&out_path, output)?;
        fs::write(dir.join("metadata.json"), metadata.to_json())?;
        Ok(out_path)
    }

    pub fn load_reference_output(&self, test_name: &str) -> Result<Vec<u8>, GoldenStoreError> {
        let dir = self.reference_dir(test_name)?;
        Ok(fs::read(dir.join("output.bin"))?)
    }

    pub fn load_candidate_output(&self, test_name: &str) -> Result<Vec<u8>, GoldenStoreError> {
        let dir = self.candidate_dir(test_name)?;
        Ok(fs::read(dir.join("output.bin"))?)
    }

    /// Persists a strict differential report to `artifacts/diffs/<test-name>/`.
    pub fn save_strict_diff(&self, report: &StrictReport) -> Result<PathBuf, GoldenStoreError> {
        let dir = self.diff_dir(&report.test_name)?;
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("report.json"), report.to_json())?;
        fs::write(dir.join("diff.txt"), format_strict_report(report))?;
        Ok(dir)
    }

    /// Helper that computes `input_sha256`, `output_sha256`, and `output_bytes` cleanly.
    pub fn build_metadata(
        input: &MetadataInput<'_>,
        input_bytes: &[u8],
        output_bytes: &[u8],
    ) -> ArtifactMetadata {
        ArtifactMetadata {
            test_id: input.test_id.to_string(),
            backend: input.backend.to_string(),
            device_name: input.device_name.to_string(),
            pci_id: input.pci_id.to_string(),
            driver_version: input.driver_version.to_string(),
            workload_version: input.workload_version.to_string(),
            input_sha256: sha256(input_bytes).to_hex(),
            output_sha256: sha256(output_bytes).to_hex(),
            output_bytes: output_bytes.len(),
            return_code: input.return_code,
            status: if input.return_code == 0 {
                "OK".to_string()
            } else {
                "ERROR".to_string()
            },
            timestamp: input.timestamp.to_string(),
            config: input.config.to_string(),
        }
    }
}

/// Input parameters for constructing `ArtifactMetadata` with verified SHA-256 digests.
#[derive(Clone, Copy, Debug)]
pub struct MetadataInput<'a> {
    pub test_id: &'a str,
    pub backend: &'a str,
    pub device_name: &'a str,
    pub pci_id: &'a str,
    pub driver_version: &'a str,
    pub workload_version: &'a str,
    pub return_code: i32,
    pub timestamp: &'a str,
    pub config: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::compare_strict;

    #[test]
    fn golden_store_protects_reference_from_accidental_overwrite() {
        let tmp = std::env::temp_dir().join(format!("amdrive-golden-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let store = GoldenStore::new(&tmp);
        let input = [1u8, 2, 3, 4];
        let output = [5u8, 6, 7, 8];
        let meta = GoldenStore::build_metadata(
            &MetadataInput {
                test_id: "vector_add_i32",
                backend: "cpu-oracle",
                device_name: "test-cpu",
                pci_id: "0000:0000",
                driver_version: "0.1.0",
                workload_version: "1.0",
                return_code: 0,
                timestamp: "2026-12-02T00:00:00Z",
                config: "n=4",
            },
            &input,
            &output,
        );

        store
            .save_reference("vector_add_i32", &output, &meta, None)
            .expect("first save");
        // Second save without explicit overwrite reason must fail.
        assert!(matches!(
            store.save_reference("vector_add_i32", &output, &meta, None),
            Err(GoldenStoreError::GoldenAlreadyExists(_))
        ));
        // Candidate save + strict diff pass.
        store
            .save_candidate("vector_add_i32", &output, &meta)
            .expect("candidate");
        let r = store.load_reference_output("vector_add_i32").expect("ref");
        let c = store.load_candidate_output("vector_add_i32").expect("cand");
        let rep = compare_strict("vector_add_i32", &r, &c, 8);
        assert!(rep.passed);
        store.save_strict_diff(&rep).expect("save diff");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rejects_path_traversal_test_names() {
        let store = GoldenStore::new("/tmp");
        assert!(matches!(
            store.reference_dir("../evil"),
            Err(GoldenStoreError::InvalidTestName(_))
        ));
    }
}
