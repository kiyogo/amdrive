//! Strict (byte-exact + SHA-256) and Numerical (abs/rel/ULP/NaN/Inf/signed-zero)
//! differential comparators.

use crate::sha256::{Sha256Digest, sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteDiff {
    pub offset: usize,
    pub reference: Option<u8>,
    pub candidate: Option<u8>,
}

/// Result of STRICT MODE differential comparison.
/// Even a single differing byte or size mismatch yields `passed == false`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrictReport {
    pub test_name: String,
    pub reference_sha256: Sha256Digest,
    pub candidate_sha256: Sha256Digest,
    pub reference_bytes: usize,
    pub candidate_bytes: usize,
    pub different_bytes: usize,
    pub sample_diffs: Vec<ByteDiff>,
    pub passed: bool,
}

impl StrictReport {
    pub fn to_json(&self) -> String {
        let mut diffs_json = String::from("[");
        for (i, d) in self.sample_diffs.iter().enumerate() {
            if i > 0 {
                diffs_json.push(',');
            }
            let r = d
                .reference
                .map(|b| format!("{b}"))
                .unwrap_or_else(|| "null".to_string());
            let c = d
                .candidate
                .map(|b| format!("{b}"))
                .unwrap_or_else(|| "null".to_string());
            diffs_json.push_str(&format!(
                "{{\"offset\":{},\"reference\":{r},\"candidate\":{c}}}",
                d.offset
            ));
        }
        diffs_json.push(']');

        format!(
            "{{\n  \"mode\": \"STRICT\",\n  \"test\": \"{}\",\n  \"reference_sha256\": \"{}\",\n  \"candidate_sha256\": \"{}\",\n  \"reference_bytes\": {},\n  \"candidate_bytes\": {},\n  \"different_bytes\": {},\n  \"status\": \"{}\",\n  \"sample_diffs\": {}\n}}\n",
            escape_json(&self.test_name),
            self.reference_sha256,
            self.candidate_sha256,
            self.reference_bytes,
            self.candidate_bytes,
            self.different_bytes,
            if self.passed { "PASS" } else { "FAIL" },
            diffs_json
        )
    }
}

/// Compares `reference` and `candidate` byte-for-byte in STRICT MODE.
/// Records up to `max_sample_diffs` exact mismatch byte offsets.
pub fn compare_strict(
    test_name: &str,
    reference: &[u8],
    candidate: &[u8],
    max_sample_diffs: usize,
) -> StrictReport {
    let ref_hash = sha256(reference);
    let cand_hash = sha256(candidate);
    let max_len = reference.len().max(candidate.len());
    let mut different_bytes = 0usize;
    let mut sample_diffs = Vec::new();

    for offset in 0..max_len {
        let r = reference.get(offset).copied();
        let c = candidate.get(offset).copied();
        if r != c {
            different_bytes += 1;
            if sample_diffs.len() < max_sample_diffs {
                sample_diffs.push(ByteDiff {
                    offset,
                    reference: r,
                    candidate: c,
                });
            }
        }
    }

    let passed =
        different_bytes == 0 && reference.len() == candidate.len() && ref_hash == cand_hash;

    StrictReport {
        test_name: test_name.to_string(),
        reference_sha256: ref_hash,
        candidate_sha256: cand_hash,
        reference_bytes: reference.len(),
        candidate_bytes: candidate.len(),
        different_bytes,
        sample_diffs,
        passed,
    }
}

/// Formats a STRICT MODE report matching the project specification layout.
pub fn format_strict_report(report: &StrictReport) -> String {
    let mut out = format!(
        "Test: {}\nReference SHA256: {}\nCandidate SHA256: {}\nReference bytes: {}\nCandidate bytes: {}\nDifferent bytes: {}\nStatus: {}\n",
        report.test_name,
        report.reference_sha256,
        report.candidate_sha256,
        report.reference_bytes,
        report.candidate_bytes,
        report.different_bytes,
        if report.passed { "PASS" } else { "FAIL" }
    );
    if !report.sample_diffs.is_empty() {
        out.push_str("First differing byte offsets:\n");
        for d in &report.sample_diffs {
            let r = d
                .reference
                .map(|b| format!("0x{b:02x}"))
                .unwrap_or_else(|| "EOF".to_string());
            let c = d
                .candidate
                .map(|b| format!("0x{b:02x}"))
                .unwrap_or_else(|| "EOF".to_string());
            out.push_str(&format!("  offset {}: ref={} cand={}\n", d.offset, r, c));
        }
    }
    out
}

/// Tolerance thresholds for NUMERICAL MODE (`f32`) comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericalConfig {
    pub max_abs_error: f64,
    pub max_rel_error: f64,
    pub max_ulp_diff: u32,
    pub require_signed_zero_match: bool,
}

impl Default for NumericalConfig {
    fn default() -> Self {
        Self {
            max_abs_error: 1e-6,
            max_rel_error: 1e-5,
            max_ulp_diff: 4,
            require_signed_zero_match: false,
        }
    }
}

/// Result of NUMERICAL MODE differential comparison.
/// Explicitly distinguishes `bit_exact` from tolerance-based `numerical_passed`.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericalReport {
    pub test_name: String,
    pub element_count: usize,
    pub length_mismatch: bool,
    pub bit_exact: bool,
    pub max_abs_error: f64,
    pub max_rel_error: f64,
    pub max_ulp_diff: u32,
    pub nan_mismatches: usize,
    pub inf_mismatches: usize,
    pub signed_zero_mismatches: usize,
    pub denormal_count: usize,
    pub exceeding_elements: usize,
    pub numerical_passed: bool,
}

impl NumericalReport {
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"mode\": \"NUMERICAL\",\n  \"test\": \"{}\",\n  \"element_count\": {},\n  \"length_mismatch\": {},\n  \"bit_exact\": {},\n  \"max_abs_error\": {:.12e},\n  \"max_rel_error\": {:.12e},\n  \"max_ulp_diff\": {},\n  \"nan_mismatches\": {},\n  \"inf_mismatches\": {},\n  \"signed_zero_mismatches\": {},\n  \"denormal_count\": {},\n  \"exceeding_elements\": {},\n  \"status\": \"{}\"\n}}\n",
            escape_json(&self.test_name),
            self.element_count,
            self.length_mismatch,
            self.bit_exact,
            self.max_abs_error,
            self.max_rel_error,
            self.max_ulp_diff,
            self.nan_mismatches,
            self.inf_mismatches,
            self.signed_zero_mismatches,
            self.denormal_count,
            self.exceeding_elements,
            if self.numerical_passed {
                "NUMERICAL_PASS"
            } else {
                "FAIL"
            }
        )
    }
}

/// Computes IEEE-754 ULP distance between two finite `f32` values.
pub fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    fn to_ordered(x: f32) -> u32 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            !bits
        } else {
            bits ^ 0x8000_0000
        }
    }
    to_ordered(a).abs_diff(to_ordered(b))
}

/// Compares two `f32` buffers in NUMERICAL MODE.
/// Never conflates `NUMERICAL_PASS` with `STRICT PASS` (`bit_exact` is tracked separately).
pub fn compare_f32_numerical(
    test_name: &str,
    reference: &[f32],
    candidate: &[f32],
    cfg: NumericalConfig,
) -> NumericalReport {
    if reference.len() != candidate.len() {
        return NumericalReport {
            test_name: test_name.to_string(),
            element_count: reference.len().max(candidate.len()),
            length_mismatch: true,
            bit_exact: false,
            max_abs_error: f64::INFINITY,
            max_rel_error: f64::INFINITY,
            max_ulp_diff: u32::MAX,
            nan_mismatches: 0,
            inf_mismatches: 0,
            signed_zero_mismatches: 0,
            denormal_count: 0,
            exceeding_elements: reference.len().abs_diff(candidate.len()),
            numerical_passed: false,
        };
    }

    let mut bit_exact = true;
    let mut max_abs_error = 0.0f64;
    let mut max_rel_error = 0.0f64;
    let mut max_ulp_diff = 0u32;
    let mut nan_mismatches = 0usize;
    let mut inf_mismatches = 0usize;
    let mut signed_zero_mismatches = 0usize;
    let mut denormal_count = 0usize;
    let mut exceeding_elements = 0usize;

    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        if r.to_bits() != c.to_bits() {
            bit_exact = false;
        }
        if r.is_subnormal() || c.is_subnormal() {
            denormal_count += 1;
        }
        if r.is_nan() || c.is_nan() {
            if !(r.is_nan() && c.is_nan()) {
                nan_mismatches += 1;
                exceeding_elements += 1;
            }
            continue;
        }
        if r.is_infinite() || c.is_infinite() {
            if !(r.is_infinite() && c.is_infinite() && r.is_sign_positive() == c.is_sign_positive())
            {
                inf_mismatches += 1;
                exceeding_elements += 1;
            }
            continue;
        }
        if r == 0.0 && c == 0.0 && r.is_sign_negative() != c.is_sign_negative() {
            signed_zero_mismatches += 1;
            if cfg.require_signed_zero_match {
                exceeding_elements += 1;
            }
            continue;
        }

        let abs_err = (f64::from(r) - f64::from(c)).abs();
        let denom = f64::from(r).abs().max(f64::from(c).abs());
        let rel_err = if denom > 0.0 { abs_err / denom } else { 0.0 };
        let ulp = f32_ulp_distance(r, c);

        if abs_err > max_abs_error {
            max_abs_error = abs_err;
        }
        if rel_err > max_rel_error {
            max_rel_error = rel_err;
        }
        if ulp > max_ulp_diff {
            max_ulp_diff = ulp;
        }

        let within_tol =
            ulp <= cfg.max_ulp_diff || abs_err <= cfg.max_abs_error || rel_err <= cfg.max_rel_error;
        if !within_tol {
            exceeding_elements += 1;
        }
    }

    let numerical_passed = nan_mismatches == 0
        && inf_mismatches == 0
        && exceeding_elements == 0
        && (!cfg.require_signed_zero_match || signed_zero_mismatches == 0);

    NumericalReport {
        test_name: test_name.to_string(),
        element_count: reference.len(),
        length_mismatch: false,
        bit_exact,
        max_abs_error,
        max_rel_error,
        max_ulp_diff,
        nan_mismatches,
        inf_mismatches,
        signed_zero_mismatches,
        denormal_count,
        exceeding_elements,
        numerical_passed,
    }
}

pub(crate) fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_mode_catches_single_byte_diff() {
        let a = vec![1u8, 2, 3, 4];
        let mut b = a.clone();
        assert!(compare_strict("exact", &a, &b, 16).passed);
        b[2] = 9;
        let rep = compare_strict("mismatch", &a, &b, 16);
        assert!(!rep.passed);
        assert_eq!(rep.different_bytes, 1);
        assert_eq!(rep.sample_diffs[0].offset, 2);
        assert_eq!(rep.sample_diffs[0].reference, Some(3));
        assert_eq!(rep.sample_diffs[0].candidate, Some(9));
    }

    #[test]
    fn numerical_mode_separates_bit_exact_from_ulp_pass() {
        let r = vec![1.0f32, -0.0, f32::INFINITY, f32::NAN];
        let c = vec![
            f32::from_bits(1.0f32.to_bits() + 1),
            0.0,
            f32::INFINITY,
            f32::NAN,
        ];
        let rep = compare_f32_numerical("fp32", &r, &c, NumericalConfig::default());
        assert!(rep.numerical_passed);
        assert!(!rep.bit_exact);
        assert_eq!(rep.max_ulp_diff, 1);
        assert_eq!(rep.signed_zero_mismatches, 1);
        assert_eq!(rep.nan_mismatches, 0);
        assert_eq!(rep.inf_mismatches, 0);
    }

    #[test]
    fn numerical_mode_rejects_nan_or_inf_mismatch() {
        let rep =
            compare_f32_numerical("nan_fail", &[1.0], &[f32::NAN], NumericalConfig::default());
        assert!(!rep.numerical_passed);
        assert_eq!(rep.nan_mismatches, 1);
    }
}
