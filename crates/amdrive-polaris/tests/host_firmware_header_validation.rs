//! Offline read-only validation of system-installed AMD Polaris 10 firmware headers.
//!
//! Policy (`reference/manifest.toml` & `AGENTS.md` §6):
//! - ZERO proprietary AMD firmware blobs are ever bundled or redistributed in `amdrive`.
//! - This test reads system `/lib/firmware/amdgpu/polaris10_*.bin.zst` read-only via
//!   `zstdcat` (skipping gracefully if unavailable) and verifies that our `#![no_std]`
//!   `amdrive_polaris::ucode` parser & IEEE CRC-32 validator pass on official AMD images.

use std::path::Path;
use std::process::Command;

use amdrive_polaris::ucode::{parse_gfx_v1_0, parse_rlc_v2_0, parse_sdma_v1};

fn read_system_fw(name: &str) -> Option<Vec<u8>> {
    let raw_path = format!("/lib/firmware/amdgpu/{name}.bin");
    if Path::new(&raw_path).exists() {
        return std::fs::read(&raw_path).ok();
    }
    let zst_path = format!("/lib/firmware/amdgpu/{name}.bin.zst");
    if !Path::new(&zst_path).exists() {
        return None;
    }
    let out = Command::new("zstdcat").arg(&zst_path).output().ok()?;
    if out.status.success() {
        Some(out.stdout)
    } else {
        None
    }
}

#[test]
fn validates_system_polaris10_firmware_headers_readonly_if_present() {
    let mut validated = 0usize;

    for gfx_fw in ["polaris10_pfp", "polaris10_me", "polaris10_mec"] {
        if let Some(bytes) = read_system_fw(gfx_fw) {
            let hdr = parse_gfx_v1_0(&bytes)
                .unwrap_or_else(|e| panic!("{gfx_fw} failed ucode validation: {e:?}"));
            assert_eq!(hdr.common.ip_version_major, 8, "{gfx_fw} must be GFX v8");
            assert_eq!(hdr.common.header_version_major, 1);
            validated += 1;
        }
    }

    if let Some(bytes) = read_system_fw("polaris10_rlc") {
        let hdr = parse_rlc_v2_0(&bytes).expect("polaris10_rlc must validate");
        assert_eq!(hdr.common.ip_version_major, 8);
        assert_eq!(hdr.common.header_version_major, 2);
        assert!(hdr.reg_list_size_bytes > 0);
        validated += 1;
    }

    for sdma_fw in ["polaris10_sdma", "polaris10_sdma1"] {
        if let Some(bytes) = read_system_fw(sdma_fw) {
            let hdr = parse_sdma_v1(&bytes)
                .unwrap_or_else(|e| panic!("{sdma_fw} failed ucode validation: {e:?}"));
            assert_eq!(hdr.common.ip_version_major, 3, "{sdma_fw} must be SDMA v3");
            assert!(hdr.digest_size.is_some());
            validated += 1;
        }
    }

    // On this RX 590 host all 6 official files exist; in minimal CI containers 0 is acceptable.
    assert!(
        validated == 0 || validated == 6,
        "unexpected partial firmware set: {validated}"
    );
}
