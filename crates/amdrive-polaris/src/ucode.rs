//! AMD Polaris 10 (`gfx803`) microcode (`ucode`) header parser & CRC-32 validator (`#![no_std]`).
//!
//! Hardware & kernel references (`torvalds/linux@693c2e04`):
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_ucode.h`:
//!   - `struct common_firmware_header` (32 bytes)
//!   - `struct gfx_firmware_header_v1_0` (44 bytes: PFP, ME, CE, MEC, MEC2)
//!   - `struct rlc_firmware_header_v2_0` (104 bytes: RLC)
//!   - `struct sdma_firmware_header_v1_0` (48 bytes) / `v1_1` (52 bytes: SDMA0, SDMA1)
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_ucode.c`: `amdgpu_ucode_validate()`
//!
//! Empirical checksum verification (read-only against system `/lib/firmware/amdgpu/polaris10_*.bin`
//! on RX 590 GME host, zero blobs redistributed): `common_firmware_header.crc32` equals standard
//! IEEE 802.3 CRC-32 (`0xEDB88320`) computed over `image[32..size_bytes]`.

use amdrive_core::{DriverError, DriverResult};

/// Byte size of `struct common_firmware_header`.
pub const COMMON_FW_HEADER_BYTES: usize = 32;
/// Byte size of `struct gfx_firmware_header_v1_0`.
pub const GFX_FW_HEADER_V1_0_BYTES: usize = 44;
/// Byte size of `struct sdma_firmware_header_v1_0`.
pub const SDMA_FW_HEADER_V1_0_BYTES: usize = 48;
/// Byte size of `struct sdma_firmware_header_v1_1` (adds `digest_size: u32`).
pub const SDMA_FW_HEADER_V1_1_BYTES: usize = 52;
/// Byte size of `struct rlc_firmware_header_v2_0`.
pub const RLC_FW_HEADER_V2_0_BYTES: usize = 104;

/// Parsed `struct common_firmware_header` (32 bytes, little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommonFirmwareHeader {
    pub size_bytes: u32,
    pub header_size_bytes: u32,
    pub header_version_major: u16,
    pub header_version_minor: u16,
    pub ip_version_major: u16,
    pub ip_version_minor: u16,
    pub ucode_version: u32,
    pub ucode_size_bytes: u32,
    pub ucode_array_offset_bytes: u32,
    pub crc32: u32,
}

/// Parsed `struct gfx_firmware_header_v1_0` (PFP/ME/CE/MEC/MEC2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfxFirmwareHeaderV1_0 {
    pub common: CommonFirmwareHeader,
    pub ucode_feature_version: u32,
    pub jt_offset: u32,
    pub jt_size: u32,
}

/// Parsed `struct sdma_firmware_header_v1_0` / `v1_1` (SDMA0 / SDMA1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdmaFirmwareHeader {
    pub common: CommonFirmwareHeader,
    pub ucode_feature_version: u32,
    pub ucode_change_version: u32,
    pub jt_offset: u32,
    pub jt_size: u32,
    /// Present in header version `1.1` (Polaris 10 SDMA v3.1).
    pub digest_size: Option<u32>,
}

/// Parsed `struct rlc_firmware_header_v2_0` (RLC v2.0 on Polaris 10).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RlcFirmwareHeaderV2_0 {
    pub common: CommonFirmwareHeader,
    pub ucode_feature_version: u32,
    pub jt_offset: u32,
    pub jt_size: u32,
    pub save_and_restore_offset: u32,
    pub clear_state_descriptor_offset: u32,
    pub avail_scratch_ram_locations: u32,
    pub reg_restore_list_size: u32,
    pub reg_list_format_start: u32,
    pub reg_list_format_separate_start: u32,
    pub starting_offsets_start: u32,
    pub reg_list_format_size_bytes: u32,
    pub reg_list_format_array_offset_bytes: u32,
    pub reg_list_size_bytes: u32,
    pub reg_list_array_offset_bytes: u32,
    pub reg_list_format_separate_size_bytes: u32,
    pub reg_list_format_separate_array_offset_bytes: u32,
    pub reg_list_separate_size_bytes: u32,
    pub reg_list_separate_array_offset_bytes: u32,
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> DriverResult<u16> {
    let bytes: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or(DriverError::InvalidArgument)?
        .try_into()
        .map_err(|_| DriverError::InvalidArgument)?;
    Ok(u16::from_le_bytes(bytes))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> DriverResult<u32> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or(DriverError::InvalidArgument)?
        .try_into()
        .map_err(|_| DriverError::InvalidArgument)?;
    Ok(u32::from_le_bytes(bytes))
}

/// Pure-Rust `#![no_std]` IEEE 802.3 CRC-32 (`0xEDB88320`, bitwise, zero lookup table bloat).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Parses and validates `struct common_firmware_header` against an entire AMD firmware blob.
///
/// Enforces:
/// 1. `image.len() >= 32` and `image.len() == size_bytes` (matching `amdgpu_ucode_validate`)
/// 2. `header_size_bytes >= 32` and `header_size_bytes <= ucode_array_offset_bytes`
/// 3. `ucode_array_offset_bytes + ucode_size_bytes <= size_bytes` and `ucode_size_bytes > 0`
/// 4. `ucode_size_bytes % 4 == 0` (DWORD-aligned microcode payload)
/// 5. Exact IEEE CRC-32 match: `crc32_ieee(&image[32..size_bytes]) == header.crc32`
pub fn parse_and_validate_common_header(image: &[u8]) -> DriverResult<CommonFirmwareHeader> {
    if image.len() < COMMON_FW_HEADER_BYTES {
        return Err(DriverError::InvalidArgument);
    }
    let hdr = CommonFirmwareHeader {
        size_bytes: read_u32_le(image, 0)?,
        header_size_bytes: read_u32_le(image, 4)?,
        header_version_major: read_u16_le(image, 8)?,
        header_version_minor: read_u16_le(image, 10)?,
        ip_version_major: read_u16_le(image, 12)?,
        ip_version_minor: read_u16_le(image, 14)?,
        ucode_version: read_u32_le(image, 16)?,
        ucode_size_bytes: read_u32_le(image, 20)?,
        ucode_array_offset_bytes: read_u32_le(image, 24)?,
        crc32: read_u32_le(image, 28)?,
    };

    if image.len() != hdr.size_bytes as usize {
        return Err(DriverError::InvalidArgument);
    }
    if (hdr.header_size_bytes as usize) < COMMON_FW_HEADER_BYTES
        || hdr.header_size_bytes > hdr.ucode_array_offset_bytes
    {
        return Err(DriverError::InvalidArgument);
    }
    if hdr.ucode_size_bytes == 0 || (hdr.ucode_size_bytes & 3) != 0 {
        return Err(DriverError::InvalidArgument);
    }
    let payload_end = hdr
        .ucode_array_offset_bytes
        .checked_add(hdr.ucode_size_bytes)
        .ok_or(DriverError::OutOfBounds)?;
    if payload_end > hdr.size_bytes {
        return Err(DriverError::OutOfBounds);
    }

    let computed = crc32_ieee(&image[COMMON_FW_HEADER_BYTES..]);
    if computed != hdr.crc32 {
        return Err(DriverError::IoFailure);
    }

    Ok(hdr)
}

/// Parses and validates a Polaris 10 GFX (`PFP`/`ME`/`CE`/`MEC`/`MEC2`) v1.0 firmware image.
pub fn parse_gfx_v1_0(image: &[u8]) -> DriverResult<GfxFirmwareHeaderV1_0> {
    let common = parse_and_validate_common_header(image)?;
    if common.header_version_major != 1
        || (common.header_size_bytes as usize) < GFX_FW_HEADER_V1_0_BYTES
    {
        return Err(DriverError::UnsupportedFeature);
    }
    let ucode_feature_version = read_u32_le(image, 32)?;
    let jt_offset = read_u32_le(image, 36)?;
    let jt_size = read_u32_le(image, 40)?;
    let ucode_dwords = common.ucode_size_bytes / 4;
    if jt_size > 0
        && jt_offset
            .checked_add(jt_size)
            .is_none_or(|end| end > ucode_dwords)
    {
        return Err(DriverError::OutOfBounds);
    }
    Ok(GfxFirmwareHeaderV1_0 {
        common,
        ucode_feature_version,
        jt_offset,
        jt_size,
    })
}

/// Parses and validates a Polaris 10 SDMA v1.0 / v1.1 firmware image.
pub fn parse_sdma_v1(image: &[u8]) -> DriverResult<SdmaFirmwareHeader> {
    let common = parse_and_validate_common_header(image)?;
    if common.header_version_major != 1
        || (common.header_size_bytes as usize) < SDMA_FW_HEADER_V1_0_BYTES
    {
        return Err(DriverError::UnsupportedFeature);
    }
    let ucode_feature_version = read_u32_le(image, 32)?;
    let ucode_change_version = read_u32_le(image, 36)?;
    let jt_offset = read_u32_le(image, 40)?;
    let jt_size = read_u32_le(image, 44)?;
    let digest_size = if common.header_version_minor >= 1
        && (common.header_size_bytes as usize) >= SDMA_FW_HEADER_V1_1_BYTES
    {
        Some(read_u32_le(image, 48)?)
    } else {
        None
    };
    let ucode_dwords = common.ucode_size_bytes / 4;
    if jt_size > 0
        && jt_offset
            .checked_add(jt_size)
            .is_none_or(|end| end > ucode_dwords)
    {
        return Err(DriverError::OutOfBounds);
    }
    Ok(SdmaFirmwareHeader {
        common,
        ucode_feature_version,
        ucode_change_version,
        jt_offset,
        jt_size,
        digest_size,
    })
}

/// Parses and validates a Polaris 10 RLC v2.0 firmware image (including register list bounds).
pub fn parse_rlc_v2_0(image: &[u8]) -> DriverResult<RlcFirmwareHeaderV2_0> {
    let common = parse_and_validate_common_header(image)?;
    if common.header_version_major != 2
        || (common.header_size_bytes as usize) < RLC_FW_HEADER_V2_0_BYTES
    {
        return Err(DriverError::UnsupportedFeature);
    }
    let hdr = RlcFirmwareHeaderV2_0 {
        common,
        ucode_feature_version: read_u32_le(image, 32)?,
        jt_offset: read_u32_le(image, 36)?,
        jt_size: read_u32_le(image, 40)?,
        save_and_restore_offset: read_u32_le(image, 44)?,
        clear_state_descriptor_offset: read_u32_le(image, 48)?,
        avail_scratch_ram_locations: read_u32_le(image, 52)?,
        reg_restore_list_size: read_u32_le(image, 56)?,
        reg_list_format_start: read_u32_le(image, 60)?,
        reg_list_format_separate_start: read_u32_le(image, 64)?,
        starting_offsets_start: read_u32_le(image, 68)?,
        reg_list_format_size_bytes: read_u32_le(image, 72)?,
        reg_list_format_array_offset_bytes: read_u32_le(image, 76)?,
        reg_list_size_bytes: read_u32_le(image, 80)?,
        reg_list_array_offset_bytes: read_u32_le(image, 84)?,
        reg_list_format_separate_size_bytes: read_u32_le(image, 88)?,
        reg_list_format_separate_array_offset_bytes: read_u32_le(image, 92)?,
        reg_list_separate_size_bytes: read_u32_le(image, 96)?,
        reg_list_separate_array_offset_bytes: read_u32_le(image, 100)?,
    };

    for &(off, sz) in &[
        (
            hdr.reg_list_format_array_offset_bytes,
            hdr.reg_list_format_size_bytes,
        ),
        (hdr.reg_list_array_offset_bytes, hdr.reg_list_size_bytes),
        (
            hdr.reg_list_format_separate_array_offset_bytes,
            hdr.reg_list_format_separate_size_bytes,
        ),
        (
            hdr.reg_list_separate_array_offset_bytes,
            hdr.reg_list_separate_size_bytes,
        ),
    ] {
        if sz > 0
            && off
                .checked_add(sz)
                .is_none_or(|end| end > common.size_bytes)
        {
            return Err(DriverError::OutOfBounds);
        }
    }

    Ok(hdr)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_gfx_blob() -> [u8; 320] {
        let mut img = [0u8; 320];
        // common header: total=320, hdr_sz=44, hdr_v=1.0, ip_v=8.0, ucode_v=0xeb, ucode_sz=64, off=256
        img[0..4].copy_from_slice(&320u32.to_le_bytes());
        img[4..8].copy_from_slice(&44u32.to_le_bytes());
        img[8..10].copy_from_slice(&1u16.to_le_bytes());
        img[10..12].copy_from_slice(&0u16.to_le_bytes());
        img[12..14].copy_from_slice(&8u16.to_le_bytes());
        img[14..16].copy_from_slice(&0u16.to_le_bytes());
        img[16..20].copy_from_slice(&0x00eb_u32.to_le_bytes());
        img[20..24].copy_from_slice(&64u32.to_le_bytes());
        img[24..28].copy_from_slice(&256u32.to_le_bytes());
        // gfx_v1_0 extension: feature=46, jt_offset=12, jt_size=4 (12+4 == 16 dwords == 64 bytes)
        img[32..36].copy_from_slice(&46u32.to_le_bytes());
        img[36..40].copy_from_slice(&12u32.to_le_bytes());
        img[40..44].copy_from_slice(&4u32.to_le_bytes());
        // payload pattern
        for (i, b) in img[256..320].iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17).wrapping_add(3);
        }
        let crc = crc32_ieee(&img[32..]);
        img[28..32].copy_from_slice(&crc.to_le_bytes());
        img
    }

    #[test]
    fn crc32_ieee_matches_standard_check_vector() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn parses_valid_gfx_v1_0_and_rejects_corrupted_crc_or_size() {
        let mut img = build_synthetic_gfx_blob();
        let parsed = parse_gfx_v1_0(&img).expect("valid synthetic gfx ucode");
        assert_eq!(parsed.common.ip_version_major, 8);
        assert_eq!(parsed.ucode_feature_version, 46);
        assert_eq!(parsed.jt_offset, 12);
        assert_eq!(parsed.jt_size, 4);

        // Corrupt 1 bit in payload -> CRC mismatch -> HardwareFault
        img[270] ^= 0x01;
        assert_eq!(parse_gfx_v1_0(&img), Err(DriverError::IoFailure));

        // Truncated slice -> InvalidArgument
        assert_eq!(
            parse_gfx_v1_0(&img[..300]),
            Err(DriverError::InvalidArgument)
        );
    }
}
