//! CUDA Fatbinary container parser (`__fatBinC_Wrapper_t` -> `0xba55ed50` -> PTX).
//!
//! Verified container layout against `vosen/ZLUDA@eb89ae3b` and NVIDIA CUDA ABI:
//! - Wrapper magic: `0x4662_43b1` (`__fatBinC_Wrapper_t`)
//! - Fatbin header magic: `0xba55_ed50` (`header_size = 16`, `fat_size: u64`)
//! - Entry `kind == 1`: PTX (`FATBIN_KIND_PTX`); `kind == 2`: ELF/CUBIN
//! - Compression flags: `0x2000` (LZ4), `0x4000` (ZSTD) — uncompressed PTX extracted directly;
//!   unsupported compressed or CUBIN-only fatbins return an explicit error (never fabricated).

use std::ffi::{CStr, c_char, c_void};

pub(crate) const FATBINC_MAGIC: u32 = 0x4662_43B1;
pub(crate) const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub(crate) const FATBIN_KIND_PTX: u16 = 1;
const FATBIN_FLAG_COMPRESSED_MASK: u64 = 0x6000;

#[repr(C)]
struct FatbinWrapper {
    magic: u32,
    version: u32,
    data: *const c_void,
    filename_or_fatbins: *const c_void,
}

#[repr(C)]
struct FatbinHeader {
    magic: u32,
    version: u16,
    header_size: u16,
    fat_size: u64,
}

/// Extracts uncompressed PTX source text (with trailing NUL) from an NVIDIA
/// `__fatBinC_Wrapper_t` pointer (as passed to `__cudaRegisterFatBinary`).
pub(crate) unsafe fn extract_ptx_from_fatbin_wrapper(
    fat_cubin: *const c_void,
) -> Result<Vec<u8>, &'static str> {
    if fat_cubin.is_null() {
        return Err("null fatbin wrapper");
    }
    // SAFETY: Caller passes a valid `__fatBinC_Wrapper_t` pointer per nvcc/clang CUDA ABI.
    let wrapper = unsafe { &*fat_cubin.cast::<FatbinWrapper>() };
    if wrapper.magic != FATBINC_MAGIC {
        return Err("invalid __fatBinC_Wrapper_t magic");
    }
    if wrapper.data.is_null() {
        return Err("null fatbin data pointer");
    }

    // SAFETY: `wrapper.data` points to a 16-byte `FatbinHeader` followed by `fat_size` bytes.
    let hdr = unsafe { &*wrapper.data.cast::<FatbinHeader>() };
    if hdr.magic != FATBIN_MAGIC {
        // Fallback: allow raw NUL-terminated PTX string stored directly in `wrapper.data`.
        let cstr = unsafe { CStr::from_ptr(wrapper.data.cast::<c_char>()) };
        let Ok(s) = cstr.to_str() else {
            return Err("unrecognized fatbin header magic");
        };
        if s.contains(".version") && s.contains(".entry") {
            let mut out = s.as_bytes().to_vec();
            out.push(0);
            return Ok(out);
        }
        return Err("unrecognized fatbin header magic");
    }

    let hdr_size = usize::from(hdr.header_size);
    let total_size = hdr_size.saturating_add(hdr.fat_size as usize);
    if hdr_size < 16 || total_size > 128 * 1024 * 1024 {
        return Err("invalid fatbin size");
    }
    // SAFETY: Fatbin image spans `total_size` contiguous readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(wrapper.data.cast::<u8>(), total_size) };

    let mut pos = hdr_size;
    while pos + 64 <= bytes.len() {
        let kind = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        let entry_hdr_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_size = u64::from_le_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
            bytes[pos + 12],
            bytes[pos + 13],
            bytes[pos + 14],
            bytes[pos + 15],
        ]) as usize;
        let flags = u64::from_le_bytes([
            bytes[pos + 40],
            bytes[pos + 41],
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
            bytes[pos + 46],
            bytes[pos + 47],
        ]);

        if entry_hdr_size < 16 {
            break;
        }
        let payload_start = pos.saturating_add(entry_hdr_size);
        let payload_end = payload_start.saturating_add(payload_size);
        if payload_end > bytes.len() {
            break;
        }

        if kind == FATBIN_KIND_PTX {
            if (flags & FATBIN_FLAG_COMPRESSED_MASK) != 0 {
                return Err("compressed PTX fatbin payload not yet supported");
            }
            let raw = &bytes[payload_start..payload_end];
            let trimmed_len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            let mut out = raw[..trimmed_len].to_vec();
            out.push(0);
            return Ok(out);
        }

        pos = payload_end;
    }

    Err("no uncompressed PTX entry found in fatbinary (CUBIN-only unsupported on gfx803)")
}
