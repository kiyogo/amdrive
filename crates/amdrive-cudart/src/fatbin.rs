//! CUDA Fatbinary registration wrapper extractor (`__fatBinC_Wrapper_t` -> raw fatbin or PTX).
//!
//! Verified container layout against `vosen/ZLUDA@eb89ae3b` and NVIDIA CUDA ABI:
//! - Wrapper magic: `0x4662_43b1` (`__fatBinC_Wrapper_t`)
//! - Inner fatbin magic: `0xba55_ed50` (`header_size = 16`, `fat_size: u64`)
//!
//! Copies the intact `0xba55_ed50` container (supporting uncompressed & LZ4-compressed PTX
//! and multi-entry CUBIN+PTX images via `libcuda.so.1`'s `cuModuleLoadData`) or falls back
//! to a direct NUL-terminated PTX string if `wrapper.data` points to plain PTX text.

use std::ffi::{CStr, c_char, c_void};

pub(crate) const FATBINC_MAGIC: u32 = 0x4662_43B1;
pub(crate) const FATBIN_MAGIC: u32 = 0xBA55_ED50;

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

/// Extracts a self-contained module image (either an intact `0xBA55ED50` fatbinary or
/// NUL-terminated PTX text) from an NVIDIA `__fatBinC_Wrapper_t` pointer so `cuModuleLoadData`
/// can decode uncompressed/LZ4 PTX or reject CUBIN-only/ZSTD images honestly.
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

    // SAFETY: `wrapper.data` points to a 16-byte `FatbinHeader` or NUL-terminated PTX string.
    let hdr = unsafe { &*wrapper.data.cast::<FatbinHeader>() };
    if hdr.magic == FATBIN_MAGIC {
        let hdr_size = usize::from(hdr.header_size);
        let total_size = hdr_size.saturating_add(hdr.fat_size as usize);
        if hdr_size < 16 || total_size > 128 * 1024 * 1024 {
            return Err("invalid fatbin size");
        }
        // SAFETY: Fatbin image spans `total_size` contiguous readable bytes.
        let bytes = unsafe { std::slice::from_raw_parts(wrapper.data.cast::<u8>(), total_size) };
        return Ok(bytes.to_vec());
    }

    // Fallback: raw NUL-terminated PTX string stored directly in `wrapper.data`.
    // SAFETY: Non-fatbin `wrapper.data` is treated as a NUL-terminated PTX string.
    let cstr = unsafe { CStr::from_ptr(wrapper.data.cast::<c_char>()) };
    let Ok(s) = cstr.to_str() else {
        return Err("unrecognized fatbin header magic");
    };
    if s.contains(".version") && s.contains(".entry") {
        let mut out = s.as_bytes().to_vec();
        out.push(0);
        return Ok(out);
    }
    Err("unrecognized fatbin header magic")
}
