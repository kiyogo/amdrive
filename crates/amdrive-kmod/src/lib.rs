#![no_std]
#![allow(clippy::missing_safety_doc)]

//! `#![no_std]` Rust Kernel Core for `amdrive.ko` (Phase 4 Offline Kernel Integration).
//!
//! Exports C-ABI entry points called by the minimal Linux Kbuild shim
//! (`kernel/linux/amdrive_shim.c`), keeping all Polaris 10 (`gfx803`) PCI
//! classification, 40-bit GMC v8 PTE encoding, VA range validation, wave64
//! sizing, and PM4 IB validation logic 100% in Rust.

use amdrive_core::{GpuVa, PciId, PhysAddr};
use amdrive_polaris::PolarisHal;
use amdrive_polaris::pci::{PolarisVariant, classify_polaris10};
use amdrive_polaris::pm4_validator::validate_polaris_compute_ib;
use amdrive_polaris::vm::{POLARIS_MAX_VA_BITS, PteFlags, encode_pte, validate_va_range};

#[cfg(all(not(test), feature = "kernel-panic-handler"))]
#[panic_handler]
fn amdrive_kernel_panic(_info: &core::panic::PanicInfo<'_>) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(not(test), feature = "kernel-panic-handler"))]
#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}

/// Classifies a PCI device against verified AMD Polaris 10 / 20 (`gfx803`) IDs
/// including the `0x67FF` revision gate.
///
/// Returns:
/// - `1`: Polaris 10 (`0x67DF` — RX 480/580/590)
/// - `2`: Polaris 20 XL / RX 590 GME (`0x6FDF`)
/// - `3`: Polaris 11/10 revision-gated variant (`0x67FF`)
/// - `0`: Not a supported Polaris 10 (`gfx803`) device
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_classify_polaris10(
    vendor_id: u16,
    device_id: u16,
    revision_id: u8,
) -> i32 {
    let pci = PciId {
        vendor_id,
        device_id,
        revision_id,
        subsystem_vendor_id: 0,
        subsystem_device_id: 0,
    };
    match classify_polaris10(pci) {
        Some(PolarisVariant::Polaris10Standard) => 1,
        Some(PolarisVariant::Polaris20XlOrRx590Gme) => 2,
        Some(PolarisVariant::Polaris10RevGated67ff) => 3,
        None => 0,
    }
}

/// Encodes a 40-bit Polaris GMC v8 Page Table Entry (`PTE`).
/// Returns `0` on invalid alignment or out-of-range physical address.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_encode_gmc8_pte(
    phys_addr: u64,
    readable: u8,
    writable: u8,
    executable: u8,
    system_mem: u8,
) -> u64 {
    let mut flags = PteFlags::VALID;
    if system_mem != 0 {
        flags = flags.with(PteFlags::SYSTEM).with(PteFlags::SNOOPED);
    }
    if readable != 0 {
        flags = flags.with(PteFlags::READABLE);
    }
    if writable != 0 {
        flags = flags.with(PteFlags::WRITEABLE);
    }
    if executable != 0 {
        flags = flags.with(PteFlags::EXECUTABLE);
    }
    encode_pte(PhysAddr::new(phys_addr), flags, 0).unwrap_or_default()
}

/// Validates a 40-bit Polaris GPU virtual address range `[va, va + len)`.
/// Returns `0` on success, `-22` (`-EINVAL`) on invalid/out-of-range VA.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_validate_polaris_va(va: u64, len: u64) -> i32 {
    match validate_va_range(GpuVa::new(va), len, POLARIS_MAX_VA_BITS) {
        Ok(()) => 0,
        Err(_) => -22,
    }
}

/// Computes GCN 4.0 wavefront64 count for block dimensions `(bx, by, bz)`.
/// Returns `> 0` wavefront count on success, or `-22` (`-EINVAL`) on invalid dimensions.
#[unsafe(no_mangle)]
pub extern "C" fn amdrive_rust_wavefronts_per_block(bx: u32, by: u32, bz: u32) -> i32 {
    match PolarisHal::wavefronts_per_block(bx, by, bz) {
        Ok(w) => w as i32,
        Err(_) => -22,
    }
}

/// Validates a Polaris 10 PM4 Type-3 compute dispatch Indirect Buffer offline/in-kernel.
/// Returns `0` if valid, `-22` (`-EINVAL`) on structural or hardware-invariant violation.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn amdrive_rust_validate_compute_ib(words: *const u32, len: usize) -> i32 {
    if words.is_null() || len == 0 {
        return -22;
    }
    // SAFETY: Caller passes a valid readable slice of `len` `u32` PM4 DWORDs.
    let slice = unsafe { core::slice::from_raw_parts(words, len) };
    match validate_polaris_compute_ib(slice) {
        Ok(_) => 0,
        Err(_) => -22,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use amdrive_polaris::pm4::{ComputeDispatchDesc, Pm4Builder};

    #[test]
    fn kernel_ffi_entry_points_match_polaris10_invariants() {
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x67df, 0xe7), 1);
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x6fdf, 0xe7), 2);
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x67ff, 0xe7), 3);
        assert_eq!(amdrive_rust_classify_polaris10(0x1002, 0x67ff, 0x00), 0);
        assert_eq!(amdrive_rust_classify_polaris10(0x10de, 0x1b06, 0xa1), 0);

        let pte = amdrive_rust_encode_gmc8_pte(0x0000_0001_0000_0000, 1, 1, 1, 0);
        assert_ne!(pte, 0);
        assert_eq!(amdrive_rust_encode_gmc8_pte(0x123, 1, 1, 0, 0), 0);

        assert_eq!(amdrive_rust_validate_polaris_va(0x10000, 4096), 0);
        assert_eq!(amdrive_rust_validate_polaris_va(1u64 << 40, 4096), -22);
        assert_eq!(amdrive_rust_wavefronts_per_block(64, 1, 1), 1);
        assert_eq!(amdrive_rust_wavefronts_per_block(256, 1, 1), 4);
        assert_eq!(amdrive_rust_wavefronts_per_block(1025, 1, 1), -22);

        let mut ib = [0u32; 128];
        let mut pm4 = Pm4Builder::new(&mut ib);
        let sgprs = [0u32; 14];
        pm4.emit_compute_dispatch_ib(&ComputeDispatchDesc {
            code_va: GpuVa::new(0x0001_0000_0100),
            pgm_rsrc1: 0x00af_0081,
            pgm_rsrc2: 0x0000_139c,
            total_lds_bytes: 0,
            user_sgprs: &sgprs,
            grid_dim: [1024, 1, 1],
            block_dim: [64, 1, 1],
        })
        .expect("emit IB");
        let dwords = pm4.as_dwords();
        assert_eq!(
            unsafe { amdrive_rust_validate_compute_ib(dwords.as_ptr(), dwords.len()) },
            0
        );
    }
}
