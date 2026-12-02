//! Polaris GMC v8.0 (40-bit, 2-level) GPUVM page table constants and PTE codec.
//!
//! Sources: `torvalds/linux/drivers/gpu/drm/amd/amdgpu/gmc_v8_0.c` and
//! `amdgpu_vm.h` (`commit 693c2e04e3f1d4c59af236e1211b7b8cb165a790`).

use amdrive_core::{DriverError, DriverResult, GpuVa, PhysAddr};

/// Base GPU page shift (4 KiB pages).
pub const GPU_PAGE_SHIFT: u32 = 12;
pub const GPU_PAGE_SIZE: u64 = 1u64 << GPU_PAGE_SHIFT;

/// Maximum GPU virtual address width on GMC v8 (`amdgpu_vm_adjust_size(..., 40)`).
pub const POLARIS_MAX_VA_BITS: u8 = 40;

/// Default page table block size in bits (9 bits = 512 PTEs = 2 MiB per PT).
pub const POLARIS_DEFAULT_PT_BLOCK_BITS: u8 = 9;

/// Mask for the 4 KiB-aligned 40-bit physical page frame address inside a GMC v8 PTE.
pub const PTE_ADDR_MASK: u64 = 0x0000_00FF_FFFF_F000;

/// Verified GMC v8 / AMDGPU PTE flag bits from `amdgpu_vm.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PteFlags(u64);

impl PteFlags {
    pub const EMPTY: Self = Self(0);
    pub const VALID: Self = Self(1u64 << 0);
    pub const SYSTEM: Self = Self(1u64 << 1);
    pub const SNOOPED: Self = Self(1u64 << 2);
    pub const EXECUTABLE: Self = Self(1u64 << 4);
    pub const READABLE: Self = Self(1u64 << 5);
    pub const WRITEABLE: Self = Self(1u64 << 6);

    #[inline]
    pub const fn bits(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Validates that `[base, base + len)` is non-null, page-aligned, does not
/// overflow, and fits inside the GPU's virtual address space (`va_bits`).
pub fn validate_va_range(base: GpuVa, len: u64, va_bits: u8) -> DriverResult<()> {
    if va_bits == 0 || va_bits > POLARIS_MAX_VA_BITS {
        return Err(DriverError::InvalidArgument);
    }
    if base.is_null() {
        return Err(DriverError::InvalidArgument);
    }
    if !base.is_aligned(GPU_PAGE_SIZE) {
        return Err(DriverError::InvalidAlignment);
    }
    let end = base.checked_add(len).ok_or(DriverError::AddressOverflow)?;
    let limit = 1u64 << va_bits;
    if end.raw() > limit {
        return Err(DriverError::OutOfBounds);
    }
    Ok(())
}

/// Encodes a GMC v8 64-bit Page Table Entry from a 4 KiB-aligned 40-bit physical
/// address, verified `PteFlags`, and a 5-bit hardware TLB fragment hint (`0..=31`).
pub fn encode_pte(phys: PhysAddr, flags: PteFlags, fragment: u8) -> DriverResult<u64> {
    if !phys.is_aligned(GPU_PAGE_SIZE) {
        return Err(DriverError::InvalidAlignment);
    }
    if phys.raw() >= (1u64 << POLARIS_MAX_VA_BITS) {
        return Err(DriverError::OutOfBounds);
    }
    if fragment > 0x1f {
        return Err(DriverError::InvalidArgument);
    }
    let frag_bits = u64::from(fragment) << 7;
    Ok((phys.raw() & PTE_ADDR_MASK) | frag_bits | flags.bits())
}

/// Decodes a GMC v8 64-bit PTE back into `(PhysAddr, PteFlags, fragment)`.
#[inline]
pub const fn decode_pte(raw: u64) -> (PhysAddr, PteFlags, u8) {
    let phys = PhysAddr::new(raw & PTE_ADDR_MASK);
    let fragment = ((raw >> 7) & 0x1f) as u8;
    let flag_mask = PteFlags::VALID.bits()
        | PteFlags::SYSTEM.bits()
        | PteFlags::SNOOPED.bits()
        | PteFlags::EXECUTABLE.bits()
        | PteFlags::READABLE.bits()
        | PteFlags::WRITEABLE.bits();
    (phys, PteFlags(raw & flag_mask), fragment)
}

/// Computes `(pde_index, pte_index)` for a 2-level GMC v8 page table walk
/// with `block_bits` (default 9 -> 512 PTEs per page table).
pub fn page_table_indices(va: GpuVa, block_bits: u8) -> DriverResult<(u64, u64)> {
    if block_bits == 0 || block_bits > 20 {
        return Err(DriverError::InvalidArgument);
    }
    if va.raw() >= (1u64 << POLARIS_MAX_VA_BITS) {
        return Err(DriverError::OutOfBounds);
    }
    let pfn = va.raw() >> GPU_PAGE_SHIFT;
    let pte_mask = (1u64 << block_bits) - 1;
    let pde_index = pfn >> block_bits;
    let pte_index = pfn & pte_mask;
    Ok((pde_index, pte_index))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pte_encode_decode_roundtrip() {
        let phys = PhysAddr::new(0x0000_0001_2345_6000);
        let flags = PteFlags::VALID
            .with(PteFlags::READABLE)
            .with(PteFlags::WRITEABLE)
            .with(PteFlags::EXECUTABLE);
        let raw = encode_pte(phys, flags, 4).expect("valid PTE");
        assert_eq!(raw & 1, 1);
        assert_eq!((raw >> 4) & 0x7, 0b111);
        assert_eq!((raw >> 7) & 0x1f, 4);
        let (d_phys, d_flags, d_frag) = decode_pte(raw);
        assert_eq!(d_phys, phys);
        assert_eq!(d_flags, flags);
        assert_eq!(d_frag, 4);
    }

    #[test]
    fn pte_rejects_unaligned_and_out_of_range() {
        assert_eq!(
            encode_pte(PhysAddr::new(0x123), PteFlags::VALID, 0),
            Err(DriverError::InvalidAlignment)
        );
        assert_eq!(
            encode_pte(PhysAddr::new(1u64 << 40), PteFlags::VALID, 0),
            Err(DriverError::OutOfBounds)
        );
        assert_eq!(
            encode_pte(PhysAddr::new(0x1000), PteFlags::VALID, 32),
            Err(DriverError::InvalidArgument)
        );
    }

    #[test]
    fn two_level_walk_indices_match_2mib_blocks() {
        // 2 MiB = 512 * 4 KiB => PDE 1, PTE 0
        assert_eq!(
            page_table_indices(GpuVa::new(2 * 1024 * 1024), POLARIS_DEFAULT_PT_BLOCK_BITS),
            Ok((1, 0))
        );
        // 2 MiB + 12 KiB => PDE 1, PTE 3
        assert_eq!(
            page_table_indices(
                GpuVa::new(2 * 1024 * 1024 + 3 * 4096),
                POLARIS_DEFAULT_PT_BLOCK_BITS
            ),
            Ok((1, 3))
        );
    }
}
