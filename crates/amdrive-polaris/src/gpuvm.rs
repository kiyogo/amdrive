//! Polaris 10 (`gfx803`) GMC v8 2-level 40-bit GPUVM Page-Table Manager
//! (`#![no_std]`, `#![forbid(unsafe_code)]`, zero heap allocation).
//!
//! Hardware & kernel references (`torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`):
//! - `drivers/gpu/drm/amd/amdgpu/gmc_v8_0.c`:
//!   - 2-level page table walk (`PAGE_TABLE_DEPTH = 1`, `PAGE_TABLE_BLOCK_SIZE = 9` -> 512 PTEs = 2 MiB/block)
//!   - PDE format (`gmc_v8_0.c:660-672`):
//!     - bits `[63:59]`: 5-bit `block_fragment_size` (`AMDGPU_PDE_BFS`)
//!     - bits `[58:40]`: reserved (`0`)
//!     - bits `[39:12]`: 4 KiB-aligned physical base address of the Page Table
//!     - bits `[11:1]`: `0` (`bits 5:1 must be 0`)
//!     - bit  `0`: `VALID` (`1 << 0`)
//!   - TLB invalidation (`mmVM_INVALIDATE_REQUEST = 0x51E`, `mmVM_INVALIDATE_RESPONSE = 0x51F`)
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_vm.h`: `AMDGPU_PTE_*`, `AMDGPU_PDE_BFS`

use amdrive_core::{DriverError, DriverResult, GpuVa, PhysAddr};

use crate::mmio::{MmioBus, program_vmid_page_table_base, trigger_vm_tlb_invalidate};
use crate::vm::{
    GPU_PAGE_SHIFT, GPU_PAGE_SIZE, POLARIS_DEFAULT_PT_BLOCK_BITS, POLARIS_MAX_VA_BITS,
    PTE_ADDR_MASK, PteFlags, decode_pte, encode_pte, page_table_indices, validate_va_range,
};

/// Number of 64-bit PTE entries in a default Polaris 10 GMC v8 2 MiB Page Table block (`2^9 = 512`).
pub const GMC8_PT_ENTRIES_PER_BLOCK: usize = 1usize << POLARIS_DEFAULT_PT_BLOCK_BITS;

/// Virtual address span covered by a single 2-level GMC v8 Page Table block (`512 * 4 KiB = 2 MiB`).
pub const GMC8_PT_BLOCK_SPAN_BYTES: u64 = (GMC8_PT_ENTRIES_PER_BLOCK as u64) * GPU_PAGE_SIZE;

/// Bit shift of the 5-bit `block_fragment_size` field in a GMC v8 PDE (`AMDGPU_PDE_BFS`).
pub const GMC8_PDE_BFS_SHIFT: u32 = 59;

/// Mask of the 4 KiB-aligned 40-bit Page Table physical address inside a GMC v8 PDE.
pub const GMC8_PDE_ADDR_MASK: u64 = PTE_ADDR_MASK;

/// Encodes a 64-bit GMC v8 Page Directory Entry (`PDE`) pointing to a 4 KiB-aligned
/// 40-bit Page Table physical address (`gmc_v8_0.c:660-672`).
pub fn encode_pde(pt_phys: PhysAddr, valid: bool, block_fragment_size: u8) -> DriverResult<u64> {
    if !pt_phys.is_aligned(GPU_PAGE_SIZE) {
        return Err(DriverError::InvalidAlignment);
    }
    if pt_phys.raw() >= (1u64 << POLARIS_MAX_VA_BITS) {
        return Err(DriverError::OutOfBounds);
    }
    if block_fragment_size > 0x1F {
        return Err(DriverError::InvalidArgument);
    }
    let valid_bit = if valid { PteFlags::VALID.bits() } else { 0 };
    let bfs_bits = u64::from(block_fragment_size) << GMC8_PDE_BFS_SHIFT;
    Ok((pt_phys.raw() & GMC8_PDE_ADDR_MASK) | bfs_bits | valid_bit)
}

/// Decodes a 64-bit GMC v8 `PDE` back into `(pt_phys_base, valid, block_fragment_size)`.
#[inline]
pub const fn decode_pde(raw: u64) -> (PhysAddr, bool, u8) {
    let pt_phys = PhysAddr::new(raw & GMC8_PDE_ADDR_MASK);
    let valid = (raw & PteFlags::VALID.bits()) != 0;
    let bfs = ((raw >> GMC8_PDE_BFS_SHIFT) & 0x1F) as u8;
    (pt_phys, valid, bfs)
}

/// Dirty GPU TLB invalidation window accumulated since the last hardware flush.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbDirtyRange {
    pub vmid: u8,
    /// Inclusive 4 KiB-aligned start GPU VA modified.
    pub start_va: GpuVa,
    /// Exclusive 4 KiB-aligned end GPU VA modified.
    pub end_va: GpuVa,
    /// Total page table mutations accumulated in this epoch.
    pub dirty_pages: u64,
    /// Epoch number that will become active once flushed.
    pub pending_epoch: u64,
}

/// Receipt returned after flushing dirty GPUVM translations via `MmioBus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbFlushReceipt {
    pub vmid: u8,
    pub flushed_epoch: u64,
    pub start_va: GpuVa,
    pub end_va: GpuVa,
    pub invalidated_pages: u64,
    pub hw_response: u32,
}

/// Result of a hardware-faithful 2-level GMC v8 GPU virtual-to-physical translation walk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuVmTranslation {
    pub pde_index: u64,
    pub pte_index: u64,
    pub pde_raw: u64,
    pub pte_raw: u64,
    pub phys_addr: PhysAddr,
    pub flags: PteFlags,
    pub fragment: u8,
}

/// Summary returned by [`Gmc8GpuVm::map_range`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapSummary {
    pub pages_mapped: usize,
    pub pt_blocks_allocated: usize,
    pub dirty_epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PageTableSlot {
    active: bool,
    pde_index: u64,
    pt_phys_base: PhysAddr,
    pde_raw: u64,
    mapped_pages: u16,
}

impl PageTableSlot {
    const EMPTY: Self = Self {
        active: false,
        pde_index: 0,
        pt_phys_base: PhysAddr::ZERO,
        pde_raw: 0,
        mapped_pages: 0,
    };
}

/// Fixed-capacity `#![no_std]` 2-level 40-bit Polaris GMC v8 GPUVM Page-Table Manager.
///
/// Manages up to `MAX_PT_BLOCKS` active 2 MiB Page Table blocks (`512` 4 KiB PTEs each),
/// strictly forbidding overlapping mappings, unaligned addresses, and partial mutations on error,
/// while tracking dirty TLB invalidation ranges and flush epochs per `vmid`.
#[derive(Debug)]
pub struct Gmc8GpuVm<const MAX_PT_BLOCKS: usize> {
    vmid: u8,
    pd_phys_base: PhysAddr,
    pt_pool_phys_base: PhysAddr,
    slots: [PageTableSlot; MAX_PT_BLOCKS],
    ptes: [[u64; GMC8_PT_ENTRIES_PER_BLOCK]; MAX_PT_BLOCKS],
    total_mapped_pages: u64,
    current_epoch: u64,
    flushed_epoch: u64,
    dirty_tlb: Option<TlbDirtyRange>,
}

impl<const MAX_PT_BLOCKS: usize> Gmc8GpuVm<MAX_PT_BLOCKS> {
    /// Creates an empty 2-level 40-bit GPUVM address space for `vmid` (`0..16`).
    ///
    /// - `pd_phys_base`: 4 KiB-aligned 40-bit physical base address of the root Page Directory.
    /// - `pt_pool_phys_base`: 4 KiB-aligned 40-bit base address of `MAX_PT_BLOCKS` contiguous
    ///   4 KiB Page Table frames backing allocated PDEs.
    pub fn new(
        vmid: u8,
        pd_phys_base: PhysAddr,
        pt_pool_phys_base: PhysAddr,
    ) -> DriverResult<Self> {
        if MAX_PT_BLOCKS == 0 || vmid >= 16 {
            return Err(DriverError::InvalidArgument);
        }
        if !pd_phys_base.is_aligned(GPU_PAGE_SIZE) || !pt_pool_phys_base.is_aligned(GPU_PAGE_SIZE) {
            return Err(DriverError::InvalidAlignment);
        }
        let max_phys = 1u64 << POLARIS_MAX_VA_BITS;
        if pd_phys_base.raw() >= max_phys {
            return Err(DriverError::OutOfBounds);
        }
        let pool_bytes = (MAX_PT_BLOCKS as u64)
            .checked_mul(GPU_PAGE_SIZE)
            .ok_or(DriverError::AddressOverflow)?;
        let pool_end = pt_pool_phys_base
            .checked_add(pool_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        if pool_end.raw() > max_phys {
            return Err(DriverError::OutOfBounds);
        }

        Ok(Self {
            vmid,
            pd_phys_base,
            pt_pool_phys_base,
            slots: [PageTableSlot::EMPTY; MAX_PT_BLOCKS],
            ptes: [[0u64; GMC8_PT_ENTRIES_PER_BLOCK]; MAX_PT_BLOCKS],
            total_mapped_pages: 0,
            current_epoch: 0,
            flushed_epoch: 0,
            dirty_tlb: None,
        })
    }

    /// Creates an inert `const` placeholder GPUVM instance for embedding in larger
    /// `#![no_std]` controller structs without placing an `8 KiB+` temporary on the stack.
    /// Must be configured via [`Self::reinit`] before use.
    pub const fn placeholder() -> Self {
        Self {
            vmid: 0,
            pd_phys_base: PhysAddr::ZERO,
            pt_pool_phys_base: PhysAddr::ZERO,
            slots: [PageTableSlot::EMPTY; MAX_PT_BLOCKS],
            ptes: [[0u64; GMC8_PT_ENTRIES_PER_BLOCK]; MAX_PT_BLOCKS],
            total_mapped_pages: 0,
            current_epoch: 0,
            flushed_epoch: 0,
            dirty_tlb: None,
        }
    }

    /// Re-initializes an existing [`Gmc8GpuVm`] in place without stack allocation.
    pub fn reinit(
        &mut self,
        vmid: u8,
        pd_phys_base: PhysAddr,
        pt_pool_phys_base: PhysAddr,
    ) -> DriverResult<()> {
        if MAX_PT_BLOCKS == 0 || vmid >= 16 {
            return Err(DriverError::InvalidArgument);
        }
        if !pd_phys_base.is_aligned(GPU_PAGE_SIZE) || !pt_pool_phys_base.is_aligned(GPU_PAGE_SIZE) {
            return Err(DriverError::InvalidAlignment);
        }
        let max_phys = 1u64 << POLARIS_MAX_VA_BITS;
        if pd_phys_base.raw() >= max_phys {
            return Err(DriverError::OutOfBounds);
        }
        let pool_bytes = (MAX_PT_BLOCKS as u64)
            .checked_mul(GPU_PAGE_SIZE)
            .ok_or(DriverError::AddressOverflow)?;
        let pool_end = pt_pool_phys_base
            .checked_add(pool_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        if pool_end.raw() > max_phys {
            return Err(DriverError::OutOfBounds);
        }

        self.vmid = vmid;
        self.pd_phys_base = pd_phys_base;
        self.pt_pool_phys_base = pt_pool_phys_base;
        self.slots.fill(PageTableSlot::EMPTY);
        for block in &mut self.ptes {
            block.fill(0);
        }
        self.total_mapped_pages = 0;
        self.current_epoch = 0;
        self.flushed_epoch = 0;
        self.dirty_tlb = None;
        Ok(())
    }

    pub const fn vmid(&self) -> u8 {
        self.vmid
    }

    pub const fn pd_phys_base(&self) -> PhysAddr {
        self.pd_phys_base
    }

    pub const fn total_mapped_pages(&self) -> u64 {
        self.total_mapped_pages
    }

    pub const fn flushed_epoch(&self) -> u64 {
        self.flushed_epoch
    }

    pub const fn current_epoch(&self) -> u64 {
        self.current_epoch
    }

    pub const fn dirty_tlb_range(&self) -> Option<TlbDirtyRange> {
        self.dirty_tlb
    }

    pub const fn needs_tlb_flush(&self) -> bool {
        self.dirty_tlb.is_some()
    }

    /// Number of currently active 2 MiB Page Table blocks.
    pub fn active_pt_blocks(&self) -> usize {
        self.slots.iter().filter(|s| s.active).count()
    }

    fn find_slot(&self, pde_index: u64) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.active && s.pde_index == pde_index)
    }

    fn find_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(|s| !s.active)
    }

    fn slot_pt_phys(&self, slot_idx: usize) -> PhysAddr {
        PhysAddr::new(self.pt_pool_phys_base.raw() + (slot_idx as u64) * GPU_PAGE_SIZE)
    }

    fn record_dirty_tlb(&mut self, start_va: GpuVa, end_va: GpuVa, pages: u64) -> u64 {
        self.current_epoch = self.current_epoch.saturating_add(1);
        let epoch = self.current_epoch;
        self.dirty_tlb = Some(match self.dirty_tlb {
            None => TlbDirtyRange {
                vmid: self.vmid,
                start_va,
                end_va,
                dirty_pages: pages,
                pending_epoch: epoch,
            },
            Some(prev) => TlbDirtyRange {
                vmid: self.vmid,
                start_va: if start_va < prev.start_va {
                    start_va
                } else {
                    prev.start_va
                },
                end_va: if end_va > prev.end_va {
                    end_va
                } else {
                    prev.end_va
                },
                dirty_pages: prev.dirty_pages.saturating_add(pages),
                pending_epoch: epoch,
            },
        });
        epoch
    }

    /// Maps a contiguous 4 KiB-aligned GPU virtual address range `[va, va + len_bytes)`
    /// to physical memory `[phys, phys + len_bytes)` with verified GMC v8 `flags` and
    /// TLB `fragment` hint (`0..=31`).
    ///
    /// Atomically validates alignment, 40-bit bounds, no overlapping mappings, and
    /// sufficient Page Table block capacity before modifying any PDE or PTE.
    pub fn map_range(
        &mut self,
        va: GpuVa,
        phys: PhysAddr,
        len_bytes: u64,
        flags: PteFlags,
        fragment: u8,
    ) -> DriverResult<MapSummary> {
        if len_bytes == 0 || (len_bytes & (GPU_PAGE_SIZE - 1)) != 0 {
            return Err(DriverError::InvalidAlignment);
        }
        if !flags.contains(PteFlags::VALID) || fragment > 0x1F {
            return Err(DriverError::InvalidArgument);
        }
        validate_va_range(va, len_bytes, POLARIS_MAX_VA_BITS)?;
        if !phys.is_aligned(GPU_PAGE_SIZE) {
            return Err(DriverError::InvalidAlignment);
        }
        let phys_end = phys
            .checked_add(len_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        if phys_end.raw() > (1u64 << POLARIS_MAX_VA_BITS) {
            return Err(DriverError::OutOfBounds);
        }

        let num_pages = (len_bytes >> GPU_PAGE_SHIFT) as usize;

        // Phase 1: Pure validation (no overlap + enough free PT block slots).
        let free_slots = self.slots.iter().filter(|s| !s.active).count();
        let mut new_blocks_needed = 0usize;
        let mut prev_new_pde: Option<u64> = None;

        for i in 0..num_pages {
            let offset = (i as u64) << GPU_PAGE_SHIFT;
            let page_va = va.checked_add(offset).ok_or(DriverError::AddressOverflow)?;
            let (pde_idx, pte_idx) = page_table_indices(page_va, POLARIS_DEFAULT_PT_BLOCK_BITS)?;
            if let Some(slot_idx) = self.find_slot(pde_idx) {
                let raw_pte = self.ptes[slot_idx][pte_idx as usize];
                if (raw_pte & PteFlags::VALID.bits()) != 0 {
                    return Err(DriverError::InvalidArgument); // Overlapping mapping
                }
            } else if prev_new_pde != Some(pde_idx) {
                new_blocks_needed += 1;
                prev_new_pde = Some(pde_idx);
                if new_blocks_needed > free_slots {
                    return Err(DriverError::OutOfMemory);
                }
            }
        }

        // Phase 2: Commit PDEs & PTEs (guaranteed not to fail midway).
        let mut pt_blocks_allocated = 0usize;
        for i in 0..num_pages {
            let offset = (i as u64) << GPU_PAGE_SHIFT;
            let page_va = va.checked_add(offset).ok_or(DriverError::AddressOverflow)?;
            let page_phys = phys
                .checked_add(offset)
                .ok_or(DriverError::AddressOverflow)?;
            let (pde_idx, pte_idx) = page_table_indices(page_va, POLARIS_DEFAULT_PT_BLOCK_BITS)?;
            let pte_raw = encode_pte(page_phys, flags, fragment)?;

            let slot_idx = match self.find_slot(pde_idx) {
                Some(idx) => idx,
                None => {
                    let free_idx = self.find_free_slot().ok_or(DriverError::OutOfMemory)?;
                    let pt_phys = self.slot_pt_phys(free_idx);
                    let pde_raw = encode_pde(pt_phys, true, 0)?;
                    self.slots[free_idx] = PageTableSlot {
                        active: true,
                        pde_index: pde_idx,
                        pt_phys_base: pt_phys,
                        pde_raw,
                        mapped_pages: 0,
                    };
                    self.ptes[free_idx] = [0u64; GMC8_PT_ENTRIES_PER_BLOCK];
                    pt_blocks_allocated += 1;
                    free_idx
                }
            };

            self.ptes[slot_idx][pte_idx as usize] = pte_raw;
            self.slots[slot_idx].mapped_pages = self.slots[slot_idx].mapped_pages.saturating_add(1);
            self.total_mapped_pages = self.total_mapped_pages.saturating_add(1);
        }

        let end_va = va
            .checked_add(len_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        let dirty_epoch = self.record_dirty_tlb(va, end_va, num_pages as u64);

        Ok(MapSummary {
            pages_mapped: num_pages,
            pt_blocks_allocated,
            dirty_epoch,
        })
    }

    /// Unmaps `[va, va + len_bytes)`, reclaiming any 2 MiB Page Table block whose
    /// mapped page count drops to zero, and marks the VA range for TLB invalidation.
    ///
    /// Atomically verifies every page in the range is currently mapped before mutating.
    pub fn unmap_range(&mut self, va: GpuVa, len_bytes: u64) -> DriverResult<usize> {
        if len_bytes == 0 || (len_bytes & (GPU_PAGE_SIZE - 1)) != 0 {
            return Err(DriverError::InvalidAlignment);
        }
        validate_va_range(va, len_bytes, POLARIS_MAX_VA_BITS)?;
        let num_pages = (len_bytes >> GPU_PAGE_SHIFT) as usize;

        // Phase 1: Verify every page is currently mapped.
        for i in 0..num_pages {
            let offset = (i as u64) << GPU_PAGE_SHIFT;
            let page_va = va.checked_add(offset).ok_or(DriverError::AddressOverflow)?;
            let (pde_idx, pte_idx) = page_table_indices(page_va, POLARIS_DEFAULT_PT_BLOCK_BITS)?;
            let slot_idx = self
                .find_slot(pde_idx)
                .ok_or(DriverError::InvalidArgument)?;
            if (self.ptes[slot_idx][pte_idx as usize] & PteFlags::VALID.bits()) == 0 {
                return Err(DriverError::InvalidArgument);
            }
        }

        // Phase 2: Clear PTEs and free empty PT blocks.
        for i in 0..num_pages {
            let offset = (i as u64) << GPU_PAGE_SHIFT;
            let page_va = va.checked_add(offset).ok_or(DriverError::AddressOverflow)?;
            let (pde_idx, pte_idx) = page_table_indices(page_va, POLARIS_DEFAULT_PT_BLOCK_BITS)?;
            let slot_idx = self
                .find_slot(pde_idx)
                .ok_or(DriverError::InvalidArgument)?;
            self.ptes[slot_idx][pte_idx as usize] = 0;
            self.slots[slot_idx].mapped_pages = self.slots[slot_idx].mapped_pages.saturating_sub(1);
            self.total_mapped_pages = self.total_mapped_pages.saturating_sub(1);
            if self.slots[slot_idx].mapped_pages == 0 {
                self.slots[slot_idx] = PageTableSlot::EMPTY;
            }
        }

        let end_va = va
            .checked_add(len_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        let _ = self.record_dirty_tlb(va, end_va, num_pages as u64);
        Ok(num_pages)
    }

    /// Walks the 2-level GMC v8 Page Directory -> Page Table for `va` (arbitrary
    /// byte offset within a 4 KiB page) and returns the decoded physical translation.
    pub fn translate(&self, va: GpuVa) -> DriverResult<GpuVmTranslation> {
        if va.is_null() || va.raw() >= (1u64 << POLARIS_MAX_VA_BITS) {
            return Err(DriverError::OutOfBounds);
        }
        let (pde_idx, pte_idx) = page_table_indices(va, POLARIS_DEFAULT_PT_BLOCK_BITS)?;
        let slot_idx = self.find_slot(pde_idx).ok_or(DriverError::OutOfBounds)?;
        let pde_raw = self.slots[slot_idx].pde_raw;
        let (_, pde_valid, _) = decode_pde(pde_raw);
        if !pde_valid {
            return Err(DriverError::OutOfBounds);
        }
        let pte_raw = self.ptes[slot_idx][pte_idx as usize];
        let (page_phys, flags, fragment) = decode_pte(pte_raw);
        if !flags.contains(PteFlags::VALID) {
            return Err(DriverError::OutOfBounds);
        }
        let page_off = va.raw() & (GPU_PAGE_SIZE - 1);
        let phys_addr = page_phys
            .checked_add(page_off)
            .ok_or(DriverError::AddressOverflow)?;

        Ok(GpuVmTranslation {
            pde_index: pde_idx,
            pte_index: pte_idx,
            pde_raw,
            pte_raw,
            phys_addr,
            flags,
            fragment,
        })
    }

    /// Verifies that every 4 KiB page covering `[va, va + len_bytes)` is mapped
    /// and permits the requested read/write/execute operations.
    pub fn check_access(
        &self,
        va: GpuVa,
        len_bytes: u64,
        need_read: bool,
        need_write: bool,
        need_exec: bool,
    ) -> DriverResult<()> {
        if va.is_null() || len_bytes == 0 {
            return Err(DriverError::InvalidArgument);
        }
        let end = va
            .checked_add(len_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        if end.raw() > (1u64 << POLARIS_MAX_VA_BITS) {
            return Err(DriverError::OutOfBounds);
        }
        let mut cursor = va.raw() & !(GPU_PAGE_SIZE - 1);
        while cursor < end.raw() {
            let tr = self.translate(GpuVa::new(cursor))?;
            if (need_read && !tr.flags.contains(PteFlags::READABLE))
                || (need_write && !tr.flags.contains(PteFlags::WRITEABLE))
                || (need_exec && !tr.flags.contains(PteFlags::EXECUTABLE))
            {
                return Err(DriverError::PermissionDenied);
            }
            cursor = cursor
                .checked_add(GPU_PAGE_SIZE)
                .ok_or(DriverError::AddressOverflow)?;
        }
        Ok(())
    }

    /// Programs the VMID's Page Directory base register and triggers a GMC v8 TLB
    /// invalidation over `bus` if any page-table mutations are pending.
    pub fn flush_tlb(&mut self, bus: &mut impl MmioBus) -> DriverResult<Option<TlbFlushReceipt>> {
        let Some(dirty) = self.dirty_tlb else {
            return Ok(None);
        };
        program_vmid_page_table_base(bus, self.vmid, self.pd_phys_base)?;
        let hw_response = trigger_vm_tlb_invalidate(bus, 1u16 << self.vmid)?;
        self.flushed_epoch = dirty.pending_epoch;
        self.dirty_tlb = None;
        Ok(Some(TlbFlushReceipt {
            vmid: self.vmid,
            flushed_epoch: self.flushed_epoch,
            start_va: dirty.start_va,
            end_va: dirty.end_va,
            invalidated_pages: dirty.dirty_pages,
            hw_response,
        }))
    }

    /// Clears all VRAM-resident PDEs and PTEs after a GPU reset reporting `VRAM_LOST`,
    /// advancing the epoch so callers must re-populate and flush page tables.
    pub fn clear_all_on_vram_lost(&mut self) {
        self.slots = [PageTableSlot::EMPTY; MAX_PT_BLOCKS];
        self.ptes = [[0u64; GMC8_PT_ENTRIES_PER_BLOCK]; MAX_PT_BLOCKS];
        self.total_mapped_pages = 0;
        self.current_epoch = self.current_epoch.saturating_add(1);
        self.dirty_tlb = Some(TlbDirtyRange {
            vmid: self.vmid,
            start_va: GpuVa::new(GPU_PAGE_SIZE),
            end_va: GpuVa::new(1u64 << POLARIS_MAX_VA_BITS),
            dirty_pages: 0,
            pending_epoch: self.current_epoch,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mmio::{
        MM_VM_INVALIDATE_REQUEST, MM_VM_INVALIDATE_RESPONSE, MockMmioBus, RegOffset,
    };

    #[test]
    fn pde_encode_decode_roundtrip_and_bounds() {
        let pt_phys = PhysAddr::new(0x0000_0001_0020_0000);
        let raw = encode_pde(pt_phys, true, 9).expect("valid pde");
        assert_eq!(raw & 0x3E, 0); // bits 5:1 must be 0 per gmc_v8_0.c:664
        let (d_phys, valid, bfs) = decode_pde(raw);
        assert_eq!(d_phys, pt_phys);
        assert!(valid);
        assert_eq!(bfs, 9);

        assert_eq!(
            encode_pde(PhysAddr::new(0x123), true, 0),
            Err(DriverError::InvalidAlignment)
        );
        assert_eq!(
            encode_pde(PhysAddr::new(1u64 << 40), true, 0),
            Err(DriverError::OutOfBounds)
        );
    }

    #[test]
    fn maps_across_2mib_pde_boundary_translates_and_flushes_tlb() {
        let mut vm = Gmc8GpuVm::<4>::new(
            2,
            PhysAddr::new(0x0000_0000_1000_0000),
            PhysAddr::new(0x0000_0000_2000_0000),
        )
        .expect("create gpuvm");

        // Map 16 KiB straddling the 2 MiB PDE boundary: [2MiB - 8KiB, 2MiB + 8KiB)
        let start_va = GpuVa::new(GMC8_PT_BLOCK_SPAN_BYTES - 2 * GPU_PAGE_SIZE);
        let phys = PhysAddr::new(0x0000_0000_8000_0000);
        let flags = PteFlags::VALID
            .with(PteFlags::READABLE)
            .with(PteFlags::WRITEABLE);

        let summary = vm
            .map_range(start_va, phys, 4 * GPU_PAGE_SIZE, flags, 0)
            .expect("map across boundary");
        assert_eq!(summary.pages_mapped, 4);
        assert_eq!(summary.pt_blocks_allocated, 2); // PDE 0 and PDE 1
        assert_eq!(vm.active_pt_blocks(), 2);
        assert_eq!(vm.total_mapped_pages(), 4);
        assert!(vm.needs_tlb_flush());

        // Translate inside PDE 0 (PTE 510, byte offset 0x123)
        let tr0 = vm
            .translate(GpuVa::new(start_va.raw() + 0x123))
            .expect("translate pde0");
        assert_eq!(tr0.pde_index, 0);
        assert_eq!(tr0.pte_index, 510);
        assert_eq!(tr0.phys_addr, PhysAddr::new(phys.raw() + 0x123));

        // Translate inside PDE 1 (PTE 1, byte offset 0x456)
        let tr1 = vm
            .translate(GpuVa::new(GMC8_PT_BLOCK_SPAN_BYTES + GPU_PAGE_SIZE + 0x456))
            .expect("translate pde1");
        assert_eq!(tr1.pde_index, 1);
        assert_eq!(tr1.pte_index, 1);
        assert_eq!(
            tr1.phys_addr,
            PhysAddr::new(phys.raw() + 3 * GPU_PAGE_SIZE + 0x456)
        );

        // Permission enforcement: write allowed, exec denied
        assert!(
            vm.check_access(start_va, 4 * GPU_PAGE_SIZE, true, true, false)
                .is_ok()
        );
        assert_eq!(
            vm.check_access(start_va, GPU_PAGE_SIZE, true, false, true),
            Err(DriverError::PermissionDenied)
        );

        // Overlap must fail atomically with zero side effects
        assert_eq!(
            vm.map_range(
                GpuVa::new(GMC8_PT_BLOCK_SPAN_BYTES),
                PhysAddr::new(0x0000_0000_9000_0000),
                GPU_PAGE_SIZE,
                flags,
                0
            ),
            Err(DriverError::InvalidArgument)
        );
        assert_eq!(vm.total_mapped_pages(), 4);

        // Flush dirty TLB via MockMmioBus
        let mut bus = MockMmioBus::<16, 16>::new();
        bus.seed(MM_VM_INVALIDATE_RESPONSE, 1u32 << 2)
            .expect("seed resp");
        let receipt = vm
            .flush_tlb(&mut bus)
            .expect("flush")
            .expect("dirty receipt");
        assert_eq!(receipt.vmid, 2);
        assert_eq!(receipt.flushed_epoch, summary.dirty_epoch);
        assert_eq!(receipt.invalidated_pages, 4);
        assert_eq!(receipt.hw_response, 1u32 << 2);
        assert!(!vm.needs_tlb_flush());
        assert_eq!(bus.peek(RegOffset::new(0x0551)), 0x0001_0000); // PD base >> 12 for VMID 2
        assert_eq!(bus.peek(MM_VM_INVALIDATE_REQUEST), 1u32 << 2);

        // Unmap reclaims both PT blocks and marks dirty again
        let unmapped = vm.unmap_range(start_va, 4 * GPU_PAGE_SIZE).expect("unmap");
        assert_eq!(unmapped, 4);
        assert_eq!(vm.active_pt_blocks(), 0);
        assert_eq!(vm.total_mapped_pages(), 0);
        assert!(vm.needs_tlb_flush());
        assert_eq!(vm.translate(start_va), Err(DriverError::OutOfBounds));
    }

    #[test]
    fn rejects_unaligned_and_out_of_capacity_without_partial_mutation() {
        let mut vm = Gmc8GpuVm::<1>::new(
            1,
            PhysAddr::new(0x0000_0000_1000_0000),
            PhysAddr::new(0x0000_0000_2000_0000),
        )
        .expect("vm");
        let flags = PteFlags::VALID.with(PteFlags::READABLE);

        // Unaligned VA
        assert_eq!(
            vm.map_range(GpuVa::new(0x1004), PhysAddr::new(0x1000), 4096, flags, 0),
            Err(DriverError::InvalidAlignment)
        );
        // Needs 2 PT blocks when capacity is 1 -> must fail with zero pages mapped!
        let straddle = GpuVa::new(GMC8_PT_BLOCK_SPAN_BYTES - GPU_PAGE_SIZE);
        assert_eq!(
            vm.map_range(
                straddle,
                PhysAddr::new(0x10000),
                2 * GPU_PAGE_SIZE,
                flags,
                0
            ),
            Err(DriverError::OutOfMemory)
        );
        assert_eq!(vm.active_pt_blocks(), 0);
        assert_eq!(vm.total_mapped_pages(), 0);
    }
}
