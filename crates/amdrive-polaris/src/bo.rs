//! Fixed-capacity `#![no_std]` Kernel Resource Ownership & GPU Buffer Object (BO) Table.
//!
//! Models Linux AMDGPU GEM/TTM buffer object ownership, placement domains, GPUVM
//! mapping association, refcounting, and fence residency tracking without heap allocation.
//!
//! Upstream references (`torvalds/linux@693c2e04e3f1d4c59af236e1211b7b8cb165a790`):
//! - `include/uapi/drm/amdgpu_drm.h`:
//!   - `AMDGPU_GEM_DOMAIN_GTT = 0x2`
//!   - `AMDGPU_GEM_DOMAIN_VRAM = 0x4`
//!   - `AMDGPU_GEM_DOMAIN_DOORBELL = 0x40`
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_gem.c`: `amdgpu_gem_create_ioctl`, `amdgpu_gem_va_ioctl`
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_bo_list.c`: BO validation & fence residency protection
//! - `drivers/gpu/drm/amd/amdgpu/amdgpu_object.c`: VRAM-lost invalidation and deterministic teardown

use amdrive_core::{BufferHandle, DriverError, DriverResult, GpuVa, PhysAddr};

use crate::fence::is_seq_signaled;
use crate::gpuvm::Gmc8GpuVm;
use crate::ring::PolarisRingKind;
use crate::vm::{GPU_PAGE_SIZE, POLARIS_MAX_VA_BITS, PteFlags};

/// Maximum concurrent in-flight hardware fences that may pin a single BO simultaneously.
pub const MAX_BO_FENCE_PINS: usize = 4;

/// Hardware placement domain for a Polaris 10 Buffer Object (`amdgpu_drm.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BoPlacement {
    /// Dedicated GPU GDDR5 Video RAM (`AMDGPU_GEM_DOMAIN_VRAM = 0x4`).
    Vram = 0x04,
    /// Host system memory mapped through the Graphics Translation Table (`AMDGPU_GEM_DOMAIN_GTT = 0x2`).
    Gtt = 0x02,
    /// PCIe Doorbell BAR MMIO aperture (`AMDGPU_GEM_DOMAIN_DOORBELL = 0x40`).
    Doorbell = 0x40,
}

impl BoPlacement {
    /// Returns the raw `AMDGPU_GEM_DOMAIN_*` bitmask value.
    #[inline]
    pub const fn domain_mask(self) -> u32 {
        self as u32
    }

    /// Returns `true` if contents in this placement are lost when a GPU reset reports `VRAM_LOST`.
    #[inline]
    pub const fn is_lost_on_vram_reset(self) -> bool {
        matches!(self, Self::Vram)
    }
}

/// Active GPUVM mapping record linking a BO to `Gmc8GpuVm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoVaMapping {
    pub va: GpuVa,
    pub flags: PteFlags,
    pub mapped_epoch: u64,
}

/// Hardware fence residency pin preventing premature BO unmap or destruction while in use by GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoFencePin {
    pub ring: PolarisRingKind,
    pub fence_seq: u32,
}

/// Single managed Buffer Object entry inside [`BoTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoEntry {
    pub handle: BufferHandle,
    pub owner_context_id: u32,
    pub placement: BoPlacement,
    pub phys_addr: PhysAddr,
    pub size_bytes: u64,
    pub refcount: u32,
    pub va_mapping: Option<BoVaMapping>,
    pub active_fences: [Option<BoFencePin>; MAX_BO_FENCE_PINS],
    pub vram_lost: bool,
}

impl BoEntry {
    /// Returns `true` iff any in-flight GPU hardware fence still references this BO.
    pub fn has_active_fences(&self) -> bool {
        self.active_fences.iter().any(Option::is_some)
    }

    /// Returns the number of active fence pins currently holding this BO resident.
    pub fn active_fence_count(&self) -> usize {
        self.active_fences.iter().filter(|f| f.is_some()).count()
    }
}

/// Summary of a context or `VRAM_LOST` BO table sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoTeardownSummary {
    pub bos_freed: usize,
    pub mappings_unmapped: usize,
    pub vram_bos_invalidated: usize,
}

/// Fixed-capacity `#![no_std]` Polaris 10 Buffer Object ownership, refcount, VA mapping,
/// and fence-residency table.
#[derive(Debug)]
pub struct BoTable<const MAX_BOS: usize> {
    slots: [Option<BoEntry>; MAX_BOS],
    next_handle_id: u64,
}

impl<const MAX_BOS: usize> BoTable<MAX_BOS> {
    /// Creates an empty fixed-capacity BO table.
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_BOS],
            next_handle_id: 1,
        }
    }

    /// Number of currently live Buffer Objects in the table.
    pub fn live_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Looks up a BO entry by opaque handle.
    pub fn get(&self, handle: BufferHandle) -> Option<&BoEntry> {
        self.slots.iter().flatten().find(|bo| bo.handle == handle)
    }

    fn find_slot_index(&self, handle: BufferHandle) -> Option<usize> {
        self.slots
            .iter()
            .position(|slot| matches!(slot, Some(bo) if bo.handle == handle))
    }

    /// Allocates and registers a new Buffer Object owned by `owner_context_id`.
    ///
    /// Enforces:
    /// - non-zero `owner_context_id`
    /// - non-zero 4 KiB-aligned `size_bytes`
    /// - 4 KiB-aligned 40-bit physical range `[phys_addr, phys_addr + size_bytes)`
    pub fn create_bo(
        &mut self,
        owner_context_id: u32,
        placement: BoPlacement,
        phys_addr: PhysAddr,
        size_bytes: u64,
    ) -> DriverResult<BufferHandle> {
        if owner_context_id == 0 {
            return Err(DriverError::InvalidContext);
        }
        if size_bytes == 0 || (size_bytes & (GPU_PAGE_SIZE - 1)) != 0 {
            return Err(DriverError::InvalidAlignment);
        }
        if !phys_addr.is_aligned(GPU_PAGE_SIZE) {
            return Err(DriverError::InvalidAlignment);
        }
        let phys_end = phys_addr
            .checked_add(size_bytes)
            .ok_or(DriverError::AddressOverflow)?;
        if phys_end.raw() > (1u64 << POLARIS_MAX_VA_BITS) {
            return Err(DriverError::OutOfBounds);
        }

        let free_idx = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or(DriverError::OutOfMemory)?;

        let handle = BufferHandle::new(self.next_handle_id)?;
        self.next_handle_id = self
            .next_handle_id
            .checked_add(1)
            .ok_or(DriverError::AddressOverflow)?;

        self.slots[free_idx] = Some(BoEntry {
            handle,
            owner_context_id,
            placement,
            phys_addr,
            size_bytes,
            refcount: 1,
            va_mapping: None,
            active_fences: [None; MAX_BO_FENCE_PINS],
            vram_lost: false,
        });
        Ok(handle)
    }

    /// Increments the reference count of `handle` after enforcing context ownership.
    pub fn retain_bo(&mut self, handle: BufferHandle, caller_context_id: u32) -> DriverResult<u32> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let bo = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
        if bo.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        bo.refcount = bo
            .refcount
            .checked_add(1)
            .ok_or(DriverError::AddressOverflow)?;
        Ok(bo.refcount)
    }

    /// Maps `handle` into `gpuvm` at `va` with verified `flags`, automatically enforcing
    /// `SYSTEM | SNOOPED` attributes for `BoPlacement::Gtt` and preventing double-mapping.
    pub fn map_bo<const MAX_PT_BLOCKS: usize>(
        &mut self,
        handle: BufferHandle,
        caller_context_id: u32,
        va: GpuVa,
        mut flags: PteFlags,
        gpuvm: &mut Gmc8GpuVm<MAX_PT_BLOCKS>,
    ) -> DriverResult<BoVaMapping> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let bo = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
        if bo.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        if bo.vram_lost {
            return Err(DriverError::DeviceLost);
        }
        if bo.va_mapping.is_some() {
            return Err(DriverError::InvalidArgument);
        }

        if bo.placement == BoPlacement::Gtt {
            flags = flags.with(PteFlags::SYSTEM).with(PteFlags::SNOOPED);
        }
        flags = flags.with(PteFlags::VALID);

        let summary = gpuvm.map_range(va, bo.phys_addr, bo.size_bytes, flags, 0)?;
        let mapping = BoVaMapping {
            va,
            flags,
            mapped_epoch: summary.dirty_epoch,
        };
        bo.va_mapping = Some(mapping);
        Ok(mapping)
    }

    /// Unmaps `handle` from `gpuvm`.
    ///
    /// Refuses unmap with `DriverError::PermissionDenied` if any in-flight hardware fence
    /// currently pins this BO resident!
    pub fn unmap_bo<const MAX_PT_BLOCKS: usize>(
        &mut self,
        handle: BufferHandle,
        caller_context_id: u32,
        gpuvm: &mut Gmc8GpuVm<MAX_PT_BLOCKS>,
    ) -> DriverResult<()> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let bo = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
        if bo.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        if bo.has_active_fences() {
            return Err(DriverError::PermissionDenied);
        }
        let mapping = bo.va_mapping.ok_or(DriverError::InvalidArgument)?;
        let _ = gpuvm.unmap_range(mapping.va, bo.size_bytes)?;
        bo.va_mapping = None;
        Ok(())
    }

    /// Pins `handle` to an in-flight hardware fence `(ring, fence_seq)` so neither unmap
    /// nor free may reclaim the backing pages until hardware signals completion.
    pub fn pin_to_fence(
        &mut self,
        handle: BufferHandle,
        caller_context_id: u32,
        ring: PolarisRingKind,
        fence_seq: u32,
    ) -> DriverResult<()> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let bo = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
        if bo.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        if bo.vram_lost {
            return Err(DriverError::DeviceLost);
        }

        // Update existing pin on the same ring if newer, otherwise allocate a pin slot.
        for pin in bo.active_fences.iter_mut().flatten() {
            if pin.ring == ring {
                if is_seq_signaled(fence_seq, pin.fence_seq) {
                    pin.fence_seq = fence_seq;
                }
                return Ok(());
            }
        }
        let empty = bo
            .active_fences
            .iter_mut()
            .find(|p| p.is_none())
            .ok_or(DriverError::OutOfMemory)?;
        *empty = Some(BoFencePin { ring, fence_seq });
        Ok(())
    }

    /// Retires all BO fence pins on `ring` whose sequence number has been reached by
    /// `signaled_hw_seq` (using signed 32-bit wrap-safe comparison).
    ///
    /// Returns the total number of fence pins released across all BOs.
    pub fn retire_fences(&mut self, ring: PolarisRingKind, signaled_hw_seq: u32) -> usize {
        let mut released = 0usize;
        for bo in self.slots.iter_mut().flatten() {
            for pin_slot in &mut bo.active_fences {
                if let Some(pin) = pin_slot
                    && pin.ring == ring
                    && is_seq_signaled(signaled_hw_seq, pin.fence_seq)
                {
                    *pin_slot = None;
                    released += 1;
                }
            }
        }
        released
    }

    /// Clears all in-flight fence pins after a GPU hardware reset cancels queued work.
    pub fn cancel_all_fences_on_reset(&mut self) -> usize {
        let mut cleared = 0usize;
        for bo in self.slots.iter_mut().flatten() {
            for pin_slot in &mut bo.active_fences {
                if pin_slot.take().is_some() {
                    cleared += 1;
                }
            }
        }
        cleared
    }

    /// Releases one reference to `handle`.
    ///
    /// When the final reference (`refcount == 1`) is dropped:
    /// - **Refuses premature free** (`Err(DriverError::PermissionDenied)`) if the BO is still
    ///   pinned by any in-flight hardware fence!
    /// - Automatically unmaps any remaining GPUVM mapping before removing the BO entry.
    ///
    /// Returns `Ok(remaining_refcount)` (`0` when freed).
    pub fn release_bo<const MAX_PT_BLOCKS: usize>(
        &mut self,
        handle: BufferHandle,
        caller_context_id: u32,
        gpuvm: &mut Gmc8GpuVm<MAX_PT_BLOCKS>,
    ) -> DriverResult<u32> {
        let idx = self
            .find_slot_index(handle)
            .ok_or(DriverError::InvalidHandle)?;
        let bo = self.slots[idx].as_ref().ok_or(DriverError::InvalidHandle)?;
        if bo.owner_context_id != caller_context_id {
            return Err(DriverError::PermissionDenied);
        }
        if bo.refcount > 1 {
            let bo_mut = self.slots[idx].as_mut().ok_or(DriverError::InvalidHandle)?;
            bo_mut.refcount -= 1;
            return Ok(bo_mut.refcount);
        }
        // Final release: refuse premature free while GPU hardware fences still reference this BO!
        if bo.has_active_fences() {
            return Err(DriverError::PermissionDenied);
        }
        if let Some(mapping) = bo.va_mapping {
            let _ = gpuvm.unmap_range(mapping.va, bo.size_bytes)?;
        }
        self.slots[idx] = None;
        Ok(0)
    }

    /// Applies `VRAM_LOST` invalidation across all tracked BOs after a full GPU reset:
    /// - Clears all in-flight fence pins (hardware engines were reset).
    /// - Clears all cached `va_mapping` records (matching `Gmc8GpuVm::clear_all_on_vram_lost`).
    /// - Flags every `BoPlacement::Vram` BO as `vram_lost = true` so subsequent binds/maps fail
    ///   with `DriverError::DeviceLost` until recreated, while `Gtt` and `Doorbell` BOs survive.
    pub fn handle_vram_lost(&mut self) -> BoTeardownSummary {
        let mut mappings_cleared = 0usize;
        let mut vram_bos_invalidated = 0usize;
        for bo in self.slots.iter_mut().flatten() {
            bo.active_fences.fill(None);
            if bo.va_mapping.take().is_some() {
                mappings_cleared += 1;
            }
            if bo.placement.is_lost_on_vram_reset() {
                bo.vram_lost = true;
                vram_bos_invalidated += 1;
            }
        }
        BoTeardownSummary {
            bos_freed: 0,
            mappings_unmapped: mappings_cleared,
            vram_bos_invalidated,
        }
    }

    /// Deterministically tears down every BO owned by `context_id`.
    ///
    /// - When `force_on_reset == false` (normal context close): fails atomically with
    ///   `DriverError::PermissionDenied` if ANY BO owned by `context_id` still has active fences.
    /// - When `force_on_reset == true` (guilty context ban after reset or full device shutdown):
    ///   clears fence pins, unmaps any live GPUVM mappings, and reclaims all BO slots for `context_id`.
    pub fn teardown_context<const MAX_PT_BLOCKS: usize>(
        &mut self,
        context_id: u32,
        gpuvm: &mut Gmc8GpuVm<MAX_PT_BLOCKS>,
        force_on_reset: bool,
    ) -> DriverResult<BoTeardownSummary> {
        if context_id == 0 {
            return Err(DriverError::InvalidContext);
        }
        if !force_on_reset {
            for bo in self.slots.iter().flatten() {
                if bo.owner_context_id == context_id && bo.has_active_fences() {
                    return Err(DriverError::PermissionDenied);
                }
            }
        }

        let mut bos_freed = 0usize;
        let mut mappings_unmapped = 0usize;
        let mut vram_bos_invalidated = 0usize;
        for slot in &mut self.slots {
            if let Some(bo) = *slot
                && bo.owner_context_id == context_id
            {
                if let Some(mapping) = bo.va_mapping {
                    // Best-effort unmap when forced (GPUVM may already have been wiped by VRAM_LOST).
                    if gpuvm.unmap_range(mapping.va, bo.size_bytes).is_ok() {
                        mappings_unmapped += 1;
                    }
                }
                if bo.vram_lost {
                    vram_bos_invalidated += 1;
                }
                *slot = None;
                bos_freed += 1;
            }
        }
        Ok(BoTeardownSummary {
            bos_freed,
            mappings_unmapped,
            vram_bos_invalidated,
        })
    }

    /// Tears down all remaining BOs across all contexts during device shutdown.
    pub fn teardown_all<const MAX_PT_BLOCKS: usize>(
        &mut self,
        gpuvm: &mut Gmc8GpuVm<MAX_PT_BLOCKS>,
    ) -> BoTeardownSummary {
        let mut bos_freed = 0usize;
        let mut mappings_unmapped = 0usize;
        let mut vram_bos_invalidated = 0usize;
        for slot in &mut self.slots {
            if let Some(bo) = slot.take() {
                if let Some(mapping) = bo.va_mapping
                    && gpuvm.unmap_range(mapping.va, bo.size_bytes).is_ok()
                {
                    mappings_unmapped += 1;
                }
                if bo.vram_lost {
                    vram_bos_invalidated += 1;
                }
                bos_freed += 1;
            }
        }
        BoTeardownSummary {
            bos_freed,
            mappings_unmapped,
            vram_bos_invalidated,
        }
    }
}

impl<const MAX_BOS: usize> Default for BoTable<MAX_BOS> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vm() -> Gmc8GpuVm<4> {
        Gmc8GpuVm::<4>::new(
            2,
            PhysAddr::new(0x0000_0000_1000_0000),
            PhysAddr::new(0x0000_0000_2000_0000),
        )
        .expect("create gpuvm")
    }

    #[test]
    fn bo_refcount_ownership_and_fence_residency_block_premature_free() {
        let mut vm = test_vm();
        let mut table = BoTable::<8>::new();
        let ctx1 = 10u32;
        let ctx2 = 20u32;

        let h = table
            .create_bo(
                ctx1,
                BoPlacement::Vram,
                PhysAddr::new(0x0000_0000_4000_0000),
                2 * GPU_PAGE_SIZE,
            )
            .expect("create vram bo");
        assert_eq!(table.live_count(), 1);

        // Cross-context retain/map must be denied
        assert_eq!(table.retain_bo(h, ctx2), Err(DriverError::PermissionDenied));
        assert_eq!(table.retain_bo(h, ctx1), Ok(2));

        let va = GpuVa::new(0x0000_0001_0000_0000);
        let rw = PteFlags::VALID
            .with(PteFlags::READABLE)
            .with(PteFlags::WRITEABLE);
        table
            .map_bo(h, ctx1, va, rw, &mut vm)
            .expect("map bo into gpuvm");
        assert_eq!(vm.total_mapped_pages(), 2);

        // Pin to in-flight SDMA fence seq=5
        table
            .pin_to_fence(h, ctx1, PolarisRingKind::Sdma(0), 5)
            .expect("pin fence");

        // Dropping refcount 2 -> 1 succeeds, but unmap or final free MUST be refused while pinned!
        assert_eq!(table.release_bo(h, ctx1, &mut vm), Ok(1));
        assert_eq!(
            table.unmap_bo(h, ctx1, &mut vm),
            Err(DriverError::PermissionDenied)
        );
        assert_eq!(
            table.release_bo(h, ctx1, &mut vm),
            Err(DriverError::PermissionDenied)
        );
        assert_eq!(table.live_count(), 1);

        // Signaling seq=4 is not enough; seq=5 retires the pin
        assert_eq!(table.retire_fences(PolarisRingKind::Sdma(0), 4), 0);
        assert_eq!(
            table.release_bo(h, ctx1, &mut vm),
            Err(DriverError::PermissionDenied)
        );
        assert_eq!(table.retire_fences(PolarisRingKind::Sdma(0), 5), 1);

        // Now final release succeeds and atomically unmaps from GPUVM!
        assert_eq!(table.release_bo(h, ctx1, &mut vm), Ok(0));
        assert_eq!(table.live_count(), 0);
        assert_eq!(vm.total_mapped_pages(), 0);
    }

    #[test]
    fn gtt_sets_system_snooped_and_vram_lost_invalidates_only_vram_bos() {
        let mut vm = test_vm();
        let mut table = BoTable::<8>::new();

        let h_vram = table
            .create_bo(
                1,
                BoPlacement::Vram,
                PhysAddr::new(0x0000_0000_5000_0000),
                GPU_PAGE_SIZE,
            )
            .expect("vram bo");
        let h_gtt = table
            .create_bo(
                1,
                BoPlacement::Gtt,
                PhysAddr::new(0x0000_0000_6000_0000),
                GPU_PAGE_SIZE,
            )
            .expect("gtt bo");
        let h_db = table
            .create_bo(
                1,
                BoPlacement::Doorbell,
                PhysAddr::new(0x0000_0000_7000_0000),
                GPU_PAGE_SIZE,
            )
            .expect("doorbell bo");

        let rw = PteFlags::VALID
            .with(PteFlags::READABLE)
            .with(PteFlags::WRITEABLE);
        let gtt_map = table
            .map_bo(h_gtt, 1, GpuVa::new(0x0000_0001_0000_0000), rw, &mut vm)
            .expect("map gtt");
        assert!(gtt_map.flags.contains(PteFlags::SYSTEM));
        assert!(gtt_map.flags.contains(PteFlags::SNOOPED));

        table
            .map_bo(h_vram, 1, GpuVa::new(0x0000_0001_0001_0000), rw, &mut vm)
            .expect("map vram");

        // Simulate VRAM_LOST reset
        vm.clear_all_on_vram_lost();
        let summary = table.handle_vram_lost();
        assert_eq!(summary.mappings_unmapped, 2);
        assert_eq!(summary.vram_bos_invalidated, 1);

        // VRAM BO is marked lost and cannot be remapped; GTT & Doorbell survive!
        assert_eq!(
            table.map_bo(h_vram, 1, GpuVa::new(0x0000_0001_0001_0000), rw, &mut vm),
            Err(DriverError::DeviceLost)
        );
        assert!(
            table
                .map_bo(h_gtt, 1, GpuVa::new(0x0000_0001_0000_0000), rw, &mut vm)
                .is_ok()
        );
        assert!(!table.get(h_db).expect("db").vram_lost);

        // Deterministic context teardown reclaims all 3 BOs cleanly
        let td = table
            .teardown_context(1, &mut vm, false)
            .expect("teardown ctx 1");
        assert_eq!(td.bos_freed, 3);
        assert_eq!(td.mappings_unmapped, 1);
        assert_eq!(td.vram_bos_invalidated, 1);
        assert_eq!(table.live_count(), 0);
        assert_eq!(vm.total_mapped_pages(), 0);
    }
}
