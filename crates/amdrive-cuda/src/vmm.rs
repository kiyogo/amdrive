//! CUDA Virtual Memory Management (VMM) state, VA reservation allocator,
//! sparse physical mapping segments, and access permission enforcement.

use crate::abi::*;
use crate::vulkan_dev_backend::{
    BufferMemoryKind, VkBufferView, VmmDeviceMemory, VulkanSparseBuffer,
};
use amdrive_core::ContextId;
use std::collections::BTreeMap;
use std::ffi::c_int;

/// Hardware/CUDA-compatible VMM allocation & mapping granularity (2 MiB).
/// Multiple of Polaris RADV sparse buffer alignment (4 KiB).
pub(crate) const VMM_GRANULARITY: u64 = 2 * 1024 * 1024;

/// Dedicated VMM virtual address aperture (`1 TiB..16 TiB`), disjoint from both RADV's
/// low-address Vulkan `bufferDeviceAddress` space (`~0x0001_0000_0000`) and
/// `GpuMemoryManager` (`0x1000_0000_0000`, `16 TiB..`).
pub(crate) const VMM_APERTURE_BASE: u64 = 0x0100_0000_0000;
pub(crate) const VMM_APERTURE_SIZE: u64 = 0x0F00_0000_0000; // 15 TiB

#[derive(Clone, Copy, Debug)]
pub(crate) struct StoredAllocProp {
    pub(crate) alloc_type: c_int,
    pub(crate) requested_handle_types: c_int,
    pub(crate) location: CUmemLocation,
    pub(crate) alloc_flags: CUmemAllocationPropAllocFlags,
}

impl StoredAllocProp {
    pub(crate) fn to_c_prop(self) -> CUmemAllocationProp {
        CUmemAllocationProp {
            type_: self.alloc_type,
            requestedHandleTypes: self.requested_handle_types,
            location: self.location,
            win32HandleMetaData: std::ptr::null_mut(),
            allocFlags: self.alloc_flags,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VmmHandleState {
    pub(crate) owner: ContextId,
    pub(crate) device_ordinal: usize,
    pub(crate) size: u64,
    pub(crate) prop: StoredAllocProp,
    pub(crate) vk_mem: VmmDeviceMemory,
    pub(crate) user_refcount: u32,
    pub(crate) active_mappings: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmmMappingSegment {
    pub(crate) start: u64,
    pub(crate) size: u64,
    pub(crate) handle: CUmemGenericAllocationHandle,
    pub(crate) handle_offset: u64,
    pub(crate) access_prot: c_int,
}

impl VmmMappingSegment {
    #[inline]
    pub(crate) fn end(&self) -> u64 {
        self.start + self.size
    }
}

#[derive(Debug)]
pub(crate) struct VmmReservation {
    pub(crate) va: u64,
    pub(crate) size: u64,
    pub(crate) sparse_buf: VulkanSparseBuffer,
    /// Sorted, non-overlapping mapped segments inside `[va, va + size)`.
    pub(crate) segments: Vec<VmmMappingSegment>,
}

impl VmmReservation {
    #[inline]
    pub(crate) fn end(&self) -> u64 {
        self.va + self.size
    }

    /// Returns true if `[start, start + len)` is completely covered by mapped segments.
    pub(crate) fn is_fully_mapped(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if start < self.va || end > self.end() {
            return false;
        }
        let mut cursor = start;
        for seg in &self.segments {
            if seg.end() <= cursor {
                continue;
            }
            if seg.start > cursor {
                return false;
            }
            cursor = seg.end();
            if cursor >= end {
                return true;
            }
        }
        false
    }

    /// Returns true if any segment overlaps `[start, start + len)`.
    pub(crate) fn overlaps_any_mapping(&self, start: u64, len: u64) -> bool {
        let Some(end) = start.checked_add(len) else {
            return true;
        };
        self.segments
            .iter()
            .any(|seg| seg.start < end && start < seg.end())
    }

    /// Checks that `[start, start + len)` is fully mapped and grants the requested access.
    pub(crate) fn check_access(&self, start: u64, len: u64, need_write: bool) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if start < self.va || end > self.end() {
            return false;
        }
        let mut cursor = start;
        for seg in &self.segments {
            if seg.end() <= cursor {
                continue;
            }
            if seg.start > cursor {
                return false;
            }
            let ok = if need_write {
                seg.access_prot == CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            } else {
                seg.access_prot == CU_MEM_ACCESS_FLAGS_PROT_READ
                    || seg.access_prot == CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            };
            if !ok {
                return false;
            }
            cursor = seg.end();
            if cursor >= end {
                return true;
            }
        }
        false
    }

    /// Returns the segment covering `addr` (`start <= addr < end`).
    pub(crate) fn segment_at(&self, addr: u64) -> Option<&VmmMappingSegment> {
        self.segments
            .iter()
            .find(|seg| addr >= seg.start && addr < seg.end())
    }

    /// Splits/updates access permissions across `[start, start + len)` and returns
    /// per-handle mapping count deltas `(handle, delta)` so `active_mappings` stays exact.
    pub(crate) fn set_access(
        &mut self,
        start: u64,
        len: u64,
        new_prot: c_int,
    ) -> Vec<(CUmemGenericAllocationHandle, i32)> {
        let end = start + len;
        let mut updated = Vec::with_capacity(self.segments.len() + 2);
        let mut deltas = Vec::new();

        for seg in self.segments.drain(..) {
            if seg.end() <= start || seg.start >= end {
                updated.push(seg);
                continue;
            }
            let mut pieces = 0i32;
            if seg.start < start {
                updated.push(VmmMappingSegment {
                    start: seg.start,
                    size: start - seg.start,
                    handle: seg.handle,
                    handle_offset: seg.handle_offset,
                    access_prot: seg.access_prot,
                });
                pieces += 1;
            }
            let mid_start = seg.start.max(start);
            let mid_end = seg.end().min(end);
            updated.push(VmmMappingSegment {
                start: mid_start,
                size: mid_end - mid_start,
                handle: seg.handle,
                handle_offset: seg.handle_offset + (mid_start - seg.start),
                access_prot: new_prot,
            });
            pieces += 1;
            if seg.end() > end {
                updated.push(VmmMappingSegment {
                    start: end,
                    size: seg.end() - end,
                    handle: seg.handle,
                    handle_offset: seg.handle_offset + (end - seg.start),
                    access_prot: seg.access_prot,
                });
                pieces += 1;
            }
            if pieces > 1 {
                deltas.push((seg.handle, pieces - 1));
            }
        }

        self.segments = updated;
        deltas
    }

    /// Removes `[start, start + len)` from mapped segments and returns per-handle
    /// `active_mappings` deltas `(handle, delta)`.
    pub(crate) fn unmap_range(
        &mut self,
        start: u64,
        len: u64,
    ) -> Vec<(CUmemGenericAllocationHandle, i32)> {
        let end = start + len;
        let mut remaining = Vec::with_capacity(self.segments.len() + 1);
        let mut deltas = Vec::new();

        for seg in self.segments.drain(..) {
            if seg.end() <= start || seg.start >= end {
                remaining.push(seg);
                continue;
            }
            let mut kept = 0i32;
            if seg.start < start {
                remaining.push(VmmMappingSegment {
                    start: seg.start,
                    size: start - seg.start,
                    handle: seg.handle,
                    handle_offset: seg.handle_offset,
                    access_prot: seg.access_prot,
                });
                kept += 1;
            }
            if seg.end() > end {
                remaining.push(VmmMappingSegment {
                    start: end,
                    size: seg.end() - end,
                    handle: seg.handle,
                    handle_offset: seg.handle_offset + (end - seg.start),
                    access_prot: seg.access_prot,
                });
                kept += 1;
            }
            deltas.push((seg.handle, kept - 1));
        }

        self.segments = remaining;
        deltas
    }
}

#[derive(Clone, Copy, Debug)]
struct FreeSpan {
    start: u64,
    len: u64,
}

#[derive(Debug)]
pub(crate) struct ContextVmmState {
    free_spans: Vec<FreeSpan>,
    pub(crate) reservations: BTreeMap<u64, VmmReservation>,
}

impl ContextVmmState {
    pub(crate) fn new() -> Self {
        Self {
            free_spans: vec![FreeSpan {
                start: VMM_APERTURE_BASE,
                len: VMM_APERTURE_SIZE,
            }],
            reservations: BTreeMap::new(),
        }
    }

    pub(crate) fn reserve_va(
        &mut self,
        size: u64,
        eff_align: u64,
        hint: u64,
    ) -> Result<u64, CUresult> {
        if hint != 0 {
            if !hint.is_multiple_of(eff_align) {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
            if let Some(hint_end) = hint.checked_add(size)
                && let Some(idx) = self
                    .free_spans
                    .iter()
                    .position(|s| hint >= s.start && hint_end <= s.start + s.len)
            {
                return Ok(self.consume_span(idx, hint, size));
            }
        }

        let mut found: Option<(usize, u64)> = None;
        for (idx, span) in self.free_spans.iter().enumerate() {
            let rem = span.start % eff_align;
            let aligned = if rem == 0 {
                span.start
            } else {
                span.start.saturating_add(eff_align - rem)
            };
            let span_end = span.start + span.len;
            if aligned < span_end && span_end - aligned >= size {
                found = Some((idx, aligned));
                break;
            }
        }
        let Some((idx, base)) = found else {
            return Err(CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        };
        Ok(self.consume_span(idx, base, size))
    }

    fn consume_span(&mut self, idx: usize, start: u64, size: u64) -> u64 {
        let span = self.free_spans.remove(idx);
        let span_end = span.start + span.len;
        let alloc_end = start + size;
        let mut insert_at = idx;
        if start > span.start {
            self.free_spans.insert(
                insert_at,
                FreeSpan {
                    start: span.start,
                    len: start - span.start,
                },
            );
            insert_at += 1;
        }
        if alloc_end < span_end {
            self.free_spans.insert(
                insert_at,
                FreeSpan {
                    start: alloc_end,
                    len: span_end - alloc_end,
                },
            );
        }
        start
    }

    pub(crate) fn release_va(&mut self, start: u64, len: u64) {
        let pos = self.free_spans.partition_point(|s| s.start < start);
        self.free_spans.insert(pos, FreeSpan { start, len });
        if pos + 1 < self.free_spans.len() {
            let cur = self.free_spans[pos];
            let next = self.free_spans[pos + 1];
            if cur.start + cur.len == next.start {
                self.free_spans[pos].len += next.len;
                self.free_spans.remove(pos + 1);
            }
        }
        if pos > 0 {
            let prev = self.free_spans[pos - 1];
            let cur = self.free_spans[pos];
            if prev.start + prev.len == cur.start {
                self.free_spans[pos - 1].len += cur.len;
                self.free_spans.remove(pos);
            }
        }
    }

    pub(crate) fn find_reservation_containing(
        &self,
        addr: u64,
        len: u64,
    ) -> Option<&VmmReservation> {
        let end = addr.checked_add(len)?;
        let (_, res) = self.reservations.range(..=addr).next_back()?;
        if addr >= res.va && end <= res.end() {
            Some(res)
        } else {
            None
        }
    }

    pub(crate) fn find_reservation_containing_mut(
        &mut self,
        addr: u64,
        len: u64,
    ) -> Option<&mut VmmReservation> {
        let end = addr.checked_add(len)?;
        let (&base, res) = self.reservations.range_mut(..=addr).next_back()?;
        if addr >= base && end <= base + res.size {
            Some(res)
        } else {
            None
        }
    }

    pub(crate) fn resolve_transfer_range(
        &self,
        dptr: u64,
        len: u64,
        need_write: bool,
    ) -> Result<(VkBufferView, u64), CUresult> {
        let res = self
            .find_reservation_containing(dptr, len)
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if !res.check_access(dptr, len, need_write) {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        Ok((res.sparse_buf.as_view(), dptr - res.va))
    }

    pub(crate) fn resolve_kernel_ptr(&self, raw_u64: u64) -> Result<u64, CUresult> {
        let (_, res) = self
            .reservations
            .range(..=raw_u64)
            .next_back()
            .ok_or(CUresult::CUDA_ERROR_INVALID_VALUE)?;
        if raw_u64 > res.end() {
            return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
        }
        if raw_u64 < res.end() {
            let Some(seg) = res.segment_at(raw_u64) else {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            };
            if seg.access_prot == CU_MEM_ACCESS_FLAGS_PROT_NONE {
                return Err(CUresult::CUDA_ERROR_INVALID_VALUE);
            }
        }
        Ok(res
            .sparse_buf
            .device_address
            .saturating_add(raw_u64 - res.va))
    }
}

#[inline]
pub(crate) fn is_vmm_aperture_addr(addr: u64) -> bool {
    (VMM_APERTURE_BASE..VMM_APERTURE_BASE + VMM_APERTURE_SIZE).contains(&addr)
}

pub(crate) fn count_vmm_mem_kind(kind: BufferMemoryKind, pure: &mut u64, bar2: &mut u64) {
    match kind {
        BufferMemoryKind::DeviceLocalPure => *pure += 1,
        BufferMemoryKind::DeviceLocalHostVisible => *bar2 += 1,
        _ => {}
    }
}
