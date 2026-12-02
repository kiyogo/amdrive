#![no_std]
#![forbid(unsafe_code)]

//! Context-isolated GPU Virtual Address (VA) and Buffer Object (BO) manager.
//!
//! Enforces:
//! - Strict address domain separation (`GpuVa`, `BufferHandle`, `ContextId`)
//! - Power-of-two alignment (minimum 4 KiB GPU page alignment)
//! - Bounds checking on sub-range resolution (including zero-length operations)
//! - Double-free and invalid-handle detection
//! - Cross-context isolation (contexts cannot inspect, access, or free another
//!   context's allocations)
//! - Out-of-memory enforcement and deterministic free-list coalescing

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;
use amdrive_core::address::align_up;
use amdrive_core::{BufferHandle, ContextId, DriverError, DriverResult, GpuVa, MemoryDomain};

pub const DEFAULT_GPU_PAGE_SIZE: u64 = 4096;

/// Metadata describing an active GPU buffer allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferAllocation {
    pub handle: BufferHandle,
    pub owner: ContextId,
    pub va: GpuVa,
    pub requested_size: u64,
    pub mapped_size: u64,
    pub domain: MemoryDomain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FreeSpan {
    start: u64,
    len: u64,
}

/// Manages a GPU virtual address aperture and tracks live/freed buffer handles
/// with strict per-context isolation.
#[derive(Debug)]
pub struct GpuMemoryManager {
    aperture_base: u64,
    aperture_size: u64,
    capacity_bytes: u64,
    used_bytes: u64,
    page_size: u64,
    next_handle_id: u64,
    free_spans: Vec<FreeSpan>,
    live_by_handle: BTreeMap<BufferHandle, BufferAllocation>,
    va_to_handle: BTreeMap<GpuVa, BufferHandle>,
    freed_handles: BTreeSet<BufferHandle>,
}

impl GpuMemoryManager {
    /// Creates a new memory manager over `[aperture_base, aperture_base + aperture_size)`
    /// with physical backing budget `capacity_bytes` and minimum `page_size`.
    pub fn new(
        aperture_base: GpuVa,
        aperture_size: u64,
        capacity_bytes: u64,
        page_size: u64,
    ) -> DriverResult<Self> {
        if aperture_base.is_null() || !page_size.is_power_of_two() || page_size < 4096 {
            return Err(DriverError::InvalidAlignment);
        }
        if !aperture_base.is_aligned(page_size)
            || aperture_size == 0
            || !aperture_size.is_multiple_of(page_size)
        {
            return Err(DriverError::InvalidAlignment);
        }
        aperture_base
            .checked_add(aperture_size)
            .ok_or(DriverError::AddressOverflow)?;

        let free_spans = alloc::vec![FreeSpan {
            start: aperture_base.raw(),
            len: aperture_size,
        }];

        Ok(Self {
            aperture_base: aperture_base.raw(),
            aperture_size,
            capacity_bytes,
            used_bytes: 0,
            page_size,
            next_handle_id: 1,
            free_spans,
            live_by_handle: BTreeMap::new(),
            va_to_handle: BTreeMap::new(),
            freed_handles: BTreeSet::new(),
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[inline]
    pub fn free_bytes(&self) -> u64 {
        self.capacity_bytes.saturating_sub(self.used_bytes)
    }

    #[inline]
    pub fn live_allocation_count(&self) -> usize {
        self.live_by_handle.len()
    }

    /// Allocates a buffer for `owner` with `requested_size` bytes and at least
    /// `alignment` (rounded up to `self.page_size`). Zero-length allocations are
    /// rejected with `DriverError::InvalidArgument`.
    pub fn allocate(
        &mut self,
        owner: ContextId,
        requested_size: u64,
        alignment: u64,
        domain: MemoryDomain,
    ) -> DriverResult<BufferAllocation> {
        if requested_size == 0 {
            return Err(DriverError::InvalidArgument);
        }
        if !alignment.is_power_of_two() {
            return Err(DriverError::InvalidAlignment);
        }
        let eff_align = alignment.max(self.page_size);
        let mapped_size = align_up(requested_size, self.page_size)?;

        if mapped_size > self.free_bytes() {
            return Err(DriverError::OutOfMemory);
        }

        let (span_idx, alloc_start) = self.find_free_span(mapped_size, eff_align)?;
        let span = self.free_spans[span_idx];
        let span_end = span.start + span.len;
        let alloc_end = alloc_start + mapped_size;

        // Replace consumed span with optional prefix and suffix remainders.
        self.free_spans.remove(span_idx);
        let mut insert_at = span_idx;
        if alloc_start > span.start {
            self.free_spans.insert(
                insert_at,
                FreeSpan {
                    start: span.start,
                    len: alloc_start - span.start,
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

        let handle = BufferHandle::new(self.next_handle_id)?;
        self.next_handle_id = self
            .next_handle_id
            .checked_add(1)
            .ok_or(DriverError::OutOfMemory)?;

        let alloc = BufferAllocation {
            handle,
            owner,
            va: GpuVa::new(alloc_start),
            requested_size,
            mapped_size,
            domain,
        };

        self.used_bytes += mapped_size;
        self.live_by_handle.insert(handle, alloc);
        self.va_to_handle.insert(alloc.va, handle);
        Ok(alloc)
    }

    fn find_free_span(&self, mapped_size: u64, alignment: u64) -> DriverResult<(usize, u64)> {
        for (idx, span) in self.free_spans.iter().enumerate() {
            let aligned = align_up(span.start, alignment)?;
            let span_end = span.start + span.len;
            if aligned < span_end && span_end - aligned >= mapped_size {
                return Ok((idx, aligned));
            }
        }
        Err(DriverError::OutOfMemory)
    }

    /// Frees a buffer owned by `owner`.
    /// Detects double-free (`DoubleFree`), invalid handles (`InvalidHandle`), and
    /// cross-context free attempts (`PermissionDenied`).
    pub fn free(&mut self, owner: ContextId, handle: BufferHandle) -> DriverResult<()> {
        if self.freed_handles.contains(&handle) {
            return Err(DriverError::DoubleFree);
        }
        let alloc = match self.live_by_handle.get(&handle) {
            Some(&a) => a,
            None => return Err(DriverError::InvalidHandle),
        };
        if alloc.owner != owner {
            return Err(DriverError::PermissionDenied);
        }

        self.live_by_handle.remove(&handle);
        self.va_to_handle.remove(&alloc.va);
        self.freed_handles.insert(handle);
        self.used_bytes = self.used_bytes.saturating_sub(alloc.mapped_size);
        self.return_span(FreeSpan {
            start: alloc.va.raw(),
            len: alloc.mapped_size,
        });
        Ok(())
    }

    /// Frees a buffer by its base `GpuVa` (mirrors `cuMemFree(CUdeviceptr)`).
    pub fn free_by_va(&mut self, owner: ContextId, va: GpuVa) -> DriverResult<()> {
        if va.is_null() {
            return Ok(());
        }
        let handle = match self.va_to_handle.get(&va) {
            Some(&h) => h,
            None => return Err(DriverError::InvalidHandle),
        };
        self.free(owner, handle)
    }

    /// Releases every buffer belonging to `owner` (used on context teardown / error cleanup).
    pub fn release_context(&mut self, owner: ContextId) -> usize {
        let handles: Vec<BufferHandle> = self
            .live_by_handle
            .values()
            .filter(|a| a.owner == owner)
            .map(|a| a.handle)
            .collect();
        let count = handles.len();
        for h in handles {
            let _ = self.free(owner, h);
        }
        count
    }

    /// Validates that `[va, va + len)` falls strictly inside a live allocation
    /// owned by `owner`, returning `(allocation, offset_within_allocation)`.
    ///
    /// Zero-length accesses are allowed at any valid address within `[alloc.va, alloc.va + requested_size]`.
    pub fn resolve_range(
        &self,
        owner: ContextId,
        va: GpuVa,
        len: u64,
    ) -> DriverResult<(BufferAllocation, u64)> {
        if va.is_null() {
            return Err(DriverError::InvalidArgument);
        }
        let end = va.checked_add(len).ok_or(DriverError::AddressOverflow)?;

        // Find the allocation whose base VA is <= `va`.
        let (_, &handle) = self
            .va_to_handle
            .range(..=va)
            .next_back()
            .ok_or(DriverError::OutOfBounds)?;
        let alloc = *self
            .live_by_handle
            .get(&handle)
            .ok_or(DriverError::InvalidHandle)?;

        if alloc.owner != owner {
            return Err(DriverError::PermissionDenied);
        }
        let alloc_end = alloc
            .va
            .checked_add(alloc.requested_size)
            .ok_or(DriverError::AddressOverflow)?;
        if end > alloc_end {
            return Err(DriverError::OutOfBounds);
        }
        Ok((alloc, va.raw() - alloc.va.raw()))
    }

    fn return_span(&mut self, span: FreeSpan) {
        let pos = self
            .free_spans
            .partition_point(|existing| existing.start < span.start);
        self.free_spans.insert(pos, span);

        // Coalesce with next span if adjacent.
        if pos + 1 < self.free_spans.len() {
            let cur = self.free_spans[pos];
            let next = self.free_spans[pos + 1];
            if cur.start + cur.len == next.start {
                self.free_spans[pos].len += next.len;
                self.free_spans.remove(pos + 1);
            }
        }
        // Coalesce with previous span if adjacent.
        if pos > 0 {
            let prev = self.free_spans[pos - 1];
            let cur = self.free_spans[pos];
            if prev.start + prev.len == cur.start {
                self.free_spans[pos - 1].len += cur.len;
                self.free_spans.remove(pos);
            }
        }
    }

    #[inline]
    pub fn aperture_bounds(&self) -> (GpuVa, u64) {
        (GpuVa::new(self.aperture_base), self.aperture_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mgr(capacity: u64) -> GpuMemoryManager {
        GpuMemoryManager::new(
            GpuVa::new(0x0001_0000_0000),
            64 * 1024 * 1024,
            capacity,
            DEFAULT_GPU_PAGE_SIZE,
        )
        .expect("manager init")
    }

    #[test]
    fn alloc_free_and_coalescing() {
        let ctx = ContextId::new(1).expect("ctx");
        let mut m = mgr(16 * 4096);
        let a = m.allocate(ctx, 100, 256, MemoryDomain::Vram).expect("a");
        let b = m.allocate(ctx, 4096, 4096, MemoryDomain::Vram).expect("b");
        assert_eq!(a.mapped_size, 4096);
        assert_eq!(b.mapped_size, 4096);
        assert_eq!(m.used_bytes(), 8192);
        assert_eq!(b.va.raw(), a.va.raw() + 4096);

        m.free(ctx, a.handle).expect("free a");
        m.free(ctx, b.handle).expect("free b");
        assert_eq!(m.used_bytes(), 0);
        // Full 16 pages should now fit contiguously again due to coalescing.
        let c = m
            .allocate(ctx, 16 * 4096, 4096, MemoryDomain::Vram)
            .expect("coalesced realloc");
        assert_eq!(c.va, a.va);
    }

    #[test]
    fn enforces_oom_double_free_invalid_handle_and_context_isolation() {
        let ctx1 = ContextId::new(1).expect("ctx1");
        let ctx2 = ContextId::new(2).expect("ctx2");
        let mut m = mgr(8192);

        let a = m.allocate(ctx1, 4096, 4096, MemoryDomain::Vram).expect("a");
        assert_eq!(
            m.allocate(ctx1, 8192, 4096, MemoryDomain::Vram),
            Err(DriverError::OutOfMemory)
        );
        // Cross-context access and free must fail with PermissionDenied.
        assert_eq!(
            m.resolve_range(ctx2, a.va, 16),
            Err(DriverError::PermissionDenied)
        );
        assert_eq!(m.free(ctx2, a.handle), Err(DriverError::PermissionDenied));

        // Freeing once succeeds; freeing twice returns DoubleFree.
        m.free(ctx1, a.handle).expect("free a");
        assert_eq!(m.free(ctx1, a.handle), Err(DriverError::DoubleFree));
        assert_eq!(
            m.free(ctx1, BufferHandle::new(999).expect("h")),
            Err(DriverError::InvalidHandle)
        );
    }

    #[test]
    fn boundary_and_zero_length_resolution() {
        let ctx = ContextId::new(1).expect("ctx");
        let mut m = mgr(65536);
        let a = m.allocate(ctx, 100, 4096, MemoryDomain::Vram).expect("a");

        // Exact requested_size boundary passes; 1 byte past requested_size fails.
        assert_eq!(m.resolve_range(ctx, a.va, 100), Ok((a, 0)));
        assert_eq!(
            m.resolve_range(ctx, a.va, 101),
            Err(DriverError::OutOfBounds)
        );
        // Zero-length at end boundary passes.
        assert_eq!(
            m.resolve_range(ctx, GpuVa::new(a.va.raw() + 100), 0),
            Ok((a, 100))
        );
        // Zero-length allocation rejected.
        assert_eq!(
            m.allocate(ctx, 0, 4096, MemoryDomain::Vram),
            Err(DriverError::InvalidArgument)
        );
    }

    #[test]
    fn context_teardown_cleans_all_owned_buffers() {
        let ctx1 = ContextId::new(1).expect("ctx1");
        let ctx2 = ContextId::new(2).expect("ctx2");
        let mut m = mgr(65536);
        let _ = m.allocate(ctx1, 4096, 4096, MemoryDomain::Vram).expect("1");
        let _ = m.allocate(ctx1, 8192, 4096, MemoryDomain::Vram).expect("2");
        let keep = m.allocate(ctx2, 4096, 4096, MemoryDomain::Vram).expect("3");
        assert_eq!(m.release_context(ctx1), 2);
        assert_eq!(m.live_allocation_count(), 1);
        assert_eq!(m.used_bytes(), 4096);
        assert!(m.resolve_range(ctx2, keep.va, 4096).is_ok());
    }
}
