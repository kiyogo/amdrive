//! Strongly typed address and resource handle wrappers.
//!
//! Mixing host virtual addresses, GPU virtual addresses, physical addresses,
//! and opaque buffer handles is a common source of memory corruption in GPU
//! drivers. These newtypes prohibit implicit conversions between address
//! domains.

use crate::error::{DriverError, DriverResult};

/// Host CPU virtual address (never implicitly convertible to `GpuVa` or `PhysAddr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct HostAddr(u64);

impl HostAddr {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn checked_add(self, offset: u64) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

/// GPU Virtual Address inside a GPU VM context (40-bit space on Polaris GMC v8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct GpuVa(u64);

impl GpuVa {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn is_aligned(self, alignment: u64) -> bool {
        alignment.is_power_of_two() && (self.0 & (alignment - 1)) == 0
    }

    #[inline]
    pub const fn checked_add(self, offset: u64) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    /// Explicitly converts a GPU virtual address to a CUDA device pointer ABI value.
    #[inline]
    pub const fn to_cu_device_ptr(self) -> CuDevicePtr {
        CuDevicePtr(self.0)
    }
}

/// Physical address (VRAM byte offset or DMA bus physical address).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct PhysAddr(u64);

impl PhysAddr {
    pub const ZERO: Self = Self(0);

    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_aligned(self, alignment: u64) -> bool {
        alignment.is_power_of_two() && (self.0 & (alignment - 1)) == 0
    }

    #[inline]
    pub const fn checked_add(self, offset: u64) -> Option<Self> {
        match self.0.checked_add(offset) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }
}

/// CUDA Driver API `CUdeviceptr` (`u64` on 64-bit Linux).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CuDevicePtr(u64);

impl CuDevicePtr {
    pub const NULL: Self = Self(0);

    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    /// Explicitly converts a CUDA device pointer to a `GpuVa` for runtime lookup.
    #[inline]
    pub const fn to_gpu_va(self) -> GpuVa {
        GpuVa(self.0)
    }
}

/// Opaque buffer object handle (scoped to a driver instance/context).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct BufferHandle(u64);

impl BufferHandle {
    pub const INVALID: Self = Self(0);

    #[inline]
    pub const fn new(id: u64) -> DriverResult<Self> {
        if id == 0 {
            Err(DriverError::InvalidHandle)
        } else {
            Ok(Self(id))
        }
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Opaque GPU execution / address-space context identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ContextId(u64);

impl ContextId {
    #[inline]
    pub const fn new(id: u64) -> DriverResult<Self> {
        if id == 0 {
            Err(DriverError::InvalidContext)
        } else {
            Ok(Self(id))
        }
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Opaque command stream identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct StreamId(u64);

impl StreamId {
    pub const DEFAULT: Self = Self(0);

    #[inline]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Opaque synchronization event identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct EventId(u64);

impl EventId {
    #[inline]
    pub const fn new(id: u64) -> DriverResult<Self> {
        if id == 0 {
            Err(DriverError::InvalidHandle)
        } else {
            Ok(Self(id))
        }
    }

    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Rounds `value` up to the next multiple of `alignment` (which must be a power of two).
#[inline]
pub const fn align_up(value: u64, alignment: u64) -> DriverResult<u64> {
    if !alignment.is_power_of_two() {
        return Err(DriverError::InvalidAlignment);
    }
    let mask = alignment - 1;
    match value.checked_add(mask) {
        Some(v) => Ok(v & !mask),
        None => Err(DriverError::AddressOverflow),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_power_of_two() {
        assert_eq!(align_up(0, 4096), Ok(0));
        assert_eq!(align_up(1, 4096), Ok(4096));
        assert_eq!(align_up(4096, 4096), Ok(4096));
        assert_eq!(align_up(4097, 4096), Ok(8192));
        assert_eq!(align_up(100, 3), Err(DriverError::InvalidAlignment));
        assert_eq!(align_up(u64::MAX, 4096), Err(DriverError::AddressOverflow));
    }

    #[test]
    fn invalid_zero_handles_rejected() {
        assert_eq!(BufferHandle::new(0), Err(DriverError::InvalidHandle));
        assert_eq!(ContextId::new(0), Err(DriverError::InvalidContext));
        assert_eq!(EventId::new(0), Err(DriverError::InvalidHandle));
    }

    #[test]
    fn explicit_cu_device_ptr_roundtrip() {
        let va = GpuVa::new(0x0001_0000_0000);
        assert!(va.is_aligned(4096));
        let ptr = va.to_cu_device_ptr();
        assert_eq!(ptr.to_gpu_va(), va);
    }
}
