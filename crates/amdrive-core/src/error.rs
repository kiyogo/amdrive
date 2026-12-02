//! Core driver error taxonomy shared across kernel-safe and userspace crates.

use core::fmt;

pub type DriverResult<T> = Result<T, DriverError>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverError {
    NotInitialized,
    InvalidArgument,
    InvalidAlignment,
    InvalidHandle,
    InvalidContext,
    PermissionDenied,
    OutOfMemory,
    AddressOverflow,
    OutOfBounds,
    DoubleFree,
    BufferTooSmall,
    UnsupportedDevice,
    UnsupportedFeature,
    NotImplemented,
    DeviceLost,
    Timeout,
    IoFailure,
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::NotInitialized => "driver is not initialized",
            Self::InvalidArgument => "invalid argument",
            Self::InvalidAlignment => "alignment must be a non-zero power of two",
            Self::InvalidHandle => "invalid resource handle",
            Self::InvalidContext => "invalid GPU context",
            Self::PermissionDenied => "cross-context or unauthorized resource access",
            Self::OutOfMemory => "out of GPU memory or virtual address space",
            Self::AddressOverflow => "address arithmetic overflow",
            Self::OutOfBounds => "memory access out of bounds",
            Self::DoubleFree => "resource has already been freed",
            Self::BufferTooSmall => "destination buffer is too small",
            Self::UnsupportedDevice => "unsupported AMD GPU hardware",
            Self::UnsupportedFeature => "feature is not supported on this target",
            Self::NotImplemented => "operation is not yet implemented",
            Self::DeviceLost => "GPU device reset or lost",
            Self::Timeout => "GPU operation timed out",
            Self::IoFailure => "kernel or hardware I/O failure",
        };
        f.write_str(msg)
    }
}
