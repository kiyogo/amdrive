#![no_std]
#![forbid(unsafe_code)]

//! Core `#![no_std]` types, strongly typed address wrappers, error codes, and
//! hardware abstraction traits for `amdrive`.
//!
//! No crate in `amdrive-core` depends on `std` or `alloc`, keeping it directly
//! usable inside both Linux kernel space and userspace runtimes.

pub mod address;
pub mod device;
pub mod error;

pub use address::{
    BufferHandle, ContextId, CuDevicePtr, EventId, GpuVa, HostAddr, PhysAddr, StreamId,
};
pub use device::{
    DeviceCapabilities, GpuArchitecture, GpuHal, IsaTarget, MemoryDomain, MemoryRegion, PciId,
    VerificationStatus,
};
pub use error::{DriverError, DriverResult};
