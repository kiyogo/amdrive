#![no_std]
#![forbid(unsafe_code)]

//! Core `#![no_std]` types, strongly typed address wrappers, error codes, and
//! hardware abstraction traits for `amdrive`.
//!
//! No crate in `amdrive-core` depends on `std` or `alloc`, keeping it directly
//! usable inside both Linux kernel space and userspace runtimes.

pub mod address;
pub mod arch;
pub mod device;
pub mod error;

pub use address::{
    BufferHandle, ContextId, CuDevicePtr, EventId, GpuVa, HostAddr, PhysAddr, StreamId,
};
pub use arch::{
    AMDGPU_LLVM_TRIPLE, AtomicCapabilities, CUDA_VIRTUAL_WARP_SIZE, DtypeCapabilities,
    GpuArchProfile, GpuArchRegistry, MemoryCapabilities, PROFILE_GFX803, PROFILE_GFX900,
    PROFILE_GFX906, PROFILE_GFX1030, PROFILE_GFX1100, WavefrontConfig, WorkgroupLimits,
};
pub use device::{
    DeviceCapabilities, GpuArchitecture, GpuHal, IsaTarget, MemoryDomain, MemoryRegion, PciId,
    VerificationStatus,
};
pub use error::{DriverError, DriverResult};
