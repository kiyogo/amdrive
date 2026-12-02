//! C-ABI compatible CUDA Runtime API (`libcudart`) types and numeric constants.
//!
//! Verified against CUDA Runtime API 11.x ABI (`driver_types.h`, `cuda_runtime_api.h`)
//! and `vosen/ZLUDA@eb89ae3b`.

use crate::driver_bridge::CUresult;
use std::ffi::{c_char, c_int, c_uint, c_void};

pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct dim3 {
    pub x: c_uint,
    pub y: c_uint,
    pub z: c_uint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorInvalidPitchValue = 12,
    cudaErrorInvalidMemcpyDirection = 21,
    cudaErrorInvalidDeviceFunction = 98,
    cudaErrorNoDevice = 100,
    cudaErrorInvalidDevice = 101,
    cudaErrorNoKernelImageForDevice = 209,
    cudaErrorInvalidPtx = 218,
    cudaErrorInvalidResourceHandle = 400,
    cudaErrorNotReady = 600,
    cudaErrorHostMemoryAlreadyRegistered = 712,
    cudaErrorHostMemoryNotRegistered = 713,
    cudaErrorLaunchFailure = 719,
    cudaErrorNotSupported = 801,
    cudaErrorUnknown = 999,
}

impl cudaError_t {
    pub const fn from_cu(res: CUresult) -> Self {
        match res {
            CUresult::CUDA_SUCCESS => Self::cudaSuccess,
            CUresult::CUDA_ERROR_INVALID_VALUE => Self::cudaErrorInvalidValue,
            CUresult::CUDA_ERROR_OUT_OF_MEMORY => Self::cudaErrorMemoryAllocation,
            CUresult::CUDA_ERROR_NOT_INITIALIZED | CUresult::CUDA_ERROR_DEINITIALIZED => {
                Self::cudaErrorInitializationError
            }
            CUresult::CUDA_ERROR_NO_DEVICE => Self::cudaErrorNoDevice,
            CUresult::CUDA_ERROR_INVALID_DEVICE => Self::cudaErrorInvalidDevice,
            CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => Self::cudaErrorNoKernelImageForDevice,
            CUresult::CUDA_ERROR_INVALID_PTX | CUresult::CUDA_ERROR_INVALID_IMAGE => {
                Self::cudaErrorInvalidPtx
            }
            CUresult::CUDA_ERROR_INVALID_HANDLE | CUresult::CUDA_ERROR_INVALID_CONTEXT => {
                Self::cudaErrorInvalidResourceHandle
            }
            CUresult::CUDA_ERROR_NOT_FOUND => Self::cudaErrorInvalidDeviceFunction,
            CUresult::CUDA_ERROR_NOT_READY => Self::cudaErrorNotReady,
            CUresult::CUDA_ERROR_LAUNCH_FAILED => Self::cudaErrorLaunchFailure,
            CUresult::CUDA_ERROR_NOT_SUPPORTED => Self::cudaErrorNotSupported,
            CUresult::CUDA_ERROR_UNKNOWN => Self::cudaErrorUnknown,
        }
    }

    pub const fn name_cstr(self) -> &'static [u8] {
        match self {
            Self::cudaSuccess => b"cudaSuccess\0",
            Self::cudaErrorInvalidValue => b"cudaErrorInvalidValue\0",
            Self::cudaErrorMemoryAllocation => b"cudaErrorMemoryAllocation\0",
            Self::cudaErrorInitializationError => b"cudaErrorInitializationError\0",
            Self::cudaErrorInvalidPitchValue => b"cudaErrorInvalidPitchValue\0",
            Self::cudaErrorInvalidMemcpyDirection => b"cudaErrorInvalidMemcpyDirection\0",
            Self::cudaErrorInvalidDeviceFunction => b"cudaErrorInvalidDeviceFunction\0",
            Self::cudaErrorNoDevice => b"cudaErrorNoDevice\0",
            Self::cudaErrorInvalidDevice => b"cudaErrorInvalidDevice\0",
            Self::cudaErrorNoKernelImageForDevice => b"cudaErrorNoKernelImageForDevice\0",
            Self::cudaErrorInvalidPtx => b"cudaErrorInvalidPtx\0",
            Self::cudaErrorInvalidResourceHandle => b"cudaErrorInvalidResourceHandle\0",
            Self::cudaErrorNotReady => b"cudaErrorNotReady\0",
            Self::cudaErrorHostMemoryAlreadyRegistered => b"cudaErrorHostMemoryAlreadyRegistered\0",
            Self::cudaErrorHostMemoryNotRegistered => b"cudaErrorHostMemoryNotRegistered\0",
            Self::cudaErrorLaunchFailure => b"cudaErrorLaunchFailure\0",
            Self::cudaErrorNotSupported => b"cudaErrorNotSupported\0",
            Self::cudaErrorUnknown => b"cudaErrorUnknown\0",
        }
    }

    pub const fn string_cstr(self) -> &'static [u8] {
        match self {
            Self::cudaSuccess => b"no error\0",
            Self::cudaErrorInvalidValue => b"invalid argument\0",
            Self::cudaErrorMemoryAllocation => b"out of memory\0",
            Self::cudaErrorInitializationError => b"initialization error\0",
            Self::cudaErrorInvalidPitchValue => b"invalid pitch argument\0",
            Self::cudaErrorInvalidMemcpyDirection => b"invalid copy direction for memcpy\0",
            Self::cudaErrorInvalidDeviceFunction => b"invalid device function\0",
            Self::cudaErrorNoDevice => b"no compatible AMD Polaris GPU device is detected\0",
            Self::cudaErrorInvalidDevice => b"invalid device ordinal\0",
            Self::cudaErrorNoKernelImageForDevice => {
                b"no kernel image is available for execution on AMD gfx803\0"
            }
            Self::cudaErrorInvalidPtx => b"a PTX JIT compilation failed\0",
            Self::cudaErrorInvalidResourceHandle => b"invalid resource handle\0",
            Self::cudaErrorNotReady => b"device not ready\0",
            Self::cudaErrorHostMemoryAlreadyRegistered => {
                b"part or all of the requested memory range is already mapped\0"
            }
            Self::cudaErrorHostMemoryNotRegistered => {
                b"pointer does not correspond to a registered memory region\0"
            }
            Self::cudaErrorLaunchFailure => b"unspecified launch failure\0",
            Self::cudaErrorNotSupported => b"operation not supported\0",
            Self::cudaErrorUnknown => b"unknown error\0",
        }
    }

    #[inline]
    pub const fn as_name_ptr(self) -> *const c_char {
        self.name_cstr().as_ptr().cast::<c_char>()
    }

    #[inline]
    pub const fn as_string_ptr(self) -> *const c_char {
        self.string_cstr().as_ptr().cast::<c_char>()
    }
}

/// CUDA Runtime API `cudaDeviceProp` header prefix (CUDA 11.x ABI layout for core fields).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct cudaDeviceProp {
    pub name: [c_char; 256],
    pub uuid: [u8; 16],
    pub luid: [c_char; 8],
    pub luidDeviceNodeMask: c_uint,
    pub totalGlobalMem: usize,
    pub sharedMemPerBlock: usize,
    pub regsPerBlock: c_int,
    pub warpSize: c_int,
    pub memPitch: usize,
    pub maxThreadsPerBlock: c_int,
    pub maxThreadsDim: [c_int; 3],
    pub maxGridSize: [c_int; 3],
    pub clockRate: c_int,
    pub totalConstMem: usize,
    pub major: c_int,
    pub minor: c_int,
    pub multiProcessorCount: c_int,
    pub pciBusID: c_int,
    pub pciDeviceID: c_int,
    pub pciDomainID: c_int,
    pub memoryClockRate: c_int,
    pub memoryBusWidth: c_int,
    pub reserved_pad: [u8; 512],
}

impl Default for cudaDeviceProp {
    fn default() -> Self {
        Self {
            name: [0; 256],
            uuid: [0; 16],
            luid: [0; 8],
            luidDeviceNodeMask: 0,
            totalGlobalMem: 0,
            sharedMemPerBlock: 0,
            regsPerBlock: 0,
            warpSize: 0,
            memPitch: 0,
            maxThreadsPerBlock: 0,
            maxThreadsDim: [0; 3],
            maxGridSize: [0; 3],
            clockRate: 0,
            totalConstMem: 0,
            major: 0,
            minor: 0,
            multiProcessorCount: 0,
            pciBusID: 0,
            pciDeviceID: 0,
            pciDomainID: 0,
            memoryClockRate: 0,
            memoryBusWidth: 0,
            reserved_pad: [0; 512],
        }
    }
}

pub const AMDRIVE_REPORTED_CUDA_RUNTIME_VERSION: c_int = 11000;

/// CUDA Runtime API `cudaFuncAttributes` struct (CUDA 11.x ABI layout, 56 bytes on x86_64).
///
/// Verified against NVIDIA CUDA 11.x `driver_types.h` and `vosen/ZLUDA@eb89ae3b`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct cudaFuncAttributes {
    pub sharedSizeBytes: usize,
    pub constSizeBytes: usize,
    pub localSizeBytes: usize,
    pub maxThreadsPerBlock: c_int,
    pub numRegs: c_int,
    pub ptxVersion: c_int,
    pub binaryVersion: c_int,
    pub cacheModeCA: c_int,
    pub maxDynamicSharedSizeBytes: c_int,
    pub preferredShmemCarveout: c_int,
}

/// Verified `cudaFuncAttribute` numeric constants (`driver_types.h` / `vosen/ZLUDA@eb89ae3b`).
pub const CUDA_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_MEMORY_SIZE: c_int = 8;
pub const CUDA_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
pub const CUDA_SHAREDMEM_CARVEOUT_DEFAULT: c_int = -1;

/// Verified `cudaHostRegister` flag bitmasks (`driver_types.h` / `vosen/ZLUDA@eb89ae3b`).
pub const CUDA_HOST_REGISTER_DEFAULT: c_uint = 0x00;
pub const CUDA_HOST_REGISTER_PORTABLE: c_uint = 0x01;
pub const CUDA_HOST_REGISTER_MAPPED: c_uint = 0x02;
pub const CUDA_HOST_REGISTER_IO_MEMORY: c_uint = 0x04;
pub const CUDA_HOST_REGISTER_READ_ONLY: c_uint = 0x08;

/// Polaris 10 (`gfx803`) per-workgroup LDS capacity in bytes (64 KiB).
pub const POLARIS_MAX_SHARED_MEM_PER_BLOCK: usize = 65_536;

/// `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags` flags.
pub const CUDA_OCCUPANCY_DEFAULT: c_uint = 0x0;
pub const CUDA_OCCUPANCY_DISABLE_CACHING_OVERRIDE: c_uint = 0x1;

/// `cudaMallocManaged` attachment flags.
pub const CUDA_MEM_ATTACH_GLOBAL: c_uint = 0x1;
pub const CUDA_MEM_ATTACH_HOST: c_uint = 0x2;
