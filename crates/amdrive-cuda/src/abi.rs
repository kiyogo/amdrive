//! C-ABI compatible CUDA Driver API types and verified numeric constants.
//!
//! Numeric constants verified against `vosen/ZLUDA@eb89ae3b` (`cuda_types/src/cuda.rs`).

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type CUdevice = c_int;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CUuuid {
    pub bytes: [u8; 16],
}

/// Verified `CUresult` numeric values from CUDA Driver API ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CUresult {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_DEINITIALIZED = 4,
    CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_NO_BINARY_FOR_GPU = 209,
    CUDA_ERROR_INVALID_PTX = 218,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_NOT_READY = 600,
    CUDA_ERROR_LAUNCH_FAILED = 719,
    CUDA_ERROR_NOT_SUPPORTED = 801,
    CUDA_ERROR_UNKNOWN = 999,
}

impl CUresult {
    pub const fn error_name_cstr(self) -> &'static [u8] {
        match self {
            Self::CUDA_SUCCESS => b"CUDA_SUCCESS\0",
            Self::CUDA_ERROR_INVALID_VALUE => b"CUDA_ERROR_INVALID_VALUE\0",
            Self::CUDA_ERROR_OUT_OF_MEMORY => b"CUDA_ERROR_OUT_OF_MEMORY\0",
            Self::CUDA_ERROR_NOT_INITIALIZED => b"CUDA_ERROR_NOT_INITIALIZED\0",
            Self::CUDA_ERROR_DEINITIALIZED => b"CUDA_ERROR_DEINITIALIZED\0",
            Self::CUDA_ERROR_NO_DEVICE => b"CUDA_ERROR_NO_DEVICE\0",
            Self::CUDA_ERROR_INVALID_DEVICE => b"CUDA_ERROR_INVALID_DEVICE\0",
            Self::CUDA_ERROR_INVALID_IMAGE => b"CUDA_ERROR_INVALID_IMAGE\0",
            Self::CUDA_ERROR_INVALID_CONTEXT => b"CUDA_ERROR_INVALID_CONTEXT\0",
            Self::CUDA_ERROR_NO_BINARY_FOR_GPU => b"CUDA_ERROR_NO_BINARY_FOR_GPU\0",
            Self::CUDA_ERROR_INVALID_PTX => b"CUDA_ERROR_INVALID_PTX\0",
            Self::CUDA_ERROR_INVALID_HANDLE => b"CUDA_ERROR_INVALID_HANDLE\0",
            Self::CUDA_ERROR_NOT_FOUND => b"CUDA_ERROR_NOT_FOUND\0",
            Self::CUDA_ERROR_NOT_READY => b"CUDA_ERROR_NOT_READY\0",
            Self::CUDA_ERROR_LAUNCH_FAILED => b"CUDA_ERROR_LAUNCH_FAILED\0",
            Self::CUDA_ERROR_NOT_SUPPORTED => b"CUDA_ERROR_NOT_SUPPORTED\0",
            Self::CUDA_ERROR_UNKNOWN => b"CUDA_ERROR_UNKNOWN\0",
        }
    }

    pub const fn error_string_cstr(self) -> &'static [u8] {
        match self {
            Self::CUDA_SUCCESS => b"no error\0",
            Self::CUDA_ERROR_INVALID_VALUE => b"invalid argument\0",
            Self::CUDA_ERROR_OUT_OF_MEMORY => b"out of memory\0",
            Self::CUDA_ERROR_NOT_INITIALIZED => b"initialization error\0",
            Self::CUDA_ERROR_DEINITIALIZED => b"driver shutting down\0",
            Self::CUDA_ERROR_NO_DEVICE => b"no compatible AMD Polaris GPU device is detected\0",
            Self::CUDA_ERROR_INVALID_DEVICE => b"invalid device ordinal\0",
            Self::CUDA_ERROR_INVALID_IMAGE => b"device kernel image is invalid\0",
            Self::CUDA_ERROR_INVALID_CONTEXT => b"invalid device context\0",
            Self::CUDA_ERROR_NO_BINARY_FOR_GPU => {
                b"no kernel image is available for execution on AMD gfx803 (CUBIN/SASS unsupported; supply PTX)\0"
            }
            Self::CUDA_ERROR_INVALID_PTX => b"a PTX JIT compilation failed\0",
            Self::CUDA_ERROR_INVALID_HANDLE => b"invalid resource handle\0",
            Self::CUDA_ERROR_NOT_FOUND => b"named symbol not found\0",
            Self::CUDA_ERROR_NOT_READY => b"device not ready\0",
            Self::CUDA_ERROR_LAUNCH_FAILED => b"unspecified launch failure\0",
            Self::CUDA_ERROR_NOT_SUPPORTED => b"operation not supported\0",
            Self::CUDA_ERROR_UNKNOWN => b"unknown error\0",
        }
    }

    #[inline]
    pub const fn as_name_ptr(self) -> *const c_char {
        self.error_name_cstr().as_ptr().cast::<c_char>()
    }

    #[inline]
    pub const fn as_string_ptr(self) -> *const c_char {
        self.error_string_cstr().as_ptr().cast::<c_char>()
    }
}

/// Verified `CUdevice_attribute` numeric values from CUDA Driver API ABI.
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: c_int = 2;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: c_int = 3;
pub const CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: c_int = 4;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: c_int = 5;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: c_int = 6;
pub const CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: c_int = 7;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
pub const CU_DEVICE_ATTRIBUTE_TOTAL_CONSTANT_MEMORY: c_int = 9;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 10;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK: c_int = 12;
pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: c_int = 19;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_MODE: c_int = 20;
pub const CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS: c_int = 31;
pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub const CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: c_int = 41;
pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: c_int = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: c_int = 82;
pub const CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: c_int = 83;
pub const CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD: c_int = 84;
pub const CU_DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED: c_int = 86;
pub const CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS: c_int = 89;
pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: c_int = 95;
pub const CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: c_int = 96;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub const CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED: c_int = 103;
pub const CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK: c_int = 111;
pub const CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED: c_int = 115;

/// Built-in default stream sentinel handles (`CU_STREAM_LEGACY` = 0x1, `CU_STREAM_PER_THREAD` = 0x2).
pub const CU_STREAM_LEGACY: CUstream = std::ptr::without_provenance_mut(1);
pub const CU_STREAM_PER_THREAD: CUstream = std::ptr::without_provenance_mut(2);

/// CUDA Driver VMM handle (`CUmemGenericAllocationHandle_v1` = `unsigned long long`).
pub type CUmemGenericAllocationHandle = u64;

pub const CU_MEM_ALLOCATION_TYPE_INVALID: c_int = 0;
pub const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const CU_MEM_ALLOCATION_TYPE_MANAGED: c_int = 2;

pub const CU_MEM_LOCATION_TYPE_INVALID: c_int = 0;
pub const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const CU_MEM_LOCATION_TYPE_HOST: c_int = 2;
pub const CU_MEM_LOCATION_TYPE_HOST_NUMA: c_int = 3;
pub const CU_MEM_LOCATION_TYPE_HOST_NUMA_CURRENT: c_int = 4;

pub const CU_MEM_HANDLE_TYPE_NONE: c_int = 0x0;
pub const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: c_int = 0x1;
pub const CU_MEM_HANDLE_TYPE_WIN32: c_int = 0x2;
pub const CU_MEM_HANDLE_TYPE_WIN32_KMT: c_int = 0x4;

pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: c_int = 1;

pub const CU_MEM_ACCESS_FLAGS_PROT_NONE: c_int = 0;
pub const CU_MEM_ACCESS_FLAGS_PROT_READ: c_int = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct CUmemLocation {
    pub type_: c_int,
    pub id: c_int,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct CUmemAllocationPropAllocFlags {
    pub compressionType: u8,
    pub gpuDirectRDMACapable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CUmemAllocationProp {
    pub type_: c_int,
    pub requestedHandleTypes: c_int,
    pub location: CUmemLocation,
    pub win32HandleMetaData: *mut c_void,
    pub allocFlags: CUmemAllocationPropAllocFlags,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

/// Honest reported driver compatibility level (CUDA 11.0 baseline target, never over-claimed).
pub const AMDRIVE_REPORTED_CUDA_DRIVER_VERSION: c_int = 11000;

/// Flags placeholder for future stream/event flags validation.
pub const CU_STREAM_DEFAULT: c_uint = 0x0;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x1;

/// `CUfunction_attribute` numeric values (verified against `vosen/ZLUDA@eb89ae3b` & `cuda.h`).
pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: c_int = 2;
pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub const CU_FUNC_ATTRIBUTE_PTX_VERSION: c_int = 5;
pub const CU_FUNC_ATTRIBUTE_BINARY_VERSION: c_int = 6;
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

/// `cuMemHostAlloc` flags (CUDA Driver API ABI).
pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 0x04;

/// `cuGetProcAddress_v2` status codes (CUDA 12.0+ ABI).
pub const CU_GET_PROC_ADDRESS_SUCCESS: c_int = 0;
pub const CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND: c_int = 1;
pub const CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT: c_int = 2;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn cuda_driver_abi_layouts_match_linux_x86_64() {
        assert_eq!(size_of::<CUresult>(), 4);
        assert_eq!(align_of::<CUresult>(), 4);
        assert_eq!(size_of::<CUdevice>(), 4);
        assert_eq!(size_of::<CUdeviceptr>(), 8);
        assert_eq!(size_of::<CUuuid>(), 16);
        assert_eq!(size_of::<CUcontext>(), 8);
        assert_eq!(size_of::<CUmodule>(), 8);
        assert_eq!(size_of::<CUfunction>(), 8);
        assert_eq!(size_of::<CUstream>(), 8);
        assert_eq!(size_of::<CUevent>(), 8);
        assert_eq!(size_of::<CUmemGenericAllocationHandle>(), 8);
        assert_eq!(size_of::<CUmemLocation>(), 8);
        assert_eq!(size_of::<CUmemAllocationProp>(), 32);
        assert_eq!(align_of::<CUmemAllocationProp>(), 8);
        assert_eq!(size_of::<CUmemAccessDesc>(), 12);
        assert_eq!(CUresult::CUDA_SUCCESS as u32, 0);
        assert_eq!(CUresult::CUDA_ERROR_NOT_SUPPORTED as u32, 801);
        assert_eq!(CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU as u32, 209);
    }
}
