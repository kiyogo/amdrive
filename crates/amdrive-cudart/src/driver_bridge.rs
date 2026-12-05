//! Bridge between `amdrive-cudart` and the CUDA Driver API (`libcuda.so.1`).
//!
//! - With `static-driver` (default for `cargo test --workspace`), calls `amdrive_cuda` directly.
//! - With `dynamic-driver` (used when building `dist/lib/libcudart.so.11.0`), links dynamically
//!   against `libcuda.so.1` so `libcuda.so.1`, `libcudart.so.11.0`, and `libcublas.so.11` share
//!   a SINGLE process-global Driver runtime, context stack, and GPU VA space.

#[cfg(all(feature = "static-driver", feature = "dynamic-driver"))]
compile_error!("Enable either `static-driver` or `dynamic-driver`, not both.");

#[cfg(feature = "static-driver")]
pub(crate) use amdrive_cuda::abi::*;
#[cfg(feature = "static-driver")]
pub(crate) use amdrive_cuda::{
    cuCtxGetCurrent, cuCtxSetCurrent, cuCtxSynchronize, cuDeviceGet, cuDeviceGetAttribute,
    cuDeviceGetCount, cuDeviceGetName, cuDeviceGetUuid, cuDevicePrimaryCtxRelease_v2,
    cuDevicePrimaryCtxRetain, cuDeviceTotalMem_v2, cuDriverGetVersion, cuEventCreate,
    cuEventDestroy_v2, cuEventElapsedTime, cuEventQuery, cuEventRecord, cuEventSynchronize,
    cuFuncGetAttribute, cuFuncGetParamInfo, cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2,
    cuMemFreeHost, cuMemGetInfo_v2, cuMemHostAlloc, cuMemHostGetDevicePointer_v2, cuMemcpyDtoD_v2,
    cuMemcpyDtoDAsync_v2, cuMemcpyDtoH_v2, cuMemcpyDtoHAsync_v2, cuMemcpyHtoD_v2,
    cuMemcpyHtoDAsync_v2, cuMemsetD8_v2, cuMemsetD8Async, cuMemsetD16_v2, cuMemsetD32_v2,
    cuModuleGetFunction, cuModuleLoadData, cuModuleUnload, cuStreamCreate, cuStreamDestroy_v2,
    cuStreamQuery, cuStreamSynchronize, cuStreamWaitEvent,
};

#[cfg(not(feature = "static-driver"))]
#[allow(dead_code, unreachable_pub)]
mod dynamic {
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
    pub const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;
    pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    pub const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
    pub const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
    pub const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
    pub const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
    pub const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
    pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

    pub const CU_STREAM_DEFAULT: c_uint = 0x0;

    pub const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
    pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
    pub const CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES: c_int = 2;
    pub const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: c_int = 3;
    pub const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
    pub const CU_FUNC_ATTRIBUTE_PTX_VERSION: c_int = 5;
    pub const CU_FUNC_ATTRIBUTE_BINARY_VERSION: c_int = 6;

    // SAFETY: Symbols are resolved dynamically against `libcuda.so.1` built from `amdrive-cuda`
    // with identical C-ABI signatures.
    #[link(name = "cuda")]
    unsafe extern "C" {
        pub safe fn cuInit(flags: c_uint) -> CUresult;
        pub unsafe fn cuDriverGetVersion(driver_version: *mut c_int) -> CUresult;
        pub unsafe fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
        pub unsafe fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
        pub unsafe fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
        pub unsafe fn cuDeviceGetUuid(uuid: *mut CUuuid, dev: CUdevice) -> CUresult;
        pub unsafe fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
        pub unsafe fn cuDeviceGetAttribute(
            pi: *mut c_int,
            attrib: c_int,
            dev: CUdevice,
        ) -> CUresult;
        pub unsafe fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
        pub safe fn cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult;
        pub safe fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
        pub unsafe fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult;
        pub safe fn cuCtxSynchronize() -> CUresult;
        pub unsafe fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
        pub safe fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
        pub unsafe fn cuMemHostAlloc(
            pp: *mut *mut c_void,
            bytesize: usize,
            flags: c_uint,
        ) -> CUresult;
        pub safe fn cuMemFreeHost(p: *mut c_void) -> CUresult;
        pub unsafe fn cuMemHostGetDevicePointer_v2(
            pdptr: *mut CUdeviceptr,
            p: *mut c_void,
            flags: c_uint,
        ) -> CUresult;
        pub unsafe fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
        pub unsafe fn cuMemcpyHtoD_v2(
            dst_device: CUdeviceptr,
            src_host: *const c_void,
            byte_count: usize,
        ) -> CUresult;
        pub unsafe fn cuMemcpyDtoH_v2(
            dst_host: *mut c_void,
            src_device: CUdeviceptr,
            byte_count: usize,
        ) -> CUresult;
        pub safe fn cuMemcpyDtoD_v2(
            dst_device: CUdeviceptr,
            src_device: CUdeviceptr,
            byte_count: usize,
        ) -> CUresult;
        pub unsafe fn cuMemcpyHtoDAsync_v2(
            dst_device: CUdeviceptr,
            src_host: *const c_void,
            byte_count: usize,
            hstream: CUstream,
        ) -> CUresult;
        pub unsafe fn cuMemcpyDtoHAsync_v2(
            dst_host: *mut c_void,
            src_device: CUdeviceptr,
            byte_count: usize,
            hstream: CUstream,
        ) -> CUresult;
        pub safe fn cuMemcpyDtoDAsync_v2(
            dst_device: CUdeviceptr,
            src_device: CUdeviceptr,
            byte_count: usize,
            hstream: CUstream,
        ) -> CUresult;
        pub safe fn cuMemsetD8_v2(dst_device: CUdeviceptr, uc: u8, n: usize) -> CUresult;
        pub safe fn cuMemsetD16_v2(dst_device: CUdeviceptr, us: u16, n: usize) -> CUresult;
        pub safe fn cuMemsetD32_v2(dst_device: CUdeviceptr, ui: u32, n: usize) -> CUresult;
        pub safe fn cuMemsetD8Async(
            dst_device: CUdeviceptr,
            uc: u8,
            n: usize,
            hstream: CUstream,
        ) -> CUresult;
        pub unsafe fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
        pub unsafe fn cuModuleGetFunction(
            hfunc: *mut CUfunction,
            hmod: CUmodule,
            name: *const c_char,
        ) -> CUresult;
        pub unsafe fn cuFuncGetAttribute(
            pi: *mut c_int,
            attrib: c_int,
            hfunc: CUfunction,
        ) -> CUresult;
        pub unsafe fn cuFuncGetParamInfo(
            func: CUfunction,
            param_index: usize,
            param_offset: *mut usize,
            param_size: *mut usize,
        ) -> CUresult;
        pub safe fn cuModuleUnload(hmod: CUmodule) -> CUresult;
        pub unsafe fn cuLaunchKernel(
            f: CUfunction,
            grid_dim_x: c_uint,
            grid_dim_y: c_uint,
            grid_dim_z: c_uint,
            block_dim_x: c_uint,
            block_dim_y: c_uint,
            block_dim_z: c_uint,
            shared_mem_bytes: c_uint,
            hstream: CUstream,
            kernel_params: *mut *mut c_void,
            extra: *mut *mut c_void,
        ) -> CUresult;
        pub unsafe fn cuStreamCreate(phstream: *mut CUstream, flags: c_uint) -> CUresult;
        pub safe fn cuStreamDestroy_v2(hstream: CUstream) -> CUresult;
        pub safe fn cuStreamSynchronize(hstream: CUstream) -> CUresult;
        pub safe fn cuStreamQuery(hstream: CUstream) -> CUresult;
        pub safe fn cuStreamWaitEvent(
            hstream: CUstream,
            hevent: CUevent,
            flags: c_uint,
        ) -> CUresult;
        pub unsafe fn cuEventCreate(phevent: *mut CUevent, flags: c_uint) -> CUresult;
        pub safe fn cuEventDestroy_v2(hevent: CUevent) -> CUresult;
        pub safe fn cuEventRecord(hevent: CUevent, hstream: CUstream) -> CUresult;
        pub safe fn cuEventSynchronize(hevent: CUevent) -> CUresult;
        pub safe fn cuEventQuery(hevent: CUevent) -> CUresult;
        pub unsafe fn cuEventElapsedTime(
            pmilliseconds: *mut f32,
            hstart: CUevent,
            hend: CUevent,
        ) -> CUresult;
    }
}

#[cfg(not(feature = "static-driver"))]
pub(crate) use dynamic::*;
