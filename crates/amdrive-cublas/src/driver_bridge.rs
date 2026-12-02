//! Bridge between `amdrive-cublas` and the CUDA Driver API (`libcuda.so.1`).
//!
//! - With `static-driver` (default for `cargo test --workspace`), links `amdrive-cuda` as an rlib.
//! - With `dynamic-driver` (used when building `dist/lib/libcublas.so.11`), resolves all `cu*`
//!   calls dynamically against `libcuda.so.1` so `libcuda.so.1`, `libcudart.so.11.0`, and
//!   `libcublas.so.11` share ONE single process-global Driver runtime and context.

#[cfg(all(feature = "static-driver", feature = "dynamic-driver"))]
compile_error!("Enable either `static-driver` or `dynamic-driver`, not both.");

#[cfg(feature = "static-driver")]
pub(crate) use amdrive_cuda::abi::*;
#[cfg(feature = "static-driver")]
pub(crate) use amdrive_cuda::{
    cuCtxGetCurrent, cuCtxSetCurrent, cuCtxSynchronize, cuDeviceGet, cuDevicePrimaryCtxRetain,
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuModuleGetFunction,
    cuModuleLoadData, cuModuleUnload,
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

    // SAFETY: Symbols are resolved dynamically against `libcuda.so.1` built from `amdrive-cuda`
    // with identical C-ABI signatures.
    #[link(name = "cuda")]
    unsafe extern "C" {
        pub safe fn cuInit(flags: c_uint) -> CUresult;
        pub unsafe fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
        pub unsafe fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
        pub safe fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
        pub unsafe fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult;
        pub safe fn cuCtxSynchronize() -> CUresult;
        pub unsafe fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
        pub safe fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
        pub unsafe fn cuMemcpyDtoH_v2(
            dst_host: *mut c_void,
            src_device: CUdeviceptr,
            byte_count: usize,
        ) -> CUresult;
        pub unsafe fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
        pub unsafe fn cuModuleGetFunction(
            hfunc: *mut CUfunction,
            hmod: CUmodule,
            name: *const c_char,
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
    }
}

#[cfg(not(feature = "static-driver"))]
pub(crate) use dynamic::*;
