//! Driver (`libcuda.so.1`) and BLAS (`libcublas.so.11`) bridge for `amdrive-cudnn`.
//!
//! - `static-driver` (default for workspace tests): links `amdrive-cuda` & `amdrive-cublas` as rlibs.
//! - `dynamic-driver` (for `dist/lib/libcudnn.so.9`): dynamically links `libcuda.so.1` & `libcublas.so.11`
//!   via `$ORIGIN` so the process shares ONE single `DriverRuntime`.

use std::ffi::{c_char, c_int, c_uint, c_void};

pub(crate) type CUresult = c_int;
pub(crate) type CUdevice = c_int;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CublasHandle = *mut c_void;
pub(crate) type CublasStatus = c_int;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;
pub(crate) const CUBLAS_OP_N: c_uint = 0;

#[cfg(feature = "static-driver")]
mod imp {
    use super::*;

    pub(crate) unsafe fn cu_init(flags: c_uint) -> CUresult {
        amdrive_cuda::cuInit(flags) as c_int
    }

    pub(crate) unsafe fn cu_device_get(device: *mut CUdevice, ordinal: c_int) -> CUresult {
        // SAFETY: Caller provides valid `device` pointer.
        unsafe { amdrive_cuda::cuDeviceGet(device, ordinal) as c_int }
    }

    pub(crate) unsafe fn cu_ctx_get_current(pctx: *mut CUcontext) -> CUresult {
        // SAFETY: Caller provides valid `pctx` pointer.
        unsafe { amdrive_cuda::cuCtxGetCurrent(pctx.cast()) as c_int }
    }

    pub(crate) unsafe fn cu_device_primary_ctx_retain(
        pctx: *mut CUcontext,
        dev: CUdevice,
    ) -> CUresult {
        // SAFETY: Caller provides valid `pctx` pointer.
        unsafe { amdrive_cuda::cuDevicePrimaryCtxRetain(pctx.cast(), dev) as c_int }
    }

    pub(crate) unsafe fn cu_ctx_set_current(ctx: CUcontext) -> CUresult {
        amdrive_cuda::cuCtxSetCurrent(ctx.cast()) as c_int
    }

    pub(crate) unsafe fn cu_mem_alloc(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
        // SAFETY: Caller provides valid `dptr` pointer.
        unsafe { amdrive_cuda::cuMemAlloc_v2(dptr, bytesize) as c_int }
    }

    pub(crate) unsafe fn cu_mem_free(dptr: CUdeviceptr) -> CUresult {
        amdrive_cuda::cuMemFree_v2(dptr) as c_int
    }

    #[cfg(test)]
    pub(crate) unsafe fn cu_memcpy_htod(
        dst_device: CUdeviceptr,
        src_host: *const c_void,
        byte_count: usize,
    ) -> CUresult {
        // SAFETY: Caller provides readable host buffer of `byte_count` bytes.
        unsafe { amdrive_cuda::cuMemcpyHtoD_v2(dst_device, src_host, byte_count) as c_int }
    }

    #[cfg(test)]
    pub(crate) unsafe fn cu_memcpy_dtoh(
        dst_host: *mut c_void,
        src_device: CUdeviceptr,
        byte_count: usize,
    ) -> CUresult {
        // SAFETY: Caller provides writable host buffer of `byte_count` bytes.
        unsafe { amdrive_cuda::cuMemcpyDtoH_v2(dst_host, src_device, byte_count) as c_int }
    }

    #[cfg(test)]
    pub(crate) unsafe fn cu_ctx_synchronize() -> CUresult {
        amdrive_cuda::cuCtxSynchronize() as c_int
    }

    pub(crate) unsafe fn cu_module_load_data(
        module: *mut CUmodule,
        image: *const c_void,
    ) -> CUresult {
        // SAFETY: Caller provides valid `module` and NUL-terminated PTX image.
        unsafe { amdrive_cuda::cuModuleLoadData(module.cast(), image) as c_int }
    }

    pub(crate) unsafe fn cu_module_unload(module: CUmodule) -> CUresult {
        amdrive_cuda::cuModuleUnload(module.cast()) as c_int
    }

    pub(crate) unsafe fn cu_module_get_function(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult {
        // SAFETY: Caller provides valid `hfunc`, `hmod`, and NUL-terminated `name`.
        unsafe { amdrive_cuda::cuModuleGetFunction(hfunc.cast(), hmod.cast(), name) as c_int }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn cu_launch_kernel(
        f: CUfunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem_bytes: c_uint,
        hstream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult {
        // SAFETY: Caller guarantees kernel arguments match `f`.
        unsafe {
            amdrive_cuda::cuLaunchKernel(
                f.cast(),
                grid_x,
                grid_y,
                grid_z,
                block_x,
                block_y,
                block_z,
                shared_mem_bytes,
                hstream.cast(),
                kernel_params,
                extra,
            ) as c_int
        }
    }

    pub(crate) unsafe fn cublas_create(handle: *mut CublasHandle) -> CublasStatus {
        let mut h: amdrive_cublas::abi::cublasHandle_t = std::ptr::null_mut();
        // SAFETY: `h` is writable stack storage.
        let rc = unsafe { amdrive_cublas::cublasCreate_v2(&mut h) as c_int };
        if !handle.is_null() {
            // SAFETY: Caller passes non-null output handle pointer.
            unsafe { *handle = h.cast() };
        }
        rc
    }

    pub(crate) unsafe fn cublas_destroy(handle: CublasHandle) -> CublasStatus {
        amdrive_cublas::cublasDestroy_v2(handle.cast()) as c_int
    }

    pub(crate) unsafe fn cublas_set_stream(handle: CublasHandle, stream: CUstream) -> CublasStatus {
        amdrive_cublas::cublasSetStream_v2(handle.cast(), stream.cast()) as c_int
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn cublas_sgemm(
        handle: CublasHandle,
        transa: c_uint,
        transb: c_uint,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
    ) -> CublasStatus {
        // SAFETY: Caller validates buffers, shapes, and scalar pointers.
        unsafe {
            amdrive_cublas::cublasSgemm_v2(
                handle.cast(),
                amdrive_cublas::abi::cublasOperation_t(transa),
                amdrive_cublas::abi::cublasOperation_t(transb),
                m,
                n,
                k,
                alpha,
                a,
                lda,
                b,
                ldb,
                beta,
                c,
                ldc,
            ) as c_int
        }
    }
}

#[cfg(not(feature = "static-driver"))]
mod imp {
    use super::*;

    #[link(name = "cuda")]
    unsafe extern "C" {
        fn cuInit(flags: c_uint) -> CUresult;
        fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
        fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult;
        fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
        fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
        fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
        fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
        #[cfg(test)]
        fn cuMemcpyHtoD_v2(
            dst_device: CUdeviceptr,
            src_host: *const c_void,
            byte_count: usize,
        ) -> CUresult;
        #[cfg(test)]
        fn cuMemcpyDtoH_v2(
            dst_host: *mut c_void,
            src_device: CUdeviceptr,
            byte_count: usize,
        ) -> CUresult;
        #[cfg(test)]
        fn cuCtxSynchronize() -> CUresult;
        fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
        fn cuModuleUnload(hmod: CUmodule) -> CUresult;
        fn cuModuleGetFunction(
            hfunc: *mut CUfunction,
            hmod: CUmodule,
            name: *const c_char,
        ) -> CUresult;
        fn cuLaunchKernel(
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

    #[link(name = "cublas")]
    unsafe extern "C" {
        fn cublasCreate_v2(handle: *mut CublasHandle) -> CublasStatus;
        fn cublasDestroy_v2(handle: CublasHandle) -> CublasStatus;
        fn cublasSetStream_v2(handle: CublasHandle, stream: CUstream) -> CublasStatus;
        fn cublasSgemm_v2(
            handle: CublasHandle,
            transa: c_uint,
            transb: c_uint,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: *const f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: *const f32,
            c: *mut f32,
            ldc: c_int,
        ) -> CublasStatus;
    }

    pub(crate) unsafe fn cu_init(flags: c_uint) -> CUresult {
        // SAFETY: Direct FFI to `libcuda.so.1`.
        unsafe { cuInit(flags) }
    }

    pub(crate) unsafe fn cu_device_get(device: *mut CUdevice, ordinal: c_int) -> CUresult {
        // SAFETY: Caller provides valid `device` pointer.
        unsafe { cuDeviceGet(device, ordinal) }
    }

    pub(crate) unsafe fn cu_ctx_get_current(pctx: *mut CUcontext) -> CUresult {
        // SAFETY: Caller provides valid `pctx` pointer.
        unsafe { cuCtxGetCurrent(pctx) }
    }

    pub(crate) unsafe fn cu_device_primary_ctx_retain(
        pctx: *mut CUcontext,
        dev: CUdevice,
    ) -> CUresult {
        // SAFETY: Caller provides valid `pctx` pointer.
        unsafe { cuDevicePrimaryCtxRetain(pctx, dev) }
    }

    pub(crate) unsafe fn cu_ctx_set_current(ctx: CUcontext) -> CUresult {
        // SAFETY: `ctx` is a valid CUcontext handle.
        unsafe { cuCtxSetCurrent(ctx) }
    }

    pub(crate) unsafe fn cu_mem_alloc(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
        // SAFETY: Caller provides valid `dptr` pointer.
        unsafe { cuMemAlloc_v2(dptr, bytesize) }
    }

    pub(crate) unsafe fn cu_mem_free(dptr: CUdeviceptr) -> CUresult {
        // SAFETY: `dptr` came from `cu_mem_alloc`.
        unsafe { cuMemFree_v2(dptr) }
    }

    #[cfg(test)]
    pub(crate) unsafe fn cu_memcpy_htod(
        dst_device: CUdeviceptr,
        src_host: *const c_void,
        byte_count: usize,
    ) -> CUresult {
        // SAFETY: Caller provides readable host buffer of `byte_count` bytes.
        unsafe { cuMemcpyHtoD_v2(dst_device, src_host, byte_count) }
    }

    #[cfg(test)]
    pub(crate) unsafe fn cu_memcpy_dtoh(
        dst_host: *mut c_void,
        src_device: CUdeviceptr,
        byte_count: usize,
    ) -> CUresult {
        // SAFETY: Caller provides writable host buffer of `byte_count` bytes.
        unsafe { cuMemcpyDtoH_v2(dst_host, src_device, byte_count) }
    }

    #[cfg(test)]
    pub(crate) unsafe fn cu_ctx_synchronize() -> CUresult {
        // SAFETY: Synchronizes current CUDA context.
        unsafe { cuCtxSynchronize() }
    }

    pub(crate) unsafe fn cu_module_load_data(
        module: *mut CUmodule,
        image: *const c_void,
    ) -> CUresult {
        // SAFETY: Caller provides valid `module` and NUL-terminated PTX image.
        unsafe { cuModuleLoadData(module, image) }
    }

    pub(crate) unsafe fn cu_module_unload(module: CUmodule) -> CUresult {
        // SAFETY: `module` is a loaded CUmodule handle.
        unsafe { cuModuleUnload(module) }
    }

    pub(crate) unsafe fn cu_module_get_function(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult {
        // SAFETY: Caller provides valid `hfunc`, `hmod`, and NUL-terminated `name`.
        unsafe { cuModuleGetFunction(hfunc, hmod, name) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn cu_launch_kernel(
        f: CUfunction,
        grid_x: c_uint,
        grid_y: c_uint,
        grid_z: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        block_z: c_uint,
        shared_mem_bytes: c_uint,
        hstream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult {
        // SAFETY: Caller guarantees kernel arguments match `f`.
        unsafe {
            cuLaunchKernel(
                f,
                grid_x,
                grid_y,
                grid_z,
                block_x,
                block_y,
                block_z,
                shared_mem_bytes,
                hstream,
                kernel_params,
                extra,
            )
        }
    }

    pub(crate) unsafe fn cublas_create(handle: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Caller provides writable `handle` pointer.
        unsafe { cublasCreate_v2(handle) }
    }

    pub(crate) unsafe fn cublas_destroy(handle: CublasHandle) -> CublasStatus {
        // SAFETY: `handle` came from `cublas_create`.
        unsafe { cublasDestroy_v2(handle) }
    }

    pub(crate) unsafe fn cublas_set_stream(handle: CublasHandle, stream: CUstream) -> CublasStatus {
        // SAFETY: `handle` came from `cublas_create`.
        unsafe { cublasSetStream_v2(handle, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn cublas_sgemm(
        handle: CublasHandle,
        transa: c_uint,
        transb: c_uint,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
    ) -> CublasStatus {
        // SAFETY: Caller validates buffers, shapes, and scalar pointers.
        unsafe {
            cublasSgemm_v2(
                handle, transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc,
            )
        }
    }
}

pub(crate) use imp::*;
