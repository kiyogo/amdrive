//! Driver (`libcuda.so.1`) and BLAS (`libcublas.so.11`) bridge for `amdrive-cublaslt`.

use crate::abi::{cublasComputeType_t, cublasOperation_t, cublasStatus_t, cudaDataType_t};
use std::ffi::{c_char, c_int, c_uint, c_void};

pub(crate) type CUresult = c_int;
pub(crate) type CUdevice = c_int;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CublasHandle = *mut c_void;

pub(crate) const CUDA_SUCCESS: CUresult = 0;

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

    pub(crate) unsafe fn cu_memcpy_dtod_async(
        dst: CUdeviceptr,
        src: CUdeviceptr,
        byte_count: usize,
        hstream: CUstream,
    ) -> CUresult {
        amdrive_cuda::cuMemcpyDtoDAsync_v2(dst, src, byte_count, hstream.cast()) as c_int
    }

    pub(crate) unsafe fn cu_memcpy_dtoh(
        dst_host: *mut c_void,
        src_device: CUdeviceptr,
        byte_count: usize,
    ) -> CUresult {
        // SAFETY: Caller provides writable host buffer of `byte_count` bytes.
        unsafe { amdrive_cuda::cuMemcpyDtoH_v2(dst_host, src_device, byte_count) as c_int }
    }

    pub(crate) unsafe fn cublas_create(handle: *mut CublasHandle) -> cublasStatus_t {
        let mut h: amdrive_cublas::abi::cublasHandle_t = std::ptr::null_mut();
        // SAFETY: `h` is writable stack storage.
        let rc = unsafe { amdrive_cublas::cublasCreate_v2(&mut h) as c_int };
        if !handle.is_null() {
            // SAFETY: Caller passes non-null output handle pointer.
            unsafe { *handle = h.cast() };
        }
        cublasStatus_t(rc)
    }

    pub(crate) unsafe fn cublas_destroy(handle: CublasHandle) -> cublasStatus_t {
        cublasStatus_t(amdrive_cublas::cublasDestroy_v2(handle.cast()) as c_int)
    }

    pub(crate) unsafe fn cublas_set_stream(
        handle: CublasHandle,
        stream: CUstream,
    ) -> cublasStatus_t {
        cublasStatus_t(amdrive_cublas::cublasSetStream_v2(handle.cast(), stream.cast()) as c_int)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn cublas_gemm_strided_batched_ex(
        handle: CublasHandle,
        transa: cublasOperation_t,
        transb: cublasOperation_t,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        atype: cudaDataType_t,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        btype: cudaDataType_t,
        ldb: c_int,
        stride_b: i64,
        beta: *const c_void,
        c: *mut c_void,
        ctype: cudaDataType_t,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
        compute_type: cublasComputeType_t,
        algo: c_int,
    ) -> cublasStatus_t {
        // SAFETY: Caller validates buffers, shapes, types, and scalar pointers.
        let rc = unsafe {
            amdrive_cublas::cublasGemmStridedBatchedEx(
                handle.cast(),
                amdrive_cublas::abi::cublasOperation_t(transa.0 as u32),
                amdrive_cublas::abi::cublasOperation_t(transb.0 as u32),
                m,
                n,
                k,
                alpha,
                a,
                amdrive_cublas::abi::cudaDataType_t(atype.0 as u32),
                lda,
                stride_a,
                b,
                amdrive_cublas::abi::cudaDataType_t(btype.0 as u32),
                ldb,
                stride_b,
                beta,
                c,
                amdrive_cublas::abi::cudaDataType_t(ctype.0 as u32),
                ldc,
                stride_c,
                batch_count,
                amdrive_cublas::abi::cublasComputeType_t(compute_type.0),
                algo,
            ) as c_int
        };
        cublasStatus_t(rc)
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
        fn cuMemcpyDtoDAsync_v2(
            dst_device: CUdeviceptr,
            src_device: CUdeviceptr,
            byte_count: usize,
            hstream: CUstream,
        ) -> CUresult;
        fn cuMemcpyDtoH_v2(
            dst_host: *mut c_void,
            src_device: CUdeviceptr,
            byte_count: usize,
        ) -> CUresult;
    }

    #[link(name = "cublas")]
    unsafe extern "C" {
        fn cublasCreate_v2(handle: *mut CublasHandle) -> c_int;
        fn cublasDestroy_v2(handle: CublasHandle) -> c_int;
        fn cublasSetStream_v2(handle: CublasHandle, stream: CUstream) -> c_int;
        fn cublasGemmStridedBatchedEx(
            handle: CublasHandle,
            transa: c_int,
            transb: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: *const c_void,
            a: *const c_void,
            atype: c_int,
            lda: c_int,
            stride_a: i64,
            b: *const c_void,
            btype: c_int,
            ldb: c_int,
            stride_b: i64,
            beta: *const c_void,
            c: *mut c_void,
            ctype: c_int,
            ldc: c_int,
            stride_c: i64,
            batch_count: c_int,
            compute_type: c_int,
            algo: c_int,
        ) -> c_int;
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

    pub(crate) unsafe fn cu_memcpy_dtod_async(
        dst: CUdeviceptr,
        src: CUdeviceptr,
        byte_count: usize,
        hstream: CUstream,
    ) -> CUresult {
        // SAFETY: Caller provides valid device addresses and stream.
        unsafe { cuMemcpyDtoDAsync_v2(dst, src, byte_count, hstream) }
    }

    pub(crate) unsafe fn cu_memcpy_dtoh(
        dst_host: *mut c_void,
        src_device: CUdeviceptr,
        byte_count: usize,
    ) -> CUresult {
        // SAFETY: Caller provides writable host buffer of `byte_count` bytes.
        unsafe { cuMemcpyDtoH_v2(dst_host, src_device, byte_count) }
    }

    pub(crate) unsafe fn cublas_create(handle: *mut CublasHandle) -> cublasStatus_t {
        // SAFETY: Caller provides writable `handle` pointer.
        cublasStatus_t(unsafe { cublasCreate_v2(handle) })
    }

    pub(crate) unsafe fn cublas_destroy(handle: CublasHandle) -> cublasStatus_t {
        // SAFETY: `handle` came from `cublas_create`.
        cublasStatus_t(unsafe { cublasDestroy_v2(handle) })
    }

    pub(crate) unsafe fn cublas_set_stream(
        handle: CublasHandle,
        stream: CUstream,
    ) -> cublasStatus_t {
        // SAFETY: `handle` came from `cublas_create`.
        cublasStatus_t(unsafe { cublasSetStream_v2(handle, stream) })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn cublas_gemm_strided_batched_ex(
        handle: CublasHandle,
        transa: cublasOperation_t,
        transb: cublasOperation_t,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        atype: cudaDataType_t,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        btype: cudaDataType_t,
        ldb: c_int,
        stride_b: i64,
        beta: *const c_void,
        c: *mut c_void,
        ctype: cudaDataType_t,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
        compute_type: cublasComputeType_t,
        algo: c_int,
    ) -> cublasStatus_t {
        // SAFETY: Caller validates buffers, shapes, types, and scalar pointers.
        cublasStatus_t(unsafe {
            cublasGemmStridedBatchedEx(
                handle,
                transa.0,
                transb.0,
                m,
                n,
                k,
                alpha,
                a,
                atype.0,
                lda,
                stride_a,
                b,
                btype.0,
                ldb,
                stride_b,
                beta,
                c,
                ctype.0,
                ldc,
                stride_c,
                batch_count,
                compute_type.0,
                algo,
            )
        })
    }
}

pub(crate) use imp::*;
