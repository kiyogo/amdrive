#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust cuBLAS C-ABI linear algebra library (`libamdrive_cublas.so`) executing
//! genuine PTX compute kernels (`SSCAL`, `SAXPY`, `SDOT`, `SGEMM`) directly on
//! AMD Polaris (`gfx803`) via `amdrive-cuda`.

pub mod abi;
mod driver_bridge;
mod kernels;

use crate::abi::*;
use crate::driver_bridge::*;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

/// Shared LDS allocation in bytes for `amdrive_sgemm_regblock_64x64`:
/// `tile_a[1088] + tile_b[1088]` (`16 x 68` stride, 1-way bank padded) * 4 bytes.
const REGBLOCK_64X64_LDS_BYTES: u32 = 8704;

struct HandleState {
    stream: CUstream,
    workspace: Option<(CUdeviceptr, usize)>,
    module: CUmodule,
    regblock_module: CUmodule,
    fn_sscal: CUfunction,
    fn_scopy: CUfunction,
    fn_saxpy: CUfunction,
    fn_sdot_partial: CUfunction,
    fn_sgemv: CUfunction,
    #[allow(dead_code)]
    fn_sgemm_naive: CUfunction,
    #[allow(dead_code)]
    fn_sgemm_tiled16: CUfunction,
    fn_sgemm_regblock_64x64: CUfunction,
    fn_hgemm_f32_out: CUfunction,
    fn_hgemm_f16_out: CUfunction,
    fn_strsm: CUfunction,
}

// SAFETY: Accessed exclusively while holding the process-global `HANDLES` Mutex.
unsafe impl Send for HandleState {}

struct CublasRegistry {
    next_id: u64,
    handles: BTreeMap<u64, HandleState>,
}

static REGISTRY: OnceLock<Mutex<CublasRegistry>> = OnceLock::new();

fn registry() -> &'static Mutex<CublasRegistry> {
    REGISTRY.get_or_init(|| {
        Mutex::new(CublasRegistry {
            next_id: 1,
            handles: BTreeMap::new(),
        })
    })
}

fn ensure_context() -> Result<(), cublasStatus_t> {
    if cuInit(0) != CUresult::CUDA_SUCCESS {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    let mut cur: CUcontext = ptr::null_mut();
    // SAFETY: `cur` is a valid stack slot.
    if unsafe { cuCtxGetCurrent(&mut cur) } != CUresult::CUDA_SUCCESS {
        return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
    }
    if cur.is_null() {
        let mut dev: CUdevice = -1;
        // SAFETY: `dev` is a valid stack slot.
        if unsafe { cuDeviceGet(&mut dev, 0) } != CUresult::CUDA_SUCCESS {
            return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        let mut pctx: CUcontext = ptr::null_mut();
        // SAFETY: `pctx` is a valid stack slot.
        if unsafe { cuDevicePrimaryCtxRetain(&mut pctx, dev) } != CUresult::CUDA_SUCCESS {
            return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
        }
        if cuCtxSetCurrent(pctx) != CUresult::CUDA_SUCCESS {
            return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
        }
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasCreate_v2(handle: *mut cublasHandle_t) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = ensure_context() {
        return e;
    }

    let mut module: CUmodule = ptr::null_mut();
    let mut regblock_module: CUmodule = ptr::null_mut();
    let mut fn_sscal: CUfunction = ptr::null_mut();
    let mut fn_scopy: CUfunction = ptr::null_mut();
    let mut fn_saxpy: CUfunction = ptr::null_mut();
    let mut fn_sdot_partial: CUfunction = ptr::null_mut();
    let mut fn_sgemv: CUfunction = ptr::null_mut();
    let mut fn_sgemm_naive: CUfunction = ptr::null_mut();
    let mut fn_sgemm_tiled16: CUfunction = ptr::null_mut();
    let mut fn_sgemm_regblock_64x64: CUfunction = ptr::null_mut();
    let mut fn_hgemm_f32_out: CUfunction = ptr::null_mut();
    let mut fn_hgemm_f16_out: CUfunction = ptr::null_mut();
    let mut fn_strsm: CUfunction = ptr::null_mut();

    let rb_ptx = kernels::sgemm_regblock_64x64_ptx();

    // SAFETY: `CUBLAS_KERNELS_PTX` and `rb_ptx` are valid static NUL-terminated PTX modules.
    unsafe {
        if cuModuleLoadData(&mut module, kernels::CUBLAS_KERNELS_PTX.as_ptr().cast())
            != CUresult::CUDA_SUCCESS
        {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        }
        if cuModuleLoadData(&mut regblock_module, rb_ptx.as_ptr().cast()) != CUresult::CUDA_SUCCESS
        {
            let _ = cuModuleUnload(module);
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        }
        if cuModuleGetFunction(&mut fn_sscal, module, c"amdrive_sscal".as_ptr())
            != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(&mut fn_scopy, module, c"amdrive_scopy".as_ptr())
                != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(&mut fn_saxpy, module, c"amdrive_saxpy".as_ptr())
                != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_sdot_partial,
                module,
                c"amdrive_sdot_partial".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(&mut fn_sgemv, module, c"amdrive_sgemv".as_ptr())
                != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_sgemm_naive,
                module,
                c"amdrive_sgemm_colmajor".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_sgemm_tiled16,
                module,
                c"amdrive_sgemm_tiled16".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_sgemm_regblock_64x64,
                regblock_module,
                c"amdrive_sgemm_regblock_64x64".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_hgemm_f32_out,
                module,
                c"amdrive_hgemm_f32_out".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_hgemm_f16_out,
                module,
                c"amdrive_hgemm_f16_out".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(&mut fn_strsm, module, c"amdrive_strsm".as_ptr())
                != CUresult::CUDA_SUCCESS
        {
            let _ = cuModuleUnload(regblock_module);
            let _ = cuModuleUnload(module);
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        }
    }

    let Ok(mut reg) = registry().lock() else {
        let _ = cuModuleUnload(regblock_module);
        let _ = cuModuleUnload(module);
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let id = reg.next_id;
    reg.next_id += 1;
    reg.handles.insert(
        id,
        HandleState {
            stream: ptr::null_mut(),
            workspace: None,
            module,
            regblock_module,
            fn_sscal,
            fn_scopy,
            fn_saxpy,
            fn_sdot_partial,
            fn_sgemv,
            fn_sgemm_naive,
            fn_sgemm_tiled16,
            fn_sgemm_regblock_64x64,
            fn_hgemm_f32_out,
            fn_hgemm_f16_out,
            fn_strsm,
        },
    );
    // SAFETY: `handle` was checked non-null.
    unsafe { *handle = id as cublasHandle_t };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasDestroy_v2(handle: cublasHandle_t) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let removed = {
        let Ok(mut reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        reg.handles.remove(&(handle as u64))
    };
    let Some(st) = removed else {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    let _ = cuModuleUnload(st.regblock_module);
    let _ = cuModuleUnload(st.module);
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasGetVersion_v2(
    handle: cublasHandle_t,
    version: *mut c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if version.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    if !reg.handles.contains_key(&(handle as u64)) {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    // SAFETY: `version` was checked non-null.
    unsafe { *version = AMDRIVE_CUBLAS_VERSION };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasSetStream_v2(
    handle: cublasHandle_t,
    stream_id: CUstream,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let Ok(mut reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.handles.get_mut(&(handle as u64)) else {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    st.stream = stream_id;
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasGetStream_v2(
    handle: cublasHandle_t,
    stream_id: *mut CUstream,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if stream_id.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.handles.get(&(handle as u64)) else {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    // SAFETY: `stream_id` was checked non-null.
    unsafe { *stream_id = st.stream };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasSetMathMode(handle: cublasHandle_t, mode: c_int) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let Ok(reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    if !reg.handles.contains_key(&(handle as u64)) {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    // Accept standard CUBLAS_DEFAULT_MATH (0), CUBLAS_TENSOR_OP_MATH (1), CUBLAS_PEDANTIC_MATH (2),
    // CUBLAS_TF32_TENSOR_OP_MATH (3), CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION (16).
    if matches!(mode, 0 | 1 | 2 | 3 | 16) {
        cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasSetWorkspace_v2(
    handle: cublasHandle_t,
    workspace: *mut c_void,
    workspace_size_in_bytes: usize,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if workspace.is_null() && workspace_size_in_bytes > 0 {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let Ok(mut reg) = registry().lock() else {
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let Some(st) = reg.handles.get_mut(&(handle as u64)) else {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    };
    st.workspace = if workspace_size_in_bytes > 0 {
        Some((workspace as CUdeviceptr, workspace_size_in_bytes))
    } else {
        None
    };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasSetWorkspace(
    handle: cublasHandle_t,
    workspace: *mut c_void,
    workspace_size_in_bytes: usize,
) -> cublasStatus_t {
    cublasSetWorkspace_v2(handle, workspace, workspace_size_in_bytes)
}

#[unsafe(no_mangle)]
pub extern "C" fn cublasGetStatusString(status: cublasStatus_t) -> *const std::ffi::c_char {
    let s: &'static [u8] = match status {
        cublasStatus_t::CUBLAS_STATUS_SUCCESS => b"CUBLAS_STATUS_SUCCESS\0",
        cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED => b"CUBLAS_STATUS_NOT_INITIALIZED\0",
        cublasStatus_t::CUBLAS_STATUS_ALLOC_FAILED => b"CUBLAS_STATUS_ALLOC_FAILED\0",
        cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE => b"CUBLAS_STATUS_INVALID_VALUE\0",
        cublasStatus_t::CUBLAS_STATUS_ARCH_MISMATCH => b"CUBLAS_STATUS_ARCH_MISMATCH\0",
        cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED => b"CUBLAS_STATUS_EXECUTION_FAILED\0",
        cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR => b"CUBLAS_STATUS_INTERNAL_ERROR\0",
        cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED => b"CUBLAS_STATUS_NOT_SUPPORTED\0",
    };
    s.as_ptr().cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSscal_v2(
    handle: cublasHandle_t,
    n: c_int,
    alpha: *const f32,
    x: *mut f32,
    incx: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if n < 0 || incx <= 0 || alpha.is_null() || (n > 0 && x.is_null()) {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_sscal, st.stream)
    };
    // SAFETY: Caller provides valid readable host `alpha` pointer.
    let mut alpha_val = unsafe { *alpha };
    let mut x_ptr = x as CUdeviceptr;
    let mut n_u32 = n as u32;
    let mut incx_u32 = incx as u32;
    let mut params: [*mut c_void; 4] = [
        (&mut x_ptr as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut incx_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
    ];
    let grid_x = n_u32.div_ceil(64);
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            grid_x,
            1,
            1,
            64,
            1,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSaxpy_v2(
    handle: cublasHandle_t,
    n: c_int,
    alpha: *const f32,
    x: *const f32,
    incx: c_int,
    y: *mut f32,
    incy: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if n < 0 || incx <= 0 || incy <= 0 || alpha.is_null() || (n > 0 && (x.is_null() || y.is_null()))
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_saxpy, st.stream)
    };
    // SAFETY: Caller provides valid readable host `alpha` pointer.
    let mut alpha_val = unsafe { *alpha };
    let mut x_ptr = x as CUdeviceptr;
    let mut y_ptr = y as CUdeviceptr;
    let mut n_u32 = n as u32;
    let mut incx_u32 = incx as u32;
    let mut incy_u32 = incy as u32;
    let mut params: [*mut c_void; 6] = [
        (&mut x_ptr as *mut CUdeviceptr).cast(),
        (&mut y_ptr as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut incx_u32 as *mut u32).cast(),
        (&mut incy_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
    ];
    let grid_x = n_u32.div_ceil(64);
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            grid_x,
            1,
            1,
            64,
            1,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSdot_v2(
    handle: cublasHandle_t,
    n: c_int,
    x: *const f32,
    incx: c_int,
    y: *const f32,
    incy: c_int,
    result: *mut f32,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if result.is_null()
        || n < 0
        || incx <= 0
        || incy <= 0
        || (n > 0 && (x.is_null() || y.is_null()))
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if n == 0 {
        // SAFETY: `result` was checked non-null.
        unsafe { *result = 0.0 };
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_sdot_partial, st.stream)
    };
    let n_u32 = n as u32;
    let blocks = n_u32.div_ceil(64);
    let partial_bytes = (blocks as usize) * 4;
    let mut d_partial: CUdeviceptr = 0;
    // SAFETY: `d_partial` is a valid stack slot.
    if unsafe { cuMemAlloc_v2(&mut d_partial, partial_bytes) } != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_ALLOC_FAILED;
    }

    let mut x_ptr = x as CUdeviceptr;
    let mut y_ptr = y as CUdeviceptr;
    let mut n_arg = n_u32;
    let mut incx_u32 = incx as u32;
    let mut incy_u32 = incy as u32;
    let mut params: [*mut c_void; 6] = [
        (&mut x_ptr as *mut CUdeviceptr).cast(),
        (&mut y_ptr as *mut CUdeviceptr).cast(),
        (&mut d_partial as *mut CUdeviceptr).cast(),
        (&mut n_arg as *mut u32).cast(),
        (&mut incx_u32 as *mut u32).cast(),
        (&mut incy_u32 as *mut u32).cast(),
    ];
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            blocks,
            1,
            1,
            64,
            1,
            1,
            256,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != CUresult::CUDA_SUCCESS || cuCtxSynchronize() != CUresult::CUDA_SUCCESS {
        let _ = cuMemFree_v2(d_partial);
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }

    let mut partials = vec![0.0f32; blocks as usize];
    // SAFETY: `partials` has `partial_bytes` writable bytes.
    let copy_rc =
        unsafe { cuMemcpyDtoH_v2(partials.as_mut_ptr().cast(), d_partial, partial_bytes) };
    let _ = cuMemFree_v2(d_partial);
    if copy_rc != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    let total: f64 = partials.into_iter().map(f64::from).sum();
    // SAFETY: `result` was checked non-null.
    unsafe { *result = total as f32 };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasScopy_v2(
    handle: cublasHandle_t,
    n: c_int,
    x: *const f32,
    incx: c_int,
    y: *mut f32,
    incy: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if n < 0 || incx <= 0 || incy <= 0 || (n > 0 && (x.is_null() || y.is_null())) {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_scopy, st.stream)
    };
    let mut x_ptr = x as CUdeviceptr;
    let mut y_ptr = y as CUdeviceptr;
    let mut n_u32 = n as u32;
    let mut incx_u32 = incx as u32;
    let mut incy_u32 = incy as u32;
    let mut params: [*mut c_void; 5] = [
        (&mut x_ptr as *mut CUdeviceptr).cast(),
        (&mut y_ptr as *mut CUdeviceptr).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut incx_u32 as *mut u32).cast(),
        (&mut incy_u32 as *mut u32).cast(),
    ];
    let grid_x = n_u32.div_ceil(64);
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            grid_x,
            1,
            1,
            64,
            1,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSnrm2_v2(
    handle: cublasHandle_t,
    n: c_int,
    x: *const f32,
    incx: c_int,
    result: *mut f32,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if result.is_null() || n < 0 || incx <= 0 || (n > 0 && x.is_null()) {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if n == 0 {
        // SAFETY: `result` was checked non-null.
        unsafe { *result = 0.0 };
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    let mut sum_sq = 0.0f32;
    // SAFETY: Delegates dot(x, x) directly to verified GPU `cublasSdot_v2`.
    let rc = unsafe { cublasSdot_v2(handle, n, x, incx, x, incx, &mut sum_sq) };
    if rc != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        return rc;
    }
    // SAFETY: `result` was checked non-null.
    unsafe { *result = sum_sq.max(0.0).sqrt() };
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSgemv_v2(
    handle: cublasHandle_t,
    trans: cublasOperation_t,
    m: c_int,
    n: c_int,
    alpha: *const f32,
    a: *const f32,
    lda: c_int,
    x: *const f32,
    incx: c_int,
    beta: *const f32,
    y: *mut f32,
    incy: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if m < 0
        || n < 0
        || lda < m.max(1)
        || incx <= 0
        || incy <= 0
        || alpha.is_null()
        || beta.is_null()
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let (rows, cols, mut a_s_row, mut a_s_col) = match trans {
        cublasOperation_t::CUBLAS_OP_N => (m, n, 1u32, lda as u32),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => (n, m, lda as u32, 1u32),
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    if rows == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a.is_null() || y.is_null() || (cols > 0 && x.is_null()) {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_sgemv, st.stream)
    };
    // SAFETY: Caller provides valid readable host `alpha` and `beta` pointers.
    let mut alpha_val = unsafe { *alpha };
    let mut beta_val = unsafe { *beta };
    let mut a_ptr = a as CUdeviceptr;
    let mut x_ptr = x as CUdeviceptr;
    let mut y_ptr = y as CUdeviceptr;
    let mut rows_u32 = rows as u32;
    let mut cols_u32 = cols as u32;
    let mut incx_u32 = incx as u32;
    let mut incy_u32 = incy as u32;
    let mut params: [*mut c_void; 11] = [
        (&mut a_ptr as *mut CUdeviceptr).cast(),
        (&mut x_ptr as *mut CUdeviceptr).cast(),
        (&mut y_ptr as *mut CUdeviceptr).cast(),
        (&mut rows_u32 as *mut u32).cast(),
        (&mut cols_u32 as *mut u32).cast(),
        (&mut a_s_row as *mut u32).cast(),
        (&mut a_s_col as *mut u32).cast(),
        (&mut incx_u32 as *mut u32).cast(),
        (&mut incy_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
        (&mut beta_val as *mut f32).cast(),
    ];
    let grid_x = rows_u32.div_ceil(64);
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            grid_x,
            1,
            1,
            64,
            1,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn dispatch_gemm_kernel(
    func: CUfunction,
    stream: CUstream,
    out_tile_dim: u32,
    block_dim: u32,
    shared_bytes: u32,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha_val: f32,
    a_ptr: CUdeviceptr,
    lda: c_int,
    b_ptr: CUdeviceptr,
    ldb: c_int,
    beta_val: f32,
    c_ptr: CUdeviceptr,
    ldc: c_int,
) -> cublasStatus_t {
    let (mut a_s_row, mut a_s_k) = match transa {
        cublasOperation_t::CUBLAS_OP_N => (1u32, lda as u32),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => (lda as u32, 1u32),
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    let (mut b_s_k, mut b_s_col) = match transb {
        cublasOperation_t::CUBLAS_OP_N => (1u32, ldb as u32),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => (ldb as u32, 1u32),
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    let mut alpha_v = alpha_val;
    let mut beta_v = beta_val;
    let mut a_p = a_ptr;
    let mut b_p = b_ptr;
    let mut c_p = c_ptr;
    let mut m_u32 = m as u32;
    let mut n_u32 = n as u32;
    let mut k_u32 = k as u32;
    let mut ldc_u32 = ldc as u32;

    let mut params: [*mut c_void; 13] = [
        (&mut a_p as *mut CUdeviceptr).cast(),
        (&mut b_p as *mut CUdeviceptr).cast(),
        (&mut c_p as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut a_s_row as *mut u32).cast(),
        (&mut a_s_k as *mut u32).cast(),
        (&mut b_s_k as *mut u32).cast(),
        (&mut b_s_col as *mut u32).cast(),
        (&mut ldc_u32 as *mut u32).cast(),
        (&mut alpha_v as *mut f32).cast(),
        (&mut beta_v as *mut f32).cast(),
    ];

    let grid_x = m_u32.div_ceil(out_tile_dim);
    let grid_y = n_u32.div_ceil(out_tile_dim);
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            grid_x,
            grid_y,
            1,
            block_dim,
            block_dim,
            1,
            shared_bytes,
            stream,
            params.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    if rc != CUresult::CUDA_SUCCESS {
        return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
fn validate_gemm_dims(
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    lda: c_int,
    ldb: c_int,
    ldc: c_int,
) -> Result<(), cublasStatus_t> {
    if m < 0 || n < 0 || k < 0 || lda < 1 || ldb < 1 || ldc < m.max(1) {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }
    let min_lda = match transa {
        cublasOperation_t::CUBLAS_OP_N => m.max(1),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => k.max(1),
        _ => return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE),
    };
    let min_ldb = match transb {
        cublasOperation_t::CUBLAS_OP_N => k.max(1),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => n.max(1),
        _ => return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE),
    };
    if lda < min_lda || ldb < min_ldb {
        return Err(cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSgemm_v2(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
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
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if alpha.is_null() || beta.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = validate_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc) {
        return e;
    }
    if m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a.is_null() || b.is_null() || c.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_sgemm_regblock_64x64, st.stream)
    };
    // SAFETY: Caller passes valid readable host `alpha` and `beta` pointers.
    let alpha_val = unsafe { *alpha };
    let beta_val = unsafe { *beta };
    dispatch_gemm_kernel(
        func,
        stream,
        64,
        16,
        REGBLOCK_64X64_LDS_BYTES,
        transa,
        transb,
        m,
        n,
        k,
        alpha_val,
        a as CUdeviceptr,
        lda,
        b as CUdeviceptr,
        ldb,
        beta_val,
        c as CUdeviceptr,
        ldc,
    )
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSgemmBatched(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a_array: *const *const f32,
    lda: c_int,
    b_array: *const *const f32,
    ldb: c_int,
    beta: *const f32,
    c_array: *const *mut f32,
    ldc: c_int,
    batch_count: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if batch_count < 0 || alpha.is_null() || beta.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = validate_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc) {
        return e;
    }
    if batch_count == 0 || m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a_array.is_null() || b_array.is_null() || c_array.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_sgemm_regblock_64x64, st.stream)
    };

    let bcnt = batch_count as usize;
    let ptr_bytes = bcnt * std::mem::size_of::<u64>();
    let mut a_ptrs = vec![0u64; bcnt];
    let mut b_ptrs = vec![0u64; bcnt];
    let mut c_ptrs = vec![0u64; bcnt];
    // Per cuBLAS ABI, `Aarray`/`Barray`/`Carray` reside in GPU device memory.
    // SAFETY: Destinations hold `ptr_bytes` writable bytes.
    unsafe {
        if cuMemcpyDtoH_v2(
            a_ptrs.as_mut_ptr().cast(),
            a_array as CUdeviceptr,
            ptr_bytes,
        ) != CUresult::CUDA_SUCCESS
            || cuMemcpyDtoH_v2(
                b_ptrs.as_mut_ptr().cast(),
                b_array as CUdeviceptr,
                ptr_bytes,
            ) != CUresult::CUDA_SUCCESS
            || cuMemcpyDtoH_v2(
                c_ptrs.as_mut_ptr().cast(),
                c_array as CUdeviceptr,
                ptr_bytes,
            ) != CUresult::CUDA_SUCCESS
        {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
    }
    // SAFETY: Caller passes valid readable host `alpha` and `beta`.
    let alpha_val = unsafe { *alpha };
    let beta_val = unsafe { *beta };
    for idx in 0..bcnt {
        if a_ptrs[idx] == 0 || b_ptrs[idx] == 0 || c_ptrs[idx] == 0 {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
        let rc = dispatch_gemm_kernel(
            func,
            stream,
            64,
            16,
            REGBLOCK_64X64_LDS_BYTES,
            transa,
            transb,
            m,
            n,
            k,
            alpha_val,
            a_ptrs[idx],
            lda,
            b_ptrs[idx],
            ldb,
            beta_val,
            c_ptrs[idx],
            ldc,
        );
        if rc != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return rc;
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasSgemmStridedBatched(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const f32,
    a: *const f32,
    lda: c_int,
    stride_a: i64,
    b: *const f32,
    ldb: c_int,
    stride_b: i64,
    beta: *const f32,
    c: *mut f32,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if batch_count < 0
        || stride_a < 0
        || stride_b < 0
        || stride_c < 0
        || alpha.is_null()
        || beta.is_null()
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = validate_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc) {
        return e;
    }
    if batch_count == 0 || m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a.is_null() || b.is_null() || c.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_sgemm_regblock_64x64, st.stream)
    };
    // SAFETY: Caller provides valid readable host `alpha` and `beta`.
    let alpha_val = unsafe { *alpha };
    let beta_val = unsafe { *beta };
    let base_a = a as CUdeviceptr;
    let base_b = b as CUdeviceptr;
    let base_c = c as CUdeviceptr;
    for batch in 0..(batch_count as u64) {
        let a_p = base_a.saturating_add(batch.saturating_mul(stride_a as u64).saturating_mul(4));
        let b_p = base_b.saturating_add(batch.saturating_mul(stride_b as u64).saturating_mul(4));
        let c_p = base_c.saturating_add(batch.saturating_mul(stride_c as u64).saturating_mul(4));
        let rc = dispatch_gemm_kernel(
            func,
            stream,
            64,
            16,
            REGBLOCK_64X64_LDS_BYTES,
            transa,
            transb,
            m,
            n,
            k,
            alpha_val,
            a_p,
            lda,
            b_p,
            ldb,
            beta_val,
            c_p,
            ldc,
        );
        if rc != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return rc;
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let exp_f32 = ((e + 127) as u32) << 23;
            f32::from_bits(sign | exp_f32 | (m << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[derive(Clone, Copy)]
struct GemmExPlan {
    func: CUfunction,
    stream: CUstream,
    out_tile_dim: u32,
    block_dim: u32,
    shared_bytes: u32,
    alpha: f32,
    beta: f32,
    a_elem_bytes: u64,
    b_elem_bytes: u64,
    c_elem_bytes: u64,
}

unsafe fn prepare_gemm_ex_plan(
    handle: cublasHandle_t,
    a_type: cudaDataType_t,
    b_type: cudaDataType_t,
    c_type: cudaDataType_t,
    compute_type: cublasComputeType_t,
    alpha: *const c_void,
    beta: *const c_void,
) -> Result<GemmExPlan, cublasStatus_t> {
    let (fn_sgemm, fn_h32, fn_h16, stream) = {
        let Ok(reg) = registry().lock() else {
            return Err(cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR);
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return Err(cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED);
        };
        (
            st.fn_sgemm_regblock_64x64,
            st.fn_hgemm_f32_out,
            st.fn_hgemm_f16_out,
            st.stream,
        )
    };

    let is_f32_compute = matches!(
        compute_type.0,
        68 | 69 | 74 | 0 // CUBLAS_COMPUTE_32F, 32F_PEDANTIC, 32F_FAST_16F, legacy CUDA_R_32F
    );
    let is_f16_compute = matches!(
        compute_type.0,
        64 | 65 | 2 // CUBLAS_COMPUTE_16F, 16F_PEDANTIC, legacy CUDA_R_16F
    );

    match (a_type, b_type, c_type) {
        (cudaDataType_t::CUDA_R_32F, cudaDataType_t::CUDA_R_32F, cudaDataType_t::CUDA_R_32F)
            if is_f32_compute =>
        {
            // SAFETY: `alpha` and `beta` are host `f32` scalars for 32F compute.
            let (alpha_v, beta_v) = unsafe { (*alpha.cast::<f32>(), *beta.cast::<f32>()) };
            Ok(GemmExPlan {
                func: fn_sgemm,
                stream,
                out_tile_dim: 64,
                block_dim: 16,
                shared_bytes: REGBLOCK_64X64_LDS_BYTES,
                alpha: alpha_v,
                beta: beta_v,
                a_elem_bytes: 4,
                b_elem_bytes: 4,
                c_elem_bytes: 4,
            })
        }
        (cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_32F)
            if is_f32_compute =>
        {
            // SAFETY: `alpha` and `beta` are host `f32` scalars for 32F compute.
            let (alpha_v, beta_v) = unsafe { (*alpha.cast::<f32>(), *beta.cast::<f32>()) };
            Ok(GemmExPlan {
                func: fn_h32,
                stream,
                out_tile_dim: 8,
                block_dim: 8,
                shared_bytes: 0,
                alpha: alpha_v,
                beta: beta_v,
                a_elem_bytes: 2,
                b_elem_bytes: 2,
                c_elem_bytes: 4,
            })
        }
        (cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F, cudaDataType_t::CUDA_R_16F)
            if is_f32_compute || is_f16_compute =>
        {
            let (alpha_v, beta_v) = if is_f16_compute {
                // SAFETY: `alpha` and `beta` are host `u16` (`__half`) scalars for 16F compute.
                unsafe {
                    (
                        f16_bits_to_f32(*alpha.cast::<u16>()),
                        f16_bits_to_f32(*beta.cast::<u16>()),
                    )
                }
            } else {
                // SAFETY: `alpha` and `beta` are host `f32` scalars for 32F compute.
                unsafe { (*alpha.cast::<f32>(), *beta.cast::<f32>()) }
            };
            Ok(GemmExPlan {
                func: fn_h16,
                stream,
                out_tile_dim: 8,
                block_dim: 8,
                shared_bytes: 0,
                alpha: alpha_v,
                beta: beta_v,
                a_elem_bytes: 2,
                b_elem_bytes: 2,
                c_elem_bytes: 2,
            })
        }
        // Explicitly reject unsupported dtype/compute combinations (INT8, BF16, FP64, etc.)
        _ => Err(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED),
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasGemmEx(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a: *const c_void,
    a_type: cudaDataType_t,
    lda: c_int,
    b: *const c_void,
    b_type: cudaDataType_t,
    ldb: c_int,
    beta: *const c_void,
    c: *mut c_void,
    c_type: cudaDataType_t,
    ldc: c_int,
    compute_type: cublasComputeType_t,
    _algo: cublasGemmAlgo_t,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if alpha.is_null() || beta.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = validate_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc) {
        return e;
    }
    // SAFETY: `handle`, `alpha`, and `beta` validated above; plan validates dtype/compute_type.
    let plan = match unsafe {
        prepare_gemm_ex_plan(handle, a_type, b_type, c_type, compute_type, alpha, beta)
    } {
        Ok(p) => p,
        Err(e) => return e,
    };
    if m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a.is_null() || b.is_null() || c.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    dispatch_gemm_kernel(
        plan.func,
        plan.stream,
        plan.out_tile_dim,
        plan.block_dim,
        plan.shared_bytes,
        transa,
        transb,
        m,
        n,
        k,
        plan.alpha,
        a as CUdeviceptr,
        lda,
        b as CUdeviceptr,
        ldb,
        plan.beta,
        c as CUdeviceptr,
        ldc,
    )
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasGemmBatchedEx(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a_array: *const *const c_void,
    a_type: cudaDataType_t,
    lda: c_int,
    b_array: *const *const c_void,
    b_type: cudaDataType_t,
    ldb: c_int,
    beta: *const c_void,
    c_array: *const *mut c_void,
    c_type: cudaDataType_t,
    ldc: c_int,
    batch_count: c_int,
    compute_type: cublasComputeType_t,
    _algo: cublasGemmAlgo_t,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if batch_count < 0 || alpha.is_null() || beta.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = validate_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc) {
        return e;
    }
    // SAFETY: `handle`, `alpha`, and `beta` validated above; plan validates dtype/compute_type.
    let plan = match unsafe {
        prepare_gemm_ex_plan(handle, a_type, b_type, c_type, compute_type, alpha, beta)
    } {
        Ok(p) => p,
        Err(e) => return e,
    };
    if batch_count == 0 || m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a_array.is_null() || b_array.is_null() || c_array.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let bcnt = batch_count as usize;
    let ptr_bytes = bcnt * std::mem::size_of::<u64>();
    let mut a_ptrs = vec![0u64; bcnt];
    let mut b_ptrs = vec![0u64; bcnt];
    let mut c_ptrs = vec![0u64; bcnt];
    // SAFETY: Device pointer arrays hold `ptr_bytes` readable bytes.
    unsafe {
        if cuMemcpyDtoH_v2(
            a_ptrs.as_mut_ptr().cast(),
            a_array as CUdeviceptr,
            ptr_bytes,
        ) != CUresult::CUDA_SUCCESS
            || cuMemcpyDtoH_v2(
                b_ptrs.as_mut_ptr().cast(),
                b_array as CUdeviceptr,
                ptr_bytes,
            ) != CUresult::CUDA_SUCCESS
            || cuMemcpyDtoH_v2(
                c_ptrs.as_mut_ptr().cast(),
                c_array as CUdeviceptr,
                ptr_bytes,
            ) != CUresult::CUDA_SUCCESS
        {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
    }
    for idx in 0..bcnt {
        if a_ptrs[idx] == 0 || b_ptrs[idx] == 0 || c_ptrs[idx] == 0 {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
        let rc = dispatch_gemm_kernel(
            plan.func,
            plan.stream,
            plan.out_tile_dim,
            plan.block_dim,
            plan.shared_bytes,
            transa,
            transb,
            m,
            n,
            k,
            plan.alpha,
            a_ptrs[idx],
            lda,
            b_ptrs[idx],
            ldb,
            plan.beta,
            c_ptrs[idx],
            ldc,
        );
        if rc != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return rc;
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasGemmStridedBatchedEx(
    handle: cublasHandle_t,
    transa: cublasOperation_t,
    transb: cublasOperation_t,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: *const c_void,
    a: *const c_void,
    a_type: cudaDataType_t,
    lda: c_int,
    stride_a: i64,
    b: *const c_void,
    b_type: cudaDataType_t,
    ldb: c_int,
    stride_b: i64,
    beta: *const c_void,
    c: *mut c_void,
    c_type: cudaDataType_t,
    ldc: c_int,
    stride_c: i64,
    batch_count: c_int,
    compute_type: cublasComputeType_t,
    _algo: cublasGemmAlgo_t,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if batch_count < 0
        || stride_a < 0
        || stride_b < 0
        || stride_c < 0
        || alpha.is_null()
        || beta.is_null()
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if let Err(e) = validate_gemm_dims(transa, transb, m, n, k, lda, ldb, ldc) {
        return e;
    }
    // SAFETY: `handle`, `alpha`, and `beta` validated above; plan validates dtype/compute_type.
    let plan = match unsafe {
        prepare_gemm_ex_plan(handle, a_type, b_type, c_type, compute_type, alpha, beta)
    } {
        Ok(p) => p,
        Err(e) => return e,
    };
    if batch_count == 0 || m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a.is_null() || b.is_null() || c.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let base_a = a as CUdeviceptr;
    let base_b = b as CUdeviceptr;
    let base_c = c as CUdeviceptr;
    for batch in 0..(batch_count as u64) {
        let a_p = base_a.saturating_add(
            batch
                .saturating_mul(stride_a as u64)
                .saturating_mul(plan.a_elem_bytes),
        );
        let b_p = base_b.saturating_add(
            batch
                .saturating_mul(stride_b as u64)
                .saturating_mul(plan.b_elem_bytes),
        );
        let c_p = base_c.saturating_add(
            batch
                .saturating_mul(stride_c as u64)
                .saturating_mul(plan.c_elem_bytes),
        );
        let rc = dispatch_gemm_kernel(
            plan.func,
            plan.stream,
            plan.out_tile_dim,
            plan.block_dim,
            plan.shared_bytes,
            transa,
            transb,
            m,
            n,
            k,
            plan.alpha,
            a_p,
            lda,
            b_p,
            ldb,
            plan.beta,
            c_p,
            ldc,
        );
        if rc != cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            return rc;
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cublasStrsmBatched(
    handle: cublasHandle_t,
    side: cublasSideMode_t,
    uplo: cublasFillMode_t,
    trans: cublasOperation_t,
    diag: cublasDiagType_t,
    m: c_int,
    n: c_int,
    alpha: *const f32,
    a_array: *const *const f32,
    lda: c_int,
    b_array: *const *mut f32,
    ldb: c_int,
    batch_count: c_int,
) -> cublasStatus_t {
    if handle.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
    }
    let side_right = match side {
        cublasSideMode_t::CUBLAS_SIDE_LEFT => false,
        cublasSideMode_t::CUBLAS_SIDE_RIGHT => true,
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    let uplo_upper = match uplo {
        cublasFillMode_t::CUBLAS_FILL_MODE_LOWER => false,
        cublasFillMode_t::CUBLAS_FILL_MODE_UPPER => true,
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    let trans_t = match trans {
        cublasOperation_t::CUBLAS_OP_N => false,
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => true,
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    let unit_diag_flag = match diag {
        cublasDiagType_t::CUBLAS_DIAG_NON_UNIT => 0u32,
        cublasDiagType_t::CUBLAS_DIAG_UNIT => 1u32,
        _ => return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE,
    };
    if m < 0 || n < 0 || batch_count < 0 || alpha.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let a_dim = if side_right { n } else { m };
    if lda < a_dim.max(1) || ldb < m.max(1) {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    if batch_count == 0 || m == 0 || n == 0 {
        return cublasStatus_t::CUBLAS_STATUS_SUCCESS;
    }
    if a_array.is_null() || b_array.is_null() {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }

    let (func, stream) = {
        let Ok(reg) = registry().lock() else {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        };
        let Some(st) = reg.handles.get(&(handle as u64)) else {
            return cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED;
        };
        (st.fn_strsm, st.stream)
    };

    let bcnt = batch_count as usize;
    let ptr_bytes = bcnt * std::mem::size_of::<u64>();
    let mut a_ptrs = vec![0u64; bcnt];
    let mut b_ptrs = vec![0u64; bcnt];
    // SAFETY: `a_array` and `b_array` are device pointer arrays of `batch_count` entries.
    unsafe {
        if cuMemcpyDtoH_v2(
            a_ptrs.as_mut_ptr().cast(),
            a_array as CUdeviceptr,
            ptr_bytes,
        ) != CUresult::CUDA_SUCCESS
            || cuMemcpyDtoH_v2(
                b_ptrs.as_mut_ptr().cast(),
                b_array as CUdeviceptr,
                ptr_bytes,
            ) != CUresult::CUDA_SUCCESS
        {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
    }

    // Transform X * op(A) = alpha * B into op(A)^T * X^T = alpha * B^T when side == RIGHT.
    let eff_trans = trans_t ^ side_right;
    let backward_flag = u32::from((uplo_upper ^ trans_t) ^ side_right);
    let mut solve_len = a_dim as u32;
    let mut rhs_vecs = (if side_right { m } else { n }) as u32;
    let (mut a_s_i, mut a_s_j) = if eff_trans {
        (lda as u32, 1u32)
    } else {
        (1u32, lda as u32)
    };
    let (mut b_s_i, mut b_s_vec) = if side_right {
        (ldb as u32, 1u32)
    } else {
        (1u32, ldb as u32)
    };
    let mut backward = backward_flag;
    let mut unit_diag = unit_diag_flag;
    // SAFETY: Caller passes valid readable host `alpha`.
    let mut alpha_val = unsafe { *alpha };

    let grid_x = rhs_vecs.div_ceil(64);
    for idx in 0..bcnt {
        let mut a_p = a_ptrs[idx];
        let mut b_p = b_ptrs[idx];
        if a_p == 0 || b_p == 0 {
            return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
        }
        let mut params: [*mut c_void; 11] = [
            (&mut a_p as *mut CUdeviceptr).cast(),
            (&mut b_p as *mut CUdeviceptr).cast(),
            (&mut solve_len as *mut u32).cast(),
            (&mut rhs_vecs as *mut u32).cast(),
            (&mut a_s_i as *mut u32).cast(),
            (&mut a_s_j as *mut u32).cast(),
            (&mut b_s_i as *mut u32).cast(),
            (&mut b_s_vec as *mut u32).cast(),
            (&mut backward as *mut u32).cast(),
            (&mut unit_diag as *mut u32).cast(),
            (&mut alpha_val as *mut f32).cast(),
        ];
        // SAFETY: Valid kernel handle and stack parameter array.
        let rc = unsafe {
            cuLaunchKernel(
                func,
                grid_x,
                1,
                1,
                64,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != CUresult::CUDA_SUCCESS {
            return cublasStatus_t::CUBLAS_STATUS_EXECUTION_FAILED;
        }
    }
    cublasStatus_t::CUBLAS_STATUS_SUCCESS
}

#[cfg(all(test, feature = "static-driver"))]
mod tests {
    use super::*;
    use amdrive_cuda::{cuDeviceGetCount, cuMemcpyHtoD_v2, current_context_gpu_telemetry};
    use amdrive_validation::{NumericalConfig, compare_f32_numerical};

    fn lcg_f32(mut x: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.push((((x & 0xFF) as i32) - 128) as f32 / scale);
        }
        out
    }

    #[test]
    fn cublas_sscal_saxpy_sdot_and_sgemm_all_transposes_on_live_rx590() {
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut cnt = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut cnt) },
            CUresult::CUDA_SUCCESS
        );
        if cnt == 0 {
            return;
        }

        let mut handle: cublasHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasCreate_v2(&mut handle) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        let mut ver = 0;
        assert_eq!(
            unsafe { cublasGetVersion_v2(handle, &mut ver) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
        assert_eq!(ver, AMDRIVE_CUBLAS_VERSION);

        // 1. SSCAL + SAXPY + SDOT (N = 16384)
        let n = 16_384usize;
        let x = lcg_f32(0x1010_2020, n, 64.0);
        let y = lcg_f32(0x3030_4040, n, 64.0);
        let mut d_x: CUdeviceptr = 0;
        let mut d_y: CUdeviceptr = 0;
        unsafe {
            assert_eq!(cuMemAlloc_v2(&mut d_x, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_y, n * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_x, x.as_ptr().cast(), n * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_y, y.as_ptr().cast(), n * 4),
                CUresult::CUDA_SUCCESS
            );

            let scale = 2.5f32;
            assert_eq!(
                cublasSscal_v2(handle, n as c_int, &scale, d_x as *mut f32, 1),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let alpha = -0.75f32;
            assert_eq!(
                cublasSaxpy_v2(
                    handle,
                    n as c_int,
                    &alpha,
                    d_x as *const f32,
                    1,
                    d_y as *mut f32,
                    1
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let mut dot_gpu = 0.0f32;
            assert_eq!(
                cublasSdot_v2(
                    handle,
                    n as c_int,
                    d_x as *const f32,
                    1,
                    d_y as *const f32,
                    1,
                    &mut dot_gpu
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );

            let mut got_y = vec![0.0f32; n];
            assert_eq!(
                cuMemcpyDtoH_v2(got_y.as_mut_ptr().cast(), d_y, n * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut exp_y = vec![0.0f32; n];
            let mut exp_dot = 0.0f64;
            for i in 0..n {
                let xs = x[i] * scale;
                let yi = alpha.mul_add(xs, y[i]);
                exp_y[i] = yi;
                exp_dot += f64::from(xs) * f64::from(yi);
            }
            let rep =
                compare_f32_numerical("cublas_saxpy", &exp_y, &got_y, NumericalConfig::default());
            assert!(
                rep.numerical_passed && rep.bit_exact,
                "SAXPY mismatch: {rep:?}"
            );
            let rel_dot = ((f64::from(dot_gpu) - exp_dot).abs()) / exp_dot.abs().max(1.0);
            println!(
                "[PASS] cublasSscal+Saxpy (bit_exact=true) + cublasSdot (gpu={dot_gpu:.4}, ref={exp_dot:.4}, rel_err={rel_dot:.2e})"
            );
            assert!(rel_dot < 1e-5, "SDOT rel error too large: {rel_dot}");

            assert_eq!(cuMemFree_v2(d_y), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_x), CUresult::CUDA_SUCCESS);
        }

        // 2. SGEMM column-major across ALL 4 transpose modes (NN, NT, TN, TT) on non-square 48x64x32
        let (m, n, k) = (48usize, 64usize, 32usize);
        let alpha = 1.25f32;
        let beta = -0.5f32;
        for (ta, tb, label) in [
            (
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                "NN",
            ),
            (
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_T,
                "NT",
            ),
            (
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                "TN",
            ),
            (
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_T,
                "TT",
            ),
        ] {
            let (a_rows, a_cols, lda) = match ta {
                cublasOperation_t::CUBLAS_OP_N => (m, k, m),
                _ => (k, m, k),
            };
            let (b_rows, b_cols, ldb) = match tb {
                cublasOperation_t::CUBLAS_OP_N => (k, n, k),
                _ => (n, k, n),
            };
            let a = lcg_f32(0xAA00_0001, a_rows * a_cols, 64.0);
            let b = lcg_f32(0xBB00_0002, b_rows * b_cols, 64.0);
            let c0 = lcg_f32(0xCC00_0003, m * n, 32.0);

            let mut exp = vec![0.0f32; m * n];
            for col in 0..n {
                for row in 0..m {
                    let mut acc = 0.0f32;
                    for p in 0..k {
                        let av = match ta {
                            cublasOperation_t::CUBLAS_OP_N => a[row + p * lda],
                            _ => a[p + row * lda],
                        };
                        let bv = match tb {
                            cublasOperation_t::CUBLAS_OP_N => b[p + col * ldb],
                            _ => b[col + p * ldb],
                        };
                        acc = av.mul_add(bv, acc);
                    }
                    exp[row + col * m] = alpha.mul_add(acc, beta * c0[row + col * m]);
                }
            }

            let mut d_a: CUdeviceptr = 0;
            let mut d_b: CUdeviceptr = 0;
            let mut d_c: CUdeviceptr = 0;
            unsafe {
                assert_eq!(cuMemAlloc_v2(&mut d_a, a.len() * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut d_b, b.len() * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemAlloc_v2(&mut d_c, c0.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_a, a.as_ptr().cast(), a.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_b, b.as_ptr().cast(), b.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_c, c0.as_ptr().cast(), c0.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cublasSgemm_v2(
                        handle,
                        ta,
                        tb,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        &alpha,
                        d_a as *const f32,
                        lda as c_int,
                        d_b as *const f32,
                        ldb as c_int,
                        &beta,
                        d_c as *mut f32,
                        m as c_int,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                let mut got = vec![0.0f32; m * n];
                assert_eq!(
                    cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), d_c, c0.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                let rep = compare_f32_numerical(
                    label,
                    &exp,
                    &got,
                    NumericalConfig {
                        max_abs_error: 1e-5,
                        max_rel_error: 1e-5,
                        max_ulp_diff: 4,
                        require_signed_zero_match: false,
                    },
                );
                assert!(rep.numerical_passed, "SGEMM {label} failed: {rep:?}");
                println!(
                    "[NUMERICAL PASS] cublasSgemm_v2 {label} (48x64x32) | bit_exact={} | max_ulp={}",
                    rep.bit_exact, rep.max_ulp_diff
                );
                assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
            }
        }

        // 3. 256x256x256 SGEMM RX 590 GME Benchmark (33.55M FLOPs)
        {
            let d = 256usize;
            let a = lcg_f32(0x1234_5678, d * d, 128.0);
            let b = lcg_f32(0x8765_4321, d * d, 128.0);
            let c0 = vec![0.0f32; d * d];
            let mut d_a: CUdeviceptr = 0;
            let mut d_b: CUdeviceptr = 0;
            let mut d_c: CUdeviceptr = 0;
            let one = 1.0f32;
            let zero = 0.0f32;
            unsafe {
                assert_eq!(cuMemAlloc_v2(&mut d_a, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut d_b, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut d_c, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(d_a, a.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_b, b.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_c, c0.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cublasSgemm_v2(
                        handle,
                        cublasOperation_t::CUBLAS_OP_N,
                        cublasOperation_t::CUBLAS_OP_N,
                        d as c_int,
                        d as c_int,
                        d as c_int,
                        &one,
                        d_a as *const f32,
                        d as c_int,
                        d_b as *const f32,
                        d as c_int,
                        &zero,
                        d_c as *mut f32,
                        d as c_int,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                let ns = current_context_gpu_telemetry()
                    .expect("telemetry")
                    .last_gpu_dispatch_ns;
                let flops = 2.0 * (d as f64) * (d as f64) * (d as f64);
                let gflops = if ns > 0 { flops / (ns as f64) } else { 0.0 };
                println!(
                    "[BENCH] cublasSgemm_v2 256x256x256 (LDS-tiled 16x16 PTX) on RX 590 GME: gpu={ns} ns ({gflops:.2} GFLOP/s)"
                );
                assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
            }
        }

        assert_eq!(
            cublasDestroy_v2(handle),
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }

    fn f32_to_f16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            let round_bias = 0x0FFF + ((mant >> 13) & 1);
            let rounded = mant + round_bias;
            let e_inc = (rounded >> 23) as u16;
            sign | (((exp as u16) + e_inc) << 10) | (((rounded >> 13) & 0x03FF) as u16)
        }
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        if exp == 0 {
            f32::from_bits(sign)
        } else if exp == 31 {
            f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    #[test]
    fn cublas_phase2_scopy_snrm2_sgemv_batched_strided_gemmex_and_lds_benchmark() {
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut cnt = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut cnt) },
            CUresult::CUDA_SUCCESS
        );
        if cnt == 0 {
            return;
        }

        let mut handle: cublasHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasCreate_v2(&mut handle) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );

        unsafe {
            // 1. SCOPY + SNRM2 (with non-unit strides incx=2, incy=3)
            let n = 1024usize;
            let x = lcg_f32(0x5555_1111, n * 2, 32.0);
            let mut d_x: CUdeviceptr = 0;
            let mut d_y: CUdeviceptr = 0;
            assert_eq!(cuMemAlloc_v2(&mut d_x, n * 2 * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_y, n * 3 * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_x, x.as_ptr().cast(), n * 2 * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cublasScopy_v2(handle, n as c_int, d_x as *const f32, 2, d_y as *mut f32, 3),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let mut nrm = 0.0f32;
            assert_eq!(
                cublasSnrm2_v2(handle, n as c_int, d_y as *const f32, 3, &mut nrm),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            let mut got_y = vec![0.0f32; n * 3];
            assert_eq!(
                cuMemcpyDtoH_v2(got_y.as_mut_ptr().cast(), d_y, n * 3 * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut ref_sq = 0.0f64;
            for i in 0..n {
                assert_eq!(
                    got_y[i * 3].to_bits(),
                    x[i * 2].to_bits(),
                    "SCOPY mismatch at {i}"
                );
                ref_sq += f64::from(x[i * 2]) * f64::from(x[i * 2]);
            }
            let ref_nrm = ref_sq.sqrt();
            let rel_nrm = (f64::from(nrm) - ref_nrm).abs() / ref_nrm.max(1.0);
            assert!(rel_nrm < 1e-5, "SNRM2 mismatch: gpu={nrm} ref={ref_nrm}");
            assert_eq!(cuMemFree_v2(d_y), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_x), CUresult::CUDA_SUCCESS);

            // 2. SGEMV (N and T, non-square 37x53, padded lda=44 > m=37)
            let (m, ncols, lda) = (37usize, 53usize, 44usize);
            let a = lcg_f32(0x7777_1234, lda * ncols, 64.0);
            let vx = lcg_f32(0x8888_2345, ncols, 32.0);
            let vy0 = lcg_f32(0x9999_3456, m, 32.0);
            let (alpha, beta) = (1.5f32, -0.25f32);
            let (mut d_a, mut d_vx, mut d_vy) = (0u64, 0u64, 0u64);
            assert_eq!(cuMemAlloc_v2(&mut d_a, a.len() * 4), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemAlloc_v2(&mut d_vx, vx.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_vy, vy0.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_a, a.as_ptr().cast(), a.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_vx, vx.as_ptr().cast(), vx.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_vy, vy0.as_ptr().cast(), vy0.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cublasSgemv_v2(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    m as c_int,
                    ncols as c_int,
                    &alpha,
                    d_a as *const f32,
                    lda as c_int,
                    d_vx as *const f32,
                    1,
                    &beta,
                    d_vy as *mut f32,
                    1,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let mut got_vy = vec![0.0f32; m];
            assert_eq!(
                cuMemcpyDtoH_v2(got_vy.as_mut_ptr().cast(), d_vy, m * 4),
                CUresult::CUDA_SUCCESS
            );
            let mut exp_vy = vec![0.0f32; m];
            for r in 0..m {
                let mut acc = 0.0f32;
                for c in 0..ncols {
                    acc = a[r + c * lda].mul_add(vx[c], acc);
                }
                exp_vy[r] = alpha.mul_add(acc, beta * vy0[r]);
            }
            let rep =
                compare_f32_numerical("sgemv_n", &exp_vy, &got_vy, NumericalConfig::default());
            assert!(
                rep.numerical_passed && rep.bit_exact,
                "SGEMV N mismatch: {rep:?}"
            );
            assert_eq!(cuMemFree_v2(d_vy), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_vx), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);

            // 3. Odd non-multiple-of-16 LDS-tiled SGEMM (17x23x31, lda=21, beta=0 NaN guard)
            let (om, on, ok, olda, oldc) = (17usize, 23usize, 31usize, 21usize, 20usize);
            let oa = lcg_f32(0x1357_2468, olda * ok, 32.0);
            let ob = lcg_f32(0x2468_1357, ok * on, 32.0);
            let oc_nan = vec![f32::NAN; oldc * on];
            let (mut d_oa, mut d_ob, mut d_oc) = (0u64, 0u64, 0u64);
            assert_eq!(
                cuMemAlloc_v2(&mut d_oa, oa.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_ob, ob.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_oc, oc_nan.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_oa, oa.as_ptr().cast(), oa.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_ob, ob.as_ptr().cast(), ob.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_oc, oc_nan.as_ptr().cast(), oc_nan.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            let (one, zero) = (1.0f32, 0.0f32);
            assert_eq!(
                cublasSgemm_v2(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    om as c_int,
                    on as c_int,
                    ok as c_int,
                    &one,
                    d_oa as *const f32,
                    olda as c_int,
                    d_ob as *const f32,
                    ok as c_int,
                    &zero,
                    d_oc as *mut f32,
                    oldc as c_int,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let mut got_oc = vec![0.0f32; oldc * on];
            assert_eq!(
                cuMemcpyDtoH_v2(got_oc.as_mut_ptr().cast(), d_oc, got_oc.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            for col in 0..on {
                for row in 0..om {
                    let mut acc = 0.0f32;
                    for p in 0..ok {
                        acc = oa[row + p * olda].mul_add(ob[p + col * ok], acc);
                    }
                    assert_eq!(
                        got_oc[row + col * oldc].to_bits(),
                        acc.to_bits(),
                        "tiled16 odd SGEMM mismatch at ({row},{col})"
                    );
                }
            }
            assert_eq!(cuMemFree_v2(d_oc), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_ob), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemFree_v2(d_oa), CUresult::CUDA_SUCCESS);

            // 4. cublasSgemmStridedBatched & cublasSgemmBatched (4 heads, 20x18x24)
            let (batch, bm, bn, bk) = (4usize, 20usize, 18usize, 24usize);
            let ba = lcg_f32(0xAAAA_0001, batch * bm * bk, 64.0);
            let bb = lcg_f32(0xBBBB_0002, batch * bk * bn, 64.0);
            let (mut d_ba, mut d_bb, mut d_bc, mut d_bc2) = (0u64, 0u64, 0u64, 0u64);
            assert_eq!(
                cuMemAlloc_v2(&mut d_ba, ba.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_bb, bb.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_bc, batch * bm * bn * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_bc2, batch * bm * bn * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_ba, ba.as_ptr().cast(), ba.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_bb, bb.as_ptr().cast(), bb.len() * 4),
                CUresult::CUDA_SUCCESS
            );

            assert_eq!(
                cublasSgemmStridedBatched(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    bm as c_int,
                    bn as c_int,
                    bk as c_int,
                    &one,
                    d_ba as *const f32,
                    bm as c_int,
                    (bm * bk) as i64,
                    d_bb as *const f32,
                    bk as c_int,
                    (bk * bn) as i64,
                    &zero,
                    d_bc as *mut f32,
                    bm as c_int,
                    (bm * bn) as i64,
                    batch as c_int,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            // Device pointer arrays for cublasSgemmBatched
            let a_ptrs: Vec<u64> = (0..batch)
                .map(|b| d_ba + (b * bm * bk * 4) as u64)
                .collect();
            let b_ptrs: Vec<u64> = (0..batch)
                .map(|b| d_bb + (b * bk * bn * 4) as u64)
                .collect();
            let c_ptrs: Vec<u64> = (0..batch)
                .map(|b| d_bc2 + (b * bm * bn * 4) as u64)
                .collect();
            let (mut d_ap, mut d_bp, mut d_cp) = (0u64, 0u64, 0u64);
            assert_eq!(cuMemAlloc_v2(&mut d_ap, batch * 8), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_bp, batch * 8), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAlloc_v2(&mut d_cp, batch * 8), CUresult::CUDA_SUCCESS);
            assert_eq!(
                cuMemcpyHtoD_v2(d_ap, a_ptrs.as_ptr().cast(), batch * 8),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_bp, b_ptrs.as_ptr().cast(), batch * 8),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_cp, c_ptrs.as_ptr().cast(), batch * 8),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cublasSgemmBatched(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    bm as c_int,
                    bn as c_int,
                    bk as c_int,
                    &one,
                    d_ap as *const *const f32,
                    bm as c_int,
                    d_bp as *const *const f32,
                    bk as c_int,
                    &zero,
                    d_cp as *const *mut f32,
                    bm as c_int,
                    batch as c_int,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let mut got_s = vec![0.0f32; batch * bm * bn];
            let mut got_b = vec![0.0f32; batch * bm * bn];
            assert_eq!(
                cuMemcpyDtoH_v2(got_s.as_mut_ptr().cast(), d_bc, got_s.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyDtoH_v2(got_b.as_mut_ptr().cast(), d_bc2, got_b.len() * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(got_s, got_b, "Batched vs StridedBatched mismatch");
            for b in 0..batch {
                for col in 0..bn {
                    for row in 0..bm {
                        let mut acc = 0.0f32;
                        for p in 0..bk {
                            acc = ba[b * bm * bk + row + p * bm]
                                .mul_add(bb[b * bk * bn + p + col * bk], acc);
                        }
                        assert_eq!(got_s[b * bm * bn + row + col * bm].to_bits(), acc.to_bits());
                    }
                }
            }
            for p in [d_cp, d_bp, d_ap, d_bc2, d_bc, d_bb, d_ba] {
                assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
            }

            // 5. cublasGemmEx: FP16xFP16->FP32 and FP16xFP16->FP16 + honest INT8 NOT_SUPPORTED
            let (hm, hn, hk) = (24usize, 20usize, 16usize);
            let ha: Vec<u16> = lcg_f32(0xF160_0001, hm * hk, 64.0)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let hb: Vec<u16> = lcg_f32(0xF160_0002, hk * hn, 64.0)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let (mut d_ha, mut d_hb, mut d_hc32, mut d_hc16) = (0u64, 0u64, 0u64, 0u64);
            assert_eq!(
                cuMemAlloc_v2(&mut d_ha, ha.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_hb, hb.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_hc32, hm * hn * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemAlloc_v2(&mut d_hc16, hm * hn * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_ha, ha.as_ptr().cast(), ha.len() * 2),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyHtoD_v2(d_hb, hb.as_ptr().cast(), hb.len() * 2),
                CUresult::CUDA_SUCCESS
            );

            assert_eq!(
                cublasGemmEx(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    hm as c_int,
                    hn as c_int,
                    hk as c_int,
                    (&one as *const f32).cast(),
                    d_ha as *const c_void,
                    cudaDataType_t::CUDA_R_16F,
                    hm as c_int,
                    d_hb as *const c_void,
                    cudaDataType_t::CUDA_R_16F,
                    hk as c_int,
                    (&zero as *const f32).cast(),
                    d_hc32 as *mut c_void,
                    cudaDataType_t::CUDA_R_32F,
                    hm as c_int,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    -1,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasGemmEx(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    hm as c_int,
                    hn as c_int,
                    hk as c_int,
                    (&one as *const f32).cast(),
                    d_ha as *const c_void,
                    cudaDataType_t::CUDA_R_16F,
                    hm as c_int,
                    d_hb as *const c_void,
                    cudaDataType_t::CUDA_R_16F,
                    hk as c_int,
                    (&zero as *const f32).cast(),
                    d_hc16 as *mut c_void,
                    cudaDataType_t::CUDA_R_16F,
                    hm as c_int,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    -1,
                ),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            // Unsupported INT8 MUST return CUBLAS_STATUS_NOT_SUPPORTED
            assert_eq!(
                cublasGemmEx(
                    handle,
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    hm as c_int,
                    hn as c_int,
                    hk as c_int,
                    (&one as *const f32).cast(),
                    d_ha as *const c_void,
                    cudaDataType_t::CUDA_R_8I,
                    hm as c_int,
                    d_hb as *const c_void,
                    cudaDataType_t::CUDA_R_8I,
                    hk as c_int,
                    (&zero as *const f32).cast(),
                    d_hc32 as *mut c_void,
                    cudaDataType_t::CUDA_R_32I,
                    hm as c_int,
                    cublasComputeType_t::CUBLAS_COMPUTE_32I,
                    -1,
                ),
                cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
            );
            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
            let mut got_h32 = vec![0.0f32; hm * hn];
            let mut got_h16 = vec![0u16; hm * hn];
            assert_eq!(
                cuMemcpyDtoH_v2(got_h32.as_mut_ptr().cast(), d_hc32, hm * hn * 4),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemcpyDtoH_v2(got_h16.as_mut_ptr().cast(), d_hc16, hm * hn * 2),
                CUresult::CUDA_SUCCESS
            );
            for col in 0..hn {
                for row in 0..hm {
                    let mut acc = 0.0f32;
                    for p in 0..hk {
                        acc =
                            f16_to_f32(ha[row + p * hm]).mul_add(f16_to_f32(hb[p + col * hk]), acc);
                    }
                    assert_eq!(got_h32[row + col * hm].to_bits(), acc.to_bits());
                    let exp_h16 = f32_to_f16(acc);
                    let ulp_h16 = got_h16[row + col * hm].abs_diff(exp_h16);
                    assert!(
                        ulp_h16 <= 1,
                        "GemmEx FP16 output mismatch at ({row},{col}): got={:#06x} exp={:#06x} (ulp={ulp_h16})",
                        got_h16[row + col * hm],
                        exp_h16
                    );
                }
            }
            for p in [d_hc16, d_hc32, d_hb, d_ha] {
                assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
            }

            // 6. Real RX 590 GME A/B Hardware Benchmark: Naive 8x8 vs LDS-Tiled 16x16 SGEMM (256^3, 512^3, 1024^3)
            let (fn_naive, fn_tiled, stream) = {
                let reg = registry().lock().expect("lock");
                let st = reg.handles.get(&(handle as u64)).expect("handle");
                (st.fn_sgemm_naive, st.fn_sgemm_tiled16, st.stream)
            };
            for d in [256usize, 512usize, 1024usize] {
                let a = lcg_f32(0x1234_5678, d * d, 128.0);
                let b = lcg_f32(0x8765_4321, d * d, 128.0);
                let (mut d_a, mut d_b, mut d_c) = (0u64, 0u64, 0u64);
                assert_eq!(cuMemAlloc_v2(&mut d_a, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut d_b, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut d_c, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(d_a, a.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_b, b.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );

                // Warmup + timed run for Naive 8x8
                for _ in 0..2 {
                    assert_eq!(
                        dispatch_gemm_kernel(
                            fn_naive,
                            stream,
                            8,
                            8,
                            0,
                            cublasOperation_t::CUBLAS_OP_N,
                            cublasOperation_t::CUBLAS_OP_N,
                            d as c_int,
                            d as c_int,
                            d as c_int,
                            1.0,
                            d_a,
                            d as c_int,
                            d_b,
                            d as c_int,
                            0.0,
                            d_c,
                            d as c_int,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                }
                let naive_ns = current_context_gpu_telemetry()
                    .expect("telemetry")
                    .last_gpu_dispatch_ns;

                // Warmup + timed run for LDS-Tiled 16x16 baseline
                for _ in 0..2 {
                    assert_eq!(
                        dispatch_gemm_kernel(
                            fn_tiled,
                            stream,
                            16,
                            16,
                            2048,
                            cublasOperation_t::CUBLAS_OP_N,
                            cublasOperation_t::CUBLAS_OP_N,
                            d as c_int,
                            d as c_int,
                            d as c_int,
                            1.0,
                            d_a,
                            d as c_int,
                            d_b,
                            d as c_int,
                            0.0,
                            d_c,
                            d as c_int,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                }
                let tiled_ns = current_context_gpu_telemetry()
                    .expect("telemetry")
                    .last_gpu_dispatch_ns;

                // Warmup + timed run for Register-Blocked 64x64 (4x4 micro-tile)
                for _ in 0..2 {
                    assert_eq!(
                        cublasSgemm_v2(
                            handle,
                            cublasOperation_t::CUBLAS_OP_N,
                            cublasOperation_t::CUBLAS_OP_N,
                            d as c_int,
                            d as c_int,
                            d as c_int,
                            &one,
                            d_a as *const f32,
                            d as c_int,
                            d_b as *const f32,
                            d as c_int,
                            &zero,
                            d_c as *mut f32,
                            d as c_int,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                }
                let regblock_ns = current_context_gpu_telemetry()
                    .expect("telemetry")
                    .last_gpu_dispatch_ns;
                let flops = 2.0 * (d as f64) * (d as f64) * (d as f64);
                let naive_gf = if naive_ns > 0 {
                    flops / (naive_ns as f64)
                } else {
                    0.0
                };
                let tiled_gf = if tiled_ns > 0 {
                    flops / (tiled_ns as f64)
                } else {
                    0.0
                };
                let regblock_gf = if regblock_ns > 0 {
                    flops / (regblock_ns as f64)
                } else {
                    0.0
                };
                let speedup_vs_tiled = if regblock_ns > 0 {
                    (tiled_ns as f64) / (regblock_ns as f64)
                } else {
                    0.0
                };
                println!(
                    "[BENCH RX590] SGEMM {d}x{d}x{d} | naive_8x8={naive_gf:.2} | tiled_16x16={tiled_gf:.2} | regblock_64x64={regblock_gf:.2} GFLOP/s ({speedup_vs_tiled:.2}x vs 16x16)"
                );
                assert_eq!(cuMemFree_v2(d_c), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_b), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemFree_v2(d_a), CUresult::CUDA_SUCCESS);
            }
        }

        assert_eq!(
            cublasDestroy_v2(handle),
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_f64_strsm(
        side: cublasSideMode_t,
        uplo: cublasFillMode_t,
        trans: cublasOperation_t,
        diag: cublasDiagType_t,
        m: usize,
        n: usize,
        alpha: f32,
        a: &[f32],
        lda: usize,
        b: &mut [f32],
        ldb: usize,
    ) {
        let side_right = side == cublasSideMode_t::CUBLAS_SIDE_RIGHT;
        let uplo_upper = uplo == cublasFillMode_t::CUBLAS_FILL_MODE_UPPER;
        let trans_t = trans != cublasOperation_t::CUBLAS_OP_N;
        let unit_diag = diag == cublasDiagType_t::CUBLAS_DIAG_UNIT;
        let eff_trans = trans_t ^ side_right;
        let backward = (uplo_upper ^ trans_t) ^ side_right;
        let solve_len = if side_right { n } else { m };
        let rhs_vecs = if side_right { m } else { n };

        let get_a = |i: usize, k: usize| -> f64 {
            let idx = if eff_trans { i * lda + k } else { i + k * lda };
            f64::from(a[idx])
        };
        let b_idx =
            |i: usize, v: usize| -> usize { if side_right { v + i * ldb } else { i + v * ldb } };

        for v in 0..rhs_vecs {
            for step in 0..solve_len {
                let i = if backward { solve_len - 1 - step } else { step };
                let mut acc = f64::from(alpha) * f64::from(b[b_idx(i, v)]);
                for s in 0..step {
                    let k = if backward { solve_len - 1 - s } else { s };
                    acc -= get_a(i, k) * f64::from(b[b_idx(k, v)]);
                }
                if !unit_diag {
                    acc /= get_a(i, i);
                }
                b[b_idx(i, v)] = acc as f32;
            }
        }
    }

    #[test]
    fn cublas_phase3_batched_ex_workspace_and_strsm_batched_on_live_rx590() {
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut cnt = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut cnt) },
            CUresult::CUDA_SUCCESS
        );
        if cnt == 0 {
            return;
        }

        let mut handle: cublasHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasCreate_v2(&mut handle) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );

        unsafe {
            // 1. cublasSetWorkspace_v2 & cublasSetWorkspace validation
            let mut d_ws: CUdeviceptr = 0;
            assert_eq!(
                cuMemAlloc_v2(&mut d_ws, 1024 * 1024),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cublasSetWorkspace_v2(handle, d_ws as *mut c_void, 1024 * 1024),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasSetWorkspace(handle, ptr::null_mut(), 0),
                cublasStatus_t::CUBLAS_STATUS_SUCCESS
            );
            assert_eq!(
                cublasSetWorkspace_v2(handle, ptr::null_mut(), 4096),
                cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE
            );
            assert_eq!(
                cublasSetWorkspace_v2(ptr::null_mut(), ptr::null_mut(), 0),
                cublasStatus_t::CUBLAS_STATUS_NOT_INITIALIZED
            );
            assert_eq!(cuMemFree_v2(d_ws), CUresult::CUDA_SUCCESS);

            // 2. cublasGemmBatchedEx & cublasGemmStridedBatchedEx (FP32, FP16->FP32, FP16->FP16 across NN/NT/TN/TT)
            let (batch, m, n, k) = (3usize, 19usize, 17usize, 23usize);
            let alpha_f32 = 1.25f32;
            let beta_f32 = -0.5f32;
            for (ta, tb, label) in [
                (
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_N,
                    "NN",
                ),
                (
                    cublasOperation_t::CUBLAS_OP_N,
                    cublasOperation_t::CUBLAS_OP_T,
                    "NT",
                ),
                (
                    cublasOperation_t::CUBLAS_OP_T,
                    cublasOperation_t::CUBLAS_OP_N,
                    "TN",
                ),
                (
                    cublasOperation_t::CUBLAS_OP_T,
                    cublasOperation_t::CUBLAS_OP_T,
                    "TT",
                ),
            ] {
                let (ar, ac) = if ta == cublasOperation_t::CUBLAS_OP_N {
                    (m, k)
                } else {
                    (k, m)
                };
                let (br, bc) = if tb == cublasOperation_t::CUBLAS_OP_N {
                    (k, n)
                } else {
                    (n, k)
                };
                let lda = ar + 3;
                let ldb = br + 2;
                let ldc = m + 5;
                let sa = lda * ac;
                let sb = ldb * bc;
                let sc = ldc * n;

                // FP32 path
                let ha32 = lcg_f32(0x1111_0001, batch * sa, 64.0);
                let hb32 = lcg_f32(0x2222_0002, batch * sb, 64.0);
                let hc32 = lcg_f32(0x3333_0003, batch * sc, 32.0);
                let (mut da32, mut db32, mut dc32_s, mut dc32_b) = (0u64, 0u64, 0u64, 0u64);
                assert_eq!(
                    cuMemAlloc_v2(&mut da32, ha32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut db32, hb32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut dc32_s, hc32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut dc32_b, hc32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(da32, ha32.as_ptr().cast(), ha32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db32, hb32.as_ptr().cast(), hb32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dc32_s, hc32.as_ptr().cast(), hc32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dc32_b, hc32.as_ptr().cast(), hc32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );

                assert_eq!(
                    cublasGemmStridedBatchedEx(
                        handle,
                        ta,
                        tb,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha_f32 as *const f32).cast(),
                        da32 as *const c_void,
                        cudaDataType_t::CUDA_R_32F,
                        lda as c_int,
                        sa as i64,
                        db32 as *const c_void,
                        cudaDataType_t::CUDA_R_32F,
                        ldb as c_int,
                        sb as i64,
                        (&beta_f32 as *const f32).cast(),
                        dc32_s as *mut c_void,
                        cudaDataType_t::CUDA_R_32F,
                        ldc as c_int,
                        sc as i64,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );

                let ap32: Vec<u64> = (0..batch).map(|b| da32 + (b * sa * 4) as u64).collect();
                let bp32: Vec<u64> = (0..batch).map(|b| db32 + (b * sb * 4) as u64).collect();
                let cp32: Vec<u64> = (0..batch).map(|b| dc32_b + (b * sc * 4) as u64).collect();
                let (mut dap, mut dbp, mut dcp) = (0u64, 0u64, 0u64);
                assert_eq!(cuMemAlloc_v2(&mut dap, batch * 8), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dbp, batch * 8), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut dcp, batch * 8), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(dap, ap32.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dbp, bp32.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dcp, cp32.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );

                assert_eq!(
                    cublasGemmBatchedEx(
                        handle,
                        ta,
                        tb,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha_f32 as *const f32).cast(),
                        dap as *const *const c_void,
                        cudaDataType_t::CUDA_R_32F,
                        lda as c_int,
                        dbp as *const *const c_void,
                        cudaDataType_t::CUDA_R_32F,
                        ldb as c_int,
                        (&beta_f32 as *const f32).cast(),
                        dcp as *const *mut c_void,
                        cudaDataType_t::CUDA_R_32F,
                        ldc as c_int,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                let mut got32_s = vec![0.0f32; batch * sc];
                let mut got32_b = vec![0.0f32; batch * sc];
                assert_eq!(
                    cuMemcpyDtoH_v2(got32_s.as_mut_ptr().cast(), dc32_s, got32_s.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyDtoH_v2(got32_b.as_mut_ptr().cast(), dc32_b, got32_b.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    got32_s, got32_b,
                    "GemmBatchedEx vs StridedBatchedEx FP32 {label}"
                );
                for b in 0..batch {
                    for col in 0..n {
                        for row in 0..m {
                            let mut acc = 0.0f64;
                            for p in 0..k {
                                let av = if ta == cublasOperation_t::CUBLAS_OP_N {
                                    ha32[b * sa + row + p * lda]
                                } else {
                                    ha32[b * sa + p + row * lda]
                                };
                                let bv = if tb == cublasOperation_t::CUBLAS_OP_N {
                                    hb32[b * sb + p + col * ldb]
                                } else {
                                    hb32[b * sb + col + p * ldb]
                                };
                                acc += f64::from(av) * f64::from(bv);
                            }
                            let ref_v = f64::from(alpha_f32) * acc
                                + f64::from(beta_f32) * f64::from(hc32[b * sc + row + col * ldc]);
                            let got_v = f64::from(got32_s[b * sc + row + col * ldc]);
                            assert!(
                                (got_v - ref_v).abs() < 1e-5,
                                "GemmStridedBatchedEx FP32 {label} mismatch at b={b} ({row},{col}): got={got_v} ref={ref_v}"
                            );
                        }
                    }
                }

                // FP16 -> FP16 and FP16 -> FP32 strided & pointer-array batched
                let ha16: Vec<u16> = ha32.iter().copied().map(f32_to_f16).collect();
                let hb16: Vec<u16> = hb32.iter().copied().map(f32_to_f16).collect();
                let hc16: Vec<u16> = hc32.iter().copied().map(f32_to_f16).collect();
                let (mut da16, mut db16, mut dc16_s, mut dc16_f32) = (0u64, 0u64, 0u64, 0u64);
                assert_eq!(
                    cuMemAlloc_v2(&mut da16, ha16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut db16, hb16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut dc16_s, hc16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut dc16_f32, hc32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(da16, ha16.as_ptr().cast(), ha16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db16, hb16.as_ptr().cast(), hb16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dc16_s, hc16.as_ptr().cast(), hc16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dc16_f32, hc32.as_ptr().cast(), hc32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );

                assert_eq!(
                    cublasGemmStridedBatchedEx(
                        handle,
                        ta,
                        tb,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha_f32 as *const f32).cast(),
                        da16 as *const c_void,
                        cudaDataType_t::CUDA_R_16F,
                        lda as c_int,
                        sa as i64,
                        db16 as *const c_void,
                        cudaDataType_t::CUDA_R_16F,
                        ldb as c_int,
                        sb as i64,
                        (&beta_f32 as *const f32).cast(),
                        dc16_s as *mut c_void,
                        cudaDataType_t::CUDA_R_16F,
                        ldc as c_int,
                        sc as i64,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );

                let ap16: Vec<u64> = (0..batch).map(|b| da16 + (b * sa * 2) as u64).collect();
                let bp16: Vec<u64> = (0..batch).map(|b| db16 + (b * sb * 2) as u64).collect();
                let cp16_f32: Vec<u64> =
                    (0..batch).map(|b| dc16_f32 + (b * sc * 4) as u64).collect();
                assert_eq!(
                    cuMemcpyHtoD_v2(dap, ap16.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dbp, bp16.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(dcp, cp16_f32.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cublasGemmBatchedEx(
                        handle,
                        ta,
                        tb,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha_f32 as *const f32).cast(),
                        dap as *const *const c_void,
                        cudaDataType_t::CUDA_R_16F,
                        lda as c_int,
                        dbp as *const *const c_void,
                        cudaDataType_t::CUDA_R_16F,
                        ldb as c_int,
                        (&beta_f32 as *const f32).cast(),
                        dcp as *const *mut c_void,
                        cudaDataType_t::CUDA_R_32F,
                        ldc as c_int,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                let mut got16 = vec![0u16; batch * sc];
                let mut got16_f32 = vec![0.0f32; batch * sc];
                assert_eq!(
                    cuMemcpyDtoH_v2(got16.as_mut_ptr().cast(), dc16_s, got16.len() * 2),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyDtoH_v2(got16_f32.as_mut_ptr().cast(), dc16_f32, got16_f32.len() * 4),
                    CUresult::CUDA_SUCCESS
                );
                for b in 0..batch {
                    for col in 0..n {
                        for row in 0..m {
                            let mut acc = 0.0f64;
                            for p in 0..k {
                                let av = if ta == cublasOperation_t::CUBLAS_OP_N {
                                    f16_to_f32(ha16[b * sa + row + p * lda])
                                } else {
                                    f16_to_f32(ha16[b * sa + p + row * lda])
                                };
                                let bv = if tb == cublasOperation_t::CUBLAS_OP_N {
                                    f16_to_f32(hb16[b * sb + p + col * ldb])
                                } else {
                                    f16_to_f32(hb16[b * sb + col + p * ldb])
                                };
                                acc += f64::from(av) * f64::from(bv);
                            }
                            let ref_f32 = f64::from(alpha_f32) * acc
                                + f64::from(beta_f32) * f64::from(hc32[b * sc + row + col * ldc]);
                            assert!(
                                (f64::from(got16_f32[b * sc + row + col * ldc]) - ref_f32).abs()
                                    < 1e-4,
                                "GemmBatchedEx FP16->F32 {label} mismatch at b={b} ({row},{col})"
                            );
                            let ref_f16_acc = f64::from(alpha_f32) * acc
                                + f64::from(beta_f32)
                                    * f64::from(f16_to_f32(hc16[b * sc + row + col * ldc]));
                            let exp_h16 = f32_to_f16(ref_f16_acc as f32);
                            let got_h16 = got16[b * sc + row + col * ldc];
                            let ulp_h16 = got_h16.abs_diff(exp_h16);
                            assert!(
                                ulp_h16 <= 1,
                                "GemmStridedBatchedEx FP16->F16 {label} mismatch at b={b} ({row},{col}): got={got_h16:#06x} exp={exp_h16:#06x} ulp={ulp_h16}"
                            );
                        }
                    }
                }

                // Honest rejection of BF16/INT8 in batched Ex calls
                assert_eq!(
                    cublasGemmStridedBatchedEx(
                        handle,
                        ta,
                        tb,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha_f32 as *const f32).cast(),
                        da16 as *const c_void,
                        cudaDataType_t::CUDA_R_16BF,
                        lda as c_int,
                        sa as i64,
                        db16 as *const c_void,
                        cudaDataType_t::CUDA_R_16BF,
                        ldb as c_int,
                        sb as i64,
                        (&beta_f32 as *const f32).cast(),
                        dc16_s as *mut c_void,
                        cudaDataType_t::CUDA_R_16BF,
                        ldc as c_int,
                        sc as i64,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
                );

                for p in [
                    dc16_f32, dc16_s, db16, da16, dcp, dbp, dap, dc32_b, dc32_s, db32, da32,
                ] {
                    assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                }
            }

            // 3. cublasStrsmBatched: ALL 16 combinations of (Left/Right, Lower/Upper, N/T, NonUnit/Unit)
            //    with odd dimensions (m=13, n=9, lda=dim+3, ldb=m+4, batch=4, alpha=-1.75)
            let (tm, tn, tbatch) = (13usize, 9usize, 4usize);
            let talpha = -1.75f32;
            let mut trsm_cases = 0usize;
            for side in [
                cublasSideMode_t::CUBLAS_SIDE_LEFT,
                cublasSideMode_t::CUBLAS_SIDE_RIGHT,
            ] {
                let adim = if side == cublasSideMode_t::CUBLAS_SIDE_RIGHT {
                    tn
                } else {
                    tm
                };
                let tlda = adim + 3;
                let tldb = tm + 4;
                let sa = tlda * adim;
                let sb = tldb * tn;

                for uplo in [
                    cublasFillMode_t::CUBLAS_FILL_MODE_LOWER,
                    cublasFillMode_t::CUBLAS_FILL_MODE_UPPER,
                ] {
                    for trans in [
                        cublasOperation_t::CUBLAS_OP_N,
                        cublasOperation_t::CUBLAS_OP_T,
                    ] {
                        for diag in [
                            cublasDiagType_t::CUBLAS_DIAG_NON_UNIT,
                            cublasDiagType_t::CUBLAS_DIAG_UNIT,
                        ] {
                            let mut ha = vec![0.0f32; tbatch * sa];
                            let raw_a =
                                lcg_f32(0x7000_0001 + trsm_cases as u32, tbatch * sa, 128.0);
                            for b in 0..tbatch {
                                for c in 0..adim {
                                    for r in 0..adim {
                                        let idx = b * sa + r + c * tlda;
                                        if r == c {
                                            // Diagonally dominant non-zero entries
                                            ha[idx] = if diag == cublasDiagType_t::CUBLAS_DIAG_UNIT
                                            {
                                                99.0 // Must be ignored when UNIT diagonal!
                                            } else {
                                                2.5 + (raw_a[idx].abs() * 0.5)
                                            };
                                        } else {
                                            ha[idx] = raw_a[idx] * 0.25;
                                        }
                                    }
                                }
                            }
                            let hb0 = lcg_f32(0x8000_0001 + trsm_cases as u32, tbatch * sb, 32.0);
                            let mut hb_ref = hb0.clone();
                            for b in 0..tbatch {
                                cpu_f64_strsm(
                                    side,
                                    uplo,
                                    trans,
                                    diag,
                                    tm,
                                    tn,
                                    talpha,
                                    &ha[b * sa..(b + 1) * sa],
                                    tlda,
                                    &mut hb_ref[b * sb..(b + 1) * sb],
                                    tldb,
                                );
                            }

                            let (mut d_ta, mut d_tb, mut d_tap, mut d_tbp) =
                                (0u64, 0u64, 0u64, 0u64);
                            assert_eq!(
                                cuMemAlloc_v2(&mut d_ta, ha.len() * 4),
                                CUresult::CUDA_SUCCESS
                            );
                            assert_eq!(
                                cuMemAlloc_v2(&mut d_tb, hb0.len() * 4),
                                CUresult::CUDA_SUCCESS
                            );
                            assert_eq!(
                                cuMemAlloc_v2(&mut d_tap, tbatch * 8),
                                CUresult::CUDA_SUCCESS
                            );
                            assert_eq!(
                                cuMemAlloc_v2(&mut d_tbp, tbatch * 8),
                                CUresult::CUDA_SUCCESS
                            );
                            assert_eq!(
                                cuMemcpyHtoD_v2(d_ta, ha.as_ptr().cast(), ha.len() * 4),
                                CUresult::CUDA_SUCCESS
                            );
                            assert_eq!(
                                cuMemcpyHtoD_v2(d_tb, hb0.as_ptr().cast(), hb0.len() * 4),
                                CUresult::CUDA_SUCCESS
                            );
                            let ap: Vec<u64> =
                                (0..tbatch).map(|b| d_ta + (b * sa * 4) as u64).collect();
                            let bp: Vec<u64> =
                                (0..tbatch).map(|b| d_tb + (b * sb * 4) as u64).collect();
                            assert_eq!(
                                cuMemcpyHtoD_v2(d_tap, ap.as_ptr().cast(), tbatch * 8),
                                CUresult::CUDA_SUCCESS
                            );
                            assert_eq!(
                                cuMemcpyHtoD_v2(d_tbp, bp.as_ptr().cast(), tbatch * 8),
                                CUresult::CUDA_SUCCESS
                            );

                            assert_eq!(
                                cublasStrsmBatched(
                                    handle,
                                    side,
                                    uplo,
                                    trans,
                                    diag,
                                    tm as c_int,
                                    tn as c_int,
                                    &talpha,
                                    d_tap as *const *const f32,
                                    tlda as c_int,
                                    d_tbp as *const *mut f32,
                                    tldb as c_int,
                                    tbatch as c_int,
                                ),
                                cublasStatus_t::CUBLAS_STATUS_SUCCESS
                            );
                            assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                            let mut got_b = vec![0.0f32; tbatch * sb];
                            assert_eq!(
                                cuMemcpyDtoH_v2(got_b.as_mut_ptr().cast(), d_tb, got_b.len() * 4),
                                CUresult::CUDA_SUCCESS
                            );
                            for b in 0..tbatch {
                                for c in 0..tn {
                                    for r in 0..tm {
                                        let idx = b * sb + r + c * tldb;
                                        let diff =
                                            (f64::from(got_b[idx]) - f64::from(hb_ref[idx])).abs();
                                        assert!(
                                            diff < 1e-5,
                                            "TRSM mismatch case={trsm_cases} b={b} ({r},{c}): got={} ref={}",
                                            got_b[idx],
                                            hb_ref[idx]
                                        );
                                    }
                                }
                            }
                            for p in [d_tbp, d_tap, d_tb, d_ta] {
                                assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                            }
                            trsm_cases += 1;
                        }
                    }
                }
            }
            assert_eq!(trsm_cases, 16);
        }

        assert_eq!(
            cublasDestroy_v2(handle),
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }

    #[test]
    fn cublas_phase3_sgemm_regblock_odd_dims_nan_guard_and_2048_bench() {
        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut cnt = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut cnt) },
            CUresult::CUDA_SUCCESS
        );
        if cnt == 0 {
            return;
        }

        let mut handle: cublasHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasCreate_v2(&mut handle) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );

        let (fn_tiled, stream) = {
            let reg = registry().lock().expect("lock");
            let st = reg.handles.get(&(handle as u64)).expect("handle");
            (st.fn_sgemm_tiled16, st.stream)
        };

        // 1. Odd dimensions across ALL 4 transpose modes (NN, NT, TN, TT) + non-zero alpha/beta
        let odd_shapes = [
            (1usize, 1usize, 1usize),
            (7, 13, 19),
            (33, 65, 49),
            (129, 97, 113),
        ];
        let ops = [
            (
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_N,
                "NN",
            ),
            (
                cublasOperation_t::CUBLAS_OP_N,
                cublasOperation_t::CUBLAS_OP_T,
                "NT",
            ),
            (
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                "TN",
            ),
            (
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_T,
                "TT",
            ),
        ];
        let alpha = -1.25f32;
        let beta = 0.375f32;

        unsafe {
            for (m, n, k) in odd_shapes {
                for (ta, tb, label) in ops {
                    let (a_rows, a_cols, lda) = match ta {
                        cublasOperation_t::CUBLAS_OP_N => (m, k, m + 3),
                        _ => (k, m, k + 2),
                    };
                    let (b_rows, b_cols, ldb) = match tb {
                        cublasOperation_t::CUBLAS_OP_N => (k, n, k + 5),
                        _ => (n, k, n + 1),
                    };
                    let ldc = m + 4;
                    let a = lcg_f32(0x3141_5926 + (m * 7 + n * 13) as u32, lda * a_cols, 64.0);
                    let b = lcg_f32(0x2718_2818 + (k * 11) as u32, ldb * b_cols, 64.0);
                    let c0 = lcg_f32(0x1618_0339 + (m + n) as u32, ldc * n, 32.0);
                    let _ = (a_rows, b_rows);

                    let mut exp = c0.clone();
                    for col in 0..n {
                        for row in 0..m {
                            let mut acc = 0.0f64;
                            for p in 0..k {
                                let av = match ta {
                                    cublasOperation_t::CUBLAS_OP_N => a[row + p * lda],
                                    _ => a[p + row * lda],
                                };
                                let bv = match tb {
                                    cublasOperation_t::CUBLAS_OP_N => b[p + col * ldb],
                                    _ => b[col + p * ldb],
                                };
                                acc += f64::from(av) * f64::from(bv);
                            }
                            exp[row + col * ldc] = (f64::from(alpha) * acc
                                + f64::from(beta) * f64::from(c0[row + col * ldc]))
                                as f32;
                        }
                    }

                    let (mut da, mut db, mut dc) = (0u64, 0u64, 0u64);
                    assert_eq!(cuMemAlloc_v2(&mut da, a.len() * 4), CUresult::CUDA_SUCCESS);
                    assert_eq!(cuMemAlloc_v2(&mut db, b.len() * 4), CUresult::CUDA_SUCCESS);
                    assert_eq!(cuMemAlloc_v2(&mut dc, c0.len() * 4), CUresult::CUDA_SUCCESS);
                    assert_eq!(
                        cuMemcpyHtoD_v2(da, a.as_ptr().cast(), a.len() * 4),
                        CUresult::CUDA_SUCCESS
                    );
                    assert_eq!(
                        cuMemcpyHtoD_v2(db, b.as_ptr().cast(), b.len() * 4),
                        CUresult::CUDA_SUCCESS
                    );
                    assert_eq!(
                        cuMemcpyHtoD_v2(dc, c0.as_ptr().cast(), c0.len() * 4),
                        CUresult::CUDA_SUCCESS
                    );

                    assert_eq!(
                        cublasSgemm_v2(
                            handle,
                            ta,
                            tb,
                            m as c_int,
                            n as c_int,
                            k as c_int,
                            &alpha,
                            da as *const f32,
                            lda as c_int,
                            db as *const f32,
                            ldb as c_int,
                            &beta,
                            dc as *mut f32,
                            ldc as c_int,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                    let mut got = vec![0.0f32; ldc * n];
                    assert_eq!(
                        cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), dc, got.len() * 4),
                        CUresult::CUDA_SUCCESS
                    );
                    for col in 0..n {
                        for row in 0..m {
                            let idx = row + col * ldc;
                            let diff = (f64::from(got[idx]) - f64::from(exp[idx])).abs();
                            assert!(
                                diff < 2e-4,
                                "odd SGEMM {label} ({m}x{n}x{k}) mismatch at ({row},{col}): got={} exp={} diff={diff}",
                                got[idx],
                                exp[idx]
                            );
                        }
                    }

                    // Beta == 0 NaN guard check on C filled with NaN (for 129x97x113 NN)
                    if (m, n, k) == (129, 97, 113) && label == "NN" {
                        let c_nan = vec![f32::NAN; ldc * n];
                        let zero_b = 0.0f32;
                        let one_a = 1.0f32;
                        assert_eq!(
                            cuMemcpyHtoD_v2(dc, c_nan.as_ptr().cast(), c_nan.len() * 4),
                            CUresult::CUDA_SUCCESS
                        );
                        assert_eq!(
                            cublasSgemm_v2(
                                handle,
                                ta,
                                tb,
                                m as c_int,
                                n as c_int,
                                k as c_int,
                                &one_a,
                                da as *const f32,
                                lda as c_int,
                                db as *const f32,
                                ldb as c_int,
                                &zero_b,
                                dc as *mut f32,
                                ldc as c_int,
                            ),
                            cublasStatus_t::CUBLAS_STATUS_SUCCESS
                        );
                        assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                        assert_eq!(
                            cuMemcpyDtoH_v2(got.as_mut_ptr().cast(), dc, got.len() * 4),
                            CUresult::CUDA_SUCCESS
                        );
                        for col in 0..n {
                            for row in 0..m {
                                let v = got[row + col * ldc];
                                assert!(!v.is_nan(), "beta==0 NaN leak at ({row},{col})");
                            }
                        }
                    }

                    for p in [dc, db, da] {
                        assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                    }
                }
            }
            println!(
                "[PASS] odd-dim SGEMM 64x64 accuracy (1x1x1, 7x13x19, 33x65x49, 129x97x113 across NN/NT/TN/TT + beta==0 NaN guard)"
            );

            // 2. Square 256^3, 512^3, 1024^3, 2048^3 accuracy (regblock_64x64 vs tiled_16x16 baseline)
            //    + Median-of-5 25 MHz HW-timestamp benchmark!
            let one = 1.0f32;
            let zero = 0.0f32;
            for d in [256usize, 512, 1024, 2048] {
                let a = lcg_f32(0x1234_5678, d * d, 128.0);
                let b = lcg_f32(0x8765_4321, d * d, 128.0);
                let (mut da, mut db, mut dc_tiled, mut dc_rb) = (0u64, 0u64, 0u64, 0u64);
                assert_eq!(cuMemAlloc_v2(&mut da, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(cuMemAlloc_v2(&mut db, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemAlloc_v2(&mut dc_tiled, d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(cuMemAlloc_v2(&mut dc_rb, d * d * 4), CUresult::CUDA_SUCCESS);
                assert_eq!(
                    cuMemcpyHtoD_v2(da, a.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(db, b.as_ptr().cast(), d * d * 4),
                    CUresult::CUDA_SUCCESS
                );

                // Warmup x2 + 5 timed runs for tiled_16x16
                let mut tiled_times = [0u64; 5];
                for iter in 0..7usize {
                    assert_eq!(
                        dispatch_gemm_kernel(
                            fn_tiled,
                            stream,
                            16,
                            16,
                            2048,
                            cublasOperation_t::CUBLAS_OP_N,
                            cublasOperation_t::CUBLAS_OP_N,
                            d as c_int,
                            d as c_int,
                            d as c_int,
                            one,
                            da,
                            d as c_int,
                            db,
                            d as c_int,
                            zero,
                            dc_tiled,
                            d as c_int,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                    if iter >= 2 {
                        tiled_times[iter - 2] = current_context_gpu_telemetry()
                            .expect("telemetry")
                            .last_gpu_dispatch_ns;
                    }
                }
                tiled_times.sort_unstable();
                let tiled_med_ns = tiled_times[2];

                // Warmup x2 + 5 timed runs for regblock_64x64
                let mut rb_times = [0u64; 5];
                for iter in 0..7usize {
                    assert_eq!(
                        cublasSgemm_v2(
                            handle,
                            cublasOperation_t::CUBLAS_OP_N,
                            cublasOperation_t::CUBLAS_OP_N,
                            d as c_int,
                            d as c_int,
                            d as c_int,
                            &one,
                            da as *const f32,
                            d as c_int,
                            db as *const f32,
                            d as c_int,
                            &zero,
                            dc_rb as *mut f32,
                            d as c_int,
                        ),
                        cublasStatus_t::CUBLAS_STATUS_SUCCESS
                    );
                    assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);
                    if iter >= 2 {
                        rb_times[iter - 2] = current_context_gpu_telemetry()
                            .expect("telemetry")
                            .last_gpu_dispatch_ns;
                    }
                }
                rb_times.sort_unstable();
                let rb_med_ns = rb_times[2];

                // Verify regblock_64x64 matches tiled_16x16 across ALL d*d elements!
                let mut out_tiled = vec![0.0f32; d * d];
                let mut out_rb = vec![0.0f32; d * d];
                assert_eq!(
                    cuMemcpyDtoH_v2(out_tiled.as_mut_ptr().cast(), dc_tiled, d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyDtoH_v2(out_rb.as_mut_ptr().cast(), dc_rb, d * d * 4),
                    CUresult::CUDA_SUCCESS
                );
                let mut max_diff = 0.0f64;
                for idx in 0..(d * d) {
                    let diff = (f64::from(out_tiled[idx]) - f64::from(out_rb[idx])).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                }
                assert!(
                    max_diff < 1e-4,
                    "SGEMM {d}^3 tiled16 vs regblock64 max_diff={max_diff}"
                );

                let flops = 2.0 * (d as f64) * (d as f64) * (d as f64);
                let tiled_gf = flops / (tiled_med_ns as f64);
                let rb_gf = flops / (rb_med_ns as f64);
                let speedup = (tiled_med_ns as f64) / (rb_med_ns as f64);
                println!(
                    "[MED5 RX590] SGEMM {d}x{d}x{d} | tiled_16x16={tiled_gf:.2} GFLOP/s ({:.3} ms) | regblock_64x64={rb_gf:.2} GFLOP/s ({:.3} ms) | {speedup:.2}x | max_diff={max_diff:.2e}",
                    tiled_med_ns as f64 / 1e6,
                    rb_med_ns as f64 / 1e6,
                );

                for p in [dc_rb, dc_tiled, db, da] {
                    assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                }
            }
        }

        assert_eq!(
            cublasDestroy_v2(handle),
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }

    #[test]
    fn cublas_gemm_batched_ex_gpu_written_bda_ptrs_and_vmm_live_rx590() {
        use amdrive_cuda::abi::{
            CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            CU_MEM_ALLOCATION_TYPE_PINNED, CU_MEM_HANDLE_TYPE_NONE, CU_MEM_LOCATION_TYPE_DEVICE,
            CUmemAccessDesc, CUmemAllocationProp, CUmemAllocationPropAllocFlags,
            CUmemGenericAllocationHandle, CUmemLocation,
        };
        use amdrive_cuda::{
            cuMemAddressFree, cuMemAddressReserve, cuMemCreate, cuMemGetAllocationGranularity,
            cuMemMap, cuMemRelease, cuMemSetAccess, cuMemUnmap,
        };

        const SET_BATCH_PTRS_PTX: &[u8] = concat!(
            ".version 7.0\n",
            ".target sm_61\n",
            ".address_size 64\n",
            ".visible .entry set_batch_ptrs(\n",
            "    .param .u64 p_a_arr,\n",
            "    .param .u64 p_b_arr,\n",
            "    .param .u64 p_c_arr,\n",
            "    .param .u64 p_a_base,\n",
            "    .param .u64 p_b_base,\n",
            "    .param .u64 p_c_base,\n",
            "    .param .u64 p_sa,\n",
            "    .param .u64 p_sb,\n",
            "    .param .u64 p_sc,\n",
            "    .param .u32 p_batch\n",
            ") {\n",
            "    .reg .pred %p<2>;\n",
            "    .reg .u32 %r<4>;\n",
            "    .reg .u64 %rd<16>;\n",
            "    ld.param.u32 %r0, [p_batch];\n",
            "    mov.u32 %r1, %tid.x;\n",
            "    setp.ge.u32 %p0, %r1, %r0;\n",
            "    @%p0 bra DONE;\n",
            "    ld.param.u64 %rd0, [p_a_arr];\n",
            "    ld.param.u64 %rd1, [p_b_arr];\n",
            "    ld.param.u64 %rd2, [p_c_arr];\n",
            "    ld.param.u64 %rd3, [p_a_base];\n",
            "    ld.param.u64 %rd4, [p_b_base];\n",
            "    ld.param.u64 %rd5, [p_c_base];\n",
            "    ld.param.u64 %rd6, [p_sa];\n",
            "    ld.param.u64 %rd7, [p_sb];\n",
            "    ld.param.u64 %rd8, [p_sc];\n",
            "    cvta.to.global.u64 %rd0, %rd0;\n",
            "    cvta.to.global.u64 %rd1, %rd1;\n",
            "    cvta.to.global.u64 %rd2, %rd2;\n",
            "    cvt.u64.u32 %rd9, %r1;\n",
            "    shl.b64 %rd10, %rd9, 3;\n",
            "    mul.lo.u64 %rd11, %rd9, %rd6;\n",
            "    add.u64 %rd11, %rd3, %rd11;\n",
            "    add.u64 %rd12, %rd0, %rd10;\n",
            "    st.global.u64 [%rd12], %rd11;\n",
            "    mul.lo.u64 %rd11, %rd9, %rd7;\n",
            "    add.u64 %rd11, %rd4, %rd11;\n",
            "    add.u64 %rd12, %rd1, %rd10;\n",
            "    st.global.u64 [%rd12], %rd11;\n",
            "    mul.lo.u64 %rd11, %rd9, %rd8;\n",
            "    add.u64 %rd11, %rd5, %rd11;\n",
            "    add.u64 %rd12, %rd2, %rd10;\n",
            "    st.global.u64 [%rd12], %rd11;\n",
            "DONE:\n",
            "    ret;\n",
            "}\n\0",
        )
        .as_bytes();

        assert_eq!(cuInit(0), CUresult::CUDA_SUCCESS);
        let mut dev_count = 0;
        assert_eq!(
            unsafe { cuDeviceGetCount(&mut dev_count) },
            CUresult::CUDA_SUCCESS
        );
        if dev_count == 0 {
            return;
        }
        let mut handle: cublasHandle_t = ptr::null_mut();
        assert_eq!(
            unsafe { cublasCreate_v2(&mut handle) },
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );

        // Exact ggml-cuda 16-token prefill shape: m=256, n=16, k=64, batch_count=9,
        // with A in a VMM-mapped 2 MiB buffer and B/C in cuMemAlloc_v2 buffers!
        let (m, n, k, batch) = (256usize, 16usize, 64usize, 9usize);
        let (lda, ldb, ldc) = (k, k, m); // TN layout: A is (k x m), B is (k x n), C is (m x n)
        let (sa, sb, sc) = (k * m, k * n, m * n);

        let prop = CUmemAllocationProp {
            type_: CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: CU_MEM_HANDLE_TYPE_NONE,
            location: CUmemLocation {
                type_: CU_MEM_LOCATION_TYPE_DEVICE,
                id: 0,
            },
            win32HandleMetaData: ptr::null_mut(),
            allocFlags: CUmemAllocationPropAllocFlags::default(),
        };
        let mut gran = 0usize;
        unsafe {
            assert_eq!(
                cuMemGetAllocationGranularity(&mut gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                CUresult::CUDA_SUCCESS
            );
            let mut vmm_a: CUdeviceptr = 0;
            let mut vmm_h: CUmemGenericAllocationHandle = 0;
            assert_eq!(
                cuMemAddressReserve(&mut vmm_a, gran, gran, 0, 0),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuMemCreate(&mut vmm_h, gran, &prop, 0),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(cuMemMap(vmm_a, gran, 0, vmm_h, 0), CUresult::CUDA_SUCCESS);
            let desc_rw = CUmemAccessDesc {
                location: CUmemLocation {
                    type_: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: 0,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            assert_eq!(
                cuMemSetAccess(vmm_a, gran, &desc_rw, 1),
                CUresult::CUDA_SUCCESS
            );

            let mut m_set: CUmodule = ptr::null_mut();
            let mut f_set: CUfunction = ptr::null_mut();
            assert_eq!(
                cuModuleLoadData(&mut m_set, SET_BATCH_PTRS_PTX.as_ptr().cast()),
                CUresult::CUDA_SUCCESS
            );
            assert_eq!(
                cuModuleGetFunction(&mut f_set, m_set, c"set_batch_ptrs".as_ptr()),
                CUresult::CUDA_SUCCESS
            );

            // Test BOTH FP32 and FP16 (ggml-cuda uses both in prefill attention)!
            let ha32 = lcg_f32(101, batch * sa, 64.0);
            let hb32 = lcg_f32(202, batch * sb, 64.0);

            for &(is_fp16, elem_bytes, dtype, tol) in &[
                (false, 4usize, cudaDataType_t::CUDA_R_32F, 1e-3f64),
                (true, 2usize, cudaDataType_t::CUDA_R_16F, 2e-2f64),
            ] {
                let mut d_b: CUdeviceptr = 0;
                let mut d_c_gpu_ptrs: CUdeviceptr = 0;
                let mut d_c_host_ptrs: CUdeviceptr = 0;
                let mut d_a_arr: CUdeviceptr = 0;
                let mut d_b_arr: CUdeviceptr = 0;
                let mut d_c_arr: CUdeviceptr = 0;
                assert_eq!(
                    cuMemAlloc_v2(&mut d_b, batch * sb * elem_bytes),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut d_c_gpu_ptrs, batch * sc * elem_bytes),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut d_c_host_ptrs, batch * sc * elem_bytes),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut d_a_arr, batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut d_b_arr, batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemAlloc_v2(&mut d_c_arr, batch * 8),
                    CUresult::CUDA_SUCCESS
                );

                if !is_fp16 {
                    assert_eq!(
                        cuMemcpyHtoD_v2(vmm_a, ha32.as_ptr().cast(), batch * sa * 4),
                        CUresult::CUDA_SUCCESS
                    );
                    assert_eq!(
                        cuMemcpyHtoD_v2(d_b, hb32.as_ptr().cast(), batch * sb * 4),
                        CUresult::CUDA_SUCCESS
                    );
                } else {
                    let ha16: Vec<u16> = ha32.iter().map(|&v| f32_to_f16(v)).collect();
                    let hb16: Vec<u16> = hb32.iter().map(|&v| f32_to_f16(v)).collect();
                    assert_eq!(
                        cuMemcpyHtoD_v2(vmm_a, ha16.as_ptr().cast(), batch * sa * 2),
                        CUresult::CUDA_SUCCESS
                    );
                    assert_eq!(
                        cuMemcpyHtoD_v2(d_b, hb16.as_ptr().cast(), batch * sb * 2),
                        CUresult::CUDA_SUCCESS
                    );
                }

                // 1) GPU kernel writes raw Vulkan BDA pointer arrays (exact ggml-cuda set_tensor_ptrs flow)
                let mut p_a_arr = d_a_arr;
                let mut p_b_arr = d_b_arr;
                let mut p_c_arr = d_c_arr;
                let mut p_a_base = vmm_a;
                let mut p_b_base = d_b;
                let mut p_c_base = d_c_gpu_ptrs;
                let mut p_sa = (sa * elem_bytes) as u64;
                let mut p_sb = (sb * elem_bytes) as u64;
                let mut p_sc = (sc * elem_bytes) as u64;
                let mut p_batch = batch as u32;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_a_arr as *mut u64).cast(),
                    (&mut p_b_arr as *mut u64).cast(),
                    (&mut p_c_arr as *mut u64).cast(),
                    (&mut p_a_base as *mut u64).cast(),
                    (&mut p_b_base as *mut u64).cast(),
                    (&mut p_c_base as *mut u64).cast(),
                    (&mut p_sa as *mut u64).cast(),
                    (&mut p_sb as *mut u64).cast(),
                    (&mut p_sc as *mut u64).cast(),
                    (&mut p_batch as *mut u32).cast(),
                ];
                assert_eq!(
                    cuLaunchKernel(
                        f_set,
                        1,
                        1,
                        1,
                        32,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                let alpha = 1.0f32;
                let beta = 0.0f32;
                assert_eq!(
                    cublasGemmBatchedEx(
                        handle,
                        cublasOperation_t::CUBLAS_OP_T,
                        cublasOperation_t::CUBLAS_OP_N,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha as *const f32).cast(),
                        d_a_arr as *const *const c_void,
                        dtype,
                        lda as c_int,
                        d_b_arr as *const *const c_void,
                        dtype,
                        ldb as c_int,
                        (&beta as *const f32).cast(),
                        d_c_arr as *const *mut c_void,
                        dtype,
                        ldc as c_int,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                // 2) Host-copied synthetic CUdeviceptr arrays (including synthetic VMM VA for A)
                let h_a_ptrs: Vec<u64> = (0..batch)
                    .map(|b| vmm_a + (b * sa * elem_bytes) as u64)
                    .collect();
                let h_b_ptrs: Vec<u64> = (0..batch)
                    .map(|b| d_b + (b * sb * elem_bytes) as u64)
                    .collect();
                let h_c_ptrs: Vec<u64> = (0..batch)
                    .map(|b| d_c_host_ptrs + (b * sc * elem_bytes) as u64)
                    .collect();
                assert_eq!(
                    cuMemcpyHtoD_v2(d_a_arr, h_a_ptrs.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_b_arr, h_b_ptrs.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyHtoD_v2(d_c_arr, h_c_ptrs.as_ptr().cast(), batch * 8),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cublasGemmBatchedEx(
                        handle,
                        cublasOperation_t::CUBLAS_OP_T,
                        cublasOperation_t::CUBLAS_OP_N,
                        m as c_int,
                        n as c_int,
                        k as c_int,
                        (&alpha as *const f32).cast(),
                        d_a_arr as *const *const c_void,
                        dtype,
                        lda as c_int,
                        d_b_arr as *const *const c_void,
                        dtype,
                        ldb as c_int,
                        (&beta as *const f32).cast(),
                        d_c_arr as *const *mut c_void,
                        dtype,
                        ldc as c_int,
                        batch as c_int,
                        cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        -1,
                    ),
                    cublasStatus_t::CUBLAS_STATUS_SUCCESS
                );
                assert_eq!(cuCtxSynchronize(), CUresult::CUDA_SUCCESS);

                // Compare GPU-written BDA run vs host-written synthetic run (bit-identical!) and CPU f64 oracle
                let mut raw_gpu = vec![0u8; batch * sc * elem_bytes];
                let mut raw_host = vec![0u8; batch * sc * elem_bytes];
                assert_eq!(
                    cuMemcpyDtoH_v2(raw_gpu.as_mut_ptr().cast(), d_c_gpu_ptrs, raw_gpu.len()),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    cuMemcpyDtoH_v2(raw_host.as_mut_ptr().cast(), d_c_host_ptrs, raw_host.len()),
                    CUresult::CUDA_SUCCESS
                );
                assert_eq!(
                    raw_gpu, raw_host,
                    "GPU-written BDA ptrs vs synthetic CUdeviceptr mismatch (is_fp16={is_fp16})"
                );

                for b in 0..batch {
                    for col in 0..n {
                        for row in 0..m {
                            let mut acc = 0.0f64;
                            for p in 0..k {
                                let av = if is_fp16 {
                                    f64::from(f16_bits_to_f32(f32_to_f16(
                                        ha32[b * sa + p + row * lda],
                                    )))
                                } else {
                                    f64::from(ha32[b * sa + p + row * lda])
                                };
                                let bv = if is_fp16 {
                                    f64::from(f16_bits_to_f32(f32_to_f16(
                                        hb32[b * sb + p + col * ldb],
                                    )))
                                } else {
                                    f64::from(hb32[b * sb + p + col * ldb])
                                };
                                acc += av * bv;
                            }
                            let idx = b * sc + row + col * ldc;
                            let got = if is_fp16 {
                                let bits =
                                    u16::from_le_bytes([raw_gpu[idx * 2], raw_gpu[idx * 2 + 1]]);
                                f64::from(f16_bits_to_f32(bits))
                            } else {
                                f64::from(f32::from_le_bytes([
                                    raw_gpu[idx * 4],
                                    raw_gpu[idx * 4 + 1],
                                    raw_gpu[idx * 4 + 2],
                                    raw_gpu[idx * 4 + 3],
                                ]))
                            };
                            let err = (got - acc).abs();
                            assert!(
                                err <= tol,
                                "batched GEMM mismatch (is_fp16={is_fp16}) b={b} r={row} c={col}: got={got} exp={acc} err={err}"
                            );
                        }
                    }
                }

                for p in [d_c_arr, d_b_arr, d_a_arr, d_c_host_ptrs, d_c_gpu_ptrs, d_b] {
                    assert_eq!(cuMemFree_v2(p), CUresult::CUDA_SUCCESS);
                }
            }

            assert_eq!(cuModuleUnload(m_set), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemUnmap(vmm_a, gran), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemRelease(vmm_h), CUresult::CUDA_SUCCESS);
            assert_eq!(cuMemAddressFree(vmm_a, gran), CUresult::CUDA_SUCCESS);
        }

        assert_eq!(
            cublasDestroy_v2(handle),
            cublasStatus_t::CUBLAS_STATUS_SUCCESS
        );
    }
}
