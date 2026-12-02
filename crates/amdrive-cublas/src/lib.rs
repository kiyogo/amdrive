#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

//! Rust cuBLAS C-ABI linear algebra library (`libamdrive_cublas.so`) executing
//! genuine PTX compute kernels (`SSCAL`, `SAXPY`, `SDOT`, `SGEMM`) directly on
//! AMD Polaris (`gfx803`) via `amdrive-cuda`.

pub mod abi;
mod kernels;

use crate::abi::*;
use amdrive_cuda::abi::*;
use amdrive_cuda::{
    cuCtxGetCurrent, cuCtxSetCurrent, cuCtxSynchronize, cuDeviceGet, cuDevicePrimaryCtxRetain,
    cuInit, cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemcpyDtoH_v2, cuModuleGetFunction,
    cuModuleLoadData, cuModuleUnload,
};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::{Mutex, OnceLock};

struct HandleState {
    stream: CUstream,
    module: CUmodule,
    fn_sscal: CUfunction,
    fn_saxpy: CUfunction,
    fn_sdot_partial: CUfunction,
    fn_sgemm: CUfunction,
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
    let mut fn_sscal: CUfunction = ptr::null_mut();
    let mut fn_saxpy: CUfunction = ptr::null_mut();
    let mut fn_sdot_partial: CUfunction = ptr::null_mut();
    let mut fn_sgemm: CUfunction = ptr::null_mut();

    // SAFETY: `CUBLAS_KERNELS_PTX` is a valid static NUL-terminated PTX module.
    unsafe {
        if cuModuleLoadData(&mut module, kernels::CUBLAS_KERNELS_PTX.as_ptr().cast())
            != CUresult::CUDA_SUCCESS
        {
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        }
        if cuModuleGetFunction(&mut fn_sscal, module, c"amdrive_sscal".as_ptr())
            != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(&mut fn_saxpy, module, c"amdrive_saxpy".as_ptr())
                != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(
                &mut fn_sdot_partial,
                module,
                c"amdrive_sdot_partial".as_ptr(),
            ) != CUresult::CUDA_SUCCESS
            || cuModuleGetFunction(&mut fn_sgemm, module, c"amdrive_sgemm_colmajor".as_ptr())
                != CUresult::CUDA_SUCCESS
        {
            let _ = cuModuleUnload(module);
            return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
        }
    }

    let Ok(mut reg) = registry().lock() else {
        let _ = cuModuleUnload(module);
        return cublasStatus_t::CUBLAS_STATUS_INTERNAL_ERROR;
    };
    let id = reg.next_id;
    reg.next_id += 1;
    reg.handles.insert(
        id,
        HandleState {
            stream: ptr::null_mut(),
            module,
            fn_sscal,
            fn_saxpy,
            fn_sdot_partial,
            fn_sgemm,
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
    if m < 0
        || n < 0
        || k < 0
        || alpha.is_null()
        || beta.is_null()
        || lda < 1
        || ldb < 1
        || ldc < m.max(1)
    {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
    }
    let min_lda = match transa {
        cublasOperation_t::CUBLAS_OP_N => m.max(1),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => k.max(1),
    };
    let min_ldb = match transb {
        cublasOperation_t::CUBLAS_OP_N => k.max(1),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => n.max(1),
    };
    if lda < min_lda || ldb < min_ldb {
        return cublasStatus_t::CUBLAS_STATUS_INVALID_VALUE;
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
        (st.fn_sgemm, st.stream)
    };

    let (mut a_s_row, mut a_s_k) = match transa {
        cublasOperation_t::CUBLAS_OP_N => (1u32, lda as u32),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => (lda as u32, 1u32),
    };
    let (mut b_s_k, mut b_s_col) = match transb {
        cublasOperation_t::CUBLAS_OP_N => (1u32, ldb as u32),
        cublasOperation_t::CUBLAS_OP_T | cublasOperation_t::CUBLAS_OP_C => (ldb as u32, 1u32),
    };

    // SAFETY: Caller passes valid readable host `alpha` and `beta` pointers.
    let mut alpha_val = unsafe { *alpha };
    let mut beta_val = unsafe { *beta };
    let mut a_ptr = a as CUdeviceptr;
    let mut b_ptr = b as CUdeviceptr;
    let mut c_ptr = c as CUdeviceptr;
    let mut m_u32 = m as u32;
    let mut n_u32 = n as u32;
    let mut k_u32 = k as u32;
    let mut ldc_u32 = ldc as u32;

    let mut params: [*mut c_void; 13] = [
        (&mut a_ptr as *mut CUdeviceptr).cast(),
        (&mut b_ptr as *mut CUdeviceptr).cast(),
        (&mut c_ptr as *mut CUdeviceptr).cast(),
        (&mut m_u32 as *mut u32).cast(),
        (&mut n_u32 as *mut u32).cast(),
        (&mut k_u32 as *mut u32).cast(),
        (&mut a_s_row as *mut u32).cast(),
        (&mut a_s_k as *mut u32).cast(),
        (&mut b_s_k as *mut u32).cast(),
        (&mut b_s_col as *mut u32).cast(),
        (&mut ldc_u32 as *mut u32).cast(),
        (&mut alpha_val as *mut f32).cast(),
        (&mut beta_val as *mut f32).cast(),
    ];

    let grid_x = m_u32.div_ceil(8);
    let grid_y = n_u32.div_ceil(8);
    // SAFETY: Valid kernel handle and stack parameter array.
    let rc = unsafe {
        cuLaunchKernel(
            func,
            grid_x,
            grid_y,
            1,
            8,
            8,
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

#[cfg(test)]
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
                    "[BENCH] cublasSgemm_v2 256x256x256 (naive PTX) on RX 590 GME: gpu={ns} ns ({gflops:.2} GFLOP/s)"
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
}
